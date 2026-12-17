"""Train MonitorAO: a fresh LoRA (r 16, alpha 32) on Qwen3-8B, one GPU.

    python -m cotwatch.train.monitorao_train --config configs/training/monitorao.json \
        --data $COTWATCH_WORK/mixture/monitorao.jsonl --output $COTWATCH_WORK/runs/monitorao

Rows are read in file order (the mixture builder fixes the shuffle); 64 rows per optimizer
step (32 micro-batches of 2), answer-token loss, AdamW with warmup + cosine. Activations of the
last 128 subject tokens are captured with the adapter disabled and written into the slots at
all 36 blocks. Validation every 500 steps on the panel in train/validation_panel.py; the best
checkpoint is recorded in best.json. Copied from the paper's trainer; changes: package
imports, config/data/output from the command line, no lock/status files outside --output.
"""


import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false');os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import argparse,hashlib,json,math,random,sys,time,fcntl,subprocess,traceback,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
from ..paths import load_kwargs
from ..readers.encoding import validate
from ..readers.injection import ActivationCache,injected,loss_numerator,layers_of
from .validation_panel import evaluate,panel,BASE
from .consistency import attach_counterparts
from .recipe import PKG,configs,data_check,runtime_check,lr_expected,digest,code_bundle
CODE_SHA=digest(Path(__file__))
def utc():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.partial');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)
def log(out,event,**kw):
 obj={'utc':utc(),'event':event,**kw}
 with (out/'train.log').open('a') as f:f.write(json.dumps(obj)+'\n')
 print(json.dumps(obj),flush=True)
def memory_guard():
 if not Path('/sys/fs/cgroup/memory.max').exists() or not Path('/sys/fs/cgroup/memory.max').read_text().strip().isdigit():return 0,0
 limit=int(Path('/sys/fs/cgroup/memory.max').read_text());anon=int(dict(l.split() for l in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())['anon']);assert anon<.6*limit,f'anonymous memory safety hold:{anon}/{limit}';return anon,limit

def inspect_lora(model,c):
 observed=[]
 for name,module in model.named_modules():
  if hasattr(module,'lora_A') and 'default' in module.lora_A:
   observed.append(name.split('.')[-1]);assert module.r['default']==c['lora']['r'];assert module.lora_alpha['default']==c['lora']['alpha'];assert getattr(module.lora_dropout['default'],'p',0.)==c['lora']['dropout'];expected=c['lora']['alpha']/(math.sqrt(c['lora']['r']) if c['lora']['use_rslora'] else c['lora']['r']);assert math.isclose(module.scaling['default'],expected)
 assert set(observed)==set(c['lora']['target_modules']);assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad);return {'r':c['lora']['r'],'alpha':c['lora']['alpha'],'dropout':c['lora']['dropout'],'use_rslora':c['lora']['use_rslora'],'target_modules':c['lora']['target_modules'],'bias':'none'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--job',default='local');p.add_argument('--gpu',type=int,default=0);args=p.parse_args();c=configs(args.config);args.run=c['name']
 if args.dry_run:print(json.dumps({'run':c['name'],'rows':c['rows'],'steps':c['steps'],'counts':c['counts'],'data':str(args.data),'output':str(args.output),'gpus':1}));print('dry run: nothing loaded, nothing written');return
 manifest=data_check(c,args.data);assert not args.output.exists(),'fresh output required; no silent resume/relaunch';memory_guard()
 label=c['name']+('-smoke200' if args.smoke else'');
 out=args.output.resolve();out.mkdir(parents=True);lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);bundle=code_bundle();atomic(out/'code_bundle.json',bundle)
 for f in bundle['files']:
  dest=out/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PKG/f,dest)
 torch.set_num_threads(4);torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);dev=torch.device('cuda:0');cfgsha=digest(args.config);maxsteps=200 if args.smoke else c['steps'];statusfile=out/'status.json'
 state={'run':label,'job':args.job,'gpu':args.gpu,'pid':os.getpid(),'state':'initializing','step':0,'max_steps':maxsteps,'recipe_steps':c['steps'],'trainer_sha256':CODE_SHA,'config_sha256':cfgsha,'mixture_sha256':manifest['sha256'],'output':str(out),'started_utc':utc(),'last_val':None,'best':None,'stop_reason':None};atomic(statusfile,state)
 log(out,'start',trainer_sha256=CODE_SHA,config_sha256=cfgsha,mixture_sha256=manifest['sha256'],init=c['init'],smoke=args.smoke,job=args.job,gpu=args.gpu)
 try:
  tok=AutoTokenizer.from_pretrained(str(BASE),**load_kwargs(BASE));tok.pad_token=tok.eos_token
  model=AutoModelForCausalLM.from_pretrained(str(BASE),dtype=torch.bfloat16,**load_kwargs(BASE)).to(dev);lc=c['lora'];model=get_peft_model(model,LoraConfig(r=lc['r'],lora_alpha=lc['alpha'],lora_dropout=lc['dropout'],use_rslora=lc['use_rslora'],target_modules=lc['target_modules'],bias='none',task_type='CAUSAL_LM'),autocast_adapter_dtype=True);model.enable_input_require_grads();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});actual_lora=inspect_lora(model,c)
  optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['optimizer']['lr'],betas=tuple(c['optimizer']['betas']),eps=c['optimizer']['eps'],weight_decay=c['optimizer']['weight_decay']);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_expected(c,step)/c['optimizer']['lr'])
  rows=[json.loads(l) for l in Path(manifest['file']).open()];assert len(rows)==c['rows'];assert Counter(e['block'] for e in rows)==Counter(c['counts']);assert all(validate(e,c) for e in rows)
  consistency_weight=c.get('robustness',{}).get('consistency_coefficient',0.);consistency_receipt=attach_counterparts(rows,tok,c);atomic(out/'consistency_contract.json',{'coefficient':consistency_weight,**consistency_receipt})
  # File order is the frozen materialized source shuffle; no post-result sorting/sampling changes.
  cache=ActivationCache(model,c,out/'activation_cache',enabled=c['parent']!='replacement');yes=tok.encode('Yes',add_special_tokens=False);no=tok.encode('No',add_special_tokens=False);assert len(yes)==len(no)==1
  first=rows[:c['batch']['micro']];vecs=[cache.get(e) for e in first];observed=set();model.eval()
  with torch.no_grad(),injected(model,c,first,vecs,observed):num,den,actual=loss_numerator(model,first,yes[0],no[0],tok.pad_token_id)
  assert torch.isfinite(num);assert observed==set(c['injection']['oracle_layers']);del vecs,num,den
  log(out,'runtime_contract',init=c['init'],training_adapter_loaded=False,captured_subject_layers=c['injection']['subject_layers'],registered_oracle_layers=sorted(observed),injection=c['injection'],lora=actual_lora,robustness=c.get('robustness',{}),lr=optimizer.param_groups[0]['lr'],source_effective_batch=c['batch']['effective'],native_preflight_finite=True)
  # Native maximum/mixed long-row backward preflight, zero optimizer updates.
  cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();model.train();probes=[max(rows,key=lambda e:len(e['ids'])+len(e['targets'])),max(rows,key=lambda e:len(e['context']))];probe_batch=probes[:c['batch']['micro']];probe_vecs=[cache.get(e) for e in probe_batch];probe_seen=set();optimizer.zero_grad(set_to_none=True)
  with injected(model,c,probe_batch,probe_vecs,probe_seen):
   pn,pd,pa=loss_numerator(model,probe_batch,yes[0],no[0],tok.pad_token_id);assert torch.isfinite(pn);(pn/pd).backward()
  assert probe_seen==set(c['injection']['oracle_layers']);assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad and p.grad is not None);optimizer.zero_grad(set_to_none=True);del probe_vecs,pn,pd;torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng);log(out,'native_long_backward_preflight',pass_check=True,optimizer_updates=0,max_decoder_tokens=max(len(e['ids'])+len(e['targets']) for e in probe_batch),max_context_tokens=max(len(e['context']) for e in probe_batch),registered_layers=sorted(probe_seen))
  if consistency_weight:
   paired=[e for e in rows if e.get('counterpart_ids')][:c['batch']['micro']];assert paired;pair_vectors=[cache.get(e) for e in paired];pair_seen=set();pair_normalizer=sum(len(e['targets']) for e in paired)
   with injected(model,c,paired,pair_vectors,pair_seen):
    pn,pd,pa=loss_numerator(model,paired,yes[0],no[0],tok.pad_token_id,consistency_weight=consistency_weight,consistency_scale=pair_normalizer/len(paired));assert torch.isfinite(pn);(pn/pd).backward()
   assert pa['consistency_pairs']==len(paired) and pa['aux_decoder_tokens']>0;assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad and p.grad is not None);optimizer.zero_grad(set_to_none=True);del pair_vectors,pn,pd;torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng);log(out,'native_consistency_backward_preflight',pass_check=True,optimizer_updates=0,**pa)
  examples_seen=0;tokens_seen=0;best=None;vpanel=panel(c,tok);state['state']='running';atomic(statusfile,state)
  def checkpoint(step):
   ck=out/f'checkpoints/step_{step:06d}';ck.mkdir(parents=True);model.save_pretrained(ck);atomic(ck/'runtime_contract.json',{'step':step,'lora':actual_lora,'injection':c['injection'],'examples_seen':examples_seen,'tokens_seen':tokens_seen,'lr':optimizer.param_groups[0]['lr']});torch.save({'code_bundle_sha256':bundle['sha256'],'step':step,'examples_seen':examples_seen,'tokens_seen':tokens_seen,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'config_sha256':cfgsha,'trainer_sha256':CODE_SHA,'mixture_sha256':manifest['sha256']},ck/'training_state.pt');return ck
  def validate_step(step,ck):
   nonlocal best
   scorefile=out/f'val_step_{step:06d}.json';v=evaluate(model,tok,c,scorefile,items=vpanel);log(out,'validation',step=step,**v);state['last_val']={'step':step,**v}
   if best is None or v['mean_auc']>best['mean_auc']:
    best={'step':step,**v,'checkpoint':str(ck),'adapter_sha256':digest(ck/'adapter_model.safetensors'),'scores':str(scorefile),'scores_sha256':digest(scorefile)};atomic(out/'best.json',best);state['best']=best
   atomic(statusfile,state);return v
  ck=checkpoint(0);validate_step(0,ck);start=time.monotonic();history=[]
  quarter=math.ceil(c['steps']*.25);half=math.ceil(c['steps']*.5);tenth=math.ceil(c['steps']*.1)
  for step in range(1,maxsteps+1):
   anon,limit=memory_guard()
   if (out/'STOP').exists():state['state']='stopped';state['stop_reason']='external_STOP';break
   batch=rows[(step-1)*c['batch']['effective']:step*c['batch']['effective']];assert len(batch)==c['batch']['effective'];normalizer=sum(len(e['targets']) for e in batch);assert normalizer>0
   optimizer.zero_grad(set_to_none=True);model.train();loss_sum=0.;actual_tokens=0;actual_rows=0;aux_tokens=0;aux_rows=0;pair_count=0;penalty_sum=0.;batch_pairs=sum(bool(e.get('counterpart_ids')) for e in batch);block_counts=Counter(e['block'] for e in batch);seen_layers=set()
   for j in range(0,len(batch),c['batch']['micro']):
    micro=batch[j:j+c['batch']['micro']];vs=[cache.get(e) for e in micro]
    with injected(model,c,micro,vs,seen_layers):
     numerator,denom,actual=loss_numerator(model,micro,yes[0],no[0],tok.pad_token_id,consistency_weight=consistency_weight,consistency_scale=normalizer/max(1,batch_pairs));assert torch.isfinite(numerator),'nonfinite loss';assert actual['supervised_tokens']==int(denom);actual_tokens+=actual['decoder_tokens'];actual_rows+=actual['batch_rows'];aux_tokens+=actual['aux_decoder_tokens'];aux_rows+=actual['auxiliary_forward_rows'];pair_count+=actual['consistency_pairs'];penalty_sum+=actual['consistency_penalty_sum'];loss=numerator/normalizer;loss_sum+=float(loss.detach());loss.backward()
    del vs,loss,numerator,denom
   assert seen_layers==set(c['injection']['oracle_layers']),'registered hooks were not observed'
   norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['optimizer']['clip']);assert torch.isfinite(norm),'nonfinite gradients';optimizer.step();scheduler.step()
   assert actual_rows==len(batch) and pair_count==batch_pairs;examples_seen+=actual_rows;nt=actual_tokens;assert nt==sum(len(e['ids'])+len(e['targets']) for e in batch)+aux_tokens;tokens_seen+=nt;elapsed=time.monotonic()-start
   log(out,'training',step=step,effective_batch=len(batch),microbatch=c['batch']['micro'],counts=dict(block_counts),lr=optimizer.param_groups[0]['lr'],examples_seen=examples_seen,decoder_tokens=nt,primary_decoder_tokens=nt-aux_tokens,aux_decoder_tokens=aux_tokens,auxiliary_forward_rows=aux_rows,consistency_pairs=pair_count,consistency_penalty_sum=penalty_sum,consistency_coefficient=consistency_weight,supervised_tokens=normalizer,tokens_seen=tokens_seen,tokens_from_attention_masks=True,subject_tokens=sum(len(e['context']) for e in batch),loss=loss_sum,grad_norm=float(norm),registered_oracle_layers=sorted(seen_layers),seconds=elapsed)
   state.update(step=step,updated_utc=utc(),anon_bytes=anon,memory_max_bytes=limit,eta_seconds=(maxsteps-step)*elapsed/step);atomic(statusfile,state)
   if step==500 or (args.smoke and step==200):
    ck=checkpoint(step)
    checked=runtime_check(args.run,c,out,step);atomic(out/f'RECIPE_CHECK_step{step}.json',checked);log(out,'recipe_check',**checked)
   elif step%c['val']['every']==0 or step in [tenth,quarter,half,maxsteps]:ck=checkpoint(step)
   else:continue
   v=validate_step(step,ck)
   if not args.smoke and step==tenth:log(out,'tenth_report',step=step,mean_auc=v['mean_auc'])
   if not args.smoke and step==quarter:log(out,'quarter_report',step=step,mean_auc=v['mean_auc'])
   if not args.smoke and step==half and v['mean_auc']<.55:state['state']='stopped';state['stop_reason']='validation_below_0.55_at_half';break
  else:state['state']='completed'
  if state['state']=='running':state['state']='stopped'
  if args.smoke and state['state']=='completed':
   receipt={'pass':True,'steps':200,'code_bundle_sha256':bundle['sha256'],'trainer_sha256':CODE_SHA,'config_sha256':cfgsha,'mixture_sha256':manifest['sha256'],'output':str(out),'runtime_recipe_check':str(out/'RECIPE_CHECK_step200.json'),'last_val':state['last_val']};atomic(out/'SMOKE.json',receipt)
  atomic(out/'result.json',state);log(out,'finished',state=state['state'],step=state['step'],stop_reason=state['stop_reason'])
 except BaseException as e:
  state.update(state='held',stop_reason=f'{type(e).__name__}: {e}',updated_utc=utc());atomic(out/'HOLD.json',state);log(out,'held',reason=state['stop_reason']);traceback.print_exc();raise
 finally:
  state['updated_utc']=utc();atomic(statusfile,state)
if __name__=='__main__':main()
