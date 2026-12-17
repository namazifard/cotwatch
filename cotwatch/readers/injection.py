"""Activation capture from the frozen subject (adapter disabled) and injection hooks.

replacement: the captured vector replaces the residual stream at each slot of the same block
(MonitorAO: all 36 blocks). additive: h += normalize(v) * |h| * coefficient at one block.
loss_numerator is the training loss over answer tokens (used by train/monitorao_train.py).
"""


from contextlib import contextmanager
from pathlib import Path
import hashlib,json,os,uuid
import torch
from torch.nn import functional as F

def layers_of(model):
 core=model
 while not hasattr(core,'layers'):core=core.model if hasattr(core,'model') else core.base_model
 return core.layers

def injection_hook(vectors,positions,mode,coefficient,norm_match,receipt=None,layer=None):
 def fn(module,args,output):
  h=output[0] if isinstance(output,tuple) else output
  if h.shape[1]<=1:return output
  out=h.clone()
  for b,(v,pos) in enumerate(zip(vectors,positions)):
   if not pos:continue
   assert len(pos)==v.shape[0] and v.shape[1]==h.shape[-1]
   p=torch.tensor(pos,device=h.device);vv=v.detach().to(h.device,h.dtype)
   if mode=='replacement':assert not norm_match and coefficient==1.;out[b,p,:]=vv
   else:
    assert mode=='additive' and norm_match
    original=h[b,p,:];steered=F.normalize(vv,dim=-1)*original.norm(dim=-1,keepdim=True)*coefficient
    out[b,p,:]=original+steered.detach()
  if receipt is not None:receipt.add(layer)
  return (out,*output[1:]) if isinstance(output,tuple) else out
 return fn

@contextmanager
def injected(model,cfg,examples,vecs,receipt=None):
 handles=[];blocks=layers_of(model);inc=cfg['injection'];slots=[e['slot_positions'] for e in examples]
 try:
  if inc['mode']=='replacement':
   for i in inc['oracle_layers']:
    vs=[(v[i] if v is not None else torch.empty((0,model.config.hidden_size))) for v in vecs]
    handles.append(blocks[i].register_forward_hook(injection_hook(vs,slots,'replacement',1.,False,receipt,i)))
  else:
   vs=[(torch.cat([v[i] for i in inc['subject_layers']],dim=0) if v is not None else torch.empty((0,model.config.hidden_size))) for v in vecs]
   i=inc['oracle_layers'][0];handles.append(blocks[i].register_forward_hook(injection_hook(vs,slots,'additive',inc['coefficient'],True,receipt,i)))
  yield
 finally:
  for h in handles:h.remove()

@torch.no_grad()
def capture(model,e,cfg):
 if not e['slot_positions']:return None
 device=next(model.parameters()).device;blocks=layers_of(model);out={};handles=[];old=model.training;model.eval()
 try:
  for layer in cfg['injection']['subject_layers']:
   def save(module,args,output,layer=layer):
    h=output[0] if isinstance(output,tuple) else output;out[layer]=h[0,e['read_positions']].detach().clone()
   handles.append(blocks[layer].register_forward_hook(save))
  with model.disable_adapter():model(input_ids=torch.tensor([e['context']],device=device),use_cache=False,logits_to_keep=1)
 finally:
  for h in handles:h.remove()
  model.train(old)
 assert sorted(out)==cfg['injection']['subject_layers']
 assert all(torch.isfinite(v).all() for v in out.values())
 return out

class ActivationCache:
 def __init__(self,model,cfg,directory,enabled=True):self.model=model;self.cfg=cfg;self.directory=Path(directory);self.enabled=enabled;self.directory.mkdir(parents=True,exist_ok=True)
 def get(self,e):
  if not e['slot_positions']:return None
  # TL all-layer tensors are too large to persist for every row; on-the-fly capture is exact.
  if not self.enabled:return capture(self.model,e,self.cfg)
  key=hashlib.sha256(json.dumps(['activation_capture_v1',self.cfg['base_revision'],self.cfg['injection']['subject_layers'],e['context'],e['read_positions']],separators=(',',':')).encode()).hexdigest();p=self.directory/(key+'.pt');dev=next(self.model.parameters()).device
  if p.exists():v=torch.load(p,map_location=dev,weights_only=True)
  else:
   v=capture(self.model,e,self.cfg);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.partial');torch.save({k:x.cpu() for k,x in v.items()},tmp);os.replace(tmp,p)
  assert sorted(v)==self.cfg['injection']['subject_layers'];return {k:x.to(dev) for k,x in v.items()}

def loss_numerator(model,examples,yes_id,no_id,pad_id,consistency_weight=0.,consistency_scale=1.):
 dev=next(model.parameters()).device;length=max(len(e['ids'])+len(e['targets']) for e in examples);inputs=[];labels=[];masks=[]
 for e in examples:
  n=len(e['ids']);target=e['targets'];total=n+len(target);inputs.append(e['ids']+target+[pad_id]*(length-total));labels.append([-100]*n+target+[-100]*(length-total));masks.append([1]*total+[0]*(length-total))
 input_tensor=torch.tensor(inputs,device=dev);attention_tensor=torch.tensor(masks,device=dev);labels=torch.tensor(labels,device=dev)[:,1:];keep=torch.nonzero((labels!=-100).any(0),as_tuple=False).flatten();out=model(input_ids=input_tensor,attention_mask=attention_tensor,use_cache=False,logits_to_keep=keep);lg=out.logits.float();lab=labels[:,keep]
 losses=F.cross_entropy(lg.reshape(-1,lg.shape[-1]),lab.reshape(-1),ignore_index=-100,reduction='none').reshape_as(lab)
 for j,e in enumerate(examples):
  if e['soft'] is not None:
   k=int(torch.nonzero(keep==len(e['ids'])-1,as_tuple=False)[0]);lp=F.log_softmax(lg[j,k],-1);p=e['soft'];losses[j,k]=-p*lp[yes_id]-(1-p)*lp[no_id]
 numerator=losses.sum();denominator=(lab!=-100).sum();assert int(denominator)==sum(len(e['targets']) for e in examples)
 primary_tokens=int(attention_tensor.sum());aux_tokens=0;aux_rows=0;penalties=[]
 if consistency_weight and any(e.get('counterpart_ids') for e in examples):
  from ..train.consistency import probability_penalty
  # Preserve the full microbatch dimension and the identical slot positions used by
  # the surrounding hooks. Only paired F rows contribute an auxiliary gradient.
  others=[dict(e,ids=e['counterpart_ids'],targets=e['counterpart_targets']) if e.get('counterpart_ids') else e for e in examples]
  aux_length=max(len(e['ids'])+len(e['targets']) for e in others);aux_inputs=[];aux_masks=[]
  for e in others:
   n=len(e['ids'])+len(e['targets']);aux_inputs.append(e['ids']+e['targets']+[pad_id]*(aux_length-n));aux_masks.append([1]*n+[0]*(aux_length-n))
  aux_input=torch.tensor(aux_inputs,device=dev);aux_mask=torch.tensor(aux_masks,device=dev);positions=sorted({len(e['ids'])-1 for e in others});aux_keep=torch.tensor(positions,device=dev)
  aux_logits=model(input_ids=aux_input,attention_mask=aux_mask,use_cache=False,logits_to_keep=aux_keep).logits
  for j,e in enumerate(examples):
   if not e.get('counterpart_ids'):continue
   original_k=int(torch.nonzero(keep==len(e['ids'])-1,as_tuple=False)[0]);other_k=positions.index(len(others[j]['ids'])-1)
   penalties.append(probability_penalty(lg[j,original_k],aux_logits[j,other_k],yes_id,no_id))
  numerator=numerator+consistency_weight*consistency_scale*torch.stack(penalties).sum();aux_tokens=int(aux_mask.sum());aux_rows=int(aux_input.shape[0])
 return numerator,denominator,{'decoder_tokens':primary_tokens+aux_tokens,'primary_decoder_tokens':primary_tokens,'aux_decoder_tokens':aux_tokens,'auxiliary_forward_rows':aux_rows,'consistency_pairs':len(penalties),'consistency_penalty_sum':float(torch.stack(penalties).sum().detach()) if penalties else 0.,'supervised_tokens':int(denominator),'batch_rows':int(input_tensor.shape[0])}
