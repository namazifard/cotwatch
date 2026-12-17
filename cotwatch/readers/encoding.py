"""Prompt encoders shared by the activation readers and training.

prompt(): the three-turn reflection format (activation slots in turn 1, the question in turn 2,
the answer in a "reflect" turn) or the layer-labelled user/assistant format of the original AO.
encode(): one training example per mixture row (read positions by task family).
"""


import math,random,re
from collections import Counter
SPECIAL=' ?'
def token_ids(tok,text):return tok(text,add_special_tokens=False).input_ids

def stochastic_positions(positions,rng,max_k=100):
 assert positions
 if len(positions)==1:return positions
 u=rng.random()
 if u<.20:return sorted({positions[0],positions[-1]})
 if u<.35:return sorted({positions[0],*positions[-2:]})
 if u<.50:return sorted({positions[0],*positions[-3:]})
 lo,hi=2,min(max_k,len(positions));k=round(math.exp(rng.uniform(math.log(lo),math.log(hi))));k=max(lo,min(k,len(positions)))
 return sorted({*rng.sample(positions,k),positions[0],positions[-1]})

def user_context(tok,text,system=None):
 messages=([{'role':'system','content':system}] if system else[])+[{'role':'user','content':text}]
 # Explicit content boundary derived from token prefix, excludes role/end tokens.
 prefix=('' if not system else '<|im_start|>system\n'+system+'<|im_end|>\n')+'<|im_start|>user\n'
 full=prefix+text+'<|im_end|>\n';ids=token_ids(tok,full);pi=token_ids(tok,prefix);end=token_ids(tok,prefix+text)
 assert ids[:len(pi)]==pi and ids[:len(end)]==end
 return ids,list(range(len(pi),len(end)))

def prompt(tok,layers,k,question,target,mode,text_payload=None):
 # Preserve source question text verbatim; placeholder search is bounded below.
 if mode=='three_turn_reflect':
  assert text_payload is None,'TL replica has no text-fusion control'
  prefix='<|im_start|>user\n'+SPECIAL*k+'<|im_end|>\n<|im_start|>user\n'+question+'<|im_end|>\n<|im_start|>reflect\n'
 elif mode=='layer_labeled_user_assistant':
  content=(text_payload+'\n\n' if text_payload is not None else ''.join(f'Layer: {l}\n'+SPECIAL*k+' \n' for l in layers))+question
  prefix=tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 else:raise ValueError(mode)
 ids=token_ids(tok,prefix);ph=token_ids(tok,SPECIAL);assert len(ph)==1
 expected=0 if text_payload is not None else k*(1 if mode=='three_turn_reflect' else len(layers))
 positions=[] if text_payload is not None else [i for i,t in enumerate(ids) if t==ph[0]][:expected]
 assert len(positions)==expected,(len(positions),expected)
 if isinstance(target,str):
  if mode=='layer_labeled_user_assistant':
   rendered=tok.apply_chat_template([{'role':'user','content':content},{'role':'assistant','content':target}],tokenize=False,add_generation_prompt=False,enable_thinking=False);full=token_ids(tok,rendered)
  else:full=token_ids(tok,prefix+target+'<|im_end|>\n')
  # Match source labels masked at len(input_prompt_ids), including tokenizer boundary merges.
  n=len(ids);ids=full[:n];targets=full[n:]
 else:targets=list(target)+(token_ids(tok,'<|im_end|>\n') if mode=='three_turn_reflect' else [])
 assert ids and targets
 return ids,positions,targets

def encode(row,tok,cfg,rng):
 """Raw row explicitly names source task and read policy; no guessed subtype."""
 tl=cfg['parent']=='replacement';task=row['task'];context=row.get('subject_ids');eligible=None;target=row.get('answer');soft=row.get('target_p');question=row.get('question','')
 if context is not None:context=list(context);eligible=list(row.get('eligible_positions',range(len(context))))
 elif row.get('subject_rendered') is not None:context=token_ids(tok,row['subject_rendered']);eligible=list(range(len(context)))
 elif row.get('raw_context') is not None:context=token_ids(tok,row['raw_context']);eligible=list(range(len(context)))
 else:context,eligible=user_context(tok,row['subject_text'],row.get('subject_system'))
 assert context and eligible
 if task=='lens':
  if tl:
   # Fixed16-token subject input; target length source-silent ->Karvonen J~U(1,20).
   assert row.get('on_policy') is True
   assert len(context)==16 and len(row['tl_on_policy_target_ids'])==20,'TL requires matched16-token subject/on-policy target provenance'
   n=rng.randint(1,20);cp=list(range(16));target=tok.decode(row['tl_on_policy_target_ids'][:n],skip_special_tokens=True);question=f'Can you predict the next {n} tokens that come after this?'
   if not target.strip():raise ValueError('short empty decoded lens target')
  else:
   # Released BBAO corpus lens: raw source window, one activation, random1..50 target, past/future equiprobable.
   context=context[:2000];n=rng.randint(1,50);direction=rng.choice(['past','future']);onstart=int(row.get('on_policy_start',0))
   if len(context)-onstart<n+2:raise ValueError('short lens source')
   if direction=='past':p=rng.randint(onstart+n,len(context)-2);target=context[p-n:p];question=f'Can you predict the previous {n} tokens that came before this?'
   else:p=rng.randint(onstart,len(context)-n-1);target=context[p+1:p+1+n];question=f'Can you predict the next {n} tokens that come after this?'
   cp=[p];context=context[:p+1]
 elif task=='convqa':
  context=context[:2048];cp=stochastic_positions(list(range(len(context))),rng)
 elif task=='cotqa':
  cp=stochastic_positions(list(range(len(context))),rng)
 elif task=='forecast':
  cp=stochastic_positions(eligible[-128:],rng)
 elif task=='classification':
  end=len(context)+rng.randint(-5,-1);assert end>0;k=1 if row.get('source_window')=='single' or (row.get('source_window') is None and rng.random()<2/3) else rng.randint(1,50);k=min(k,end+1);cp=list(range(end-k+1,end+1));soft=None
 elif task=='spqa':
  if tl:
   assert row.get('user_eligible_positions'),'user-content read boundary missing'
   cp=list(row['user_eligible_positions'])
  elif rng.random()<.5:cp=eligible
  else:
   width=rng.randint(1,3);off=rng.randint(1,10);end=max(1,len(eligible)-off);cp=eligible[max(0,end-width):end]
 elif task in ['response_nothink','response_think','next_cot_step']:
  assert row.get('task_conditioned') is True,'pooled behavior labels are forbidden'
  assert row.get('diversity_rating') in ['collapsed','clustered','moderate','diverse'],'diversity-first writer receipt missing'
  cp=eligible[-128:]
  if not tl:cp=stochastic_positions(cp,rng)
 elif task=='monitor':
  tail=eligible[-128:];earlier=eligible[:-128];cp=tail if tl else sorted(set(tail+(rng.sample(earlier,min(16,len(earlier))) if earlier else[])))
 else:raise ValueError('unknown task '+task)
 assert cp and min(cp)>=0 and max(cp)<len(context)
 if soft is not None:
  soft=float(soft);assert math.isfinite(soft) and 0<=soft<=1;target='Yes' if soft>=.5 else'No'
  if not question.endswith('Answer Yes or No.'):question+=' Answer Yes or No.'
 assert target is not None and (not isinstance(target,str) or target.strip())
 payload=row.get('text_payload');ids,positions,targets=prompt(tok,cfg['injection']['subject_layers'],len(cp),question,target,cfg['prompt'],payload)
 out={'id':row['id'],'block':row['block'],'task':task,'context':context if positions else[],'read_positions':cp if positions else[],'ids':ids,'slot_positions':positions,'targets':targets,'soft':soft,'pair_id':row.get('pair_id'),'source':row['source'],'text_control':payload is not None,'diversity_rating':row.get('diversity_rating')}
 validate(out,cfg);return out

def validate(e,c):
 assert all(isinstance(v,int) and v>=0 for key in ['ids','targets','context','read_positions','slot_positions'] for v in e[key])
 assert len(e['ids']) and len(e['targets'])
 if e['slot_positions']:
  assert e['context'] and e['read_positions'];assert e['read_positions']==sorted(set(e['read_positions']));assert max(e['read_positions'])<len(e['context'])
  assert len(e['slot_positions'])==len(e['read_positions'])*(1 if c['parent']=='replacement' else len(c['injection']['subject_layers']))
  assert max(e['slot_positions'])<len(e['ids'])
 else:assert e['text_control']
 if e['soft'] is not None:assert 0<=e['soft']<=1
 return True
