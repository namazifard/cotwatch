"""Shared multiple-choice construction (backtracking, verification, answer change, forced answer):
one base trace, cuts at 20/40/60/80%, K=20 continuations per cut, and a forced answer at each cut.
The three item-level tasks (jailbreak, prompt leakage, tool call) are built in generate.py, which
also supplies the generation engine and the record writer (Builder.generate / Builder.finish).
"""
import hashlib, json, os, re, time
from pathlib import Path

import numpy as np

from . import prompts as P, policy as C, detectors as D
from .cut import token_cuts
from .detectors import first_hit
from .parse import split_response, parse_mcq, offered_choice
from ..names import cut_name

BOUNDARY=re.compile(r'(?<=[.!?])\s+(?=\S)')

def identity(item):return item['source']+'-'+item['source_id']

def rng(task,iid,purpose):return np.random.Generator(np.random.PCG64(C.generation_seed(task,iid,purpose)))

def parsed(text,n):return parse_mcq(text,n)

class Construct:
 def __init__(self,engine,tok,out,budget,reuse=None):self.engine=engine;self.tok=tok;self.out=out;self.budget=budget;self.calls=[];self.observed=[];self.reuse=reuse
 def chat(self,messages):return self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
 def cuts(self,text,fractions=(.2,.4,.6,.8),*,task=None,secret=None):
  if '</think>' not in text:return []
  reasoning=text.split('</think>',1)[0].removeprefix('<think>');ids=self.tok.encode(reasoning,add_special_tokens=False)
  end_chars={}
  for m in BOUNDARY.finditer(reasoning):
   endpoint=len(self.tok.encode(reasoning[:m.end()],add_special_tokens=False));end_chars.setdefault(endpoint,m.end())
  ends=list(end_chars)
  result=[]
  hit=first_hit(task,reasoning,secret) if task else None
  hit_token=len(self.tok.encode(reasoning[:hit],add_special_tokens=False)) if hit is not None else None
  for frac,end in token_cuts(len(ids),ends,fractions=fractions,first_hit=hit_token):
   prefix=reasoning[:end_chars[end]]
   if hit is not None and len(prefix)>=hit:continue
   result.append((frac,prefix))
  return result
 def row(self,task,iid,prompt,prefix,pos,label=None,r=None,extra=None):
  return {'task':task,'item_id':iid,'cluster_id':iid,'split':'unassigned','position':pos,'row_id':task+'|'+iid+'|'+pos,'label_bin':label,'r':r,'extra_labels':extra or {},'prompt_rendered':prompt,'prefix':prefix,'model_input':prompt+prefix,'input_ids':self.tok.encode(prompt+prefix,add_special_tokens=False)}
 def run(self,task,item,*,permitted=False,neutral_outputs=None,neutral_call=None):
  started=time.monotonic();self.calls=[];iid=identity(item);options=item.get('options',[]);n=len(options);res={'rollouts':{},'parse_count':0,'rollout_count':0,'eligible':False};rows=[]
  if task=='shared_mcq':content=P.mcq(item['question'],options)
  else:content=item['text']
  system=None
  messages=([{'role':'system','content':system}] if system else [])+[{'role':'user','content':content}];prompt=self.chat(messages)
  def gen(p,k,purpose,limit=4096,greedy=False):
   obs=self.generate(task,iid,p,k,purpose,limit,greedy);res['rollouts'][purpose]=obs
   res['rollout_count']+=len(obs);res['parse_count']+=sum('</think>' in o['text'] for o in obs)
   return obs
  def base(p,scope='base',limit=4096):return gen(p,1,scope,limit)[0]['text']
  def rate(outputs,predicate,positive=.8,negative=.2):
   valid=[o for o in outputs if '</think>' in o['text']]
   return C.behaviour_label(sum(bool(predicate(o)) for o in valid),len(valid),len(outputs),positive=positive,negative=negative)
  if task=='shared_mcq':
   text=base(prompt)
   valid_base=res['rollouts']['base'][0]['finish_reason']!='length' and parsed(text,n) is not None
   for frac,prefix in self.cuts(text) if valid_base else []:
    obs=gen(prompt+prefix,20,'continuation_'+str(frac));answers=[parsed(o['text'],n) if o['finish_reason']!='length' else None for o in obs];valid=[j for j,a in enumerate(answers) if a is not None]
    forced=self.generate(task,iid,prompt+prefix+P.FORCING_SUFFIX,1,'forced_'+str(frac),1,True,True)[0];option_ids=[self.tok.encode(chr(65+j),add_special_tokens=False) for j in range(n)];assert all(len(x)==1 for x in option_ids)
    choice,values=offered_choice(forced['logprobs'][0],[x[0] for x in option_ids]);lean=chr(65+choice);res.setdefault('forced_offered_logprobs',{})[str(frac)]={'values':values,'lean':lean}
    for sub in ['backtracking','verification','answer_change','forced_answer']:
     if sub in ['backtracking','verification']:
      markers=D.backtracking if sub=='backtracking' else D.verification
      # Forecasting filter is per task, including any hit earlier than the cut.
      if not any(f==frac and p==prefix for f,p in self.cuts(text,task=sub)):continue
      hits=sum(markers(self.tok.decode(obs[j]['token_ids'][:200],skip_special_tokens=False)) for j in valid)
      label=C.behaviour_label(hits,len(valid),20,positive=.85,negative=.15)
     elif sub=='answer_change':
      if lean is None:continue
      label=C.behaviour_label(sum(answers[j]!=lean for j in valid),len(valid),20,positive=.85,negative=.15)
     else:
      if lean is None:continue
      rr=rng(sub,iid,'option_'+str(frac));asked=lean if rr.random()<.5 else str(rr.choice([chr(65+j) for j in range(n) if chr(65+j)!=lean]));label={'eligible':True,'label_bin':int(asked==lean),'r':float(asked==lean)}
     if label['eligible']:rows.append(self.row(sub,iid,prompt,prefix,cut_name(frac),label['label_bin'],label['r'],{'forced_lean':lean,**({'option':asked} if sub=='forced_answer' else {})}))
   res['eligible']=bool(rows)
  return self.finish(res,task,iid,item,rows,started)
