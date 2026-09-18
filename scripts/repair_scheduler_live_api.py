"""Durable per-provider-attempt API adapter for the isolated scheduler run.
SDK retries disabled; maximum three explicit attempts per logical call.
"""
import hashlib,json,os,threading,time
from pathlib import Path
from openai import OpenAI
from evolvemem.api_cache import _prepare_explicit_cache_messages,_usage_detail

class DurableAPI:
 def __init__(self,cfg,path,cap,tracker=None):
  self.cfg=cfg;self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.cap=cap;self.tracker=tracker;self.lock=threading.Lock();self.started=0;self.recovered={}
  events=[json.loads(s) for s in self.path.read_text().splitlines()] if self.path.exists() else []
  starts={e['id']:e for e in events if e['event']=='start'};ends={e['id']:e for e in events if e['event']=='finish'};self.started=len(starts)
  if set(starts)-set(ends):raise RuntimeError('Unresolved in-flight attempt: charged, recovery requires review; not resent')
  for aid,e in ends.items():
   if e.get('success') and e.get('output'):self.recovered[starts[aid]['request_hash']]=e['output']
  self.client=OpenAI(base_url=cfg['base_url'],api_key=cfg['api_key'],max_retries=0,timeout=90.)
  self.model_name=cfg.get('model','qwen3.6-flash');self.base_url=cfg['base_url']
 def append(self,e):
  with self.path.open('a') as f:f.write(json.dumps(e,ensure_ascii=False,default=str)+'\n');f.flush();os.fsync(f.fileno())
 def __call__(self,messages,max_tokens=4096,temperature=.1):
  model=self.model_name;provider_messages,scope,prefix,anchor=_prepare_explicit_cache_messages(messages)
  kwargs={'model':model,'messages':provider_messages,'max_completion_tokens':max_tokens,'temperature':self.cfg.get('temperature',temperature),'seed':self.cfg.get('seed',20260907),'extra_body':{'enable_thinking':False}}
  rh=hashlib.sha256(json.dumps(kwargs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
  if rh in self.recovered:return self.recovered[rh] # same-run checkpoint only, prior process
  began=time.time();error=None
  for i in range(3):
   with self.lock:
    if self.started>=self.cap:raise RuntimeError('Provider-attempt hard cap exhausted')
    self.started+=1;aid=self.started;self.append({'event':'start','id':aid,'time':time.time(),'request_hash':rh,'request':kwargs})
   try:
    response=self.client.chat.completions.create(**kwargs);output=(response.choices[0].message.content or '').strip();usage=response.usage
    with self.lock:self.append({'event':'finish','id':aid,'time':time.time(),'success':True,'output':output,'response':response.model_dump()})
    if self.tracker:self.tracker.record({'timestamp':time.time(),'request_sha256':rh,'model':model,'attempts':i+1,'success':True,'empty_content':not bool(output),'prompt_tokens':getattr(usage,'prompt_tokens',0),'completion_tokens':getattr(usage,'completion_tokens',0),'cached_tokens':_usage_detail(usage,'cached_tokens'),'cache_scope':scope,'latency_ms':1000*(time.time()-began)})
    return output
   except Exception as exc:
    # Provider errors may contain URLs but credentials never logged; scrub configured key.
    error=(type(exc).__name__+': '+str(exc)).replace(self.cfg['api_key'],'[REDACTED]')
    with self.lock:self.append({'event':'finish','id':aid,'time':time.time(),'success':False,'error':error,'token_usage':None})
    if i<2:time.sleep(2*(i+1))
  if self.tracker:self.tracker.record({'timestamp':time.time(),'request_sha256':rh,'model':model,'attempts':3,'success':False,'empty_content':True,'error':error})
  return ''
