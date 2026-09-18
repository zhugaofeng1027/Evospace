"""Durable transport with global quota circuit breaker. No SDK retry storm."""
import threading,time
from repair_scheduler_live_api import DurableAPI
class InfrastructureStop(BaseException):pass
STOP=threading.Event()
class Client:
 def __init__(self,*args,**kwargs):
  self.inner=DurableAPI(*args,**kwargs)
  self.model_name=self.inner.model_name;self.base_url=self.inner.base_url
  original=self.inner.client.chat.completions.create
  def request(**kw):
   if STOP.is_set():
    self.inner.append({'event':'finish','time':time.time(),'id':self.inner.started,'success':False,'error':'cancelled before dispatch; global circuit open','sent_to_provider':False})
    raise InfrastructureStop('global provider circuit open')
   try:return original(**kw)
   except Exception as exc:
    text=str(exc).lower()
    if 'insufficient_quota' in text or 'quota has been exhausted' in text:
     STOP.set()
     # Account for the rejected remote request before BaseException escapes
     # DurableAPI's generic retry handler. One outstanding request per client.
     self.inner.append({'event':'finish','time':time.time(),'id':self.inner.started,'success':False,'error':'insufficient_quota; global circuit opened'})
     raise InfrastructureStop('provider quota exhausted; no further retries') from exc
    raise
  self.inner.client.chat.completions.create=request
 @property
 def started(self):return self.inner.started
 def __call__(self,*args,**kwargs):
  if STOP.is_set():raise InfrastructureStop('global provider circuit open')
  result=self.inner(*args,**kwargs)
  if not result:STOP.set();raise InfrastructureStop('transport returned empty; stop scientific evaluation')
  return result
