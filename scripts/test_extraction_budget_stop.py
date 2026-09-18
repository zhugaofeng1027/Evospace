import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evolvemem.extractor import MemoryExtractor,ExtractionConfig
turns=[{'text':'This is a sufficiently long source turn for deterministic mock extraction.','speaker':'User','dia_id':f'D1:{i}'} for i in range(20)]
class Limited:
 def __init__(self):self.calls=0
 def __call__(self,*a):self.calls+=1;raise RuntimeError('Provider-attempt hard cap exhausted')
with patch('evolvemem.extractor.time.sleep') as sleep:
 llm=Limited();e=MemoryExtractor(llm,ExtractionConfig(window_size=4,overlap=0));r=e.extract_session(turns,'s');assert llm.calls==1 and not r.memories;sleep.assert_not_called()
 llm=Limited();e=MemoryExtractor(llm);r=e.extract_targeted_evidence(turns,'s','',targets=[{'qid':'q','question':'Which fact?','evidence_ids':[]}]);assert llm.calls==1;sleep.assert_not_called()
 # Preserve successful earlier windows when a later window exhausts budget.
 llm=Limited();e=MemoryExtractor(llm,ExtractionConfig(window_size=4,overlap=0));original=e._extract_window;count=[0]
 def window(*a):
  count[0]+=1
  return [{'content':'kept','session_id':'s'}] if count[0]==1 else original(*a)
 e._extract_window=window;r=e.extract_session(turns,'s');assert len(r.memories)==1 and r.memories[0]['content']=='kept' and llm.calls==1
 # Other RuntimeErrors still use the existing retry policy.
 calls=[0]
 def transient(*a):calls[0]+=1;raise RuntimeError('temporary network error')
 e=MemoryExtractor(transient,ExtractionConfig(max_retries=2));e._extract_window(turns,'s','',[]);assert calls[0]==2
print('PASS: hard cap stops window/chunk/targeted retries without sleeps, partial memories retained, transient retries unchanged; zero API')
