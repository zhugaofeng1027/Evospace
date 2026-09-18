"""Offline adapter witness: no provider API allowed."""
import sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'scripts')]
from table4_membench.components import fixed_targets,randomized_targets,bind_new
from table4_membench.evaluate import preview_signature
from frozen_intent_plan import FrozenIntentEngine,binding,digest
from evolvemem.multi_retriever import MultiViewIndex
import numpy as np
p=R/'refine-logs/table4_membench252_20260910';man=json.loads((p/'freeze_manifest.json').read_text());qa=json.loads((p/'qa.json').read_text());mem=json.loads((p/'M0.json').read_text());cfg=man['config'];q=qa[0];sid=q['_sample_id'];qid=q['meta']['qid']
assert len(randomized_targets(qa,1))==252
rows=[{'qid':x['meta']['qid'],'f1':int(i%2==0)} for i,x in enumerate(qa)];assert len(fixed_targets(qa,rows))==126
samplemem=[m for m in mem if m['session_id'].split('::')[0]==sid]
b=bind_new([samplemem[0]],{sid:[qid]});assert b[0]['target_qids']==[qid]
class Embed:
 def encode(self,texts,**kw):
  single=isinstance(texts,str);texts=[texts] if single else texts
  a=np.array([[1.,len(t)%17+1.,sum(map(ord,t))%23+1.] for t in texts]);a/=np.linalg.norm(a,axis=1)[:,None];return a[0] if single else a
seed=20260910;queries=[q['question']];FrozenIntentEngine.plans={qid:{'binding':binding(qid,q['question'],cfg['intent_max_subqs'],seed,cfg),'queries':queries,'queries_hash':digest(queries),'bypass':False}};FrozenIntentEngine.plan_seed=seed;FrozenIntentEngine.plan_config=cfg
index=MultiViewIndex(samplemem,Embed(),query_scoped_targeting=True);model={'model':'qwen3.6-flash','base_url':'offline','seed':seed}
a=preview_signature(index,q,cfg,Embed(),model);b=preview_signature(index,q,cfg,Embed(),model);assert a==b
print('PASS: 252 pool, 126 accuracy-failure targets, sample binding, actual MemBench prompt preview deterministic, zero provider API')
from evolvemem.evolution import EvolutionConfig
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.multi_retriever import RetrievalConfig
from table4_membench.evaluate import row_signature
from run_three_arm_fresh_reeval import serialize_result
def fake(messages,max_tokens=4096,temperature=.1):return 'A'
fake.model_name=model['model'];fake.base_url=model['base_url']
e=FrozenIntentEngine(llm_call=fake,embedder=Embed(),config=EvolutionConfig(max_rounds=1,api_concurrency=1),adapter=MemBenchAdapter(category_hints=True))
row=serialize_result(e._evaluate_qa(index,[q],RetrievalConfig(**cfg),True)[0],'mock','mock')
assert row_signature(row,model)==a
assert 'accuracy' in row['metrics']
print('PASS: fake answer execution matches preview signature and emits Accuracy')
