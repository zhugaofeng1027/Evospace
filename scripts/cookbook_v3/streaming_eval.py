"""One full-pass queue, bounded workers, per-query durable completion."""
import os
import json
from concurrent.futures import ThreadPoolExecutor,as_completed
from .core import digest
from .executor import save


def run_queue(items,work,record,workers=256):
    with ThreadPoolExecutor(max_workers=min(workers,max(1,len(items)))) as pool:
        futures={pool.submit(work,item):item for item in items}
        for future in as_completed(futures):record(future.result())


def evaluate(transport,name,n,label,mem,p,seed_rows):
    s=transport.s;m=s.m;phase=transport.out/name/f'round_{n}_{label}_stream'
    path=phase/'query_results.jsonl';phase.mkdir(parents=True,exist_ok=True)
    existing=s.jr(path);combined=seed_rows+existing
    byqid={r['qid']:r for r in combined}
    if len(byqid)!=len(combined):raise RuntimeError('duplicate checkpoint qid')
    wanted={m.qid_of(q) for q in transport.qa}
    if not set(byqid)<=wanted:raise RuntimeError('unexpected checkpoint query')
    pending=[q for q in transport.qa if m.qid_of(q) not in byqid]
    if not pending:return list(byqid.values()),phase
    from repair_scheduler_live_api import DurableAPI
    tracker=m.APICacheTracker(ledger_path=phase/'api_calls.jsonl',summary_path=phase/'api_cache_summary.json');tracker.load_existing_ledger()
    llm=DurableAPI(m.key_config(str(phase),temperature=0.),phase/'provider_attempts.jsonl',15*len(transport.qa),tracker)
    configs={m.shared.config_key(v):v for v in transport.configs.values()}
    if len(configs)!=1:raise RuntimeError('stream runner requires one frozen config')
    cfg=next(iter(configs.values()));cid=m.shared.config_key(cfg)
    engine=m.EvolutionEngine(llm_call=llm,embedder=transport.embed,config=m.EvolutionConfig(max_rounds=1,api_concurrency=256,cache_dir=str(phase/'cache'),results_dir=str(phase)),adapter=m.LoCoMoAdapter(),llm_call_factory=lambda _:llm)
    index=m.MultiViewIndex(mem,transport.embed,query_scoped_targeting=bool(p['I']))
    ret=m.RetrievalConfig(**cfg)
    def work(q):return m.shared.serialize_result(engine._evaluate_qa(index,[q],ret,True)[0],name,cid)
    print(f'{name} R{n} {label}: unbatched queue, workers=256, restored={len(byqid)}/{len(wanted)}, pending={len(pending)}',flush=True)
    with path.open('a') as output:
        def record(row):
            q=row['qid']
            if q in byqid or q not in wanted:raise RuntimeError('duplicate/unexpected completion')
            output.write(json.dumps(row,ensure_ascii=False)+'\n');output.flush();os.fsync(output.fileno());byqid[q]=row
            count=len(byqid)
            s.status(status='running',arm=name,round=n,stage=label,completed=count,total_qids=len(wanted),workers=256,batching=False)
            if count%25==0 or count==len(wanted):print(f'{name} R{n} {label}: completed={count}/{len(wanted)} workers=256 unbatched',flush=True)
        run_queue(pending,work,record)
    if set(byqid)!=wanted:raise RuntimeError('incomplete full pass')
    m.write_cache_summary(tracker,f'{name}:{n}:{label}:stream',minimum_successful_responses=len(pending),require_all_logical_successes=True)
    save(phase/'completion.json',{'n':len(byqid),'restored':len(combined),'new':len(pending),'memory_hash':digest(mem),'workers':256})
    return list(byqid.values()),phase
