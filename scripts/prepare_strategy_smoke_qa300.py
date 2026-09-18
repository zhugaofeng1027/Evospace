"""Freeze current QA300 identities from exact triples. Zero API calls."""
from pathlib import Path
import collections,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'refine-logs/strategy_smoke_qa300_20260907'
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    (OUT/'inputs').mkdir(parents=True,exist_ok=True);manifest=[]
    paths=[(ROOT/'data/locomo_s300_proportional_seed42.json','qa300_source.json'),
           (ROOT/'refine-logs/repair_strategy_step0_v2_20260907/inputs/M0_fresh_baseline.jsonl','full_baseline.jsonl'),
           (ROOT/'refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json','M0.json'),
           (ROOT/'refine-logs/repair_strategy_step0_v2_20260907/public_start.json','public_start.json'),
           (Path('/Users/zhugaofeng/Downloads/SMOKE_QA300_PLAN_v1.md'),'SMOKE_QA300_PLAN_v1.md'),
           (Path('/Users/zhugaofeng/Downloads/STRATEGY_CONFIG_SPEC_v1.md'),'STRATEGY_CONFIG_SPEC_v1.md')]
    for src,name in paths:
        dst=OUT/'inputs'/name;shutil.copyfile(src,dst)
        manifest.append({'source':str(src),'copy':'inputs/'+name,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
    baseline=[json.loads(l) for l in (OUT/'inputs/full_baseline.jsonl').read_text().splitlines()]
    index=collections.defaultdict(list)
    for r in baseline:index[(r['qid'].rsplit('-',1)[0],r['question'],str(r['reference']))].append(r)
    mapping=[]
    for conv in json.loads((OUT/'inputs/qa300_source.json').read_text()):
        for q in conv['qa']:
            key=(conv['sample_id'],q['question'],str(q.get('answer') or q.get('adversarial_answer','')))
            matches=sorted(index[key],key=lambda r:int(r['qid'].rsplit('-',1)[1]))
            if not matches:raise ValueError(f'Unmatched triple {key}')
            r=matches[0];assert int(r['category'])==int(q['category'])
            mapping.append({'old_qid':q.get('qid'),'qid':r['qid'],'question':r['question'],'reference':r['reference'],
                            'category':r['category'],'baseline_f1':r['f1'],'F0':r['f1']==0 and int(r['category'])!=5,
                            'all_matching_qids':[x['qid'] for x in matches]})
    mapping.sort(key=lambda r:(r['qid'].rsplit('-',1)[0],int(r['qid'].rsplit('-',1)[1])))
    qids=[r['qid'] for r in mapping];assert len(qids)==len(set(qids))==300
    digest=hashlib.sha256('\n'.join(qids).encode()).hexdigest()
    expected='cba3d53981cd6400c66b3fd914efa5e71c0b05902c14e420d049bf7184520d97'
    assert digest==expected,(digest,expected)
    f0=[r['qid'] for r in mapping if r['F0']];assert len(f0)==44
    cats=dict(collections.Counter(str(r['category']) for r in mapping));assert cats=={'1':43,'2':48,'3':15,'4':127,'5':67}
    dump('qa300_qids.json',{'qids':qids,'sha256_newline_join_no_trailing_newline':digest,'F0':f0,'S0':[q for q in qids if q not in f0],
           'category_counts':cats,'conversation_counts':dict(collections.Counter(q.rsplit('-',1)[0] for q in qids)),
           'historical_mean_f1':sum(r['baseline_f1'] for r in mapping)/300,'duplicate_rule':'Smallest numeric qid among exact triple matches','mapping':mapping})
    dump('input_manifest.json',manifest)
    dump('preparation_status.json',{'qid_mapping':'PASS','M0_count':len(json.loads((OUT/'inputs/M0.json').read_text())),
         'new_API_calls':0,'full_smoke_run':'NOT_STARTED','T0_full_replay':'PENDING','executor_resume_fixture':'PENDING','quota_balance':'UNKNOWN'})
    print(json.dumps({'matched':300,'F0':44,'S0':256,'qid_hash':digest,'mean_f1':sum(r['baseline_f1'] for r in mapping)/300}))
if __name__=='__main__':main()
