from pathlib import Path
from collections import Counter
import json,hashlib
from repair_scheduler_policy import group,locator_margin
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_live_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution';E=H/'EvolveMem2'
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def main():
 files=[H/'round_1_committed_memories.json',H/'round_1_decision.json',H/'manifest.json']
 sources={};audit={}
 for stage in ['round_1_no_change_shadow','round_1_candidate','round_1_sg_scoped/locator','round_1_sg_scoped/extraction']:
  p=E/stage/'api_calls.jsonl';files.append(p);rs=rows(p);assert all(r['success'] and not r.get('empty_content',False) for r in rs)
  audit[stage]={'logical_calls':len(rs),'provider_attempts':sum(r['attempts'] for r in rs),'failures':0,'empty':0}
 bp=E/'round_1_no_change_shadow/query_results.jsonl';ap=E/'round_1_candidate/query_results.jsonl';tp=E/'round_1_sg_scoped/targets.jsonl';lp=E/'round_1_sg_scoped/locator/results.jsonl';xp=E/'round_1_sg_scoped/extraction/batch_results.jsonl'
 files +=[bp,ap,tp,lp,xp];before={r['qid']:r for r in rows(bp)};after={r['qid']:r for r in rows(ap)};loc={r['qid']:r for r in rows(lp)};batches=rows(xp)
 assert len(before)==len(after)==1986
 bad={q for b in batches if not b['success'] for q in b['target_qids']};counts={};feedback=[];attempts=Counter()
 for t in rows(tp):
  q=t['qid'];attempts[q]+=1
  if t['category']==5:continue
  g=group(t['source_failure_layer'],t['category'],locator_margin(loc[q]),.2);success=None if q in bad else after[q]['f1']>before[q]['f1']
  feedback.append({'qid':q,'group':g,'success':success,'candidate_f1':after[q]['f1'],'shadow_f1':before[q]['f1'],'credit':'bundle-level paired candidate association, not isolated patch effect'})
  if success is not None and not g.endswith('|missing'):counts.setdefault(g,[0,0])[0 if success else 1]+=1
 valid=[f for f in feedback if f['success'] is not None];p0=(sum(f['success'] for f in valid)+.5)/(len(valid)+1)
 for p in files:sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 result={'status':'common_R1_frozen','source_seed':20260903,'seed':20260907,'p0':p0,'n0':5,'decay':.7,'epsilon':.2,'margin_threshold':.2,'counts':counts,'prior_target_occurrences':dict(attempts),'feedback':feedback,'audit':audit,'source_hashes':sources,'source_shared_with_prior':True}
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/'common_r1.json'
 if p.exists():assert json.loads(p.read_text())==result
 else:p.write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print(json.dumps({'p0':p0,'valid_feedback':len(valid),'positive':sum(f['success'] for f in valid),'excluded_failed_extraction':len(feedback)-len(valid),'counts':counts}))
if __name__=='__main__':main()
