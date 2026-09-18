from pathlib import Path
import json,statistics,tarfile,hashlib,io
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'exp/locomo/qwen3.6-flash/guided_v0_full_20260908'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def main():
 costs=[]
 for f in P.rglob('provider_attempts.jsonl'):
  es=rows(f);starts={e['id'] for e in es if e['event']=='start'};ends={e['id'] for e in es if e['event']=='finish'};us=[e.get('response',{}).get('usage') or {} for e in es if e['event']=='finish'];costs.append({'stage':str(f.parent.relative_to(P)),'attempts':len(starts),'errors':sum(e['event']=='finish' and not e.get('success') for e in es),'unresolved':len(starts-ends),'input_tokens':sum(u.get('prompt_tokens',0) for u in us),'cached_tokens':sum((u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0 for u in us),'output_tokens':sum(u.get('completion_tokens',0) for u in us),'cached_requests':sum(bool((u.get('prompt_tokens_details') or {}).get('cached_tokens',0)) for u in us)})
 (P/'cost_ledger.json').write_text(json.dumps(costs,indent=2)+'\n')
 phases=[{'phase':f.parent.name,'n':len(rows(f)),'F1':statistics.mean(x['f1'] for x in rows(f))} for f in P.glob('v0/round_*/query_results.jsonl')]
 result={'status':read(P/'status.json'),'passes':phases,'attempts':sum(x['attempts'] for x in costs),'errors':sum(x['errors'] for x in costs),'unresolved':sum(x['unresolved'] for x in costs),'provider_billing':'not_available_client_ledger_only','controls_run':False}
 for key,path in [('decision','v0/decision.json'),('terminal','v0/terminal_summary.json'),('calibration','calibration.json')]:
  if (P/path).exists():result[key]=read(P/path)
 (P/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');(P/'REPORT.md').write_text('# 全集v0与同状态校准\n\n不属于策略选择移动。原始结果与限制见下。\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n')
 files={f for f in P.rglob('*') if f.is_file()}
 for rel,h in read(P/'freeze_manifest.json').items():
  f=ROOT/rel;assert hashlib.sha256(f.read_bytes()).hexdigest()==h,rel;files.add(f)
 manifest=[{'path':str(f.relative_to(ROOT)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(files)]
 archive=ROOT/'artifacts/experiment_bundles/guided_v0_full_20260908_ALL_DATA.tar.xz'
 with tarfile.open(archive,'w:xz',preset=6) as t:
  for f in sorted(files):t.add(f,arcname=str(f.relative_to(ROOT)),recursive=False)
  raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
 assert archive.stat().st_size<=100000000
 with tarfile.open(archive,'r:xz') as t:
  for x in manifest:assert hashlib.sha256(t.extractfile(x['path']).read()).hexdigest()==x['sha256']
 v={'bytes':archive.stat().st_size,'files':len(manifest),'verified':True,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()};archive.with_suffix('.xz.verification.json').write_text(json.dumps(v,indent=2));print(json.dumps({'result':result,'archive':str(archive),'verification':v},ensure_ascii=False))
if __name__=='__main__':main()
