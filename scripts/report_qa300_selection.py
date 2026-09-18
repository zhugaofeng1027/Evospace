from pathlib import Path
import json,statistics,hashlib,tarfile,io
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'exp/locomo/qwen3.6-flash/qa300_selection_20260908'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def main():
 costs=[]
 for f in P.rglob('provider_attempts.jsonl'):
  es=rows(f);ss={e['id'] for e in es if e['event']=='start'};ee={e['id'] for e in es if e['event']=='finish'};us=[e.get('response',{}).get('usage') or {} for e in es if e['event']=='finish'];costs.append({'stage':str(f.parent.relative_to(P)),'attempts':len(ss),'errors':sum(e['event']=='finish' and not e.get('success') for e in es),'unresolved':len(ss-ee),'input_tokens':sum(u.get('prompt_tokens',0) for u in us),'cached_tokens':sum((u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0 for u in us),'cached_requests':sum(bool((u.get('prompt_tokens_details') or {}).get('cached_tokens',0)) for u in us),'output_tokens':sum(u.get('completion_tokens',0) for u in us)})
 (P/'cost_ledger.json').write_text(json.dumps(costs,indent=2)+'\n');status=read(P/'status.json');state=read(P/'search_state.json') if (P/'search_state.json').exists() else None
 report={'status':status,'search_state':state,'provider_attempts':sum(c['attempts'] for c in costs),'errors':sum(c['errors'] for c in costs),'unresolved':sum(c['unresolved'] for c in costs),'full_run_resumed':False,'scope':'development_not_learning_claim'}
 (P/'RESULTS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');lines=['# QA300选择环开发验证','','仅三个预声明比较；不是多步进化或正式学习证据。全集保持暂停。','','| 动作 | 元收益pp | 校正下界pp | S0状态 | 接受 |','|---|---:|---:|---|---|']
 if state:
  for d in state['trace']:lines.append(f"| {d['action']} | {100*d['gain_corrected']['mean']:+.3f} | {100*d['gain_corrected']['lower']:+.3f} | {d['safety_state']} | {d['accepted']} |")
 lines+=['','```json',json.dumps(report,ensure_ascii=False,indent=2),'```'];(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
 files={f for f in P.rglob('*') if f.is_file()}
 for rel,h in read(P/'freeze_manifest.json').items():
  f=ROOT/rel;assert hashlib.sha256(f.read_bytes()).hexdigest()==h,rel;files.add(f)
 manifest=[{'path':str(f.relative_to(ROOT)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(files)];archive=ROOT/'artifacts/experiment_bundles/qa300_selection_20260908_ALL_DATA.tar.xz'
 with tarfile.open(archive,'w:xz',preset=6) as t:
  for f in sorted(files):t.add(f,arcname=str(f.relative_to(ROOT)),recursive=False)
  raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
 assert archive.stat().st_size<=100000000
 with tarfile.open(archive,'r:xz') as t:
  for e in manifest:assert hashlib.sha256(t.extractfile(e['path']).read()).hexdigest()==e['sha256']
 v={'bytes':archive.stat().st_size,'files':len(files),'verified':True,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()};archive.with_suffix('.xz.verification.json').write_text(json.dumps(v,indent=2));print(json.dumps({'status':status,'archive':str(archive),'verification':v}))
if __name__=='__main__':main()
