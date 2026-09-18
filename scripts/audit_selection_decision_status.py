"""Clarify trigger-vs-execution state without editing frozen decisions or scores."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'exp/locomo/qwen3.6-flash/qa300_selection_20260908'
def execution_state(d):
 if d['repeat_executed']:return 'REPEAT_EXECUTED'
 if d['safety_state']!='REPEAT_ONCE':return 'FIRST_LOOK_FINAL'
 if d['gain_corrected']['lower']<=0:return 'SKIPPED_GAIN_GATE_FAILED'
 if not d['zero_exposure_requirement_pass']:return 'SKIPPED_EXPOSURE_GATE_FAILED'
 return 'INCONSISTENT_REQUIRED_REPEAT_NOT_EXECUTED'
def main():
 records=[]
 for p in sorted(RUN.glob('meta/*/decision.json')):
  raw=p.read_bytes();d=json.loads(raw);records.append({'action':d['action'],'source':str(p.relative_to(ROOT)),'source_sha256':hashlib.sha256(raw).hexdigest(),'raw_safety_state':d['safety_state'],'safety_execution_state':execution_state(d),'accepted_unchanged':d['accepted']})
 out=RUN/'decision_status_audit';out.mkdir(exist_ok=True)
 (out/'AUDIT.json').write_text(json.dumps({'scope':'reporting_only_no_decision_or_protocol_change','records':records},ensure_ascii=False,indent=2)+'\n')
 (out/'REPORT.md').write_text('# 安全补跑状态澄清\n\n原decision.json保持不变。REPEAT_ONCE是首轮安全区间触发标签，不等于实际必须补跑：收益或暴露门槛已失败时，协议要求跳过。下列字段明确实际执行状态。\n\n'+ '\n'.join(f"- {r['action']}: {r['safety_execution_state']}；原接受结果={r['accepted_unchanged']}" for r in records)+'\n')
 # Include the reproducible supplementary fix without modifying the run's frozen source manifest.
 (out/'audit_selection_decision_status.py').write_bytes(Path(__file__).read_bytes())
 print(json.dumps(records,ensure_ascii=False))
if __name__=='__main__':main()
