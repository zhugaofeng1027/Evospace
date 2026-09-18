"""Supplementary v2 report; original smoke remains immutable."""
from pathlib import Path
import json,statistics
import report_strategy_smoke_qa300 as report
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_v2_20260907';OLD=OUT.with_name('strategy_smoke_qa300_20260907')
def main():
 report.OUT=OUT;report.main()
 result=json.loads((OUT/'results_summary.json').read_text())
 noise=[]
 for root in [OLD,OUT]:
  for p in sorted(root.glob('*/round_*/memory_identity.json')):
   identity=json.loads(p.read_text())
   if identity['sha256']=='6bf7329a13e5bec7fe1510940720d2a7cc17e5a1e2cbcd58c2897f0121ae6289':
    noise.append({'pass':str(p.parent.relative_to(ROOT)),'mean_f1':statistics.mean(r['f1'] for r in report.rows(p.parent/'query_results.jsonl'))})
 old=[x['mean_f1'] for x in noise if 'strategy_smoke_qa300_20260907/' in x['pass']]
 audit={'same_M0_passes':noise,'original_five_pass_sd':statistics.stdev(old),'all_available_same_M0_sd':statistics.stdev([x['mean_f1'] for x in noise]),'independent_replicates_claim':False,'full_search_automatically_authorized':False}
 if result['decisions']:
  d=result['decisions'][0];sel=json.loads((OUT/'v_hand/round_1/repair/selection.json').read_text());audit.update(target_ci_pass=d['target_delta']['conversation_block_bootstrap_95_ci'][0]>0,all_eligible_selected=not sel['unselected_qids'],selected_targets=len(sel['selected_qids']),overall=d['paired_candidate_delta'],F0=d['F0_delta'],S0=d['S0_delta'],zero_unauthorized_exposure=d['exposure_audit']['non_target_scoped_memory_exposures']==0)
 (OUT/'V2_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
 with (OUT/'SMOKE_REPORT.md').open('a') as f:
  f.write('\n\n## v2补充审计\n\n'+json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
