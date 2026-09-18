"""Offline historical T0 evidence check. Never declares output replay from outputs alone."""
import ast,hashlib,json,re,shutil,__future__,logging
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'refine-logs/repair_strategy_launch_gate_20260907'
H=ROOT/'exp/ablation study/locomo/qwen3.6-flash/evolvemem_frozen_memory_mechanism_ablation'
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
    (OUT/'inputs').mkdir(parents=True,exist_ok=True);manifest=[]
    def copy(p,name):
        dst=OUT/'inputs'/name;shutil.copyfile(p,dst);manifest.append({'original':str(p.relative_to(ROOT)),'copy':str(dst.relative_to(OUT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()});return dst
    diag=copy(ROOT/'evolvemem/diagnosis.py','diagnosis.py');evo=copy(ROOT/'evolvemem/evolution.py','evolution.py')
    copy(ROOT/'scripts/run_frozen_memory_mechanism_ablation.py','native_wrapper.py')
    base=copy(ROOT/'data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json','M0.json')
    corpus=copy(ROOT/'data/locomo10.json','locomo10.json')
    baseline=copy(H/'shared/round_0_baseline/query_results.jsonl','native_historical_baseline.jsonl')
    memories=json.loads(base.read_text());rr=rows(baseline)
    dt=ast.parse(diag.read_text());et=ast.parse(evo.read_text())
    stop=next(n for n in dt.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_STOP' for t in n.targets))
    detector=next(n for n in ast.walk(dt) if isinstance(n,ast.FunctionDef) and n.name=='_detect_coverage_gaps')
    extractor=next(n for n in ast.walk(et) if isinstance(n,ast.FunctionDef) and n.name=='_targeted_extraction')
    env={'re':re,'logger':logging.getLogger('fixture')}
    tree=ast.fix_missing_locations(ast.Module(body=[stop,detector,extractor],type_ignores=[]))
    exec(compile(tree,'actual_host_AST','exec',flags=__future__.annotations.compiler_flag),env)
    missing=env['_detect_coverage_gaps'](None,[SimpleNamespace(reference=r['reference']) for r in rr if r['f1']==0],memories)
    sessions=[]
    for c in json.loads(corpus.read_text()):
        conv=c['conversation']
        for key,turns in conv.items():
            if re.fullmatch(r'session_\d+',key):sessions.append((f"{c['sample_id']}::{key}",conv.get(key+'_date_time',''),turns))
    requested=[]
    class Recorder:
        def extract_session(self,turns,sid,date):
            requested.append(sid);return SimpleNamespace(memories=[])
    # This exercises actual local host routing, not the LLM or output parser.
    if len(missing)>5:env['_targeted_extraction'](SimpleNamespace(extractor=Recorder()),sessions,memories,missing[:10])
    cases=[]
    for arm in ['ArmN','Arm1']:
        p=H/arm/'round_1_native_coverage'
        ss=json.loads(copy(p/'summary.json',arm+'_summary.json').read_text())
        new=json.loads(copy(p/'new_memories.json',arm+'_new_memories.json').read_text())
        calls=rows(copy(p/'api_calls.jsonl',arm+'_api_calls.jsonl'))
        cases.append({'arm':arm,'trigger_keywords_equal':missing==ss['missing_keywords'],
          'stored_count':len(new),'summary_count_equal':len(new)==ss['new_memories'],
          'source_sessions_in_host_route':all(m['session_id'] in requested for m in new),
          'memory_span_or_dia_ids_count':sum(bool(m.get('dia_ids') or m.get('source_span') or m.get('source_spans')) for m in new),
          'api_records':len(calls),'raw_response_records':sum(any(k in c for k in ['response','raw_response','output']) for c in calls),
          'full_replay_status':'UNVERIFIABLE_MISSING_RAW_RESPONSES_AND_SPANS'})
    dump('T0_fixture.json',{'status':'NOT_PASSED','actual_local_host_AST_executed':True,
      'missing_keywords':missing,'triggered':len(missing)>5,'requested_sessions':requested,'cases':cases,
      'scope':'Checks source-controlled local host method, not provenance of an official upstream commit; no LLM generation replay.',
      'not_claimed':'Reinjecting stored new memories and getting same count would be circular, so not done.'})
    old=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_live_20260907/frozen/round_3_sg_scoped/locator/provider_attempts.jsonl'
    last=rows(copy(old,'last_quota_provider_attempts.jsonl'))
    errors=[e for e in last if e.get('event')=='finish' and not e.get('success')]
    dump('quota_status.json',{'status':'UNVERIFIED_CURRENT_BALANCE','last_recorded_error':errors[-1].get('error') if errors else None,
      'new_API_calls':0,'note':'Historical exhausted quota is not a fresh balance reading. Reset time alone does not prove enough remaining tokens; no quota-read API is configured in existing adapter.'})
    dump('input_manifest.json',manifest)
    dump('launch_gate.json',{'launch_allowed':False,'T0_fixture':'NOT_PASSED',
      'full_executor_mock':'NOT_RUN_EXECUTOR_NOT_IMPLEMENTED','safety_and_coordinate_registration':'FROZEN_USER_DECISIONS',
      'first_EL_budget_coverage':'UNVERIFIED','new_API_calls':0,
      'next_required':['Original native generation request/response or incremental extraction records with independent source trace; upstream version provenance.',
        'Implement and test real candidate evaluator only after faithful T0 semantics can be established.',
        'Provider quota balance and first-candidate token estimate, not just successful probe.']})
    print(json.dumps({'T0_status':'NOT_PASSED','cases':cases,'sessions_requested':len(requested),'launch_allowed':False}))
if __name__=='__main__':main()
