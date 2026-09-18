import sys,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'scripts')]
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution
P=R/'refine-logs/subset_ablation_20260910_v3';P.mkdir(parents=True,exist_ok=True)
lm=json.loads((R/'refine-logs/table4_probe_parser_v2/freeze_manifest.json').read_text());mb=R/'refine-logs/table4_membench252_20260910';mm=json.loads((mb/'freeze_manifest.json').read_text());public=json.loads((R/lm['public_start']).read_text());wanted=set(json.loads((R/lm['qa300']).read_text())['qids']);sessions,qa=_merge_samples_for_evolution(LoCoMoAdapter().load(str(R/'data/locomo10.json')));qa=sorted([q for q in qa if q['meta']['qid'] in wanted],key=lambda q:q['meta']['qid']);assert len(qa)==300
(P/'locomo_qa.json').write_text(json.dumps(qa,ensure_ascii=False));(P/'locomo_sessions.json').write_text(json.dumps(sessions,ensure_ascii=False))
specs={'locomo':{'qa':str((P/'locomo_qa.json').relative_to(R)),'sessions':str((P/'locomo_sessions.json').relative_to(R)),'M0':lm['M0'],'config':public['frozen_config'],'cap':150,'source':'exp/locomo/qwen3.6-flash/table4_qa300_20260910'},'membench':{'qa':str((mb/'qa.json').relative_to(R)),'sessions':str((mb/'sessions.json').relative_to(R)),'M0':mm['M0'],'config':mm['config'],'cap':126,'source':'exp/membench/qwen3.6-flash/table4_qa252_20260910'}}
(P/'PREREGISTRATION.md').write_text('''# Subset SG mechanism ablations
User-approved reference is fixed full SG mechanism T1/L1/E1/I1, NOT an automatically selected endpoint. No full-dataset numbers reused. QA300 and QA252 existing development qids and M0, same two seeds 20260910/20260911, no new dataset split.
Full: all eligible non-Cat5 zero-score targets shuffled, LLM top2 localization, question-targeted evidence extraction with provenance spans, strict query-scoped visibility in both datasets. A/K outside this study; one repair round, no gate or extra confirmation. Full extraction reused exactly from existing fixed_sg records, restoring original repair_origin_target_qids. Frozen results reused; full and variant QA recomputed for changed inputs. Latest user explicitly requires strict query scope. Fresh QA only when complete program input changes; plans and Frozen answers reused. Extraction reuse and original repair cost reported explicitly.
-T: change only eligible qid selection to first10 missing answer keyword overlap. User previously removed >5 threshold; retain that removal, any nonempty words qualifies. Existing pooled-memory token presence proxy retained and documented; not a native full Coverage pipeline. -L: top2 word-overlap ranking, other coordinates unchanged. -E: whole-session lossless restatement extraction instead of question-targeted extraction; shared sessions extracted once with union target visibility, preserve source qid visibility. This tests targeted vs whole-session restatement, NOT a pure verbatim vs rewrite test. -I LoCoMo only, strict query-scoped to global visibility: remove target_qids from SAME full repair records, global visibility in the original LoCoMo index. User excludes MemBench -I: one question/sample and sample-isolated retrieval would make it a no-op. Do not merge sample stores.
Per variant hard actual repair-attempt cap150 LoCoMo/126 MemBench; retries charged. Zero-API lexical localization may allocate saved budget to more extraction, so budget-constrained end-to-end coordinate ablation, not equal target counts. Full/-I share extraction, no duplicate intervention calls. -T/L/E execute independently from same M0 and same baseline scores. No Probe, oracle or additional random variant: scope is requested table rows; Random remains separate Table4 evidence under its conversation-scope protocol.
Primary LoCoMo F1 / MemBench Accuracy. Delta each dataset vs its full mechanism, not a single mixed delta column. Per seed and mean; paired bootstrap 20000: LoCoMo conversation blocks, MemBench qtype-stratified sample bootstrap; nominal95 and conservative four-comparison correction. No independent generalization claim from seeds.
Report eligible/selected/task-bearing/successful-task/memory-bearing/retrieved/improved target counts, F0/S0 counts and gains, new memory count, logical original repair calls versus newly incurred API/input/output/cached tokens, fresh/inherited rows. Task-bearing is localization routing coverage, not gold-source recall. Gold correctness only for outcome scoring and declared missing-word trigger; no reference answer enters L/E prompts.
Use process-local exact-content/order/metadata/embedder index reuse tested offline. No answer cache beyond declared unchanged-program inheritance. Logs, inputs, original repair provenance, code and results archived losslessly <=100MB with SHA256. No paid calls in preparation or mock tests. Protocol frozen before live.
''')
files={p for p in P.glob('*') if p.is_file() and p.name!='freeze_manifest.json'}
for s in specs.values():
 for key in ['qa','sessions','M0']:files.add(R/s[key])
 for seed in [20260910,20260911]:
  src=R/s['source']/f'seed_{seed}'
  for dirname in ['frozen','eval_planning','fixed_sg/repair','fixed_sg/qa']:
   files.update(p for p in (src/dirname).rglob('*') if p.is_file())
files.update((R/'evolvemem').rglob('*.py'))
files.update(p for p in (R/'exp/ablation/subset_sg_20260910_v2').glob('*/seed_*/*/repair/**/*') if p.is_file())
for name in ['subset_ablation','table4_qa300','table4_membench','cookbook_membench','cookbook_v3']:
 files.update((R/'scripts'/name).glob('*.py'))
for name in ['prepare_subset_ablation.py','run_subset_ablation.py','launch_subset_ablation.py','test_subset_ablation.py','run_table4_qa300.py','run_table4_membench252.py','frozen_intent_plan.py','run_frozen_memory_mechanism_ablation.py','run_three_arm_fresh_reeval.py','repair_scheduler_live_api.py']:files.add(R/'scripts'/name)
files.add(R/'run_benchmark.py')
man={'version':'subset_sg_ablation_v3_strict_scope','seeds':[20260910,20260911],'benchmarks':specs,'files':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}};(P/'freeze_manifest.json').write_text(json.dumps(man,indent=2));print('frozen files',len(files))
