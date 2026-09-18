import sys,json,hashlib,random,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'scripts')]
from evolvemem.benchmarks import MemBenchAdapter
from run_benchmark import _merge_samples_for_evolution
P=R/'refine-logs/table4_membench252_20260910';P.mkdir(parents=True,exist_ok=True)
s,q=_merge_samples_for_evolution(MemBenchAdapter(category_hints=True).load(str(R/'data/membench/lowlevel504/MemData'),agent='FirstAgent'))
g=collections.defaultdict(list)
for x in q:g[x['meta']['qtype']].append(x)
rng=random.Random(20260910);chosen=[]
for t in sorted(g):chosen+=rng.sample(sorted(g[t],key=lambda x:x['meta']['qid']),36)
chosen.sort(key=lambda x:x['meta']['qid']);ids={x['_sample_id'] for x in chosen}
(P/'subset.json').write_text(json.dumps({'seed':20260910,'sampling':'36 per qtype, sorted strata, random without replacement; no outcome input','qids':[x['meta']['qid'] for x in chosen],'sample_ids':sorted(ids),'counts':{t:36 for t in sorted(g)}},indent=2))
m=[x for x in json.loads((R/'data/membench/extracted_memories_lowlevel504.json').read_text()) if x['session_id'].split('::')[0] in ids];(P/'M0.json').write_text(json.dumps(m,ensure_ascii=False))
(P/'qa.json').write_text(json.dumps(chosen,ensure_ascii=False));(P/'sessions.json').write_text(json.dumps([x for x in s if x[0].split('::')[0] in ids],ensure_ascii=False))
spec=json.loads((R/'refine-logs/cookbook8_r0first_20260910/membench_manifest.json').read_text())['spec']
(P/'PREREGISTRATION.md').write_text('''# MemBench QA252 four-arm supplementary comparison
Frozen before API. Scope revision: user removed Probe before starting; no probe generation, answering or repair. No cookbook.
252 qids, 36 from each of seven qtypes, chosen by fixed sampling seed 20260910 without consulting outcomes. Same development pool, no train/test split. Two run seeds 20260910/20260911, not independent question sets.
Existing extracted M0 restricted to selected source samples; host configuration from existing MemBench frozen host manifest. R0 answers all 252 before repair. Each arm independently starts at M0.
Arms Frozen, Random, Coverage, Fixed SG. Random all questions shuffled; SG baseline accuracy-zero questions shuffled. Random and SG share L1 top2/E1 targeted extraction. New memories visible only within source sample; this dataset has one selected QA per sample. Coverage reproduces the existing keyword hook adapter: gap>5, first10 words, session summary extraction; gold-aware; not a pure trigger ablation and not guaranteed to spend cap.
Per repair arm per seed at most126 actual provider attempts, retries charged immediately. Planning and QA costs separate. Accuracy is primary, textual F1 retained separately. Frozen planning per seed; local per-sample retrieval; unchanged full program signatures inherit baseline rows, changed rows answered fresh; runtime witness required. No internal acceptance, no fresh confirmation. Report harmful/improved, F0/S0, all seven categories, memories, fresh/inherited, API usage, tokens and cached input ratio.
Uncertainty: within-qtype paired sample bootstrap 20000 draws; nominal95% and three-comparison Bonferroni intervals. 504 unique sample IDs do not prove absence of shared source dependence; this bootstrap does not model cross-sample dependence. Two seeds reported individually and mean, not pooled as independent data.
No outcome-based subset replacement. Infrastructure failure pauses incomplete; do not blindly restart unresolved provider attempts. Resume completed phases under identical hashes. End archive all inputs, code, raw logs, results and SHA256 manifest <=100000000 bytes, no secrets. Historical LoCoMo results stay intact.
''')
files=list(P.glob('*'))+list((R/'scripts/table4_membench').glob('*.py'))+[R/'scripts/run_table4_membench252.py',R/'scripts/prepare_table4_membench252.py',R/'scripts/run_table4_qa300.py']+list((R/'scripts/table4_qa300').glob('*.py'))+list((R/'scripts/cookbook_membench').glob('*.py'))+list((R/'evolvemem').rglob('*.py'))+[R/'scripts/frozen_intent_plan.py',R/'scripts/run_frozen_memory_mechanism_ablation.py',R/'scripts/run_three_arm_fresh_reeval.py',R/'run_benchmark.py',R/'scripts/launch_table4_membench252.py',R/'scripts/package_table4_membench252.py']
files += [f for f in (R/spec['data']).rglob('*') if f.is_file()]
files=[f for f in files if f.name!='freeze_manifest.json']
man={'version':'membench252_four_arm_v1','seeds':[20260910,20260911],'repair_cap':126,'data':spec['data'],'subset':str((P/'subset.json').relative_to(R)),'M0':str((P/'M0.json').relative_to(R)),'config':spec['config'],'files':{str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
(P/'freeze_manifest.json').write_text(json.dumps(man,indent=2));print('FROZEN',len(chosen),'M0',len(m),'files',len(files))
