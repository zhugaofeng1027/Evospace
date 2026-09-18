import pathlib,subprocess,sys,json,time
r=pathlib.Path(__file__).resolve().parents[1];o=r/'exp/membench/qwen3.6-flash/table4_qa252_coverage_no_threshold_20260910';o.mkdir(parents=True,exist_ok=True)
with (o/'run.log').open('a') as f:
 p=subprocess.Popen([sys.executable,'-u',str(r/'scripts/run_coverage252_no_threshold.py')],cwd=r,stdout=f,stderr=f);(o/'worker.pid').write_text(str(p.pid));rc=p.wait()
(o/'process_exit.json').write_text(json.dumps({'returncode':rc,'status':'completed' if rc==0 else 'incomplete','time':time.time()}))
if (o/'freeze_manifest.json').exists():
 with (o/'package.log').open('a') as f:subprocess.run([sys.executable,str(r/'scripts/package_table4_membench252.py'),str(o)],cwd=r,stdout=f,stderr=f)
