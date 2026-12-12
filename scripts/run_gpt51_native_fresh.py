"""Run native GPT-5.1 configuration evolution with complete API recording and packaging."""
import argparse, json, os, runpy, shutil, sys, threading, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from scripts.transfer.bundle_inputs import digest, dump, write_bundle

def package(out, data, memory, cache, secret):
    shutil.copytree(cache,out/'evolution_cache',dirs_exist_ok=True)
    if (out/'run.log').exists():
        shutil.copyfile(out/'run.log',out/'completed_run.log')
    files={p for p in out.rglob('*') if p.is_file() and p.name!='run.log'}
    files.update(data.rglob('*') if data.is_dir() else [data])
    files.add(memory)
    files.add(ROOT / 'scripts/transfer/bundle_inputs.py')
    files.update((ROOT/'evolvemem').rglob('*.py'))
    files.update([ROOT/'run_benchmark.py',ROOT/'scripts/run_gpt51_native_fresh.py',ROOT/'pyproject.toml',ROOT/'requirements.txt',ROOT/'AGENTS.md'])
    files={p for p in files if p.is_file()}
    return write_bundle(files, ROOT, out, secret)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('benchmark',choices=['locomo','membench']);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args()
    out = a.output_dir.resolve()
    if out == ROOT or ROOT not in out.parents:
        ap.error('Use a dedicated output directory under the checkout for bundling.')
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)  # run_benchmark writes its cache relative to the working directory.
    if (out / 'manifest.json').exists():
        ap.error('Use a new directory; automatic relaunch disabled')
    data=ROOT/('data/locomo10.json' if a.benchmark=='locomo' else 'data/membench/lowlevel504/MemData')
    memory=ROOT/('data/extracted_memories.json' if a.benchmark=='locomo' else 'data/membench/extracted_memories_lowlevel504.json')
    run_id=out.name
    cache=ROOT/'evolution_cache'/a.benchmark/run_id
    if cache.exists():
        ap.error('The run ID already has a cache; use a new output directory name.')
    args=[str(ROOT/'run_benchmark.py'),a.benchmark,'--data',str(data),'--cache',str(memory),'--initial','weak','--max-rounds','8','--max-consec-noaccept','8','--freeze-memories','--answer-model','gpt-5.1','--embed-model',str(ROOT/'model/embedding'),'--api-concurrency','8','--llm-temperature','0','--llm-seed','20260915','--key-file',str(ROOT/'gpt_key.yaml'),'--output-root',str(out/'results'),'--run-id',run_id,'--verbose']
    if a.benchmark=='membench':args+=['--membench-category-hints']
    from run_benchmark import _load_key_config
    import openai,httpx,torch
    secret=str(_load_key_config(str(ROOT/'gpt_key.yaml'))['api_key']);lock=threading.Lock()
    class RecordingTransport(httpx.HTTPTransport):
        def handle_request(self,request):
            request.read();event={'timestamp':time.time(),'request':json.loads(request.content)}
            try:
                response=super().handle_request(request);response.read();event.update(status_code=response.status_code,response=response.text);return response
            except Exception as e:
                event.update(error_type=type(e).__name__,error=str(e));raise
            finally:
                with lock:
                    with (out/'raw_api_attempts.jsonl').open('a') as f:f.write(json.dumps(event,ensure_ascii=False).replace(secret,'[REDACTED]')+'\n')
    original=openai.OpenAI
    def client(**kwargs):
        kwargs['http_client']=httpx.Client(transport=RecordingTransport(),timeout=120);kwargs['timeout']=120;return original(**kwargs)
    openai.OpenAI=client
    torch.set_num_threads(4)
    dump(out/'manifest.json',{'benchmark':a.benchmark,'model':'gpt-5.1','seed':20260915,'initial':'weak','memory':str(memory),'memory_sha256':digest(memory),'memory_count':len(json.loads(memory.read_text())),'data':str(data),'command':args,'protocol':'Fresh native R0-R7 configuration evolution; frozen initial memories; no imported Qwen settings; no SG memory phase. Native LoCoMo GPT maturation round defaults to 5.','sampling':'temperature omitted for GPT-5.1 by existing API wrapper','python':sys.version})
    code=out/'code';code.mkdir();shutil.copy2(ROOT/'run_benchmark.py',code);shutil.copy2(Path(__file__),code);shutil.copytree(ROOT/'evolvemem',code/'evolvemem',ignore=shutil.ignore_patterns('__pycache__'))
    dump(out/'status.json',{'status':'RUNNING','started_at':time.time()})
    sys.argv=args
    try:
        runpy.run_path(str(ROOT/'run_benchmark.py'),run_name='__main__')
        dump(out/'status.json',{'status':'PACKAGING'})
        package(out, data, memory, cache, secret)
        dump(out/'status.json',{'status':'COMPLETE'})
        print('COMPLETE_AND_BUNDLE_VERIFIED',flush=True)
    except BaseException as e:
        dump(out/'status.json',{'status':'FAILED','error':str(e).replace(secret,'[REDACTED]')});raise
if __name__=='__main__':main()
