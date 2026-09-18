#!/usr/bin/env python3
"""Offline invariants and independent binomial checks; no experiment API access."""
from pathlib import Path
import hashlib,json,tarfile
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_bounded_gate_20260906'
def write(name,value): (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def main():
 archive=ROOT/'artifacts/experiment_bundles/repair_rule_qualification_20260906_ALL_DATA.tar.gz'
 with tarfile.open(archive) as t: manifest=json.load(t.extractfile('BUNDLE_MANIFEST.json'))
 entries=[e for e in manifest['files'] if e['path'].startswith(('exp/locomo/qwen3.6-flash/repair_rule_transfer_pilot_','exp/locomo/qwen3.6-flash/repair_rule_qualification_')) or e['path']=='data/locomo10.json']
 changed=[e['path'] for e in entries if hashlib.sha256((ROOT/e['path']).read_bytes()).hexdigest()!=e['sha256']]
 assert not changed
 write('prior_data_immutability_check.json',{'reference_archive':str(archive),'checked_files':len(entries),'changed_files':changed,'status':'all prior pilot/qualification files and dataset unchanged'})
 checks=[]
 for row in json.loads((OUT/'sign_power_planning.json').read_text())['rows']:
  n=row['n'];pw=row['conditional_win_probability'];value=0.
  for d in range(1,n+1):
   # CDF threshold avoids repeated scalar tail scans.
   k=int(binom.ppf(.95,d,.5))+1
   assert binom.sf(k-1,d,.5)<=.05
   if k>0: assert binom.sf(k-2,d,.5)>.05
   value+=binom.pmf(d,n,1/6)*binom.sf(k-1,d,pw)
  error=abs(value-row['power']);assert error<1e-12
  checks.append({'n':n,'win_probability':pw,'absolute_difference':error})
 write('sign_power_independent_check.json',{'method':'scipy.stats.binom.ppf/sf/pmf vs integer-combination calculation','checks':checks})
 contexts=json.loads((OUT/'harm_context_review.json').read_text());assert len(contexts)==10
 assert all(x['key_fact_in_generation_prompt']['before'] for x in contexts)
 assert sum(x['key_fact_in_generation_prompt']['after'] for x in contexts)==7
 assert not any(x['qualified'] for x in json.loads((OUT/'specificity_contrast_attempts.json').read_text()))
 print(json.dumps({'immutable_files':len(entries),'independent_power_checks':len(checks),'harm_prompt_checks':len(contexts),'new_api_calls':0}))
if __name__=='__main__': main()
