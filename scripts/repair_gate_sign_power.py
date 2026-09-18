#!/usr/bin/env python3
"""Illustrative IID planning only. No observed outcomes enter sample selection."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sign_tail(k,n):return sum(math.comb(n,j) for j in range(k,n+1))/2**n
def power(n,discordance,pwin,alpha=.05):
 total=0.
 for d in range(1,n+1):
  tail=0.;threshold=d+1
  for w in range(d,-1,-1):
   tail+=math.comb(d,w)/2**d
   if tail<=alpha: threshold=w
   else: break
  conditional=sum(math.comb(d,w)*pwin**w*(1-pwin)**(d-w) for w in range(threshold,d+1))
  total+=math.comb(n,d)*discordance**d*(1-discordance)**(n-d)*conditional
 return total
if __name__=='__main__':
 result={'label':'Illustrative IID power; not preregistration or measured performance',
  'assumptions':'Independent qids, fixed discordance 1/6, constant win probability given discordance, one-sided exact sign alpha .05. Conversation dependence ignored; cannot claim these powers for LoCoMo.',
  'rows':[{'n':n,'expected_discordant':n/6,'conditional_win_probability':p,'power':power(n,1/6,p)} for n in [150,240,360,600] for p in [.6,.65,.7]],
  'decision':'240 is a minimum, not guaranteed power. Select effect size and design before new outcomes; fix N before outcomes; do not expand after observing outcomes in pursuit of significance.'}
 p=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_bounded_gate_20260906/sign_power_planning.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
