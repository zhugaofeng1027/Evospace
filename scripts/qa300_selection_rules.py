"""Fixed development search actions and provenance-preserving T0 composition."""
from dataclasses import asdict
from repair_strategy_config import RepairStrategy
from run_frozen_memory_mechanism_ablation import missing_keywords_native

ACTIONS={'bundle_LEI':RepairStrategy(L=1,E=1,I=1),'control_A':RepairStrategy(A=1),'control_K':RepairStrategy(K=1)}
def t0_targets(rows,memories):
 words=missing_keywords_native(rows,memories)
 chosen=[];origins={}
 if len(words)>5:
  for row in rows:
   matched=sorted(set(words[:10])&set(missing_keywords_native([row],memories)))
   if matched:chosen.append(row);origins[row['qid']]=matched
 return chosen,{'missing_keywords':words,'triggered':len(words)>5,'used_keywords':words[:10] if len(words)>5 else [],'qid_keyword_origins':origins}

def select_move(gain_lower,safety_state,zero_exposure):
 return bool(gain_lower>0 and safety_state=='PASS' and zero_exposure)
