"""Opt-in exact-state index reuse. Use a NEW frozen manifest including this file.
Never swap a running experiment's entry point or existing manifest.
"""
import run_table4_membench252 as runner
from table4_membench.index_reuse import IndexPool
import table4_membench.evaluate as evaluation

if __name__ == '__main__':
    evaluation.MultiViewIndex = IndexPool()
    runner.main()
