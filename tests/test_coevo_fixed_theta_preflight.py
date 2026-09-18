import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/coevo_qa300/preflight_fixed_theta.py"
SPEC = importlib.util.spec_from_file_location("coevo_preflight", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_fixed_theta_provenance_and_expected_scores():
    public = MODULE.load(MODULE.PUBLIC_START)
    evolved = MODULE.load(MODULE.EVOLVED_MANIFEST)
    assert public["frozen_config"] == evolved["frozen_config"]
    assert evolved["configuration_phase_best_round"] == 7
    assert public["frozen_config"]["enable_entity_swap"] is True
    assert public["frozen_config"]["enable_intent_planning"] is True
    assert MODULE.EXPECTED == {
        20260910: {"A0": 0.6049, "A2": 0.6440},
        20260911: {"A0": 0.5954, "A2": 0.6363},
    }


def test_frozen_inputs_have_expected_shape():
    qa = MODULE.load(MODULE.SUBSET / "locomo_qa.json")
    memories = MODULE.load(MODULE.M0_PATH)
    assert len(qa) == 300
    assert len({q["meta"]["qid"] for q in qa}) == 300
    assert len(memories) == 5149
    for seed in MODULE.SEEDS:
        repair = MODULE.load(
            MODULE.SOURCE / f"seed_{seed}/fixed_sg/repair/completed.json"
        )
        assert repair["attempts"] == 150
        assert repair["new"]
