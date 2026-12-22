"""Shared provider configuration and sample identity handling."""

import os

import yaml

from .api_cache import APICacheTracker, make_tracked_llm_call
from .benchmarks import BenchmarkSample


def _load_key_config(path: str = "openai_key.yaml") -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("Please set OPENAI_API_KEY or provide openai_key.yaml")
    return {
        "api_key": api_key,
        "base_url": os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
        "model": os.environ.get("LLM_MODEL", "gpt-4o"),
    }


def _make_llm_call(cfg: dict, tracker: APICacheTracker | None = None):
    return make_tracked_llm_call(cfg, tracker=tracker)


def _merge_samples_for_evolution(
    samples: list[BenchmarkSample],
) -> tuple[list[tuple[str, str, list[dict]]], list[dict]]:
    """Flatten a list of BenchmarkSamples into a single (sessions, qa_pairs)
    tuple suitable for `EvolutionEngine.evolve`.

    Session ids get a per-sample prefix to avoid collisions.
    """
    all_sessions: list[tuple[str, str, list[dict]]] = []
    all_qa: list[dict] = []
    for s in samples:
        for sid, date, turns in s.sessions:
            all_sessions.append((f"{s.sample_id}::{sid}", date, turns))
        for qa in s.qa_pairs:
            qa2 = dict(qa)
            qa2["_sample_id"] = s.sample_id
            all_qa.append(qa2)
    return all_sessions, all_qa
