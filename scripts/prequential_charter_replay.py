#!/usr/bin/env python3
"""Prequential replay: learn after R0/R1, route continuation into R2/R3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer


SOURCE = (
    ROOT / 'exp/baseline/locomo/qwen3.6-flash/evolvemem_query_level/native_full_20260821T070720Z/'
    'query_compact_results.jsonl'
)
OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_prequential_charter_replay'
EMBED = ROOT / 'model/embedding'
SEED = 20260901
BUDGET_FRACTIONS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.00)


def config_dict(config: dict, prefix: str) -> dict:
    row = {}
    for key, value in config.items():
        name = f'{prefix}.{key}'
        if value is None:
            row[name] = '__NONE__'
        elif isinstance(value, (bool, int, float, str)):
            row[name] = value
        elif isinstance(value, dict):
            row[name] = json.dumps(value, sort_keys=True, separators=(',', ':'))
    return row


def best_index(trajectory: list[dict], end: int) -> int:
    scores = [float(row['f1']) for row in trajectory[:end]]
    return int(np.argmax(scores))


def score_budget(
    prediction: np.ndarray,
    early_best: np.ndarray,
    final_best: np.ndarray,
    fraction: float,
) -> tuple[dict, np.ndarray]:
    budget = int(round(fraction * len(prediction)))
    order = np.argsort(prediction)[::-1]
    selected = np.zeros(len(prediction), dtype=bool)
    selected[order[:budget]] = True
    outcome = early_best.copy()
    outcome[selected] = final_best[selected]
    late_gain = final_best - early_best
    true_winner = late_gain > 0
    tp = int(np.count_nonzero(selected & true_winner))
    fp = int(np.count_nonzero(selected & ~true_winner))
    return {
        'budget_fraction': fraction,
        'selected': int(selected.sum()),
        'score': float(outcome.mean()),
        'gain_vs_stop_after_R1': float(outcome.mean() - early_best.mean()),
        'late_oracle_gain_recovery': float(
            late_gain[selected].sum() / late_gain[true_winner].sum()
        ),
        'true_positive': tp,
        'false_positive': fp,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / np.count_nonzero(true_winner),
    }, selected


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in SOURCE.open()]
    if len(rows) != 1986 or any(len(row['trajectory']) != 4 for row in rows):
        raise ValueError('expected 1,986 complete four-round trajectories')

    questions = [str(row['best_rows'][0]['question']) for row in rows]
    categories = np.array([int(row['best_rows'][0]['category']) for row in rows])
    qids = [str(row['unit']) for row in rows]
    trajectories = [row['trajectory'] for row in rows]
    r0 = np.array([float(t[0]['f1']) for t in trajectories])
    r1 = np.array([float(t[1]['f1']) for t in trajectories])
    early_best = np.maximum(r0, r1)
    final_best = np.array([max(float(item['f1']) for item in t) for t in trajectories])
    late_gain = final_best - early_best

    config_rows = []
    for trajectory in trajectories:
        incumbent_idx = best_index(trajectory, 1)
        values = {}
        values.update(config_dict(trajectory[incumbent_idx]['retrieval_config'], 'incumbent'))
        values.update(config_dict(trajectory[1]['retrieval_config'], 'candidate'))
        config_rows.append(values)
    config_vectorizer = DictVectorizer(sparse=False)
    config_x = config_vectorizer.fit_transform(config_rows)

    history_x = np.column_stack([
        r0, r1, early_best, r1 - r0,
        (r0 == 0).astype(float), (r1 == 0).astype(float),
        np.eye(5)[categories - 1],
    ])
    history_x = StandardScaler().fit_transform(history_x)
    embedder = SentenceTransformer(str(EMBED), device='cpu')
    embeddings = np.asarray(embedder.encode(
        questions, batch_size=128, show_progress_bar=True, normalize_embeddings=True,
    ), dtype=np.float32)
    dense_x = np.column_stack([embeddings, history_x, config_x])

    # The only supervised target available at the R1 cutoff is the observed
    # R1 response relative to R0. The charter uses this early response surface
    # to rank which queries should receive two additional evolution rounds.
    early_target = r1 - r0
    predictions = {}

    tree = DecisionTreeRegressor(
        max_depth=8, min_samples_leaf=15, random_state=SEED,
    ).fit(dense_x, early_target)
    predictions['interpretable_tree'] = tree.predict(dense_x)
    (OUT / 'decision_tree_rules.txt').write_text(export_text(tree, max_depth=8))

    extra = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=5, max_features=0.7,
        n_jobs=-1, random_state=SEED,
    ).fit(dense_x, early_target)
    predictions['embedding_history_charter'] = extra.predict(dense_x)

    text_vectorizer = FeatureUnion([
        ('word', TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_features=30_000,
            sublinear_tf=True, strip_accents='unicode',
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb', lowercase=True, ngram_range=(3, 5), min_df=2,
            max_features=30_000, sublinear_tf=True,
        )),
    ])
    text_x = text_vectorizer.fit_transform(questions)
    text_full_x = sparse.hstack([
        text_x, sparse.csr_matrix(history_x), sparse.csr_matrix(config_x),
    ], format='csr')
    text_model = Ridge(alpha=0.1).fit(text_full_x, early_target)
    predictions['text_history_charter'] = text_model.predict(text_full_x)

    # Direct early-history heuristics are important controls: a learned charter
    # should outperform simply continuing low-score or early-responsive queries.
    predictions['early_improvement'] = r1 - r0
    predictions['low_incumbent'] = -early_best
    predictions['zero_incumbent'] = (early_best == 0).astype(float)

    model_results = []
    assignments = {name: {} for name in predictions}
    for name, prediction in predictions.items():
        budgets = []
        for fraction in BUDGET_FRACTIONS:
            result, selected = score_budget(
                prediction, early_best, final_best, fraction,
            )
            budgets.append(result)
            assignments[name][str(fraction)] = selected
        model_results.append({'model': name, 'budgets': budgets})
        np.save(OUT / f'{name}_prediction.npy', prediction)

    stop_score = float(early_best.mean())
    all_score = float(final_best.mean())
    true_winners = int(np.count_nonzero(late_gain > 0))
    analysis = {
        'protocol': {
            'setting': 'same-dataset prequential self-evolution',
            'learning_cutoff': 'after R1',
            'observations_available_to_charter': 'R0/R1 query text, configs, and feedback only',
            'decision': 'which queries continue through both R2 and R3',
            'unselected_policy': 'stop at the best R0/R1 incumbent',
            'selected_policy': 'execute the logged R2/R3 evolution branch with elitism',
            'future_feedback_used_for_training': False,
            'qid_feature_used': False,
            'new_evaluation_api_calls': 0,
        },
        'queries': len(rows),
        'late_winners': true_winners,
        'stop_after_R1_score': stop_score,
        'continue_all_score': all_score,
        'maximum_late_gain': all_score - stop_score,
        'round_mean_f1': {
            str(round_id): float(np.mean([float(t[round_id]['f1']) for t in trajectories]))
            for round_id in range(4)
        },
        'models': model_results,
    }
    (OUT / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2))

    with (OUT / 'assignments.jsonl').open('w') as handle:
        for index, qid in enumerate(qids):
            row = {
                'qid': qid, 'question': questions[index],
                'category': int(categories[index]),
                'r0_f1': float(r0[index]), 'r1_f1': float(r1[index]),
                'early_best_f1': float(early_best[index]),
                'final_best_f1': float(final_best[index]),
                'late_gain': float(late_gain[index]),
            }
            for name, prediction in predictions.items():
                row[f'{name}_score'] = float(prediction[index])
                for fraction in BUDGET_FRACTIONS:
                    row[f'{name}_selected_{fraction}'] = bool(
                        assignments[name][str(fraction)][index]
                    )
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
