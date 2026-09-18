#!/usr/bin/env python3
"""Leakage-controlled offline LOCO benchmark for exception membership."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer


EXP = ROOT / 'exp'
OUT = EXP / 'evolvemem_offline_membership_router'
EMBED = ROOT / 'model/embedding'
SEED = 20260901


def load(path: Path) -> dict[str, dict]:
    return {str(row['qid']): row for row in map(json.loads, path.open())}


def retrieval_features(row: dict) -> list[float]:
    question = str(row['question'])
    lower = question.lower()
    tokens = re.findall(r"[a-z0-9']+", lower)
    hits = row['trajectory']['retrieval'].get('final_retrieved') or []
    scores = np.array([float(hit.get('score') or 0.0) for hit in hits], dtype=float)
    sources = Counter(str(hit.get('source') or '') for hit in hits)
    meta = row['trajectory']['input'].get('meta') or {}
    extras = meta.get('extras') or {} if isinstance(meta, dict) else {}
    evidence = extras.get('evidence') or [] if isinstance(extras, dict) else []
    wh_words = ['what', 'when', 'where', 'who', 'why', 'how', 'which', 'did', 'does', 'is', 'are']
    temporal = ['when', 'date', 'year', 'month', 'week', 'day', 'before', 'after', 'first', 'last', 'long', 'often']
    reasoning = ['why', 'how', 'reason', 'likely', 'infer', 'suggest', 'think', 'feel']
    features = [
        len(question), len(tokens), len(set(tokens)), question.count('?'),
        sum(ch.isdigit() for ch in question), len(evidence), len(hits),
        float(scores.mean()) if len(scores) else 0.0,
        float(scores.std()) if len(scores) else 0.0,
        float(scores.max()) if len(scores) else 0.0,
        float(scores.min()) if len(scores) else 0.0,
        float(scores[0] - scores[1]) if len(scores) > 1 else 0.0,
        sources.get('semantic', 0), sources.get('keyword', 0),
        sources.get('structured', 0), sources.get('swap', 0),
        sum(word in tokens for word in temporal),
        sum(word in tokens for word in reasoning),
    ]
    features.extend(float(tokens[:1] == [word]) for word in wh_words)
    return features


def choose_threshold(prediction: np.ndarray, delta: np.ndarray, non_cat5: np.ndarray) -> float:
    eligible = prediction[non_cat5]
    if not len(eligible):
        return float('inf')
    candidates = np.unique(np.quantile(eligible, np.linspace(0.0, 1.0, 101)))
    best = (0.0, float('inf'))
    for threshold in candidates:
        selected = non_cat5 & (prediction >= threshold)
        utility = float(delta[selected].sum() / len(delta))
        if utility > best[0] + 1e-12:
            best = (utility, float(threshold))
    return best[1]


def fit_predict_ridge(train_x, train_y, test_x, alpha: float = 10.0) -> np.ndarray:
    model = Ridge(alpha=alpha)
    model.fit(train_x, train_y)
    return np.asarray(model.predict(test_x), dtype=float)


def nested_loco_predictions(
    model_name: str,
    delta: np.ndarray,
    categories: np.ndarray,
    groups: np.ndarray,
    texts: list[str],
    embeddings: np.ndarray,
    structured: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    predictions = np.zeros(len(delta), dtype=float)
    thresholds = {}
    unique_groups = sorted(np.unique(groups))
    for held_out in unique_groups:
        outer_train = groups != held_out
        outer_test = groups == held_out
        inner_prediction = np.zeros(len(delta), dtype=float)
        for inner_held_out in unique_groups:
            if inner_held_out == held_out:
                continue
            inner_train = outer_train & (groups != inner_held_out)
            inner_test = groups == inner_held_out
            inner_prediction[inner_test] = train_model(
                model_name, inner_train, inner_test, delta, categories, texts, embeddings, structured,
            )
        threshold = choose_threshold(
            inner_prediction[outer_train],
            delta[outer_train],
            categories[outer_train] != 5,
        )
        thresholds[str(held_out)] = threshold
        predictions[outer_test] = train_model(
            model_name, outer_train, outer_test, delta, categories, texts, embeddings, structured,
        )
    return predictions, thresholds


def train_model(
    model_name: str,
    train: np.ndarray,
    test: np.ndarray,
    delta: np.ndarray,
    categories: np.ndarray,
    texts: list[str],
    embeddings: np.ndarray,
    structured: np.ndarray,
) -> np.ndarray:
    if model_name == 'category_mean':
        result = np.zeros(np.count_nonzero(test), dtype=float)
        test_categories = categories[test]
        for category in np.unique(test_categories):
            values = delta[train & (categories == category)]
            result[test_categories == category] = values.mean() if len(values) else 0.0
        return result
    if model_name == 'embedding_ridge':
        train_x = np.column_stack([embeddings[train], np.eye(5)[categories[train] - 1]])
        test_x = np.column_stack([embeddings[test], np.eye(5)[categories[test] - 1]])
        return fit_predict_ridge(train_x, delta[train], test_x, alpha=100.0)
    if model_name == 'structured_hgb':
        train_x = np.column_stack([structured[train], np.eye(5)[categories[train] - 1]])
        test_x = np.column_stack([structured[test], np.eye(5)[categories[test] - 1]])
        model = HistGradientBoostingRegressor(
            learning_rate=0.04, max_iter=150, max_leaf_nodes=12,
            min_samples_leaf=30, l2_regularization=2.0, random_state=SEED,
        )
        model.fit(train_x, delta[train])
        return np.asarray(model.predict(test_x), dtype=float)
    if model_name == 'text_ridge':
        vectorizer = FeatureUnion([
            ('word', TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), min_df=3, max_features=20_000,
                sublinear_tf=True, strip_accents='unicode',
            )),
            ('char', TfidfVectorizer(
                analyzer='char_wb', lowercase=True, ngram_range=(3, 5), min_df=4,
                max_features=20_000, sublinear_tf=True,
            )),
        ])
        train_text = [texts[i] for i in np.flatnonzero(train)]
        test_text = [texts[i] for i in np.flatnonzero(test)]
        train_x = vectorizer.fit_transform(train_text)
        test_x = vectorizer.transform(test_text)
        train_cat = sparse.csr_matrix(np.eye(5)[categories[train] - 1])
        test_cat = sparse.csr_matrix(np.eye(5)[categories[test] - 1])
        return fit_predict_ridge(
            sparse.hstack([train_x, train_cat], format='csr'),
            delta[train],
            sparse.hstack([test_x, test_cat], format='csr'),
            alpha=20.0,
        )
    raise ValueError(model_name)


def evaluate(
    name: str,
    prediction: np.ndarray,
    thresholds: dict[str, float],
    delta: np.ndarray,
    categories: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict, np.ndarray]:
    selected = np.zeros(len(delta), dtype=bool)
    for group, threshold in thresholds.items():
        selected |= (groups == group) & (prediction >= threshold) & (categories != 5)
    winners = delta > 0
    tp = int(np.count_nonzero(selected & winners))
    fp = int(np.count_nonzero(selected & ~winners))
    fn = int(np.count_nonzero(~selected & winners))
    contribution = float(delta[selected].sum() / len(delta))
    return {
        'model': name,
        'selected': int(selected.sum()),
        'true_positive': tp,
        'false_positive': fp,
        'false_negative': fn,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'membership_only_all_in_gain_vs_D': contribution,
        'membership_only_score': float(0.0 + contribution),
        'selected_mean_delta': float(delta[selected].mean()) if selected.any() else 0.0,
        'conversation_gain': {
            str(group): float(delta[selected & (groups == group)].sum() / np.count_nonzero(groups == group))
            for group in sorted(np.unique(groups))
        },
        'thresholds': thresholds,
    }, selected


def evaluate_fixed_budget(
    name: str,
    prediction: np.ndarray,
    delta: np.ndarray,
    categories: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict, np.ndarray]:
    selected = np.zeros(len(delta), dtype=bool)
    budgets = {}
    for held_out in sorted(np.unique(groups)):
        train = groups != held_out
        test_indices = np.flatnonzero((groups == held_out) & (categories != 5))
        train_non_cat5 = train & (categories != 5)
        winner_rate = float(np.mean(delta[train_non_cat5] > 0))
        budget = int(round(winner_rate * len(test_indices)))
        budgets[str(held_out)] = {
            'training_non_cat5_winner_rate': winner_rate,
            'held_out_non_cat5_queries': len(test_indices),
            'selected_budget': budget,
        }
        if budget > 0:
            order = test_indices[np.argsort(prediction[test_indices])[::-1]]
            selected[order[:budget]] = True
    winners = delta > 0
    tp = int(np.count_nonzero(selected & winners))
    fp = int(np.count_nonzero(selected & ~winners))
    fn = int(np.count_nonzero(~selected & winners & (categories != 5)))
    contribution = float(delta[selected].sum() / len(delta))
    return {
        'model': name,
        'selection_protocol': 'fixed budget from outer-training non-Cat5 winner rate',
        'selected': int(selected.sum()),
        'true_positive': tp,
        'false_positive': fp,
        'false_negative_non_cat5': fn,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall_non_cat5': tp / (tp + fn) if tp + fn else 0.0,
        'membership_only_all_in_gain_vs_D': contribution,
        'selected_mean_delta': float(delta[selected].mean()) if selected.any() else 0.0,
        'conversation_gain': {
            str(group): float(delta[selected & (groups == group)].sum() / np.count_nonzero(groups == group))
            for group in sorted(np.unique(groups))
        },
        'budgets': budgets,
    }, selected


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    b = load(EXP / 'evolvemem_three_arm_fresh_reeval/B/query_results.jsonl')
    d = load(EXP / 'evolvemem_arm_d_fresh_reeval/D/query_results.jsonl')
    qids = sorted(b)
    texts = [str(b[q]['question']) for q in qids]
    categories = np.array([int(b[q]['category']) for q in qids])
    groups = np.array([str(b[q]['trajectory']['input']['sample_id']) for q in qids])
    delta = np.array([float(b[q]['f1']) - float(d[q]['f1']) for q in qids])
    structured = np.asarray([retrieval_features(d[q]) for q in qids], dtype=float)
    structured = StandardScaler().fit_transform(structured)
    embedder = SentenceTransformer(str(EMBED), device='cpu')
    embeddings = np.asarray(embedder.encode(
        texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True,
    ), dtype=np.float32)

    results = []
    fixed_budget_results = []
    selections = {}
    for model_name in ('category_mean', 'structured_hgb', 'embedding_ridge', 'text_ridge'):
        prediction, thresholds = nested_loco_predictions(
            model_name, delta, categories, groups, texts, embeddings, structured,
        )
        result, selected = evaluate(
            model_name, prediction, thresholds, delta, categories, groups,
        )
        results.append(result)
        selections[model_name] = selected
        budget_result, budget_selected = evaluate_fixed_budget(
            model_name, prediction, delta, categories, groups,
        )
        fixed_budget_results.append(budget_result)
        selections[f'{model_name}_fixed_budget'] = budget_selected
        np.save(OUT / f'{model_name}_predictions.npy', prediction)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        print(json.dumps(budget_result, ensure_ascii=False), flush=True)

    best = max(results, key=lambda row: row['membership_only_all_in_gain_vs_D'])
    best_fixed = max(
        fixed_budget_results,
        key=lambda row: row['membership_only_all_in_gain_vs_D'],
    )
    report = {
        'protocol': {
            'target': 'B_F1 - D_F1 > 0',
            'held_out_unit': 'conversation',
            'folds': 10,
            'cat5_routing_disabled': True,
            'threshold_selection': 'nested LOCO on the nine outer-training conversations',
            'evaluation': (
                'membership-only surrogate: selected queries use their already observed B result; '
                'this does not validate held-out config assignment'
            ),
            'external_evaluation_api_calls': 0,
        },
        'dataset': {
            'queries': len(qids),
            'winners': int(np.count_nonzero(delta > 0)),
            'winner_rate': float(np.mean(delta > 0)),
            'perfect_membership_gain_vs_D': float(np.maximum(delta, 0).mean()),
        },
        'models': results,
        'fixed_budget_models': fixed_budget_results,
        'best_model': best['model'],
        'best_membership_only_gain_vs_D': best['membership_only_all_in_gain_vs_D'],
        'preregistered_magnitude_pass': best['membership_only_all_in_gain_vs_D'] >= 0.02,
        'best_fixed_budget_model': best_fixed['model'],
        'best_fixed_budget_gain_vs_D': best_fixed['membership_only_all_in_gain_vs_D'],
        'fixed_budget_magnitude_pass': (
            best_fixed['membership_only_all_in_gain_vs_D'] >= 0.02
        ),
        'warning': (
            'The unconstrained surrogate degenerates to selecting nearly every non-Cat5 query '
            'because it grants each selected held-out query access to its own known B config. '
            'Use the fixed-budget ranking results to assess membership learnability.'
        ),
    }
    (OUT / 'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (OUT / 'predictions.jsonl').open('w') as handle:
        for index, qid in enumerate(qids):
            row = {
                'qid': qid, 'conversation_id': groups[index],
                'category': int(categories[index]), 'question': texts[index],
                'delta_BD': float(delta[index]), 'is_winner': bool(delta[index] > 0),
            }
            for model_name, selected in selections.items():
                row[f'{model_name}_selected'] = bool(selected[index])
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
