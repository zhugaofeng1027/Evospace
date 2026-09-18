#!/usr/bin/env python3
"""All-data transductive charter router for the self-evolution setting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer
from scripts.offline_membership_router_benchmark import retrieval_features


EXP = ROOT / 'exp'
OUT = EXP / 'evolvemem_full_data_charter_router'
EMBED = ROOT / 'model/embedding'
SEED = 20260901


def load(path: Path) -> dict[str, dict]:
    return {str(row['qid']): row for row in map(json.loads, path.open())}


def select_and_score(
    name: str, prediction: np.ndarray, delta: np.ndarray, eligible: np.ndarray, budget: int,
) -> tuple[dict, np.ndarray]:
    indices = np.flatnonzero(eligible)
    chosen = indices[np.argsort(prediction[indices])[::-1][:budget]]
    selected = np.zeros(len(delta), dtype=bool)
    selected[chosen] = True
    winners = (delta > 0) & eligible
    tp = int(np.count_nonzero(selected & winners))
    fp = int(np.count_nonzero(selected & ~winners))
    fn = int(np.count_nonzero(~selected & winners))
    return {
        'model': name,
        'selected': int(selected.sum()),
        'true_positive': tp,
        'false_positive': fp,
        'false_negative': fn,
        'precision': tp / (tp + fp),
        'recall': tp / (tp + fn),
        'all_in_gain_vs_D': float(delta[selected].sum() / len(delta)),
        'selected_mean_delta': float(delta[selected].mean()),
    }, selected


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    b = load(EXP / 'evolvemem_three_arm_fresh_reeval/B/query_results.jsonl')
    d = load(EXP / 'evolvemem_arm_d_fresh_reeval/D/query_results.jsonl')
    qids = sorted(b)
    texts = [str(b[q]['question']) for q in qids]
    categories = np.array([int(b[q]['category']) for q in qids])
    delta = np.array([float(b[q]['f1']) - float(d[q]['f1']) for q in qids])
    eligible = categories != 5
    winner = (delta > 0) & eligible
    budget = int(np.count_nonzero(winner))

    structured = np.asarray([retrieval_features(d[q]) for q in qids], dtype=float)
    structured = StandardScaler().fit_transform(structured)
    embedder = SentenceTransformer(str(EMBED), device='cpu')
    embeddings = np.asarray(embedder.encode(
        texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True,
    ), dtype=np.float32)
    category_one_hot = np.eye(5)[categories - 1]
    dense_features = np.column_stack([embeddings, structured, category_one_hot])

    models = []
    selections = {}

    tree = DecisionTreeRegressor(
        max_depth=10, min_samples_leaf=5, random_state=SEED,
    ).fit(dense_features, delta)
    result, selected = select_and_score(
        'interpretable_tree_depth10', tree.predict(dense_features), delta, eligible, budget,
    )
    models.append(result)
    selections[result['model']] = selected
    (OUT / 'decision_tree_rules.txt').write_text(export_text(tree, max_depth=10))

    extra = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=0.7,
        n_jobs=-1, random_state=SEED,
    ).fit(dense_features, delta)
    result, selected = select_and_score(
        'embedding_retrieval_charter', extra.predict(dense_features), delta, eligible, budget,
    )
    models.append(result)
    selections[result['model']] = selected

    vectorizer = FeatureUnion([
        ('word', TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_features=30_000,
            sublinear_tf=True, strip_accents='unicode',
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb', lowercase=True, ngram_range=(3, 5), min_df=2,
            max_features=30_000, sublinear_tf=True,
        )),
    ])
    text_features = vectorizer.fit_transform(texts)
    text_input = sparse.hstack([
        text_features, sparse.csr_matrix(structured), sparse.csr_matrix(category_one_hot),
    ], format='csr')
    text_model = Ridge(alpha=0.1).fit(text_input, delta)
    result, selected = select_and_score(
        'text_charter', text_model.predict(text_input), delta, eligible, budget,
    )
    models.append(result)
    selections[result['model']] = selected

    word_vectorizer = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 3), min_df=3, max_features=40_000,
        sublinear_tf=True, strip_accents='unicode',
    )
    word_x = word_vectorizer.fit_transform(texts)
    word_model = Ridge(alpha=0.1).fit(word_x, delta)
    terms = np.asarray(word_vectorizer.get_feature_names_out())
    order = np.argsort(word_model.coef_)
    positive_terms = [
        {'term': str(terms[index]), 'weight': float(word_model.coef_[index])}
        for index in order[-100:][::-1]
    ]
    negative_terms = [
        {'term': str(terms[index]), 'weight': float(word_model.coef_[index])}
        for index in order[:100]
    ]
    (OUT / 'charter_terms.json').write_text(json.dumps({
        'positive': positive_terms, 'negative': negative_terms,
    }, ensure_ascii=False, indent=2))

    d_mean = float(np.mean([float(d[q]['f1']) for q in qids]))
    non_cat5_oracle_gain = float(delta[winner].sum() / len(delta))
    analysis = {
        'setting': 'all-data transductive self-evolution',
        'qid_feature_used': False,
        'training_queries': len(qids),
        'evaluation_queries': len(qids),
        'non_cat5_winners': budget,
        'arm_D_mean_f1': d_mean,
        'non_cat5_perfect_membership_gain_vs_D': non_cat5_oracle_gain,
        'non_cat5_perfect_membership_score': d_mean + non_cat5_oracle_gain,
        'models': models,
    }
    for row in models:
        row['implied_score_from_D'] = d_mean + row['all_in_gain_vs_D']
        row['oracle_gain_recovery'] = row['all_in_gain_vs_D'] / non_cat5_oracle_gain
    (OUT / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2))

    with (OUT / 'assignments.jsonl').open('w') as handle:
        for index, qid in enumerate(qids):
            row = {
                'qid': qid,
                'conversation_id': b[qid]['trajectory']['input']['sample_id'],
                'category': int(categories[index]),
                'question': texts[index],
                'delta_BD': float(delta[index]),
                'is_non_cat5_winner': bool(winner[index]),
                'b_config_id': b[qid]['config_id'],
            }
            for name, selected in selections.items():
                row[f'{name}_selected'] = bool(selected[index])
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    charter = [
        '# All-Data Self-Evolution Charter', '',
        '## Scope', '',
        'This charter is transductive: it is learned from and applied to the same full LoCoMo evaluation set. '
        'It must not be presented as held-out generalization. Query identifiers are not model features, but '
        'benchmark-specific names, places, events, and response effects are allowed.', '',
        '## Routing Policy', '',
        '1. Cat5 always uses Arm D and is excluded from exception routing.',
        '2. Rank non-Cat5 queries by the learned charter score.',
        f'3. Route the top {budget} queries to their evolved B configuration; use Arm D for all others.',
        '4. The text charter combines benchmark-specific word/phrase evidence, question form, category, and '
        '   retrieval diagnostics. The stronger charter additionally uses local question embeddings.', '',
        '## Semantic Profile', '',
        '- Highest prior: Cat1/Cat2 direct fact and temporal questions; Cat3/Cat4 remain eligible but lower prior.',
        '- Positive patterns frequently involve a specific person-action-event relation, dates or sequence, '
        '  outdoor/activity/travel details, recommendations, and exact named objects.',
        '- The charter is benchmark-specific: character names and recurring event phrases are legitimate memory.',
        '- Cat5 is a stable exception handled by the global Cat5 MCQ policy rather than query routing.', '',
        '## Caveat', '',
        'The score measures how much of the already observed B-vs-D response structure can be compressed without '
        'a qid feature. It does not estimate performance on unseen conversations or a new benchmark.',
    ]
    (OUT / 'CHARTER.md').write_text('\n'.join(charter) + '\n')


if __name__ == '__main__':
    main()
