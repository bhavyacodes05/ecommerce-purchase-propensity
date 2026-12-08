"""Offline audit of session-start conversion ranking on UCI dataset 468."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
UCI_URL = (
    'https://archive.ics.uci.edu/static/public/468/'
    'online+shoppers+purchasing+intention+dataset.zip'
)
CSV_NAME = 'online_shoppers_intention.csv'
CSV_SHA256 = 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'
MONTH = 'Month'
TARGET = 'Revenue'
FEATURES = ('OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend')
TRAIN_MONTHS = ('Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep')
VALID_MONTHS = ('Oct',)
TEST_MONTHS = ('Nov', 'Dec')
CAPACITY = 0.10
REQUIRED = (MONTH, TARGET, *FEATURES)


def download_csv(path: Path) -> None:
    """Download only the named member; never unpack unknown files into the workspace."""
    with urllib.request.urlopen(UCI_URL, timeout=40) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        raw = zf.read(CSV_NAME)
    if hashlib.sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError('Official download did not match the expected UCI CSV checksum.')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if frame.loc[:, list(REQUIRED)].isna().any().any():
        raise ValueError('Unexpected missing values in required fields.')
    target = frame[TARGET].astype(str).str.lower()
    if not target.isin(['true', 'false']).all():
        raise ValueError('Revenue must contain only True or False.')
    frame[TARGET] = target.eq('true').astype(int)
    for field in FEATURES:
        frame[field] = frame[field].astype(str)
    return frame


def split_months(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = (TRAIN_MONTHS, VALID_MONTHS, TEST_MONTHS)
    unexpected = set(frame[MONTH]) - {m for months in groups for m in months}
    if unexpected:
        raise ValueError(f'Unrecognized month groups: {sorted(unexpected)}')
    result = tuple(frame.loc[frame[MONTH].isin(months)].copy() for months in groups)
    if any(x.empty or x[TARGET].nunique() != 2 for x in result):
        raise ValueError('All splits need both Revenue classes.')
    return result


def matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(FEATURES)]


def candidate_models() -> dict[str, object]:
    return {
        'Logistic regression (C=0.1)': LogisticRegression(C=0.1, max_iter=2000),
        'Logistic regression (C=1)': LogisticRegression(C=1.0, max_iter=2000),
        'Random forest (depth=6)': RandomForestClassifier(
            n_estimators=180, max_depth=6, min_samples_leaf=20, random_state=73, n_jobs=1
        ),
        'Random forest (depth=10)': RandomForestClassifier(
            n_estimators=180, max_depth=10, min_samples_leaf=12, random_state=73, n_jobs=1
        ),
    }


def fitted_model(estimator: object, training: pd.DataFrame):
    preprocess = ColumnTransformer(
        [('categories', OneHotEncoder(handle_unknown='ignore'), list(FEATURES))],
        remainder='drop',
    )
    pipeline = make_pipeline(preprocess, estimator)
    return pipeline.fit(matrix(training), training[TARGET])


def ranking_order(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Provide a nonempty finite vector of scores.')
    # Use seeded tie-breaking in both policies for a like-for-like comparison.
    tie_order = np.random.default_rng(73).permutation(len(scores))
    return tie_order[np.argsort(-scores[tie_order], kind='stable')]


def top_capacity(scores, fraction: float = CAPACITY) -> np.ndarray:
    order = ranking_order(scores)
    if not 0 < fraction <= 1:
        raise ValueError('Capacity must be within (0, 1].')
    k = max(1, math.floor(len(order) * fraction))
    result = np.zeros(len(order), dtype=bool)
    result[order[:k]] = True
    return result


def proportional_review(scores, returning, budget: int) -> np.ndarray:
    """Allocate slots by session mix, then rank inside each visitor group."""
    order = ranking_order(scores)
    returning = np.asarray(returning, dtype=bool)
    if returning.shape != order.shape or not 0 <= budget <= len(order):
        raise ValueError('Groups must align with scores and budget must fit the batch.')
    # Round to nearest slot (half up); assign the rest to non-returning sessions.
    n = len(order)
    returning_count = int(returning.sum())
    returning_slots = (2 * budget * returning_count + n) // (2 * n)
    other_slots = budget - returning_slots
    result = np.zeros(n, dtype=bool)
    result[order[returning[order]][:returning_slots]] = True
    result[order[~returning[order]][:other_slots]] = True
    return result


def compare_review_policies(frame, scores, global_review):
    returning = frame['VisitorType'].eq('Returning_Visitor').to_numpy()
    labels = frame[TARGET].to_numpy(dtype=bool)
    proportional = proportional_review(scores, returning, int(global_review.sum()))
    rows = []
    for name, selected in [('global_rank', global_review), ('proportional_review', proportional)]:
        for cohort, mask in [('all', np.ones(len(frame), dtype=bool)),
                             ('returning', returning), ('other', ~returning)]:
            reviewed = int((selected & mask).sum())
            buyers = int((labels & mask).sum())
            matched = int((labels & selected & mask).sum())
            rows.append({
                'policy': name, 'cohort': cohort, 'sessions': int(mask.sum()),
                'buyers': buyers, 'reviewed': reviewed, 'buyers_reviewed': matched,
                'precision': matched / reviewed if reviewed else None,
                'buyer_recall': matched / buyers if buyers else None,
            })
    return pd.DataFrame(rows)


def report_metrics(y, scores, selected) -> dict:
    y, selected = np.asarray(y, dtype=int), np.asarray(selected, dtype=bool)
    tp = int(np.sum(y[selected]))
    positives = int(y.sum())
    base = positives / len(y)
    precision = tp / int(selected.sum())
    return {
        'sessions': len(y), 'buyers': positives, 'base_rate': base,
        'average_precision': float(average_precision_score(y, scores)),
        'roc_auc': float(roc_auc_score(y, scores)),
        'selected': int(selected.sum()), 'buyers_selected': tp,
        'precision_at_capacity': precision, 'recall_at_capacity': tp / positives,
        'precision_lift_vs_base_rate': precision / base,
    }


def cohort_audit(frame: pd.DataFrame, chosen: np.ndarray) -> pd.DataFrame:
    sessions = pd.DataFrame({
        'month': frame[MONTH].to_numpy(), 'visitor_type': frame['VisitorType'].to_numpy(),
        'weekend': frame['Weekend'].to_numpy(), 'bought': frame[TARGET].to_numpy(),
        'selected': chosen.astype(int),
    })
    with sqlite3.connect(':memory:') as conn:
        sessions.to_sql('holdout', conn, index=False)
        sql = (HERE / 'cohort_audit.sql').read_text(encoding='utf-8')
        return pd.read_sql_query(sql, conn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Optional path to a local UCI CSV')
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    path = args.data or (HERE / 'data' / CSV_NAME)
    if args.data is None and not path.exists():
        download_csv(path)
    frame = load_csv(path)
    train, validation, test = split_months(frame)
    candidates = {}
    for name, estimator in candidate_models().items():
        model = fitted_model(estimator, train)
        scores = model.predict_proba(matrix(validation))[:, 1]
        candidates[name] = float(average_precision_score(validation[TARGET], scores))

    winner = max(candidates, key=candidates.get)
    development = pd.concat([train, validation])
    fit = fitted_model(candidate_models()[winner], development)
    scores = fit.predict_proba(matrix(test))[:, 1]
    selected = top_capacity(scores)
    holdout = report_metrics(test[TARGET], scores, selected)
    # A constant-score baseline's AP is the test prevalence. Its top-k has no signal,
    # so use the expected random-selection yield instead of ordering identical scores.
    baseline = {
        'average_precision': holdout['base_rate'],
        'expected_random_buyers_at_capacity': holdout['selected'] * holdout['base_rate'],
    }
    cutoff = float(np.min(scores[selected]))
    report = {
        'dataset_doi': '10.24432/C5F88Q',
        'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'feature_allowlist': list(FEATURES), 'capacity_fraction': CAPACITY,
        'train_months': list(TRAIN_MONTHS), 'train_rows': len(train),
        'validation_months': list(VALID_MONTHS), 'validation_rows': len(validation),
        'test_months': list(TEST_MONTHS),
        'validation_average_precision': candidates,
        'selected_model': winner, 'holdout': holdout, 'constant_baseline': baseline,
        'score_ties_touching_capacity_boundary': int(np.sum(scores == cutoff)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    cohort_audit(test, selected).to_csv(args.out / 'cohort_audit.csv', index=False, float_format='%.6f')
    compare_review_policies(test, scores, selected).to_csv(
        args.out / 'review_policy.csv', index=False, float_format='%.6f',
    )
    print(f'{winner}: Nov/Dec AP {holdout["average_precision"]:.4f} '
          f'vs no-signal AP {baseline["average_precision"]:.4f}; '
          f'{holdout["selected"]} selected, {holdout["buyers_selected"]} buyers '
          f'({holdout["precision_at_capacity"]:.1%} precision, '
          f'{holdout["recall_at_capacity"]:.1%} recall).')
    print(f'Results saved in {args.out}')


if __name__ == '__main__':
    main()
