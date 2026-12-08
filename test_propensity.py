import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from propensity import (
    FEATURES, cohort_audit, fitted_model, load_csv, matrix,
    report_metrics, split_months, top_capacity,
)


def example():
    rows = []
    for month in ('Feb', 'Sep', 'Oct', 'Nov', 'Dec'):
        for bought in (0, 1):
            rows.append({
                **{k: str(int(bought)) for k in FEATURES},
                'Month': month, 'Revenue': bought, 'PageValues': 999.0,
                'ProductRelated_Duration': 840.0,
            })
    return pd.DataFrame(rows)


class PropensityTests(unittest.TestCase):
    def test_no_finished_session_or_label_fields_can_enter_model(self):
        self.assertEqual(tuple(matrix(example()).columns), FEATURES)
        self.assertFalse({'Revenue', 'PageValues', 'ProductRelated_Duration', 'Month'}
                         .intersection(matrix(example()).columns))

    def test_month_holdout_excludes_future_partition_from_fit(self):
        train, val, test = split_months(example())
        self.assertEqual(set(train.Month), {'Feb', 'Sep'})
        self.assertEqual(set(val.Month), {'Oct'})
        self.assertEqual(set(test.Month), {'Nov', 'Dec'})
        self.assertEqual(len(train) + len(val) + len(test), len(example()))

    def test_capacity_is_bounded_and_ties_reproducible(self):
        scores = [0.1, 0.9, 0.5, 0.5, 0.3]
        chosen = top_capacity(scores, 0.41)
        np.testing.assert_array_equal(chosen, top_capacity(scores, 0.41))
        self.assertEqual(chosen.sum(), 2)
        self.assertTrue(chosen[1])
        self.assertEqual(sum(chosen[2:4]), 1)

    def test_validation_rejects_invalid_targets(self):
        frame = example()
        frame['Revenue'] = 'invalid'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.csv'
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'True or False'):
                load_csv(path)

    def test_unseen_categorical_levels_are_accepted(self):
        train, _, test = split_months(example())
        model = fitted_model(LogisticRegression(), train)
        test.loc[:, 'Region'] = 'unseen'
        scores = model.predict_proba(matrix(test))[:, 1]
        self.assertTrue(np.isfinite(scores).all())

    def test_holdout_metric_and_sql_audit_preserve_counts(self):
        y = np.array([0, 1, 1, 0])
        scores = np.array([.4, .9, .7, .1])
        chosen = top_capacity(scores, .25)
        summary = report_metrics(y, scores, chosen)
        self.assertEqual(summary['precision_at_capacity'], 1)
        self.assertEqual(summary['recall_at_capacity'], .5)
        _, _, test = split_months(example())
        chosen = np.array([False, True, False, False])
        sql = cohort_audit(test, chosen)
        totals = sql[sql.dimension.eq('Month')]
        self.assertEqual(sum(totals.sessions), len(test))
        self.assertEqual(sum(totals.true_positives), 1)
        self.assertTrue(pd.isna(totals.loc[totals.segment.eq('Dec'), 'precision']).all())


if __name__ == '__main__':
    unittest.main()
