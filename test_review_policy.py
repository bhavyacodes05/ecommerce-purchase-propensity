import unittest

import numpy as np
import pandas as pd

from propensity import compare_review_policies, proportional_review, top_capacity


class ReviewPolicyTests(unittest.TestCase):
    def test_keeps_same_budget_and_ranks_within_group(self):
        scores = [.99, .80, .70, .60, .50, .45]
        groups = [False, False, True, True, True, True]
        review = proportional_review(scores, groups, 3)
        np.testing.assert_array_equal(review, [True, False, True, True, False, False])
        self.assertEqual(review.sum(), 3)

    def test_handles_single_group_and_zero_slots(self):
        np.testing.assert_array_equal(proportional_review([.1, .9], [True, True], 1), [False, True])
        np.testing.assert_array_equal(proportional_review([.1, .9], [True, False], 0), [False, False])

    def test_comparison_reports_review_yield_and_unserved_buyers(self):
        frame = pd.DataFrame({'VisitorType': ['New_Visitor', 'New_Visitor',
                                             'Returning_Visitor', 'Returning_Visitor'],
                              'Revenue': [1, 0, 1, 0]})
        scores = [.99, .80, .50, .30]
        report = compare_review_policies(frame, scores, top_capacity(scores, .5))
        pooled, quota = report[report.cohort.eq('all')].itertuples(index=False)
        self.assertEqual((pooled.reviewed, quota.reviewed), (2, 2))
        self.assertEqual((pooled.buyers_reviewed, quota.buyers_reviewed), (1, 2))
