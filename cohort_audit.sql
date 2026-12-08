-- Each dimension partitions the same holdout; do not sum across dimensions.
WITH cohorts AS (
  SELECT 'Month' AS dimension, month AS segment, bought, selected FROM holdout
  UNION ALL
  SELECT 'Visitor type', visitor_type, bought, selected FROM holdout
  UNION ALL
  SELECT 'Weekend', weekend, bought, selected FROM holdout
)
SELECT dimension, segment,
       COUNT(*) AS sessions,
       SUM(bought) AS buyers,
       SUM(selected) AS selected,
       SUM(bought * selected) AS true_positives,
       1.0 * SUM(bought) / COUNT(*) AS base_rate,
       1.0 * SUM(selected) / COUNT(*) AS selection_rate,
       1.0 * SUM(bought * selected) / NULLIF(SUM(selected), 0) AS precision,
       1.0 * SUM(bought * selected) / NULLIF(SUM(bought), 0) AS recall
FROM cohorts
GROUP BY dimension, segment
ORDER BY dimension, segment;
