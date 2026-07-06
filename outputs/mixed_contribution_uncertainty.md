# Mixed-Contribution Uncertainty

This generated summary adds percentile bootstrap intervals to the mixed-contribution holdout scores.
The mixed rows are ambiguous contribution levels, not ordinary binary ground truth.

- Run directory: `work/results/20260622T100315Z_gede_mixed_holdout_scores`
- Model: `word_logreg`
- Bootstrap samples: 2000
- Seed: 42

| Contribution level | n | Mean AI prob. | 95% CI | Predicted AI share | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Improved-Human | 1832 | 0.4184 | [0.4032, 0.4347] | 0.4012 | [0.3772, 0.4225] |
| Rewrite-Human | 1832 | 0.8374 | [0.8258, 0.8482] | 0.8810 | [0.8652, 0.8957] |
| Humanize | 1783 | 0.6867 | [0.6711, 0.7018] | 0.7190 | [0.6977, 0.7392] |
| Rewrite-LLM | 1832 | 0.9935 | [0.9903, 0.9964] | 0.9956 | [0.9924, 0.9984] |

Interpretation:

- The intervals are tight because each contribution level has about 1.8k scored rows.
- Rewrite-LLM remains near-saturated, while Improved-Human is much closer to the decision boundary.
- These intervals quantify score uncertainty only; they do not turn mixed-contribution rows into misconduct labels.
