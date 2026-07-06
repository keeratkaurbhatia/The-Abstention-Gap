# Near-Duplicate Split Audit

This audit complements exact-text split leakage checks by comparing hashed
normalized word-shingle sets across reconstructed partitions. It reports
counts and identifiers only; no raw essay text is written.

- Comparisons checked: 15
- Maximum Jaccard similarity: 1.0000
- Pairs with Jaccard >= 0.95: 10
- Test-partition pairs with Jaccard >= 0.95: 1
- Fail threshold: 0.9500
- Strict threshold clear: False

| Setting | Left | Right | Left rows | Right rows | Max Jaccard | >=0.80 | >=0.90 | >=0.95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | train | validation | 4118 | 951 | 0.0000 | 0 | 0 | 0 |
| Within-GEDE | train | test | 4118 | 1268 | 0.9606 | 1 | 1 | 1 |
| Within-GEDE | validation | test | 951 | 1268 | 0.0000 | 0 | 0 | 0 |
| Held-out BAWE | train | validation | 2791 | 493 | 0.0000 | 0 | 0 | 0 |
| Held-out BAWE | train | test | 2791 | 3053 | 0.0000 | 0 | 0 | 0 |
| Held-out BAWE | validation | test | 493 | 3053 | 0.0000 | 0 | 0 | 0 |
| GEDE -> HC3 | train | validation | 5386 | 951 | 0.9606 | 1 | 1 | 1 |
| GEDE -> HC3 | train | test | 5386 | 79330 | 0.0000 | 0 | 0 | 0 |
| GEDE -> HC3 | validation | test | 951 | 79330 | 0.0000 | 0 | 0 | 0 |
| HC3 -> GEDE | train | validation | 67430 | 11900 | 1.0000 | 9 | 8 | 8 |
| HC3 -> GEDE | train | test | 67430 | 6337 | 0.0000 | 0 | 0 | 0 |
| HC3 -> GEDE | validation | test | 11900 | 6337 | 0.0000 | 0 | 0 | 0 |
| Mixed holdout | train | holdout | 4118 | 7279 | 0.7134 | 0 | 0 | 0 |
| Mixed holdout | validation | holdout | 951 | 7279 | 0.6122 | 0 | 0 | 0 |
| Mixed holdout | test | holdout | 1268 | 7279 | 0.6694 | 0 | 0 | 0 |

Top high-similarity pairs are written to the companion CSV without raw text.

| Setting | Left | Right | Jaccard | Left domain | Right domain |
| --- | --- | --- | ---: | --- | --- |
| HC3 -> GEDE | train | validation | 1.0000 | HC3_reddit_eli5 | HC3_reddit_eli5 |
| HC3 -> GEDE | train | validation | 1.0000 | HC3_reddit_eli5 | HC3_reddit_eli5 |
| HC3 -> GEDE | train | validation | 1.0000 | HC3_reddit_eli5 | HC3_reddit_eli5 |
| HC3 -> GEDE | train | validation | 1.0000 | HC3_reddit_eli5 | HC3_reddit_eli5 |
| HC3 -> GEDE | train | validation | 1.0000 | HC3_open_qa | HC3_open_qa |
| GEDE -> HC3 | train | validation | 0.9606 | GEDE_argument-annotated-essays | GEDE_argument-annotated-essays |
| Within-GEDE | train | test | 0.9606 | argument-annotated-essays | argument-annotated-essays |

Interpretation:

- This is a high-similarity audit, not a semantic paraphrase detector.
- High-similarity pairs above the threshold should be interpreted alongside the affected partition; train-validation pairs affect calibration, while train-test pairs affect reported test metrics.
- If future datasets introduce many pairs above the threshold, the paper should report that limitation or remove the affected items before claiming split independence.
