# Near-Duplicate Metric Sensitivity

This sensitivity check recomputes primary reported metrics after excluding
test rows that appear in near-duplicate pairs with Jaccard >= 0.95.
It uses saved prediction files; no models are rerun and no raw text is written.

| Setting | Variant | Excluded test rows | n | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | original | 0 | 1268 | 0.9945 | 0.9740 | 0.9613 | 0.9996 | 0.0492 | 0.0028 |
| Within-GEDE | exclude_jaccard_ge_0.95 | 1 | 1267 | 0.9945 | 0.9739 | 0.9612 | 0.9996 | 0.0495 | 0.0028 |
| Held-out BAWE | original | 0 | 3053 | 0.9759 | 0.8569 | 0.8198 | 0.9964 | 0.2847 | 0.0015 |
| Held-out BAWE | exclude_jaccard_ge_0.95 | 0 | 3053 | 0.9759 | 0.8569 | 0.8198 | 0.9964 | 0.2847 | 0.0015 |
| GEDE -> HC3 | original | 0 | 79330 | 0.2183 | 0.5037 | 0.0097 | 0.5660 | 0.1530 | 0.8395 |
| GEDE -> HC3 | exclude_jaccard_ge_0.95 | 0 | 79330 | 0.2183 | 0.5037 | 0.0097 | 0.5660 | 0.1530 | 0.8395 |
| HC3 -> GEDE | original | 0 | 6337 | 0.9241 | 0.9004 | 0.6524 | 0.9649 | 0.0679 | 0.1313 |
| HC3 -> GEDE | exclude_jaccard_ge_0.95 | 0 | 6337 | 0.9241 | 0.9004 | 0.6524 | 0.9649 | 0.0679 | 0.1313 |

Interpretation:

- Affected test-row counts: Within-GEDE: 1, Held-out BAWE: 0, GEDE -> HC3: 0, HC3 -> GEDE: 0.
- The main held-out BAWE and cross-dataset test results have no high-similarity affected test rows under this audit.
- Any within-GEDE sensitivity difference should be treated as a bounded limitation of the within-benchmark sanity check, not hidden.
