# Slice Risk Summary

This file is generated from saved error-slice tables. It highlights selected
failure modes for the current paper narrative without adding new or manual
metrics.

| Setting | Slice | Model | n | F1 | ROC-AUC | FPR | FNR | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out BAWE | overall domain: domain=BAWE | Word TF-IDF LR | 3053 | 0.9759 | 0.9964 | 0.2847 | 0.0015 | 125 | 4 |
| Held-out BAWE | highest length-bin FPR: length_bin=(291.0, 304.0] | Word TF-IDF LR | 767 | 0.9656 | 0.9945 | 0.3719 | 0.0015 | 45 | 1 |
| GEDE -> HC3 | highest domain FPR: domain=HC3_open_qa | Word TF-IDF LR | 4689 | 0.5648 | 0.2316 | 0.8753 | 0.4918 | 1025 | 1730 |
| GEDE -> HC3 | highest domain FNR: domain=HC3_medicine | Word TF-IDF LR | 2549 | 0.0921 | 0.5761 | 0.0843 | 0.9478 | 105 | 1235 |
| GEDE -> HC3 | highest length-bin FNR: length_bin=(195.0, 7904.0] | Word TF-IDF LR | 19753 | 0.1762 | 0.8831 | 0.0048 | 0.9028 | 51 | 8316 |
| HC3 -> GEDE | highest domain FPR: domain=GEDE_BAWE | Complement NB | 3053 | 0.8845 | 0.9472 | 0.0729 | 0.1974 | 32 | 516 |
| HC3 -> GEDE | highest domain FNR: domain=GEDE_persuade | Complement NB | 565 | 0.8674 | 0.9822 | 0.0133 | 0.2327 | 1 | 114 |
| HC3 -> GEDE | highest length-bin FNR: length_bin=(314.0, 498.0] | Complement NB | 1513 | 0.9045 | 0.9644 | 0.0629 | 0.1622 | 18 | 199 |

Interpretation:

- Held-out BAWE shows that false-positive risk persists inside the education-focused GEDE setting.
- GEDE -> HC3 shows severe missed-detection risk on several HC3 slices.
- HC3 -> GEDE performs better overall with Complement NB, but domain and length slices still expose errors.

Full source tables are under `outputs/paper_artifacts/tables/*_error_slices.csv`.
