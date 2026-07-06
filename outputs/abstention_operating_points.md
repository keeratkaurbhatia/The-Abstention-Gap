# Abstention Operating Points

This file is generated from saved abstention curves. For each setting and
target false-positive rate, it selects the highest-coverage operating point
whose measured false-positive rate is at or below the target.

| Setting | Model | Target FPR | Cutoff | Coverage | FPR | FNR | F1 | Covered n | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out BAWE | Word TF-IDF LR | 0.10 | 0.9000 | 0.8935 | 0.0881 | 0.0000 | 0.9973 | 2728 | 14 | 0 |
| Held-out BAWE | Word TF-IDF LR | 0.05 | 0.9700 | 0.8094 | 0.0411 | 0.0000 | 0.9994 | 2471 | 3 | 0 |
| Held-out BAWE | Word TF-IDF LR | 0.01 | 0.9900 | 0.6695 | 0.0000 | 0.0000 | 1.0000 | 2044 | 0 | 0 |
| GEDE -> HC3 | Word TF-IDF LR | 0.10 | 0.8000 | 0.8062 | 0.0918 | 0.9093 | 0.1413 | 63957 | 3975 | 18784 |
| GEDE -> HC3 | Word TF-IDF LR | 0.05 | 0.9500 | 0.6032 | 0.0342 | 0.9632 | 0.0662 | 47849 | 1129 | 14302 |
| GEDE -> HC3 | Word TF-IDF LR | 0.01 | 0.9900 | 0.4148 | 0.0042 | 0.9865 | 0.0263 | 32907 | 100 | 8996 |
| HC3 -> GEDE | Complement NB | 0.10 | 0.5000 | 1.0000 | 0.0679 | 0.1313 | 0.9241 | 6337 | 62 | 712 |
| HC3 -> GEDE | Complement NB | 0.05 | 0.6500 | 0.8873 | 0.0428 | 0.0914 | 0.9484 | 5623 | 36 | 437 |
| HC3 -> GEDE | Complement NB | 0.01 | 0.9500 | 0.4673 | 0.0062 | 0.0185 | 0.9900 | 2961 | 3 | 46 |

Interpretation:

- These are not recommended deployment thresholds; they expose the coverage-risk tradeoff.
- On GEDE -> HC3, low false-positive operating points still retain very high false-negative rates.
- Use the full `abstention.csv` files when a target venue asks for more threshold detail.
