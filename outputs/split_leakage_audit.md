# Split Leakage Audit

This audit reconstructs saved splits from metadata and source CSV files,
then compares normalized SHA-256 text hashes across partitions.

- Runs checked: 10
- Partition comparisons: 33
- Maximum exact-text overlap count: 0
- Passed: True

| Setting | Left | Right | Left rows | Right rows | Overlap |
| --- | --- | --- | ---: | ---: | ---: |
| Within-GEDE | train | validation | 4118 | 951 | 0 |
| Within-GEDE | train | test | 4118 | 1268 | 0 |
| Within-GEDE | validation | test | 951 | 1268 | 0 |
| Within-GEDE seed 7 | train | validation | 4118 | 951 | 0 |
| Within-GEDE seed 7 | train | test | 4118 | 1268 | 0 |
| Within-GEDE seed 7 | validation | test | 951 | 1268 | 0 |
| Within-GEDE seed 13 | train | validation | 4118 | 951 | 0 |
| Within-GEDE seed 13 | train | test | 4118 | 1268 | 0 |
| Within-GEDE seed 13 | validation | test | 951 | 1268 | 0 |
| Within-GEDE seed 99 | train | validation | 4118 | 951 | 0 |
| Within-GEDE seed 99 | train | test | 4118 | 1268 | 0 |
| Within-GEDE seed 99 | validation | test | 951 | 1268 | 0 |
| Held-out BAWE | train | validation | 2791 | 493 | 0 |
| Held-out BAWE | train | test | 2791 | 3053 | 0 |
| Held-out BAWE | validation | test | 493 | 3053 | 0 |
| Held-out argument-annotated-essays | train | validation | 3075 | 543 | 0 |
| Held-out argument-annotated-essays | train | test | 3075 | 2719 | 0 |
| Held-out argument-annotated-essays | validation | test | 543 | 2719 | 0 |
| Held-out persuade | train | validation | 4906 | 866 | 0 |
| Held-out persuade | train | test | 4906 | 565 | 0 |
| Held-out persuade | validation | test | 866 | 565 | 0 |
| GEDE -> HC3 | train | validation | 5386 | 951 | 0 |
| GEDE -> HC3 | train | test | 5386 | 79330 | 0 |
| GEDE -> HC3 | validation | test | 951 | 79330 | 0 |
| HC3 -> GEDE | train | validation | 67430 | 11900 | 0 |
| HC3 -> GEDE | train | test | 67430 | 6337 | 0 |
| HC3 -> GEDE | validation | test | 11900 | 6337 | 0 |
| Mixed holdout | train | validation | 4118 | 951 | 0 |
| Mixed holdout | train | test | 4118 | 1268 | 0 |
| Mixed holdout | train | holdout | 4118 | 7279 | 0 |
| Mixed holdout | validation | test | 951 | 1268 | 0 |
| Mixed holdout | validation | holdout | 951 | 7279 | 0 |
| Mixed holdout | test | holdout | 1268 | 7279 | 0 |
