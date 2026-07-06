# Data Provenance and Redistribution Report

Generated: 2026-06-23T08:26:05.386877+00:00

Status: PASS

## Source Documents

| Source | Local source doc | License / use note |
| --- | --- | --- |
| GEDE | `work/external/gede/README.md` | README states CC BY-NC-SA 4.0 / Attribution-NonCommercial-ShareAlike. |
| HC3 | `work/external/hc3/README.md` | README states CC-BY-SA unless a stricter source dataset license applies. |

## Validation Summary

| Dataset | Raw rows | Deduplicated rows | Source path |
| --- | ---: | ---: | --- |
| GEDE clear | 6340 | 6337 | `work/data/processed/gede_clear_human_vs_generated.csv` |
| HC3 | 85431 | 79330 | `work/data/processed/hc3_all_flattened.csv` |
| GEDE+HC3 combined | 91771 | 85667 | `work/data/processed/gede_hc3_combined.csv` |

## Processed File Hashes

| Dataset file | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `work/data/processed/gede_clear_human_vs_generated.csv` | 6340 | 13516349 | `8eea911de48398a72f6971c4c5ec22afa6be5023babacf2fc48816250c69b4ee` |
| `work/data/processed/gede_mixed_contribution_holdout.csv` | 7279 | 14373643 | `11e1ccdb8d0207c9b7a8df7f6473b93d36e416beb23aa7f997c461741beb34d9` |
| `work/data/processed/hc3_all_flattened.csv` | 85431 | 84919752 | `2ddff829e991907facc0e9af33fc4d35194c9e2fdbcc78a81fe0a0a1ebd1ca2b` |
| `work/data/processed/gede_hc3_combined.csv` | 91771 | 83303760 | `5b98926c484fff0120541956a31056e9b72236d6f29774ee65edb32d6227fa0b` |

## Redistribution Policy

- Raw GEDE, HC3, and combined processed text CSV files are not included in the submission package.
- Evidence tables and figures are derived metrics only.
- HC3 raw data is not redistributed because source licenses vary across splits.
- GEDE is treated as non-commercial/share-alike data according to the local source README.
- The Colab package excludes the combined CSV; the user uploads it separately when running the notebook.

## Checks

16 checks passed; 0 failed.
