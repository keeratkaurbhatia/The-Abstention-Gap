# DistilBERT Colab Results

This generated summary is parsed from the real Colab `distilbert_outputs.zip`.
The importer validated the uploaded dataset against the local manifest before writing these results.

- Dataset SHA-256: `5b98926c484fff0120541956a31056e9b72236d6f29774ee65edb32d6227fa0b`
- Rows after empty-text filtering: 91771
- Model: `distilbert-base-uncased`
- Max token length: 256
- Epochs: 2
- The cross-dataset transformer runs use capped/sampled Colab splits, so they are neural-baseline evidence rather than exact replacements for full-corpus classical transfer.

| Setting | Train | Val | Test | F1 | ROC-AUC | FPR | FNR | Train sec. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | 3952 | 848 | 1200 | 0.9923 | 0.9979 | 0.0925 | 0.0000 | 53.81 |
| HC3-sample -> GEDE | 17000 | 3000 | 6000 | 0.8300 | 0.9021 | 0.1119 | 0.2772 | 228.11 |
| GEDE -> HC3-sample | 3952 | 848 | 20000 | 0.7347 | 0.8923 | 0.1399 | 0.2425 | 53.49 |

Interpretation:

- Within-GEDE DistilBERT is strong, but still has measured FPR 0.0925; the lightweight baseline remains a useful reproducible reference.
- GEDE -> HC3-sample improves substantially over the full-corpus classical GEDE -> HC3 failure, with F1 0.7347 and FNR 0.2425, but this is a sampled transformer run rather than the exact full HC3 test.
- HC3-sample -> GEDE reaches F1 0.8300 with FPR 0.1119 and FNR 0.2772, so the transformer baseline does not remove the need to report both error directions.
