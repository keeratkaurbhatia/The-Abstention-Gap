# Confounder Baseline Audit

This generated audit trains transparent non-lexical baselines on the same reconstructed splits used by the reported runs.
The goal is to test whether length and stylometric cues alone can explain the reported detector behavior.
These are diagnostic baselines, not proposed deployment models.

| Setting | Feature family | Model | n | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR | Brier | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEDE -> HC3 | lexical_primary | word_logreg | 79330 | 0.2183 | 0.5037 | 0.0097 | 0.5660 | 0.1530 | 0.8395 | 0.3179 | 0.2863 |
| GEDE -> HC3 | length_only | length_only | 79330 | 0.4009 | 0.4232 | -0.1717 | 0.2928 | 0.8206 | 0.3331 | 0.5198 | 0.4970 |
| GEDE -> HC3 | style_no_lexical | style_no_lexical | 79330 | 0.5180 | 0.6336 | 0.2605 | 0.7036 | 0.2809 | 0.4518 | 0.2583 | 0.2060 |
| HC3 -> GEDE | lexical_primary | nb | 6337 | 0.9241 | 0.9004 | 0.6524 | 0.9649 | 0.0679 | 0.1313 | 0.0879 | 0.0043 |
| HC3 -> GEDE | length_only | length_only | 6337 | 0.9256 | 0.6353 | 0.3557 | 0.6153 | 0.6911 | 0.0383 | 0.1595 | 0.2163 |
| HC3 -> GEDE | style_no_lexical | style_no_lexical | 6337 | 0.7223 | 0.6637 | 0.2309 | 0.7281 | 0.2629 | 0.4097 | 0.2629 | 0.1603 |
| Held-out BAWE | lexical_primary | word_logreg | 3053 | 0.9759 | 0.8569 | 0.8198 | 0.9964 | 0.2847 | 0.0015 | 0.0293 | 0.0161 |
| Held-out BAWE | length_only | length_only | 3053 | 0.9354 | 0.6053 | 0.3966 | 0.8579 | 0.7836 | 0.0057 | 0.0961 | 0.0758 |
| Held-out BAWE | style_no_lexical | style_no_lexical | 3053 | 0.9399 | 0.6283 | 0.4597 | 0.8783 | 0.7403 | 0.0031 | 0.0905 | 0.0812 |
| Within-GEDE | lexical_primary | word_logreg | 1268 | 0.9945 | 0.9740 | 0.9613 | 0.9996 | 0.0492 | 0.0028 | 0.0068 | 0.0086 |
| Within-GEDE | length_only | length_only | 1268 | 0.9472 | 0.7389 | 0.5758 | 0.8978 | 0.4973 | 0.0249 | 0.0732 | 0.0185 |
| Within-GEDE | style_no_lexical | style_no_lexical | 1268 | 0.9651 | 0.8373 | 0.7384 | 0.9683 | 0.3060 | 0.0194 | 0.0423 | 0.0119 |

Interpretation:

- Length/style baselines are weaker than the primary lexical baselines in the main GEDE settings, so the reported detector is not merely a length-only classifier.
- Non-lexical cues are still predictive in some shifted settings, which supports keeping the paper's claims cautious and evaluation-focused.
- The strongest non-lexical row by F1 is Within-GEDE / style_no_lexical: F1 0.9651, balanced accuracy 0.8373, MCC 0.7384, FPR 0.3060, FNR 0.0194.
- On held-out BAWE, the style-only baseline has F1 0.9399, balanced accuracy 0.6283, and FPR 0.7403; this is a warning that educational writing detectors can reflect superficial writing cues.
- In GEDE -> HC3 transfer, the length-only baseline has F1 0.4009, balanced accuracy 0.4232, and FNR 0.3331; this reinforces that cross-dataset transfer should not be summarized by one aggregate metric.
