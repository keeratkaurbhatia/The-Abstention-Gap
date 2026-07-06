# Lexical Shift Audit

This generated audit measures lexical and class-prior shift using the reconstructed reported train/test splits.
It writes aggregate metrics only; no raw text is included.

| Setting | Train rows | Test rows | Train gen. share | Test gen. share | Test OOV token rate | Test OOV type share | JS divergence | Train mean words | Test mean words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | 4118 | 1268 | 0.8560 | 0.8557 | 0.0068 | 0.1414 | 0.0237 | 303.71 | 303.09 |
| Held-out BAWE | 2791 | 3053 | 0.8556 | 0.8562 | 0.0671 | 0.5493 | 0.1649 | 300.52 | 307.38 |
| GEDE -> HC3 | 5386 | 79330 | 0.8559 | 0.3308 | 0.0506 | 0.7580 | 0.2145 | 303.84 | 138.97 |
| HC3 -> GEDE | 67430 | 6337 | 0.3308 | 0.8559 | 0.0100 | 0.2265 | 0.2137 | 138.77 | 303.80 |

Interpretation:

- Within-GEDE random splitting gives the lowest lexical shift, as expected.
- Cross-dataset transfer has the largest train/test lexical and prior differences, which supports treating transfer results as dataset-shift evidence.
- The strongest unigram distribution shift is GEDE -> HC3 with JS divergence 0.2145 and test OOV token rate 0.0506.
