# Project Status

The experiment and analysis artifact set is complete. The quality gate passed
on 2026-06-23, including leakage checks and artifact generation. Publication
drafts and submission planning are maintained separately from this repository.

## Study

**When Should AI-Generated Text Detectors Abstain? A Calibration- and
Shift-Aware Study of Educational Writing Detection**

This empirical study evaluates classical text classifiers and an imported
DistilBERT baseline on GEDE and HC3 evidence. It covers calibration,
false-positive risk, abstention, held-out domains, cross-dataset transfer, and
mixed-contribution writing.

## Main Finding

High aggregate performance can hide education-relevant false-positive risk
under domain shift. Abstention can reduce that risk, but only by lowering
coverage. Cross-dataset transfer is uneven, and mixed human/AI contributions
do not fit a simple authorship decision. These results support cautious risk
analysis; they do not establish detector scores as proof of authorship or as a
basis for automatic accusations.

## Evidence Snapshot

- GEDE clear: 6,337 deduplicated rows; HC3: 79,330; combined: 85,667.
- Held-out BAWE word-logistic-regression F1 is 0.9759 while its false-positive
  rate is 0.2847.
- On held-out BAWE, a 0.99 confidence threshold gives 0.6695 coverage and a
  0.0000 false-positive rate in the saved run.
- GEDE-to-HC3 transfer is weak for the word-logistic-regression baseline
  (F1 0.2183). HC3-to-GEDE transfer is stronger for Complement Naive Bayes
  (F1 0.9241), with a 0.0679 false-positive rate.
- The DistilBERT results use sampled/capped Colab runs for HC3 settings; they
  are not full-corpus replacements.

Consult the generated [paper artifact summary](paper_artifacts/paper_artifacts_summary.md)
for detailed tables, figures, and source runs. The [experiment integrity
report](experiment_integrity_report.md) and [data provenance
report](data_provenance_report.md) record validation boundaries and dataset
handling.
