# Research Plan

## Working Title

When Should AI-Generated Text Detectors Abstain? A Calibration-Aware Study in
Educational Writing

## Paper Type

Experimental empirical paper, not a review paper.

## Central Claim

In educational settings, AI-generated text detectors should be evaluated not
only for classification performance, but also for calibration quality,
false-positive behavior, abstention tradeoffs, and robustness under domain
shift.

## Research Questions

1. How do lightweight text classifiers perform on existing human-vs-AI writing
   datasets?
2. Are model confidence scores reliable enough for education-facing use?
3. How much can abstention reduce false positives at acceptable coverage?
4. How much does performance drop under domain shift?
5. Can classical models remain competitive with transformer baselines for this
   task?

## Minimum Research-Worthy Experiment Set

Required before writing a result section:

- At least one education/student-writing dataset.
- At least one additional domain or dataset for robustness testing.
- Classical baselines: word TF-IDF logistic regression, char TF-IDF logistic
  regression, hybrid TF-IDF + stylometric logistic regression.
- Metrics: F1, precision, recall, ROC-AUC, false-positive rate, Brier score,
  expected calibration error.
- Abstention curve using calibrated confidence.
- Duplicate/leakage report saved with each run.
- Reproducible scripts and saved outputs.

Added after the minimum became stable:

- DistilBERT baseline in Colab, imported only after dataset and row-count
  validation.
- Cross-dataset train/test split.
- Reliability diagrams and error slices by domain/length.

## Evidence Policy

No metric enters the paper unless it is produced by `scripts/run_experiment.py`
or a later documented experiment script and saved under `work/results/`.

Smoke tests and toy data are allowed only to verify code execution. They must
not be reported as research results.

## User Loop

The user is needed for:

- confirming the topic before full experiment execution;
- downloading datasets if automated access is blocked;
- running a Colab notebook if transformer training is needed;
- obtaining faculty consent/sign-off for title and final manuscript;
- providing target conference template and submission constraints.

## Stop or Pivot Gates

- If education-focused datasets cannot be accessed quickly, use HC3/RAID subsets
  and reframe around educational risk rather than student-only data.
- If results are uninteresting with plain accuracy/F1, prioritize calibration,
  false-positive control, abstention, and domain shift.
- If transformer runs are slow, keep the paper classical-model centered and use
  the transformer only as optional comparison.
- If no credible IEEE/Springer/Scopus venue fits the final scope, pause before
  writing and retarget.
