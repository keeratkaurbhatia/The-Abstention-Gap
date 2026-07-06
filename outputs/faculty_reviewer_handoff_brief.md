# Faculty and Reviewer Handoff Brief

Date: 2026-06-23

## Paper Position

Working title:

**When Should AI-Generated Text Detectors Abstain? A Calibration- and Shift-Aware Study of Educational Writing Detection**

The defensible contribution is not a new detector. The paper is an empirical
risk-analysis study for education-facing AI-generated writing detection. It
shows that high aggregate detector scores can coexist with false-positive risk,
base-rate sensitivity, calibration problems, dataset shift, and ambiguous
mixed-contribution writing.

## Evidence That Is Already Real

- GEDE and HC3 public datasets are prepared locally with row-count and hash
  provenance.
- Classical baselines, calibration, abstention, cross-dataset transfer, error
  slices, bootstrap intervals, leakage audits, negative controls, confounder
  baselines, lexical-shift analysis, base-rate sensitivity, and the imported
  DistilBERT Colab baseline are generated or imported through scripts.
- The current local quality gate passes, and reported claims are checked
  against generated tables.
- The release package excludes raw dataset CSVs and raw text prediction files.

Latest checks after the literature-review update:

- claim verification passed;
- manuscript preflight passed;
- submission package audit passed;
- release package audit passed.

## Literature Context

The related work now positions the paper against recent work on:

- AI-generated text detection methods such as DetectGPT, Ghostbuster,
  watermarking, MAGE, and RAID;
- educational/integrity evaluations of commercial and public AI detectors;
- detector unreliability under paraphrasing, obfuscation, domain shift, and
  adversarial settings;
- fairness concerns, including false positives for non-native English writers;
- academic-integrity guidance that discourages treating detector output as
  standalone proof of misconduct.

This framing supports the paper as a risk-aware empirical evaluation, not as a
new detector-architecture paper.

## Claims To Keep

- Aggregate F1 is insufficient for education-facing detector evaluation.
- False-positive rate, false-negative rate, calibration, abstention coverage,
  base-rate sensitivity, and dataset shift should be reported together.
- Detector outputs should be treated, at most, as screening signals that require
  human review and student due process.
- Mixed human-LLM writing should not be forced into simple misconduct labels.

## Claims To Avoid

- Do not claim a state-of-the-art detector.
- Do not claim deployment readiness.
- Do not claim proof of misconduct.
- Do not manually edit transformer metrics; report only values imported from the
  real Colab output zip and checked by the local verifier.
- Do not imply the datasets represent Indian institutional submissions.

## Pending Items Before Submission

1. Replace author, affiliation, and email placeholders.
2. Get written approval for author order and exact submitted version.
3. Verify the official venue CFP, track fit, proceedings path, page limit, and
   template.
4. Render the final PDF in Overleaf/TeX Live and run the similarity/format
   check required by the target venue.
5. If the selected venue has a strict page limit, shorten tables or move some
   evidence to supplementary material.

## Faculty Ask

Please review whether the topic and claims are acceptable for submission under
your name. If yes, confirm:

- author order;
- affiliation spelling;
- corresponding author;
- whether the official venue CFP is valid;
- whether the paper should target the IEEE lead first or a Springer/Scopus
  backup.

## Student Next Action

Use the imported DistilBERT results and do not edit them manually. Before
submission, rerun the full quality gate with:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py
```
