# Submission Readiness Plan

Date: 2026-06-23

## Topic Decision

Working title:

**When Should AI-Generated Text Detectors Abstain? A Calibration- and Shift-Aware Study of Educational Writing Detection**

Recommendation: **Proceed, but frame it carefully.**

This should not be pitched as a new universal AI-text detector. The stronger
paper is an empirical risk-analysis paper: detectors can look excellent inside
one benchmark, but false-positive risk, calibration, abstention, and
cross-dataset transfer expose failures that matter in education.

## Criteria Rating

| Criterion | Rating | Reason |
| --- | ---: | --- |
| Feasibility on normal laptop | 9/10 | Lightweight baselines, validation, figures, and CIs already run locally. |
| Need for paid resources | 9/10 | No dataset payment is required and the transformer baseline has been completed on free Colab. Registration is normally a post-acceptance/admin issue, so it should not block the current experiment build. |
| Research quality | 8.5/10 | Uses GEDE, HC3, deduplication, calibration, abstention, CIs, error slices, mixed-contribution holdout, cross-dataset transfer, and an imported DistilBERT baseline. |
| Novelty without over-risk | 8/10 | Not a brand-new model, but the education-facing abstention/shift/base-rate framing plus verified neural baseline is stronger than a common detector paper. |
| Acceptance chance in India | 8.5/10 for student-friendly applied venues | Current package is credible for student-friendly Scopus/Springer/IEEE venues because it now includes a real DistilBERT baseline. |
| Ethical defensibility | 8/10 | Paper avoids deployment claims and treats mixed human-LLM writing as ambiguous rather than forcing binary labels. |
| Faculty-name risk | 6/10 until consent is explicit | Faculty must at least approve the final manuscript and authorship. Adding a name without approval is not safe. |

## Go / No-Go

**Go for paper drafting now.**

**Conditional before final submission:** finish venue-specific formatting,
author approval, final PDF rendering, and official CFP verification.

## Implementation Plan

1. Freeze the current evidence pack.
   - Use `outputs/evidence_manifest.json` to record hashes and row counts.
   - Use `outputs/paper_artifacts/` for paper tables and figures.

2. Keep the imported transformer baseline auditable.
   - Use only values in `outputs/distilbert_colab_summary.md` and generated
     DistilBERT CSV tables.
   - Do not manually edit transformer metrics in the manuscript.

3. Write the manuscript around these claims.
   - Main claim: aggregate F1/ROC-AUC is insufficient for education-facing AI-text detection.
   - Evidence: within-GEDE performance, held-out BAWE false positives, abstention tradeoff, GEDE-HC3 transfer failure, mixed-contribution scoring.
   - Avoid: "we propose a state-of-the-art detector" or "ready for deployment".

4. Choose venue after official CFP verification.
   - Prioritize credible IEEE India-hosted AI/NLP/trustworthy-AI conferences or workshops with a clear official CFP and publication path.
   - Use student-friendly Springer/Scopus or university conferences as backup where empirical applied studies are acceptable and costs are transparent.
   - Treat registration fees after acceptance as an admin/funding item, while avoiding pay-first or unclear publication venues.

5. Finalize paper integrity.
   - Add verified citations only.
   - Add dataset/license notes.
   - Add faculty approval before listing them as author.
   - Add reproducibility appendix with commands and manifest.

## Timeline

| Day | Work |
| --- | --- |
| 0 | Current local evidence pack is ready; artifact generator, claim verifier, evidence manifest, and first IEEE-style draft are in place. |
| 1 | DistilBERT Colab baseline imported; lock the final result tables, figure captions, and exact claims. |
| 2 | Verify official CFP, page limit, template, and proceedings path. |
| 3-4 | Draft IEEE/Springer manuscript: abstract, intro, related work, method, experiments. |
| 5 | Write discussion, limitations, ethics, reproducibility, and conclusion. |
| 6 | Faculty review and authorship approval. |
| 7 | Format to target venue template and fix references. |
| 8 | Internal quality pass: grammar, plagiarism/similarity check, table consistency, figure readability. |
| 9 | Submit or prepare backup venue package. |

## Current Blocking Items

The main experiment-level blocker is resolved because the DistilBERT Colab
baseline has been imported and validated. The remaining submission-level
blockers are official venue CFP verification, faculty approval for authorship,
and final PDF rendering.
