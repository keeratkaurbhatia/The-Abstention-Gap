# Authorship and Submission Checklist

Date: 2026-06-23

Use this before adding names, selecting a final venue, or paying any conference
fee after acceptance.

## Authorship

- Get explicit faculty approval before listing their name.
- Share the final PDF, not only the idea or abstract.
- Confirm author order in writing.
- Confirm affiliation spelling and email IDs.
- Confirm who will be the corresponding author.
- Do not list a person who has not approved the exact submitted version.

Minimum safe message to faculty:

```text
Sir/Ma'am, I have prepared the final draft for submission to [venue name].
May I include your name as an author in the attached version? Please also confirm
the author order, affiliation, and corresponding-author details before I submit.
```

## Fee and Venue Safety

- Do not pay anything before peer review or acceptance.
- Treat registration fees as a post-acceptance/admin item, but record the
  expected fee route before final commitment to a venue.
- Prefer official IEEE, Springer, or university-hosted pages over conference
  listing websites.
- Check whether the fee is registration-only or publication plus registration.
- Avoid venues that advertise "Scopus guaranteed" without clear publisher
  proceedings history.
- Save a PDF or screenshot of the official CFP, fee page, paper template, and
  submission deadline.

## Paper Integrity

- Report only metrics produced by the scripts or imported from the real Colab
  output zip.
- Do not manually type transformer numbers into the manuscript.
- Keep the claim verifier passing before submission.
- Describe the work as "lightweight reproducible baselines plus an imported
  DistilBERT neural baseline"; do not imply a broad transformer benchmark.
- Do not describe the detector as deployment-ready or as proof of misconduct.

## Final Pre-Submission Gate

Run:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py
```

If the real Colab zip is available:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py \
  --distilbert-zip distilbert_outputs.zip \
  --force-import
```

Then check:

- `outputs/quality_gate_run_report.json` says `passed: true`.
- `outputs/submission_package_audit.json` has no failures.
- Remaining warnings are only author placeholders or missing local `pdflatex`.
- The final PDF has correct author names, affiliations, page limit, and figures.
