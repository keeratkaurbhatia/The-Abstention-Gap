# Venue Targeting Matrix

Date checked: 2026-06-23

## User Constraints

- Student author, CSE-AI, entering third year.
- Faculty is in the loop, but must still approve final authorship.
- Preference: IEEE first, then Springer/Scopus.
- Highest realistic acceptance chance matters more than brand prestige.
- No paid compute. Treat conference registration fees as a post-acceptance/admin
  item for now, while avoiding predatory or pay-first publication paths.
- No fake metrics and no inflated novelty claims.
- Topic: AI-generated writing detection with calibration, abstention,
  cross-dataset robustness, and education-facing false-positive risk.

## Current Paper Fit

Best venue category:

**Applied AI / intelligent systems / trustworthy AI / AI in education.**

The paper is not a top-tier algorithm-novelty paper. Its strength is an
evaluation and risk-analysis package:

- GEDE and HC3 datasets;
- within-dataset, leave-one-domain-out, and cross-dataset transfer;
- calibration, abstention, confidence intervals, and error slices;
- mixed-contribution holdout;
- IEEE-style draft, claim verifier, submission audit, and Overleaf package.

## Verified / Partly Verified Options

| Venue option | Status | Fit | Acceptance strategy | Decision |
| --- | --- | --- | --- | --- |
| ICNDIA-2026, AIT Pune | News-confirmed only; public official CFP still not found in 2026-06-23 web search | Potentially strong if AI/NLP/intelligent-applications track exists | Good near-term IEEE possibility, but only after official CFP, indexing, and paper template are confirmed | **Do not lock yet** |
| COMSNETS 2027, Bengaluru | Official site verified | Weak-to-medium for main conference; possible for SysAI/workshop/poster/graduate forum | Use only if a workshop/track welcomes AI systems, trustworthy AI, or applied ML evaluation | Backup / workshop route |
| PReMI series, Springer | Springer proceedings history verified through PReMI 2025 and earlier volumes | Medium for pattern recognition / machine intelligence; not education-specific | Watch for next CFP, likely not immediate because PReMI is biennial and 2025 just occurred | Watchlist, not immediate |
| Generic Springer/Scopus applied-AI conference in India | Not selected yet | Could be good if CFP is broad and non-predatory | Verify official publisher/proceedings history before paying | Backup pool |

## Source Notes

### ICNDIA-2026

Current evidence:

- Times of India reports an IEEE international conference on "Nexus of
  Digitalisation, Intelligence and Applications" at Army Institute of
  Technology, Pune, scheduled for September 18-19, 2026.
- The report says the event is organised in association with IEEE and will
  include technical paper presentations.
- A fresh public web search on 2026-06-23 still did not surface a verifiable
  official CFP/submission page, IEEE conference listing, paper template, or
  proceedings statement. Treat this as a lead to ask faculty/AIT contacts about,
  not as a target venue yet.

Source:

https://timesofindia.indiatimes.com/city/pune/army-commander-unveils-brochure-of-ieees-global-meet-at-ait-in-sept-2026/articleshow/125369685.cms

Risk:

- I still have not verified the official CFP/submission page or IEEE conference
  record.
- Do not pay, submit, or format around this venue until the official CFP is
  obtained from AIT/IEEE and checked.

If official CFP confirms AI/ML/NLP/intelligent-applications tracks, this is the
best near-term IEEE candidate because the paper's applied risk-analysis story
fits broad "intelligence and applications" framing.

### COMSNETS 2027

Current evidence:

- Official COMSNETS site lists COMSNETS 2027 as January 5-9, 2027 in Bengaluru,
  India.
- The site has calls and workshop links, including SysAI, poster session, and
  graduate forum links.
- The accessible page text did not expose detailed workshop/track CFP content
  to verify fit for this education-facing detector paper.

Source:

https://www.comsnets.org/

Risk:

- COMSNETS is primarily communication systems and networks.
- The full-paper main conference is not a natural fit for an education/NLP
  detector paper.

Use:

- Keep as a backup only if a workshop, poster session, or graduate forum accepts
  AI systems, applied ML, or trustworthy AI evaluation.
- Do not make main COMSNETS the primary target unless the final paper is reframed
  around systems or deployment infrastructure.

### PReMI / Springer Watchlist

Current evidence:

- SpringerLink lists PReMI 2025 in Delhi, India, December 11-14, with 154
  papers across two volumes.
- SpringerLink also lists earlier PReMI proceedings, showing real publication
  history.
- SpringerLink confirms publication history, not a current open CFP.

Source:

https://link.springer.com/conference/premi

Risk:

- PReMI 2025 has already happened.
- No verified next CFP was found during this check.

Use:

- Keep the series on a Springer watchlist.
- If PReMI 2027 or a similar Springer LNCS/LNAI machine-intelligence venue opens,
  this paper can fit after the transformer baseline is added.

## Recommendation Right Now

Do **not** lock the venue today.

Best sequence:

1. Use the imported DistilBERT baseline and locked evidence package.
2. Ask faculty/AIT contacts for the official ICNDIA-2026 CFP/brochure.
3. If ICNDIA confirms relevant AI/ML/NLP/intelligent-applications tracks and
   a clear IEEE/publication path, target ICNDIA first.
4. If ICNDIA CFP is unavailable, unclear, or too vague, use the Overleaf
   package to target a verified Springer/Scopus applied-AI conference with
   clear proceedings history.
5. Keep COMSNETS 2027 only as a workshop/poster/graduate-forum backup.

## Acceptance-Oriented Framing

For IEEE / applied intelligent systems:

> Calibration-Aware Evaluation of AI-Generated Writing Detection Under Dataset
> Shift

For education / responsible AI:

> False-Positive Risk in AI-Generated Writing Detection for Educational Use

For Springer / machine intelligence:

> Abstention and Cross-Dataset Transfer in AI-Generated Text Detection

Avoid:

- "state-of-the-art detector";
- "AI cheating detector";
- "deployment-ready";
- "guaranteed detection";
- claims based on transformer metrics before Colab import.

## Venue Decision Checklist

Before selecting any venue, verify:

1. Official CFP URL, not only conference-listing pages.
2. Track fit: AI/ML, NLP, trustworthy AI, AI in education, or intelligent
   applications.
3. Proceedings publisher: IEEE Xplore or Springer volume, from official pages or
   past proceedings.
4. Indexing wording: avoid "Scopus guaranteed" marketing if publisher history
   is unclear.
5. Fees: registration/publication cost and refund policy.
   Treat this as a post-acceptance/admin item, but avoid venues that ask for
   payment before review or make publication/indexing unclear.
6. Page limit and template.
7. Similarity/plagiarism policy.
8. Faculty consent and final author order.

A send-ready due-diligence request and email draft are in
`outputs/venue_due_diligence_request.md`.

## Practical Timeline

| Day | Action |
| --- | --- |
| 0 | DistilBERT baseline imported; keep the evidence package locked. |
| 1 | Regenerate paper artifacts, claim checks, and package after any wording changes. |
| 1 | Request official ICNDIA-2026 CFP from AIT/faculty contacts. |
| 2 | If ICNDIA is valid, adapt IEEE draft to its template and page limit. |
| 3 | If ICNDIA is not valid, shortlist 3 verified Springer/Scopus alternatives. |
| 4-5 | Finalize paper text, references, author block, and ethics/data-use note. |
| 6 | Faculty approval. |
| 7 | PDF render, similarity check, and submission. |

## Bottom Line

The paper package is now strong enough to pursue a student-friendly applied
AI venue. For maximum acceptance chance, the best near-term path is:

**Imported DistilBERT evidence -> official ICNDIA CFP verification -> IEEE
submission if fit is clear -> Springer/Scopus backup if not.**
