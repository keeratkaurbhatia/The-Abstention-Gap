# Initial Research Idea Note for Faculty

## Broad Research Domain

The broad research domain is **Trustworthy AI / AI in Education / Natural
Language Processing**, with a focus on **AI-generated text detection in
educational writing**.

This area studies whether tools that detect AI-written text are reliable enough
for academic-integrity settings, especially when student writing style, domain,
language background, or AI-assistance level changes.

## Brief Background from Recent Papers

Recent work shows that AI-generated text detection is not just a normal binary
classification problem. It has direct consequences in education because a false
positive can wrongly place suspicion on a student.

Recent papers suggest the following issues:

1. **Commercial and public AI detectors are not consistently reliable.**
   Studies evaluating detector tools report inconsistent performance on human
   and AI-written text, especially when newer models or paraphrased text are
   involved.

2. **High accuracy claims can hide harmful error types.**
   A detector may show high overall accuracy or F1 score, but still produce
   false positives on human-written academic text. In education, false
   positives are more serious than in many ordinary classification tasks.

3. **Detector performance changes under dataset and domain shift.**
   A model trained on one kind of writing may not work equally well on another
   kind of writing. For example, student essays, question-answer text, and
   domain-specific academic writing may have different linguistic patterns.

4. **AI detectors can be biased against some writers.**
   Prior work reports that non-native English writers may be misclassified as
   AI-generated more often. This creates fairness concerns in university
   settings.

5. **Paraphrasing and simple editing can reduce detector reliability.**
   Recent work shows that AI-generated text can often evade detection after
   paraphrasing, prompt changes, translation, or other simple modifications.

6. **Mixed human-AI writing is difficult to classify.**
   Many real student submissions may not be purely human or purely AI-generated.
   They may involve grammar correction, rewriting, idea generation, or partial
   AI assistance. Treating all such cases as simple misconduct labels is
   ethically and technically weak.

## Potential Research Problems in This Area

Based on the recent literature, some possible research problems are:

1. **How reliable are AI-text detectors under educational domain shift?**
   For example, if a detector works well on one essay dataset, does it still
   work on a different educational writing domain?

2. **Can high F1/accuracy hide false-positive risk in student writing?**
   This is important because false positives can lead to unfair academic
   suspicion.

3. **When should an AI-text detector abstain instead of making a prediction?**
   A detector may be safer if it refuses to classify uncertain cases, but this
   creates a coverage-risk tradeoff.

4. **How do base rates affect the usefulness of AI detector flags?**
   If only a small percentage of submissions are actually AI-generated, even a
   detector with moderate error rates may produce many false accusations.

5. **How should mixed human-AI writing be evaluated?**
   Instead of forcing mixed writing into human/AI labels, it may be better to
   study detector scores across contribution levels.

6. **Do simple and reproducible models reveal similar risks as transformer
   models?**
   Comparing lightweight baselines with a neural baseline can show whether the
   risk is specific to one model type or part of the broader evaluation problem.

## Proposed Research Idea

The proposed idea is to conduct a **risk-aware empirical evaluation of
AI-generated text detectors for educational writing**.

Instead of proposing a new detector, the study evaluates existing lightweight
machine-learning baselines and a transformer baseline under realistic
evaluation conditions:

- within-dataset testing;
- held-out educational domain testing;
- cross-dataset transfer;
- false-positive and false-negative analysis;
- calibration analysis;
- abstention/coverage tradeoff;
- base-rate sensitivity;
- leakage and near-duplicate checks;
- mixed human-AI contribution analysis.

## Core Research Question

**Can AI-generated text detectors that appear highly accurate still create
unacceptable false-positive risk when used on educational writing under domain
shift?**

## Expected Contribution

The expected contribution is not a new model architecture. The contribution is
an evaluation framework and empirical evidence showing that:

- aggregate metrics such as accuracy or F1 are not enough for education-facing
  AI detector evaluation;
- false-positive rate, calibration, abstention, base-rate sensitivity, and
  dataset shift should be reported together;
- detector outputs should not be treated as standalone proof of academic
  misconduct;
- mixed human-AI writing requires more careful handling than binary labels.

## Initial Observation from Our Experiments

In our current experiments, a lightweight detector performs extremely well on a
normal within-dataset split, but under held-out educational-domain evaluation,
the false-positive rate increases substantially while F1 remains high. This
suggests that strong aggregate scores can hide education-relevant risk.

The current work also includes a DistilBERT baseline, leakage checks,
near-duplicate checks, negative controls, base-rate analysis, and
mixed-contribution scoring.

## Why This May Be Suitable for a Conference Paper

This topic is timely because universities are actively discussing AI use,
academic integrity, and detector-based monitoring. A careful empirical study
that avoids overclaiming and focuses on student-facing risk can be useful for
AI, NLP, educational technology, and trustworthy AI venues.

The paper should be framed as:

**an empirical risk-analysis study of AI-generated text detection in education**

and not as:

**a new state-of-the-art AI detector**.

## Representative Recent Papers

- Gehring and Paaßen, *Assessing LLM Text Detection in Educational Contexts:
  Does Human Contribution Affect Detection?*, 2025.
- Liang et al., *GPT Detectors Are Biased Against Non-Native English Writers*,
  Patterns, 2023.
- Weber-Wulff et al., *Testing of Detection Tools for AI-Generated Text*,
  International Journal for Educational Integrity, 2023.
- Elkhatat et al., *Evaluating the Efficacy of AI Content Detection Tools in
  Differentiating Between Human and AI-Generated Text*, International Journal
  for Educational Integrity, 2023.
- Perkins et al., *Simple Techniques to Bypass GenAI Text Detectors:
  Implications for Inclusive Education*, International Journal of Educational
  Technology in Higher Education, 2024.
- Sadasivan et al., *Can AI-Generated Text be Reliably Detected?*, 2023.
- Dugan et al., *RAID: A Shared Benchmark for Robust Evaluation of
  Machine-Generated Text Detectors*, 2024.
- Li et al., *MAGE: Machine-Generated Text Detection in the Wild*, 2023.

