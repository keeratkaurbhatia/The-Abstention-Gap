# The Abstention Gap

### A detector can be right most of the time and still get the thing that matters wrong.

Picture a teacher reviewing 100 human-written essays from a writing domain the
detector did not train on. In this project’s held-out BAWE evaluation, a
word-based model would flag about **29 of those 100 essays** as AI-written.
Its F1 score was still **0.976**.

That is the gap this project studies: a strong-looking score can sit beside a
serious risk for the people on the receiving end of a mistake.

![High F1 can hide a high false-positive rate under domain shift](outputs/paper_artifacts/figures/domain_shift_f1_fpr.png)

## Maybe the detector should pause

Instead of forcing a yes-or-no answer every time, a detector can abstain when
it is unsure. That sounds simple, but every cautious system has a tradeoff:
fewer decisions can mean fewer false alarms, while more cases are left
unclassified.

On that same BAWE test set, a strict confidence cutoff brought the measured
false-positive rate down to zero. The detector still made a decision on about
67 out of every 100 examples. Those are results from one saved evaluation, not
a promise about future writing.

![Abstaining can lower false positives while reducing coverage](outputs/paper_artifacts/figures/bawe_abstention_tradeoff.png)

Confidence itself deserves a check. Think of it like a weather forecast: if a
model says “80% likely AI” many times, roughly 80% of those cases should be AI
for that confidence to mean what it says. The reliability plot below shows the
held-out BAWE model often gave higher AI probabilities than the observed AI
share in those confidence bins.

![Calibration on held-out BAWE writing](outputs/paper_artifacts/figures/reliability_bawe_shift_word_logreg.png)

## One more test: change the dataset

A model may learn patterns that work in one collection of writing and falter
in another. So the project tests both directions: train on GEDE and evaluate
on HC3, then train on HC3 and evaluate on GEDE. Performance changes sharply
with the direction of transfer.

![Model performance changes across dataset directions](outputs/paper_artifacts/figures/cross_dataset_transfer_f1_fpr.png)

And writing is not always simply “human” or “AI.” Some examples have been
edited, rewritten, or humanized with different levels of AI involvement. The
project scores those mixed-contribution examples as a gray area instead of
pretending they have a clean binary answer.

![Detector scores across mixed-contribution levels](outputs/paper_artifacts/figures/mixed_contribution_ai_probability.png)

## The research question

**When should an AI-writing detector make a call, and when should it abstain?**

To explore that, the project compares a set of text classifiers across GEDE
and HC3. It looks beyond one headline score and asks:

- How often does a model incorrectly flag human writing?
- Do its confidence scores mean what they appear to mean?
- How much risk can abstention reduce, and how much coverage does it cost?
- What changes when the writing domain or dataset changes?
- How do scores behave on mixed human and AI contributions?

These experiments are research evidence about the included datasets and saved
runs. They do not show that a detector can establish who wrote a student’s
work.

## From writing to evidence

Here is the experiment in one pass. The validation split helps tune confidence;
the test split is where the reported results are measured.

```mermaid
flowchart LR
    A[GEDE and HC3 writing] --> B[Prepare, validate, deduplicate]
    B --> C[Train / validation / test splits]
    C --> D[Train text classifiers]
    D --> E[Calibrate confidence on validation data]
    E --> F[Evaluate on test data]
    F --> G[Metrics and error slices]
    F --> H[Abstention and coverage curves]
    G --> I[Result tables and figures]
    H --> I
```

The code mirrors that path. `run_experiment.py` coordinates the library,
stores each run, and the summary scripts turn saved results into the figures
and tables shown above.

```mermaid
flowchart TD
    subgraph CORE["Core library: src/aigendetect"]
        A[data.py<br/>validation, deduplication, splits]
        B[features.py and models.py<br/>TF-IDF and writing-style features]
        C[calibration.py<br/>sigmoid / isotonic]
        D[metrics.py<br/>classification and abstention]
        A --> B --> C --> D
    end
    E[scripts/run_experiment.py] --> A
    E --> B
    E --> C
    E --> D
    D --> F[work/results/<br/>metadata, metrics, predictions]
    F --> G[summary and audit scripts]
    G --> H[outputs/paper_artifacts/<br/>tables and figures]
```

### Models in the comparison

- Word TF-IDF logistic regression
- Character TF-IDF logistic regression
- A hybrid TF-IDF and stylometric model
- Complement Naive Bayes
- An imported DistilBERT baseline

The HC3 DistilBERT Colab runs are sampled or capped. They are not full-corpus
transformer results.

### What the measurements mean

| Measure | Plain-language meaning |
| --- | --- |
| F1 | A balance between catching AI examples and avoiding incorrect AI labels |
| False-positive rate | How often human examples are incorrectly flagged |
| Calibration | Whether confidence matches how often predictions are correct |
| Coverage | How many examples receive a decision when abstention is allowed |
| Domain shift | How model behavior changes on a different kind of writing |

## Take it for a spin

The repository includes code and derived results. It does not include the raw
GEDE/HC3 datasets or the full experiment runs. Obtain the datasets under their
applicable terms, prepare local files under `work/`, and run the experiments
before rebuilding the complete reports. The checked-in smoke-test CSV is only
for code checks; it is not research evidence.

Set up Python dependencies:

```bash
python -m venv .venv
# Activate .venv using the command for your shell, then:
python -m pip install -r requirements.txt
```

For a single run, provide a CSV with `text` and `label` columns. Add a `domain`
column when you want to run domain-shift experiments.

```bash
python scripts/run_experiment.py \
  --name my_run \
  --data work/data/processed/my_dataset.csv \
  --text-col text \
  --label-col label \
  --domain-col domain \
  --models word_logreg char_logreg hybrid_logreg nb \
  --outdir work/results
```

Each run writes metadata, metrics, abstention curves, and prediction files to
a timestamped directory under `work/results/`. Once the expected experiment
runs are present, regenerate the research summaries and audits with:

```bash
python scripts/run_quality_gate.py
```

The gate does not download datasets or fill in missing experiment results. It
writes its local run report to `outputs/quality_gate_run_report.json`.

## Explore the project

- [Detailed results, tables, and figures](outputs/paper_artifacts/paper_artifacts_summary.md)
- [Data provenance and redistribution notes](outputs/data_provenance_report.md)
- [Experiment integrity report](outputs/experiment_integrity_report.md)
- [Research questions and evidence policy](docs/research_plan.md)

## License

The original project code, README, and research documentation are licensed
under the [MIT License](LICENSE). Some files under `outputs/` are derived from
third-party datasets; the MIT license does not override those datasets’ terms.
See the [data provenance notes](outputs/data_provenance_report.md) before
redistributing derived artifacts. Third-party dependencies keep their own
licenses.

| Folder | Contents |
| --- | --- |
| `src/aigendetect/` | Data handling, features, models, calibration, and metrics |
| `scripts/` | Dataset preparation, experiments, summaries, and audits |
| `configs/` | Example local configuration |
| `docs/` | Research plan and evidence policy |
| `outputs/` | Derived results, figures, tables, and reports |
| `work/` | Local datasets and runs; mostly git-ignored |
