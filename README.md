# Resume Screener — DSPy + GEPA

An AI resume screening and rating system built with **DSPy** and optimized with **GEPA** (Generalized Expectation with Prompt Adaptation). Given a job role and a resume, the system rates the candidate 1–5 and explains its reasoning. GEPA automatically improves the rating prompt using company-specific feedback, without manual prompt engineering.

---

## What is GEPA?

**GEPA** is DSPy's newest optimizer. Unlike MIPROv2 (which uses Bayesian search over instruction candidates), GEPA uses a *reflection LM* to read the metric's feedback on wrong predictions and propose targeted instruction edits. This makes it particularly effective when you can provide structured, actionable feedback per failure case.

The key idea: instead of just knowing a rating was wrong, GEPA's reflection LM is told *why* it was wrong (e.g., "InnovateTech requires Python — Java-only developers cannot meet this requirement") and uses that to rewrite the prompt.

---

## Pipeline

```
Resume Text + Company/Role
           │
           ▼
   ┌───────────────────┐
   │  ResumeRaterModule│  ← ChainOfThought(ResumeRating signature)
   │                   │
   │  Inputs:          │
   │  · company_and_role│
   │  · resume_text    │
   │                   │
   │  Outputs:         │
   │  · reasoning      │  step-by-step analysis
   │  · rating         │  integer 1–5
   └───────────────────┘
           │
           ▼
    GEPA Optimizer
    · reflection_lm reads metric feedback
    · proposes instruction edits
    · compiles → compiled/{company}.json
```

There is also a `ResumeScreenerModule` for binary HIRE / NO_HIRE decisions.

---

## Company Configurations

Three fictional companies, each with distinct hiring criteria hidden from the LM (only used in the metric to provide GEPA feedback):

| Company | Role | Key Requirements |
|---------|------|-----------------|
| **InnovateTech** | Software Engineer | Python + cloud (AWS/GCP/Azure) |
| **DataFirst** | Data Scientist | SQL proficiency + production ML |
| **GrowthCo** | Product Manager | B2B experience + enterprise stakeholder management |

---

## Project Structure

```
resume-screener/
├── src/
│   ├── screener.py       # ResumeScreenerModule — binary HIRE/NO_HIRE
│   ├── rater.py          # ResumeRaterModule — 1-5 rating
│   ├── metric.py         # rating_metric with per-scenario ASI feedback for GEPA
│   └── data.py           # dataset loading, company configs, scenario ratings
├── data/
│   ├── UpdatedResumeDataSet.csv   # 20 synthetic resumes across 10 scenarios
│   ├── innovatech_se.json         # company job spec
│   ├── datafirst_ds.json
│   └── growthco_pm.json
├── compiled/             # GEPA-optimized programs (one JSON per company)
├── results/              # Before/after scores and comparison tables
├── gepa_logs/            # GEPA optimization logs per company
├── run_experiment.py     # Full before → optimize → after pipeline
├── optimize.py           # Standalone GEPA optimization
├── infer.py              # Rate a single resume with the optimized program
├── create_data.py        # Dataset creation utilities
├── download_data.py      # Kaggle dataset downloader
└── requirements.txt
```

---

## Setup

### 1. Get a free Groq API key

Sign up at [console.groq.com](https://console.groq.com) — no credit card required.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your API key

```bash
cp .env.example .env
# then edit .env and add your key
```

Or export directly:

```bash
export GROQ_API_KEY=gsk_your_key_here
```

---

## Running the Experiment

```bash
# Run full before → GEPA optimize → after comparison for all companies
python3 run_experiment.py

# Single company only
python3 run_experiment.py --company innovatech_se
python3 run_experiment.py --company datafirst_ds
python3 run_experiment.py --company growthco_pm
```

This will:
1. Rate all resumes **before** optimization (baseline)
2. Run **GEPA** with the rating metric + per-scenario feedback
3. Rate all resumes **after** optimization
4. Save results to `results/<company>_scores.csv` and `results/<company>_table.txt`
5. Append a summary line to `results/summary.txt`

### Rate a single resume

```bash
# From a file
python3 infer.py --role innovatech_se --resume path/to/resume.txt

# From a string
python3 infer.py --role datafirst_ds --text "Jane, 4 years Python, built ML pipelines..."

# Interactive paste
python3 infer.py --role growthco_pm
```

### Standalone optimization only

```bash
python3 optimize.py --company innovatech_se
python3 optimize.py --company all
```

---

## How GEPA Works Here

The metric function does more than return a score — it also returns **Actionable Side Information (ASI)**: a string explaining *why* a rating was wrong, specific to that scenario and company.

```python
# Example ASI for a Java dev rated for InnovateTech SE:
"InnovateTech requires Python — Java-only developers cannot meet this requirement.
 InnovateTech also requires cloud experience (AWS/GCP/Azure).
 This candidate has neither Python nor cloud experience.
 Both are hard requirements: without them, the rating must be 2 or lower."
```

GEPA's reflection LM reads this feedback and proposes edits to the rater's instruction. The task LM never sees the ASI — it only sees the improved prompt.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error between predicted and manual ratings (lower = better) |
| **Per-scenario delta** | Whether each resume improved, stayed the same, or regressed |

The manual ratings are derived from each company's hidden hiring rules and serve as ground truth.

---

## Results (sample)

```
InnovateTech — Software Engineer   MAE before=1.45  after=0.55  improvement=+62.1%
DataFirst — Data Scientist         MAE before=1.00  after=0.90  improvement=+10.0%
```

Results vary by run due to LLM non-determinism. See `results/summary.txt` for the full run history.

---

## Rate Limit Tips

Groq's free tier: ~30 req/min (8B models) / ~14 req/min (70B).

```bash
# run_experiment.py sleeps 3s between resume ratings automatically.
# If you hit 429s during GEPA, reduce num_threads in run_experiment.py (already set to 1).
```
