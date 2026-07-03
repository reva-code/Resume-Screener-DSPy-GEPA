"""
Full before → optimize → after → compare experiment.

Usage:
    python3 run_experiment.py                               # all 3 companies
    python3 run_experiment.py --company innovatech_se       # one company only

Results saved to:
    results/<company>_scores.csv   raw numbers per resume (manual / before / after)
    results/<company>_table.txt    human-readable comparison table
    results/summary.txt            MAE improvement across all companies
"""
import os
import csv
import time
import argparse
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import dspy

from src.data import (
    load_dataset, build_resumes, to_dspy_examples,
    COMPANY_CONFIGS, SCENARIO_RATINGS,
)
from src.rater import ResumeRaterModule
from src.metric import rating_metric, _parse_rating

load_dotenv()

RESULTS_DIR = Path("results")


def rate_all(rater: ResumeRaterModule, resumes: list[dict], company: str) -> list[int]:
    """Run the rater on every resume. Returns predicted ratings (-1 on failure).
    Sleeps 3 s between calls to stay within Groq's free-tier 30 RPM limit."""
    config = COMPANY_CONFIGS[company]
    results = []
    for i, r in enumerate(resumes):
        if i > 0:
            time.sleep(3)
        try:
            pred = rater(
                company_and_role=config["company_and_role"],
                resume_text=r["resume_text"],
            )
            val = _parse_rating(pred.rating)
            results.append(val if val is not None else -1)
        except Exception as e:
            print(f"    Warning: resume {i+1} failed — {e}")
            results.append(-1)
    return results


def compute_mae(manual: list[int], predicted: list[int]) -> float:
    pairs = [(m, p) for m, p in zip(manual, predicted) if p != -1]
    if not pairs:
        return float("inf")
    return sum(abs(m - p) for m, p in pairs) / len(pairs)


def build_table(resumes: list[dict], company: str, before: list[int], after: list[int]) -> str:
    config = COMPANY_CONFIGS[company]
    manual = [SCENARIO_RATINGS[r["scenario"]][company] for r in resumes]
    mae_before = compute_mae(manual, before)
    mae_after  = compute_mae(manual, after)
    improvement = ((mae_before - mae_after) / mae_before * 100) if mae_before > 0 else 0.0

    lines = []
    lines.append("=" * 70)
    lines.append(f"  Company/Role : {config['display_name']}")
    lines.append(f"  Run          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)
    lines.append(f"  {'#':<3} {'Scenario':<24} {'Manual':>6} {'Before':>6} {'After':>6}  {'':>8}")
    lines.append("  " + "-" * 64)

    for i, (r, m, b, a) in enumerate(zip(resumes, manual, before, after), 1):
        b_str = str(b) if b != -1 else "?"
        a_str = str(a) if a != -1 else "?"
        before_err = abs(b - m) if b != -1 else None
        after_err  = abs(a - m) if a != -1 else None

        if before_err is not None and after_err is not None:
            if after_err < before_err:
                flag = "✓ better"
            elif after_err == before_err:
                flag = "= same"
            else:
                flag = "✗ worse"
        else:
            flag = ""

        lines.append(f"  {i:<3} {r['category']:<24} {m:>6} {b_str:>6} {a_str:>6}  {flag}")

    lines.append("  " + "-" * 64)
    lines.append(f"  {'Mean Absolute Error':<32} {mae_before:>6.2f} {mae_after:>6.2f}")
    lines.append(f"  Improvement: {improvement:+.1f}%")
    lines.append("=" * 70)
    return "\n".join(lines)


def save_results(resumes: list[dict], company: str, before: list[int], after: list[int]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    manual = [SCENARIO_RATINGS[r["scenario"]][company] for r in resumes]

    csv_path = RESULTS_DIR / f"{company}_scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["#", "scenario", "manual", "before", "after",
                         "before_error", "after_error", "improved"])
        for i, (r, m, b, a) in enumerate(zip(resumes, manual, before, after), 1):
            b_err = abs(b - m) if b != -1 else ""
            a_err = abs(a - m) if a != -1 else ""
            improved = ""
            if b_err != "" and a_err != "":
                improved = "yes" if a_err < b_err else ("same" if a_err == b_err else "no")
            writer.writerow([i, r["category"], m,
                             b if b != -1 else "",
                             a if a != -1 else "",
                             b_err, a_err, improved])
    print(f"  Saved scores → {csv_path}")

    txt_path = RESULTS_DIR / f"{company}_table.txt"
    txt_path.write_text(build_table(resumes, company, before, after))
    print(f"  Saved table  → {txt_path}")


def append_summary(company: str, resumes: list[dict], before: list[int], after: list[int]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    config = COMPANY_CONFIGS[company]
    manual = [SCENARIO_RATINGS[r["scenario"]][company] for r in resumes]
    mae_before  = compute_mae(manual, before)
    mae_after   = compute_mae(manual, after)
    improvement = ((mae_before - mae_after) / mae_before * 100) if mae_before > 0 else 0.0

    summary_path = RESULTS_DIR / "summary.txt"
    with open(summary_path, "a") as f:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(
            f"{ts}  {config['display_name']:<30}"
            f"  MAE before={mae_before:.2f}"
            f"  after={mae_after:.2f}"
            f"  improvement={improvement:+.1f}%\n"
        )
    print(f"  Appended to  → {summary_path}")


def run_company(company: str, resumes: list[dict], api_key: str) -> None:
    config = COMPANY_CONFIGS[company]
    print(f"\n{'#'*70}")
    print(f"  Processing: {config['display_name']}")
    print(f"{'#'*70}")

    task_lm       = dspy.LM("groq/llama-3.1-8b-instant",     api_key=api_key)
    reflection_lm = dspy.LM("groq/llama-3.3-70b-versatile", api_key=api_key)
    dspy.configure(lm=task_lm)

    trainset, valset = to_dspy_examples(resumes, company)
    print(f"  Examples → train: {len(trainset)}, val: {len(valset)}")

    # ── 1. Rate BEFORE ────────────────────────────────────────────────────────
    print("\n  [1/3] Rating resumes BEFORE optimization...")
    student = ResumeRaterModule()
    before_ratings = rate_all(student, resumes, company)

    # ── 2. GEPA optimization ──────────────────────────────────────────────────
    print("  [2/3] Running GEPA optimization...")
    import shutil
    log_dir = f"gepa_logs/{company}"
    shutil.rmtree(log_dir, ignore_errors=True)

    optimizer = dspy.GEPA(
        metric=rating_metric,
        reflection_lm=reflection_lm,
        auto="light",
        num_threads=1,   # serial to avoid Groq rate limits
        track_stats=True,
        log_dir=log_dir,
    )
    compiled = optimizer.compile(student, trainset=trainset, valset=trainset)

    Path("compiled").mkdir(exist_ok=True)
    compiled.save(f"compiled/{company}.json")
    print(f"  Compiled program saved → compiled/{company}.json")

    if hasattr(compiled, "detailed_results") and compiled.detailed_results is not None:
        dr = compiled.detailed_results
        scores = dr.val_aggregate_scores or []
        if scores:
            print(f"  Candidates tried: {len(scores)}")
            for i, s in enumerate(scores):
                marker = " ← best" if i == dr.best_idx else ""
                print(f"    Candidate {i}: val_score={s:.3f}{marker}")
            print(f"  Best val score: {max(scores):.3f} (baseline before opt: varies)")

    # ── 3. Rate AFTER ─────────────────────────────────────────────────────────
    print("  [3/3] Rating resumes AFTER optimization...")
    dspy.configure(lm=task_lm)
    after_ratings = rate_all(compiled, resumes, company)

    # ── 4. Print + save ───────────────────────────────────────────────────────
    print("\n" + build_table(resumes, company, before_ratings, after_ratings))
    save_results(resumes, company, before_ratings, after_ratings)
    append_summary(company, resumes, before_ratings, after_ratings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume rater: before vs after GEPA")
    parser.add_argument(
        "--company",
        choices=list(COMPANY_CONFIGS.keys()),
        default=None,
        help="Single company to run (default: all three)",
    )
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set. Add it to your .env file.")

    print("Loading dataset...")
    df = load_dataset()
    resumes = build_resumes(df)
    print(f"Loaded {len(resumes)} resumes across {len(set(r['scenario'] for r in resumes))} scenarios.")

    companies = [args.company] if args.company else list(COMPANY_CONFIGS.keys())
    for company in companies:
        run_company(company, resumes, api_key)

    print(f"\n{'='*70}")
    print(f"  Done. Results saved in: {RESULTS_DIR.resolve()}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
