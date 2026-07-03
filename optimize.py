"""
Standalone GEPA optimization (without the before/after comparison).
Use run_experiment.py for the full demo.

Usage:
    python3 optimize.py --company innovatech_se
    python3 optimize.py --company all
"""
import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
import dspy

from src.data import load_dataset, build_resumes, to_dspy_examples, COMPANY_CONFIGS
from src.rater import ResumeRaterModule
from src.metric import rating_metric

load_dotenv()


def optimize_company(company: str) -> None:
    config = COMPANY_CONFIGS[company]
    print(f"\n{'='*60}\nOptimizing: {config['display_name']}\n{'='*60}")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set. Add it to your .env file.")

    task_lm       = dspy.LM("groq/llama-3.3-70b-versatile", api_key=api_key)
    reflection_lm = dspy.LM("groq/llama-3.3-70b-versatile", api_key=api_key)
    dspy.configure(lm=task_lm)

    df = load_dataset()
    resumes = build_resumes(df)
    trainset, valset = to_dspy_examples(resumes, company)
    print(f"Train: {len(trainset)} | Val: {len(valset)}")

    optimizer = dspy.GEPA(
        metric=rating_metric,
        reflection_lm=reflection_lm,
        auto="light",
        num_threads=4,
        track_stats=True,
    )

    student = ResumeRaterModule()
    compiled = optimizer.compile(student, trainset=trainset, valset=valset)

    Path("compiled").mkdir(exist_ok=True)
    compiled.save(f"compiled/{company}.json")
    print(f"Saved → compiled/{company}.json")

    if hasattr(compiled, "detailed_results") and compiled.detailed_results is not None:
        dr = compiled.detailed_results
        scores = dr.val_aggregate_scores or []
        if scores:
            print(f"Candidates: {len(dr.candidates)} | Best val score: {max(scores):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--company",
        choices=list(COMPANY_CONFIGS.keys()) + ["all"],
        required=True,
    )
    args = parser.parse_args()
    companies = list(COMPANY_CONFIGS.keys()) if args.company == "all" else [args.company]
    for company in companies:
        optimize_company(company)


if __name__ == "__main__":
    main()
