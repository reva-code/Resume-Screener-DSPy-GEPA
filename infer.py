"""
Rate a single resume using the GEPA-optimized program.
Run run_experiment.py first to create compiled/{role}.json.

Usage:
    python3 infer.py --role software_engineer --resume path/to/resume.txt
    python3 infer.py --role data_scientist --text "Jane, 4 years Python, built ML pipelines..."
    python3 infer.py --role product_manager   # interactive paste, Ctrl+D to submit
"""
import os
import sys
import argparse
from dotenv import load_dotenv
import dspy

from src.rater import ResumeRaterModule
from src.data import ROLE_CONFIGS

load_dotenv()


def rate_resume(role: str, resume_text: str) -> dict:
    config = ROLE_CONFIGS[role]
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set. Add it to your .env file.")

    dspy.configure(lm=dspy.LM("groq/llama-3.1-8b-instant", api_key=api_key))

    rater = ResumeRaterModule()
    compiled_path = f"compiled/{role}.json"
    try:
        rater.load(compiled_path)
        print(f"(Using GEPA-optimized program from {compiled_path})\n")
    except FileNotFoundError:
        print(f"Warning: {compiled_path} not found. Using unoptimized program.")
        print(f"Run `python3 run_experiment.py --role {role}` to optimize first.\n")

    result = rater(
        role=config["display_name"],
        required_skills=config["required_skills"],
        min_years_experience=str(config["min_years_experience"]),
        resume_text=resume_text,
    )

    print(f"{'='*55}")
    print(f"Role : {config['display_name']}  (min {config['min_years_experience']} yrs exp)")
    print(f"{'='*55}")
    print(f"\nReasoning:\n{result.reasoning}")
    print(f"\nRating: {result.rating} / 5")
    print(f"{'='*55}\n")

    return {"reasoning": result.reasoning, "rating": result.rating}


def main():
    parser = argparse.ArgumentParser(description="Rate a resume for a role (1-5)")
    parser.add_argument("--role", choices=list(ROLE_CONFIGS.keys()), required=True)
    parser.add_argument("--resume", type=str, help="Path to a .txt resume file")
    parser.add_argument("--text", type=str, help="Resume text as a direct string")
    args = parser.parse_args()

    if args.resume:
        with open(args.resume) as f:
            resume_text = f.read()
    elif args.text:
        resume_text = args.text
    else:
        print("Paste resume text below, then press Ctrl+D (Mac/Linux) or Ctrl+Z+Enter (Windows):")
        resume_text = sys.stdin.read()

    rate_resume(args.role, resume_text)


if __name__ == "__main__":
    main()
