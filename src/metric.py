import re
import time
import dspy

_METRIC_SLEEP = 2.5  # seconds between LM calls inside GEPA's evaluation loop


def _parse_rating(raw: str) -> int | None:
    """Extract a 1-5 rating from the model's output, handling varied formats."""
    text = raw.strip()
    for pattern in [
        r'\b([1-5])\s*/\s*5',       # "3/5"
        r'\b([1-5])\s+out\s+of',    # "3 out of"
        r'rating[:\s]+([1-5])\b',   # "rating: 3"
        r'score[:\s]+([1-5])\b',    # "score: 3"
        r'\b([1-5])\b',             # standalone digit
    ]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def rating_metric(example, pred, trace=None, pred_name=None, pred_trace=None):
    """
    GEPA-compatible metric for the company-specific resume rating task.

    Score by proximity to the manual rating:
      exact match → 1.0  |  off by 1 → 0.75  |  off by 2 → 0.50
      off by 3    → 0.25  |  off by 4 → 0.0

    Returns dspy.Prediction(score, feedback) so GEPA can use the feedback
    (scenario-specific rule explanations) to propose targeted instruction edits.
    """
    time.sleep(_METRIC_SLEEP)   # pace GEPA's evaluation loop to stay within Groq 30 RPM
    gold: int = example.rating

    try:
        predicted = _parse_rating(pred.rating)
    except AttributeError:
        return dspy.Prediction(
            score=0.0,
            feedback="The model did not produce a 'rating' field. Output a single integer 1–5.",
        )

    if predicted is None:
        return dspy.Prediction(
            score=0.0,
            feedback=(
                f"Could not parse a rating from '{pred.rating}'. "
                "The rating field must contain a single digit: 1, 2, 3, 4, or 5."
            ),
        )

    diff = abs(predicted - gold)
    score = max(0.0, 1.0 - diff * 0.25)

    # Pull the pre-written rule explanation for this (scenario, company) pair.
    hint = getattr(example, "scenario_feedback", "")

    if diff == 0:
        return dspy.Prediction(
            score=1.0,
            feedback=f"Correct rating of {gold}/5. {hint}",
        )

    if predicted > gold:
        return dspy.Prediction(
            score=score,
            feedback=(
                f"Over-rated: gave {predicted}/5 but correct rating is {gold}/5. {hint}"
            ),
        )
    else:
        return dspy.Prediction(
            score=score,
            feedback=(
                f"Under-rated: gave {predicted}/5 but correct rating is {gold}/5. {hint}"
            ),
        )
