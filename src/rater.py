import dspy


class ResumeRating(dspy.Signature):
    """Rate this candidate's resume for the given position with a score from 1 to 5."""

    company_and_role: str = dspy.InputField(desc="The company and role being hired for")
    resume_text: str = dspy.InputField(desc="The candidate's resume")

    reasoning: str = dspy.OutputField(
        desc=(
            "Step-by-step analysis: "
            "(1) identify the candidate's key skills and background, "
            "(2) assess how well they match this specific role and company, "
            "(3) identify any gaps or disqualifying factors, "
            "(4) justify the final rating"
        )
    )
    rating: str = dspy.OutputField(desc="A single integer from 1 to 5, nothing else")


class ResumeRaterModule(dspy.Module):
    def __init__(self):
        self.rate = dspy.ChainOfThought(ResumeRating)

    def forward(self, company_and_role: str, resume_text: str):
        return self.rate(
            company_and_role=company_and_role,
            resume_text=resume_text,
        )
