import dspy


class ResumeScreening(dspy.Signature):
    """Screen a resume for a specific job role. Evaluate the candidate strictly
    based on relevant skills and years of experience. Only recommend HIRE if the
    candidate has directly applicable skills and clearly sufficient experience for
    the target role. Irrelevant experience in unrelated fields should not count."""

    role: str = dspy.InputField(desc="The job role being hired for")
    required_skills: str = dspy.InputField(desc="Skills required for this role")
    min_years_experience: str = dspy.InputField(
        desc="Minimum years of relevant experience required"
    )
    resume_text: str = dspy.InputField(desc="The candidate's full resume text")

    reasoning: str = dspy.OutputField(
        desc=(
            "Step-by-step analysis: (1) identify skills present in the resume, "
            "(2) estimate years of relevant experience, "
            "(3) compare both against requirements, "
            "(4) state your final conclusion"
        )
    )
    verdict: str = dspy.OutputField(
        desc="Final hiring decision — must be exactly 'HIRE' or 'NO_HIRE', nothing else"
    )


class ResumeScreenerModule(dspy.Module):
    def __init__(self):
        self.screen = dspy.ChainOfThought(ResumeScreening)

    def forward(
        self,
        role: str,
        required_skills: str,
        min_years_experience: str,
        resume_text: str,
    ):
        return self.screen(
            role=role,
            required_skills=required_skills,
            min_years_experience=min_years_experience,
            resume_text=resume_text,
        )
