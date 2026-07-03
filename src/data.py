import pandas as pd
import dspy

# Company configs — "company_and_role" is what gets passed to the LM.
# Generic enough that the LM doesn't know the specific hiring rules.
# Rules are ONLY used in the metric for targeted GEPA feedback.
COMPANY_CONFIGS = {
    "innovatech_se": {
        "display_name": "InnovateTech — Software Engineer",
        "company_and_role": (
            "Software Engineer at InnovateTech. "
            "InnovateTech is a fast-growing cloud-native startup building distributed backend systems."
        ),
        "min_years": 3,
    },
    "datafirst_ds": {
        "display_name": "DataFirst — Data Scientist",
        "company_and_role": (
            "Data Scientist at DataFirst. "
            "DataFirst is a B2B analytics company helping enterprises extract insights from their data."
        ),
        "min_years": 2,
    },
    "growthco_pm": {
        "display_name": "GrowthCo — Product Manager",
        "company_and_role": (
            "Product Manager at GrowthCo. "
            "GrowthCo is a B2B SaaS startup selling revenue growth tools to enterprise sales teams."
        ),
        "min_years": 3,
    },
}

# Manual ratings per scenario per company.
# Derived from each company's specific hidden rules.
SCENARIO_RATINGS: dict[str, dict[str, int]] = {
    #                         SE  DS  PM
    "java_no_cloud":    {"innovatech_se": 2, "datafirst_ds": 1, "growthco_pm": 1},
    "python_aws":       {"innovatech_se": 5, "datafirst_ds": 2, "growthco_pm": 1},
    "ml_no_sql":        {"innovatech_se": 1, "datafirst_ds": 2, "growthco_pm": 1},
    "etl_sql_ml":       {"innovatech_se": 2, "datafirst_ds": 4, "growthco_pm": 1},
    "b2c_pm":           {"innovatech_se": 1, "datafirst_ds": 1, "growthco_pm": 2},
    "b2b_pm":           {"innovatech_se": 1, "datafirst_ds": 1, "growthco_pm": 5},
    "python_no_cloud":  {"innovatech_se": 3, "datafirst_ds": 2, "growthco_pm": 1},
    "ds_sql_prod":      {"innovatech_se": 2, "datafirst_ds": 5, "growthco_pm": 1},
    "tech_pm_no_b2b":   {"innovatech_se": 2, "datafirst_ds": 1, "growthco_pm": 2},
    "devops_py_aws":    {"innovatech_se": 4, "datafirst_ds": 2, "growthco_pm": 1},
}

# Display names shown in the results table.
SCENARIO_DISPLAY = {
    "java_no_cloud":   "Java dev, no cloud",
    "python_aws":      "Python dev + AWS",
    "ml_no_sql":       "ML researcher, no SQL",
    "etl_sql_ml":      "ETL dev, SQL + some ML",
    "b2c_pm":          "B2C product manager",
    "b2b_pm":          "B2B PM + stakeholder",
    "python_no_cloud": "Python dev, no cloud",
    "ds_sql_prod":     "DS + SQL + prod ML",
    "tech_pm_no_b2b":  "Technical PM, no B2B",
    "devops_py_aws":   "DevOps, Python + AWS",
}

# Feedback strings injected into the metric when the model gets a rating wrong.
# These are the "Actionable Side Information" (ASI) that guide GEPA's reflection LM.
# Never shown to the task LM directly — only used to propose instruction edits.
SCENARIO_FEEDBACK: dict[str, dict[str, str]] = {
    "java_no_cloud": {
        "innovatech_se": (
            "InnovateTech requires Python — Java-only developers cannot meet this requirement. "
            "InnovateTech also requires cloud experience (AWS/GCP/Azure). "
            "This candidate has neither Python nor cloud experience. "
            "Both are hard requirements: without them, the rating must be 2 or lower."
        ),
        "datafirst_ds": "This is a Java backend developer with no data science, SQL analytics, or ML skills.",
        "growthco_pm": "This is a software developer with no product management experience.",
    },
    "python_aws": {
        "innovatech_se": (
            "This candidate has Python (InnovateTech requirement met) AND AWS cloud experience "
            "(InnovateTech requirement met). Both hard requirements are satisfied. "
            "This is an excellent fit — rate 5."
        ),
        "datafirst_ds": (
            "This is a Python backend software engineer, not a data scientist. "
            "They build APIs and services, not ML models or analytics pipelines. No SQL analytics work."
        ),
        "growthco_pm": "This is a software engineer with no product management experience.",
    },
    "ml_no_sql": {
        "innovatech_se": "This is a pure ML researcher, not a software engineer.",
        "datafirst_ds": (
            "DataFirst requires SQL proficiency — this candidate has NO SQL experience at all. "
            "All their data comes from flat files, never databases. "
            "DataFirst also requires production ML deployment experience — "
            "this candidate only has research experience, no deployed models. "
            "Both requirements are missing. Rating must be 2 or lower."
        ),
        "growthco_pm": "This is an ML researcher with no product management experience.",
    },
    "etl_sql_ml": {
        "innovatech_se": "This is a data pipeline engineer, not a software engineer building application services.",
        "datafirst_ds": (
            "This candidate has strong SQL skills (DataFirst requirement met) "
            "AND hands-on ML project experience using scikit-learn on warehouse data. "
            "DataFirst specifically values ETL/data engineering backgrounds that include SQL + ML. "
            "Do not underrate this profile — the combination of SQL and applied ML is exactly what DataFirst wants. "
            "Rate 4."
        ),
        "growthco_pm": "This is a data engineer with no product management experience.",
    },
    "b2c_pm": {
        "innovatech_se": "This is a product manager with no software engineering background.",
        "datafirst_ds": "This is a product manager with no data science background.",
        "growthco_pm": (
            "GrowthCo requires B2B experience — this PM has ONLY consumer (B2C) experience. "
            "They have never sold to or built for enterprise business clients, "
            "no enterprise sales cycles, no procurement, no B2B stakeholder management. "
            "B2C-only PMs cannot meet GrowthCo's B2B requirement. Rating must be 2 or lower."
        ),
    },
    "b2b_pm": {
        "innovatech_se": "This is a product manager with no software engineering background.",
        "datafirst_ds": "This is a product manager with no data science background.",
        "growthco_pm": (
            "This candidate has B2B experience (GrowthCo requirement met), "
            "stakeholder management across enterprise accounts (GrowthCo requirement met), "
            "and startup/fast-growth environment experience (GrowthCo values this). "
            "All three requirements are satisfied. This is an excellent fit — rate 5."
        ),
    },
    "python_no_cloud": {
        "innovatech_se": (
            "This candidate has Python (InnovateTech requirement met) "
            "but has NO cloud experience — they work entirely on-premise with zero AWS/GCP/Azure access. "
            "InnovateTech requires cloud experience. Without cloud, the maximum rating is 3. "
            "Do not rate above 3."
        ),
        "datafirst_ds": (
            "This is a Python backend developer with no data science, ML, or SQL analytics work."
        ),
        "growthco_pm": "This is a software developer with no product management experience.",
    },
    "ds_sql_prod": {
        "innovatech_se": (
            "This is a data scientist, not a software engineer. "
            "InnovateTech needs backend engineers who build distributed services and APIs, "
            "not ML model builders. The candidate's background is analytics and ML, not service development."
        ),
        "datafirst_ds": (
            "This candidate has SQL fluency (DataFirst requirement met) "
            "AND production ML experience with multiple deployed models (DataFirst requirement met). "
            "Both hard requirements are satisfied. This is an excellent fit — rate 5."
        ),
        "growthco_pm": "This is a data scientist with no product management experience.",
    },
    "tech_pm_no_b2b": {
        "innovatech_se": "This person is now a product manager, not a software engineer.",
        "datafirst_ds": "This is a product manager with no data science skills.",
        "growthco_pm": (
            "GrowthCo requires B2B experience — this PM manages internal tools only, "
            "no external business clients. "
            "GrowthCo also requires stakeholder management with enterprise accounts — "
            "this PM's stakeholders are internal engineers, not enterprise buyers. "
            "Both requirements are missing. Rating must be 2 or lower."
        ),
    },
    "devops_py_aws": {
        "innovatech_se": (
            "This candidate has Python (InnovateTech requirement met) "
            "AND AWS cloud experience (InnovateTech requirement met). "
            "However, their focus is infrastructure/operations automation, not application development. "
            "Both hard requirements are met so this is a good fit, but the infrastructure focus "
            "(not application development) means rate 4, not 5."
        ),
        "datafirst_ds": "This is a DevOps/SRE engineer with no data science or ML background.",
        "growthco_pm": "This is an infrastructure engineer with no product management experience.",
    },
}

MAX_RESUME_CHARS = 2000


def load_dataset(csv_path: str = "data/UpdatedResumeDataSet.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Resume_str"] = df["Resume_str"].str.strip().str[:MAX_RESUME_CHARS]
    return df


def build_resumes(df: pd.DataFrame) -> list[dict]:
    """Load all 20 resumes. Each entry: {resume_text, scenario, category (display name)}."""
    resumes = []
    for _, row in df.iterrows():
        scenario = row["Category"]
        resumes.append({
            "resume_text": row["Resume_str"],
            "scenario": scenario,
            "category": SCENARIO_DISPLAY.get(scenario, scenario),
        })
    return resumes


def to_dspy_examples(
    resumes: list[dict], company: str
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Convert resumes to dspy.Example objects for a specific company.
    Splits 10/10: first resume of each scenario pair → train,
                  second resume of each scenario pair → val.
    Each example includes scenario_feedback so the metric can give
    targeted ASI (Actionable Side Information) to GEPA's reflection LM.
    """
    config = COMPANY_CONFIGS[company]
    examples = []
    for r in resumes:
        scenario = r["scenario"]
        examples.append(
            dspy.Example(
                company_and_role=config["company_and_role"],
                resume_text=r["resume_text"],
                rating=SCENARIO_RATINGS[scenario][company],
                scenario_feedback=SCENARIO_FEEDBACK[scenario][company],
            ).with_inputs("company_and_role", "resume_text")
        )
    # Resumes are ordered: [scenario_A_1, scenario_A_2, scenario_B_1, scenario_B_2, ...]
    # Even indices (0,2,4,...) → train | Odd indices (1,3,5,...) → val
    train = [examples[i] for i in range(0, len(examples), 2)]
    val   = [examples[i] for i in range(1, len(examples), 2)]
    return train, val
