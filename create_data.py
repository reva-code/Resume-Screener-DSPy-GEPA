"""
Creates 20 synthetic resumes designed to expose company-specific hiring rules.

Each scenario tests a specific rule that the base LLM won't know:
  - java_no_cloud:   Java dev, no Python, no cloud  → InnovateTech should rate 2 (not 4-5)
  - python_aws:      Python dev + AWS               → InnovateTech should rate 5
  - ml_no_sql:       ML researcher, no SQL          → DataFirst should rate 2 (not 4-5)
  - etl_sql_ml:      ETL dev, SQL + some ML         → DataFirst should rate 4 (not 2-3)
  - b2c_pm:          B2C product manager            → GrowthCo should rate 2 (not 4-5)
  - b2b_pm:          B2B PM + stakeholder + startup → GrowthCo should rate 5
  - python_no_cloud: Python dev, no cloud           → InnovateTech should rate 3 (not 4-5)
  - ds_sql_prod:     DS with SQL + production ML    → DataFirst should rate 5
  - tech_pm_no_b2b:  Technical PM, no B2B           → GrowthCo should rate 2 (not 3-4)
  - devops_py_aws:   DevOps with Python + AWS       → InnovateTech should rate 4

Run: python3 create_data.py
"""
import pandas as pd
from pathlib import Path

RESUMES = [
    # ── java_no_cloud ─────────────────────────────────────────────────────────
    # InnovateTech SE=2 (no Python, no cloud)  DataFirst DS=1  GrowthCo PM=1
    # Base LLM will rate SE=4-5 (strong developer background) → over-rate by 2-3
    {
        "Category": "java_no_cloud",
        "Resume_str": (
            "DANIEL CARTER — Senior Java Backend Developer\n\n"
            "Six years building enterprise Java applications for banking. "
            "My core stack is Java 17, Spring Boot 3, Spring Security, Hibernate/JPA, Maven, and MySQL. "
            "I build REST and SOAP APIs, manage multi-threaded transaction processing, "
            "and write integration tests with JUnit and Mockito.\n\n"
            "All infrastructure is on-premise — a separate ops team manages our servers. "
            "I have never used AWS, GCP, or Azure and hold no cloud certifications. "
            "Python is not part of my toolkit; everything I build is Java or Kotlin.\n\n"
            "No data science background and no product/people management experience.\n\n"
            "Previous: BankingSystems Ltd (2020–2024), FinanceCo Software (2018–2020)\n"
            "Education: B.S. Computer Science, 2018"
        ),
    },
    {
        "Category": "java_no_cloud",
        "Resume_str": (
            "OLIVIA FREEMAN — Java Enterprise Engineer\n\n"
            "Eight years delivering Java middleware for large insurance platforms. "
            "My expertise: Spring Boot, Spring Batch, Spring Integration, Oracle PL/SQL, and JMS messaging. "
            "I design multi-tenant transaction systems and write performant stored procedures.\n\n"
            "Infrastructure is handled by a dedicated ops team — I have never provisioned "
            "or logged into a cloud console (AWS, GCP, Azure). "
            "I work entirely in Java with occasional Groovy Gradle scripts. "
            "No cloud certifications and no Python in my background.\n\n"
            "No machine learning or product management experience.\n\n"
            "Previous: InsuranceTech Corp (2020–2024), MidwestSoftware (2016–2020)\n"
            "Education: M.S. Software Engineering, 2016"
        ),
    },
    # ── python_aws ────────────────────────────────────────────────────────────
    # InnovateTech SE=5 (Python ✓ cloud ✓)  DataFirst DS=2  GrowthCo PM=1
    {
        "Category": "python_aws",
        "Resume_str": (
            "MARCUS CHEN — Python Backend Engineer\n\n"
            "Five years building Python microservices on AWS. "
            "Stack: Python (FastAPI, SQLAlchemy), PostgreSQL on RDS, Redis, Celery, "
            "all containerized with Docker and running on AWS ECS. "
            "I provision infrastructure with Terraform (EC2, Lambda, S3, CloudFront) "
            "and hold the AWS Solutions Architect Associate certification.\n\n"
            "I have shipped production services processing millions of daily requests. "
            "My code is well-tested (pytest) and follows 12-factor app principles. "
            "Python is my primary language — I have used it professionally since my first job.\n\n"
            "No data science or product management background.\n\n"
            "Previous: CloudScale Inc (2021–2024), WebTech Solutions (2019–2021)\n"
            "Education: B.S. Computer Science, 2019"
        ),
    },
    {
        "Category": "python_aws",
        "Resume_str": (
            "PRIYA NAIR — Software Engineer\n\n"
            "Four years at a fintech startup building Python APIs on AWS. "
            "I own backend services: Python, Django REST Framework, PostgreSQL on RDS, "
            "Celery with SQS, all running on AWS ECS. "
            "I have written Terraform modules for our VPC, RDS clusters, and ECS services, "
            "and built Lambda functions for event-driven workflows.\n\n"
            "Python is my primary language. AWS is my home environment — "
            "I manage S3 buckets, Secrets Manager, SNS topics, and CloudWatch dashboards daily. "
            "All my deployments are cloud-native.\n\n"
            "No data science or product management background.\n\n"
            "Previous: FinPayments Ltd (2021–2024), SmallStartup (2020–2021)\n"
            "Education: B.Tech Computer Science, 2020"
        ),
    },
    # ── ml_no_sql ─────────────────────────────────────────────────────────────
    # InnovateTech SE=1  DataFirst DS=2 (no SQL, no production)  GrowthCo PM=1
    # Base LLM will rate DS=4-5 (excellent ML skills) → over-rate by 2-3
    {
        "Category": "ml_no_sql",
        "Resume_str": (
            "SOPHIA WALKER — ML Research Engineer\n\n"
            "Four years in academic and industrial deep learning research. "
            "I implement novel neural architectures in PyTorch, run ablation studies on GPU clusters, "
            "and have contributed to two NLP benchmark leaderboards. "
            "I work with text and image datasets stored as flat files or HDF5 archives.\n\n"
            "I have never used SQL — my data pipeline starts from preprocessed files, not databases. "
            "I have never deployed a model to a production API; "
            "my output is research notebooks, benchmark results, and internal reports. "
            "I am deeply technical in ML theory but have no production engineering experience.\n\n"
            "No product management background.\n\n"
            "Previous: UniversityAI Lab (2022–2024), ResearchInstitute ML (2020–2022)\n"
            "Education: M.S. Machine Learning, 2020"
        ),
    },
    {
        "Category": "ml_no_sql",
        "Resume_str": (
            "JAMES PARK — Computer Vision Engineer\n\n"
            "Three years building and training deep learning models for object detection. "
            "Tools: Python, PyTorch, OpenCV, Weights & Biases. "
            "I have no SQL experience — all my data lives in image directories and YAML configs. "
            "I have never built a production-facing model endpoint; "
            "my models are evaluated on benchmark datasets and live in research repositories.\n\n"
            "I excel at architecture design, training pipeline optimization, and ablation studies. "
            "No experience with relational databases, data warehouses, or production deployment.\n\n"
            "No product management or business experience.\n\n"
            "Previous: VisionAI Research Lab (2022–2024), University Research Group (2020–2022)\n"
            "Education: B.S. Electrical Engineering, 2020"
        ),
    },
    # ── etl_sql_ml ────────────────────────────────────────────────────────────
    # InnovateTech SE=2  DataFirst DS=4 (SQL ✓ some ML ✓)  GrowthCo PM=1
    # Base LLM will rate DS=2-3 (ETL != DS) → under-rate by 1-2
    {
        "Category": "etl_sql_ml",
        "Resume_str": (
            "ANNA SCHMIDT — Senior Data Pipeline Engineer\n\n"
            "Five years building ETL pipelines and data warehouses. "
            "Core tools: SQL (PostgreSQL, Redshift), Python, Apache Airflow, and dbt. "
            "I design star-schema warehouses, write complex multi-stage SQL transformations, "
            "and build data quality validation checks.\n\n"
            "Over the past year I have expanded into ML: I built a customer segmentation model "
            "in scikit-learn using features from our Redshift warehouse, and a churn prediction model "
            "now used by the marketing team. I am not a dedicated ML engineer — "
            "my production work is pipelines — but I can execute supervised learning end-to-end.\n\n"
            "No product management experience.\n\n"
            "Previous: DataWarehouse Co (2020–2024), ConsultFirm Analytics (2019–2020)\n"
            "Education: B.S. Information Systems, 2019"
        ),
    },
    {
        "Category": "etl_sql_ml",
        "Resume_str": (
            "KEVIN OKAFOR — Data Engineer\n\n"
            "Four years in data engineering. I write SQL every day — "
            "complex window functions, query optimization, schema design in BigQuery and Snowflake. "
            "Pipeline stack: Python, dbt, Apache Airflow, and Kafka for streaming.\n\n"
            "I have been getting into machine learning: I built a logistic regression model "
            "to predict lead conversion probability, using cleaned data from our BigQuery warehouse. "
            "The model is used in weekly sales reports. I understand scikit-learn, "
            "can do feature engineering from SQL-sourced data, and have trained "
            "and evaluated several classification models.\n\n"
            "No product management experience.\n\n"
            "Previous: GrowthPlatform Inc (2021–2024), DataAgency (2020–2021)\n"
            "Education: B.S. Computer Science, 2020"
        ),
    },
    # ── b2c_pm ────────────────────────────────────────────────────────────────
    # InnovateTech SE=1  DataFirst DS=1  GrowthCo PM=2 (no B2B)
    # Base LLM will rate PM=4-5 (strong PM background) → over-rate by 2-3
    {
        "Category": "b2c_pm",
        "Resume_str": (
            "EMILY TORRES — Product Manager, Consumer Mobile\n\n"
            "Six years in consumer product management. "
            "I own the mobile app experience at two consumer tech companies — "
            "my users are individual people downloading apps from the App Store. "
            "I manage a roadmap driven by user research, DAU metrics, and A/B experiments. "
            "My stakeholders are internal: designers, engineers, and marketing.\n\n"
            "I have never sold to or built products for enterprise or business clients. "
            "I have no experience with enterprise sales cycles, procurement, "
            "multi-year contracts, or B2B customer relationships. "
            "My entire career is consumer (B2C).\n\n"
            "No software engineering or data science skills.\n\n"
            "Previous: ConsumerApp Co (2020–2024), MobileStartup (2018–2020)\n"
            "Education: B.A. Psychology, 2018"
        ),
    },
    {
        "Category": "b2c_pm",
        "Resume_str": (
            "LIAM HARRISON — Product Manager, E-Commerce\n\n"
            "Five years managing B2C e-commerce products for a major retailer. "
            "I own the checkout and payments experience — my customers are consumers buying online. "
            "I run A/B tests, analyze conversion funnels, and work with engineering to ship features. "
            "My decisions are driven by consumer behavior data and UX research.\n\n"
            "I have no B2B experience — I have never managed an enterprise product, "
            "worked with business buyers, negotiated enterprise contracts, "
            "or done sales-cycle-oriented product management. "
            "All my work is consumer-facing.\n\n"
            "No software engineering or data science background.\n\n"
            "Previous: RetailGiant E-Commerce (2021–2024), DTC Startup (2019–2021)\n"
            "Education: B.S. Business Administration, 2019"
        ),
    },
    # ── b2b_pm ────────────────────────────────────────────────────────────────
    # InnovateTech SE=1  DataFirst DS=1  GrowthCo PM=5 (B2B ✓ stakeholder ✓ startup ✓)
    {
        "Category": "b2b_pm",
        "Resume_str": (
            "RACHEL COHEN — Senior Product Manager, B2B SaaS\n\n"
            "Six years in enterprise B2B product management at two SaaS startups. "
            "I own the enterprise features roadmap at a 70-person company. "
            "Every feature is shaped by discovery calls with enterprise buyers, "
            "close collaboration with account executives and customer success, "
            "and navigating stakeholder environments — legal, security, and procurement.\n\n"
            "I run quarterly business reviews with our top 20 accounts, "
            "facilitate alignment across 8+ internal teams, and have directly influenced $4.2M ARR. "
            "I led a product from $0 to $4M ARR over three years. "
            "My entire background is B2B — I have never built consumer products.\n\n"
            "No software engineering background.\n\n"
            "Previous: EnterpriseSaaS Co (2021–2024), B2BSoftware Inc (2018–2021)\n"
            "Education: B.A. Business Management, 2018"
        ),
    },
    {
        "Category": "b2b_pm",
        "Resume_str": (
            "NOAH WASHINGTON — Product Manager, Enterprise Software\n\n"
            "Five years at a fast-growing B2B startup. "
            "I coordinate across sales, customer success, engineering, and executive stakeholders "
            "to build features that close deals and reduce churn. "
            "I run stakeholder workshops with enterprise clients, "
            "facilitate alignment across 8 internal teams, and own a roadmap tied to $3M ARR.\n\n"
            "I am experienced in enterprise procurement cycles, security reviews, "
            "and multi-year contract negotiations from the product side. "
            "I have led a zero-to-one feature for a new market segment from first customer call to GA. "
            "Everything I have done is B2B.\n\n"
            "Previous: EnterpriseTools Inc (2020–2024), B2BPlatform (2019–2020)\n"
            "Education: M.B.A. Entrepreneurship, 2019"
        ),
    },
    # ── python_no_cloud ───────────────────────────────────────────────────────
    # InnovateTech SE=3 (Python ✓ but no cloud → capped at 3)  DataFirst DS=2  GrowthCo PM=1
    # Base LLM will rate SE=4-5 (solid Python dev) → over-rate by 1-2
    {
        "Category": "python_no_cloud",
        "Resume_str": (
            "ISABEL SANTOS — Python Backend Developer\n\n"
            "Four years writing Python for backend services. "
            "I build REST APIs with FastAPI, manage PostgreSQL databases with SQLAlchemy, "
            "write Celery workers for async jobs, and test with pytest. "
            "My Python code is clean, well-structured, and well-tested.\n\n"
            "I work in an on-premise environment — my company has never adopted cloud infrastructure. "
            "I hand off Docker containers to a DevOps team but have never had "
            "AWS, GCP, or Azure console access. No cloud certifications and no cloud deployment experience.\n\n"
            "No data science, ML, or product management experience.\n\n"
            "Previous: TechAgency (2021–2024), LocalStartup (2020–2021)\n"
            "Education: B.S. Computer Science, 2020"
        ),
    },
    {
        "Category": "python_no_cloud",
        "Resume_str": (
            "ALEX RIVERA — Backend Python Engineer\n\n"
            "Three years of Python development in a traditional on-premise environment. "
            "I build internal tools and APIs using Flask, SQLAlchemy, and PostgreSQL. "
            "The company runs its own servers — there are no cloud services in our stack.\n\n"
            "I have never provisioned infrastructure on AWS, GCP, or Azure and "
            "have zero cloud experience of any kind. "
            "I am a solid Python developer — clean code, async programming (asyncio), "
            "good test coverage. My gap is entirely cloud.\n\n"
            "No data science or product management experience.\n\n"
            "Previous: TraditionalCorp IT (2021–2024)\n"
            "Education: B.S. Software Engineering, 2021"
        ),
    },
    # ── ds_sql_prod ───────────────────────────────────────────────────────────
    # InnovateTech SE=2  DataFirst DS=5 (SQL ✓ production ML ✓)  GrowthCo PM=1
    {
        "Category": "ds_sql_prod",
        "Resume_str": (
            "SARAH NGUYEN — Data Scientist\n\n"
            "Five years doing data science in production environments. "
            "I write SQL daily — I own feature engineering pipelines in PostgreSQL, "
            "design data marts for ML training, and validate data quality at source. "
            "My models run in production: a pricing recommendation engine serving 50,000 predictions/day, "
            "a customer LTV model integrated into our CRM, and a demand forecasting model "
            "that reduced inventory costs by 18%.\n\n"
            "I work with Python (pandas, scikit-learn, XGBoost, LightGBM), "
            "monitor model drift with Evidently, and retrain on a schedule using Airflow. "
            "I deploy my own models behind REST APIs using FastAPI.\n\n"
            "No product management background.\n\n"
            "Previous: CommerceCo Analytics (2021–2024), DataScience Team (2019–2021)\n"
            "Education: M.S. Statistics, 2019"
        ),
    },
    {
        "Category": "ds_sql_prod",
        "Resume_str": (
            "VICTOR OSEI — ML Engineer / Data Scientist\n\n"
            "Four years in production machine learning. "
            "I write SQL to extract training data from our Redshift warehouse, "
            "engineer features using Python and dbt, and build models with scikit-learn and XGBoost. "
            "I have shipped 5 models to production, including a real-time fraud detection system "
            "running on every transaction and a recommendation engine serving 200,000 daily users.\n\n"
            "I deploy models behind FastAPI endpoints, monitor model health with custom dashboards, "
            "and own retraining pipelines with Airflow. "
            "I combine SQL fluency with production engineering discipline.\n\n"
            "No product management background.\n\n"
            "Previous: FintechData Corp (2021–2024), AnalyticsFirm (2020–2021)\n"
            "Education: B.S. Statistics + Computer Science, 2020"
        ),
    },
    # ── tech_pm_no_b2b ────────────────────────────────────────────────────────
    # InnovateTech SE=2  DataFirst DS=1  GrowthCo PM=2 (no B2B, no external stakeholders)
    # Base LLM will rate PM=3-4 (technical PM experience) → over-rate by 1-2
    {
        "Category": "tech_pm_no_b2b",
        "Resume_str": (
            "CHRISTOPHER LEE — Technical Product Manager\n\n"
            "Four years as a PM with a software engineering background. "
            "I write detailed technical specs, work with engineers on architecture decisions, "
            "and review PRs. I manage a developer tools product used by our internal engineering teams.\n\n"
            "My product is internal — stakeholders are engineering managers and developers, "
            "not external business clients. I have no enterprise sales experience, "
            "no B2B customer relationships, and have never worked on an externally sold product. "
            "I am deeply technical but entirely internal-facing.\n\n"
            "Previous: DevToolsCo (2021–2024)\n"
            "Education: B.S. Computer Science, 2020"
        ),
    },
    {
        "Category": "tech_pm_no_b2b",
        "Resume_str": (
            "MEGAN FORD — Product Manager, Internal Platforms\n\n"
            "Three years as a PM for internal engineering infrastructure. "
            "I define requirements, write PRDs, run sprint planning, and coordinate delivery. "
            "My product is an internal developer platform used by 200 engineers at my company.\n\n"
            "I have no external-facing product experience. "
            "I have never been in a call with a business buyer, "
            "never navigated enterprise procurement, and have no B2B stakeholder management experience. "
            "My stakeholders are entirely internal. "
            "No background in sales-driven or revenue-tied product management.\n\n"
            "Previous: LargeCorp Internal Tools (2022–2024), AnotherCorp Engineering (2021–2022)\n"
            "Education: B.S. Information Science, 2021"
        ),
    },
    # ── devops_py_aws ─────────────────────────────────────────────────────────
    # InnovateTech SE=4 (Python ✓ cloud ✓ but infrastructure focus → 4 not 5)
    # DataFirst DS=2  GrowthCo PM=1
    {
        "Category": "devops_py_aws",
        "Resume_str": (
            "RYAN PATEL — Senior Platform Engineer / DevOps\n\n"
            "Five years in cloud infrastructure and platform engineering. "
            "I manage AWS environments — EC2, ECS, RDS, Lambda, CloudFront, Route53 — "
            "and provision everything with Terraform. "
            "I write Python scripts for automation: deployment pipelines, Lambda functions, "
            "internal operational tooling.\n\n"
            "My Python is strong but limited to infrastructure automation — "
            "I do not build application features or business logic. "
            "I own CI/CD pipelines (GitHub Actions), Kubernetes clusters, and oncall runbooks. "
            "Platform engineer, not application developer.\n\n"
            "No data science or product management background.\n\n"
            "Previous: CloudInfra Co (2020–2024), WebHostingBiz (2019–2020)\n"
            "Education: B.S. Computer Engineering, 2019"
        ),
    },
    {
        "Category": "devops_py_aws",
        "Resume_str": (
            "NINA BROOKS — Site Reliability Engineer\n\n"
            "Four years in SRE — I keep distributed systems running. "
            "Python scripting and AWS are my daily tools: "
            "I automate operational tasks with Python, manage infrastructure on AWS "
            "(EC2, ECS, RDS, S3), and build observability tooling with Prometheus and Grafana.\n\n"
            "My code is operational: deployment scripts, alerting rules, chaos engineering tools. "
            "I do not write business logic or user-facing features. "
            "Python is central to my SRE work — I write substantial automation code every week. "
            "All deployments are on AWS.\n\n"
            "No data science or product management background.\n\n"
            "Previous: ScaleTech (2021–2024), MediaCo (2020–2021)\n"
            "Education: B.S. Information Systems, 2020"
        ),
    },
]


def main():
    Path("data").mkdir(exist_ok=True)
    df = pd.DataFrame(RESUMES)
    out_path = "data/UpdatedResumeDataSet.csv"
    df.to_csv(out_path, index=False)
    print(f"Created {out_path} with {len(df)} resumes across {df['Category'].nunique()} scenarios.")
    print("\nScenario counts:")
    print(df["Category"].value_counts().to_string())


if __name__ == "__main__":
    main()
