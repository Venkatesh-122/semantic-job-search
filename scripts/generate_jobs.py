"""Generate a seeded synthetic jobs dataset. All companies are fictional.

    python scripts/generate_jobs.py --jobs 2000 --out data

Writes:
  data/jobs_v1.csv                    first snapshot (with planted duplicates and bad rows)
  data/jobs_v2.csv                    second snapshot: known new / changed / removed jobs
  data/expected_sync.json             what scripts/sync.py should report for v1 -> v2
  data/eval/queries_synthetic.jsonl   labeled queries, graded from the generator's metadata

The text is templated, so relevance metrics on it are optimistic: use them to compare
modes, not as absolute quality numbers.
"""

import argparse
import csv
import json
import random
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from jobsearch.text.normalize import dedup_key

FAMILIES = {
    "data-engineer": {
        "titles": ["Data Engineer", "Big Data Engineer", "ETL Developer"],
        "skills": ["python", "sql", "spark", "airflow", "kafka", "dbt", "aws", "snowflake"],
        "summary": "build and operate the data platform that feeds analytics and machine learning",
        "duties": ["Design, build and operate batch and streaming data pipelines",
                "Model warehouse tables and maintain data quality checks",
                "Own ingestion from event streams and third-party APIs",
                "Tune slow queries and partition large datasets for cost and speed",
                "Set up orchestration, alerting and backfills for critical workflows"]},
    "analytics-engineer": {
        "titles": ["Analytics Engineer", "BI Engineer"],
        "skills": ["sql", "dbt", "snowflake", "bigquery", "python", "tableau", "power bi"],
        "summary": "turn raw data into trusted, well-modeled datasets for the business",
        "duties": ["Build and document dbt models used across the company",
                "Define company metrics with finance and product teams",
                "Maintain the semantic layer and self-serve dashboards",
                "Review SQL for correctness and performance"]},
    "ml-engineer": {
        "titles": ["Machine Learning Engineer", "ML Engineer", "Applied ML Engineer"],
        "skills": ["python", "pytorch", "machine learning", "scikit-learn", "docker", "kubernetes", "aws", "spark"],
        "summary": "take models from notebook to production and keep them healthy",
        "duties": ["Train, evaluate and ship ranking and prediction models",
                "Build feature pipelines and model serving infrastructure",
                "Monitor models for drift and run retraining jobs",
                "Run offline evaluations and online experiments"]},
    "genai": {
        "titles": ["Generative AI Engineer", "LLM Engineer", "NLP Engineer"],
        "skills": ["python", "llm", "nlp", "pytorch", "fastapi", "docker", "machine learning"],
        "summary": "build product features on top of large language models",
        "duties": ["Build retrieval-augmented generation pipelines over company documents",
                "Design prompts, evaluation sets and guardrails for LLM features",
                "Fine-tune and serve open models with low latency",
                "Measure hallucination rates and answer quality"]},
    "data-scientist": {
        "titles": ["Data Scientist", "Applied Scientist"],
        "skills": ["python", "statistics", "machine learning", "sql", "pandas", "scikit-learn", "a/b testing"],
        "summary": "answer product questions with data and build predictive models",
        "duties": ["Design and analyze A/B experiments",
                "Build forecasting and propensity models",
                "Present findings to leadership with clear narratives",
                "Define north-star metrics with product managers"]},
    "data-analyst": {
        "titles": ["Data Analyst", "Business Intelligence Analyst", "Product Analyst"],
        "skills": ["sql", "excel", "tableau", "power bi", "statistics", "python"],
        "summary": "help teams make decisions with reliable reporting",
        "duties": ["Build dashboards and weekly business reviews",
                "Write SQL to answer ad-hoc questions from stakeholders",
                "Track funnel and retention metrics",
                "Automate recurring reports in spreadsheets and BI tools"]},
    "backend-python": {
        "titles": ["Backend Engineer", "Python Developer", "Software Engineer - Backend"],
        "skills": ["python", "django", "fastapi", "postgresql", "redis", "docker", "aws", "rest api"],
        "summary": "design and run the APIs behind our web and mobile apps",
        "duties": ["Design REST APIs and data models",
                "Improve latency and reliability of high-traffic services",
                "Write tests and review code with care",
                "Own services in production as part of an on-call rotation"]},
    "backend-java": {
        "titles": ["Java Developer", "Backend Engineer (Java)", "Software Engineer - Java"],
        "skills": ["java", "spring boot", "kafka", "mysql", "docker", "kubernetes", "rest api"],
        "summary": "build the transaction services at the core of our platform",
        "duties": ["Build microservices with Spring Boot",
                "Integrate event-driven workflows over Kafka",
                "Optimize JVM performance and database access",
                "Take part in system design reviews"]},
    "backend-go": {
        "titles": ["Go Developer", "Backend Engineer (Golang)"],
        "skills": ["go", "postgresql", "redis", "docker", "kubernetes", "aws", "grpc"],
        "summary": "write fast, reliable services that other teams build on",
        "duties": ["Write concurrent, well-tested services in Golang",
                "Build internal platforms used by other engineering teams",
                "Profile services and remove performance bottlenecks",
                "Design gRPC and REST interfaces"]},
    "frontend": {
        "titles": ["Frontend Engineer", "UI Developer", "React Developer"],
        "skills": ["javascript", "typescript", "react", "html", "css", "graphql", "figma"],
        "summary": "craft fast, accessible interfaces that customers love",
        "duties": ["Build responsive, accessible user interfaces",
                "Turn Figma designs into reusable components",
                "Improve page load performance and Core Web Vitals",
                "Write unit and end-to-end tests for UI flows"]},
    "fullstack": {
        "titles": ["Full Stack Developer", "Full Stack Engineer"],
        "skills": ["javascript", "typescript", "react", "node.js", "postgresql", "mongodb", "aws", "docker"],
        "summary": "ship product features end to end, from database to UI",
        "duties": ["Ship features from the database schema to the UI",
                "Build APIs in Node.js and screens in React",
                "Own deployment pipelines and monitoring",
                "Work directly with customers to refine requirements"]},
    "devops": {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
        "skills": ["kubernetes", "docker", "terraform", "aws", "ci/cd", "linux", "python", "gcp"],
        "summary": "keep our infrastructure reliable and our releases boring",
        "duties": ["Run Kubernetes clusters and the deployment platform",
                "Manage infrastructure as code with Terraform",
                "Improve CI/CD pipelines and release safety",
                "Define SLOs and lead incident response"]},
    "cloud-architect": {
        "titles": ["Cloud Architect", "Solutions Architect - Cloud"],
        "skills": ["aws", "azure", "gcp", "terraform", "kubernetes", "linux"],
        "summary": "design secure, cost-efficient cloud platforms",
        "duties": ["Design landing zones and multi-account cloud setups",
                "Lead migrations from data centers to the cloud",
                "Review architectures for cost, security and resilience",
                "Advise teams on cloud best practices"]},
    "security": {
        "titles": ["Security Engineer", "Application Security Engineer"],
        "skills": ["python", "linux", "aws", "kubernetes", "threat modeling", "penetration testing"],
        "summary": "make security the easy default for every engineering team",
        "duties": ["Run threat modeling and secure design reviews",
                "Build security tooling into CI pipelines",
                "Triage vulnerabilities and coordinate fixes",
                "Harden cloud and container infrastructure"]},
    "qa": {
        "titles": ["QA Automation Engineer", "SDET", "Test Automation Engineer"],
        "skills": ["selenium", "python", "java", "ci/cd", "rest api", "git"],
        "summary": "build the automated safety net that lets us ship daily",
        "duties": ["Build automated UI and API test suites",
                "Integrate tests into CI pipelines",
                "Own test plans for major releases",
                "Track flaky tests and quality metrics"]},
    "android": {
        "titles": ["Android Developer", "Mobile Engineer (Android)"],
        "skills": ["kotlin", "android", "java", "rest api", "git"],
        "summary": "build the Android app used by millions of customers",
        "duties": ["Build Android features in Kotlin",
                "Improve app startup time and crash-free rate",
                "Work with designers on native UI",
                "Publish releases to the Play Store"]},
    "ios": {
        "titles": ["iOS Developer", "Mobile Engineer (iOS)"],
        "skills": ["swift", "ios", "rest api", "git"],
        "summary": "build a polished, fast iOS app",
        "duties": ["Build iOS features in Swift and SwiftUI",
                "Improve app performance and accessibility",
                "Ship releases through the App Store",
                "Write unit and UI tests"]},
    "flutter": {
        "titles": ["Flutter Developer", "Cross-platform Mobile Developer"],
        "skills": ["flutter", "android", "ios", "rest api", "git"],
        "summary": "ship one codebase to Android and iOS",
        "duties": ["Build cross-platform features in Flutter",
                "Integrate native modules when needed",
                "Keep the app fast on low-end devices",
                "Automate builds and store releases"]},
    "product-manager": {
        "titles": ["Product Manager", "Technical Product Manager"],
        "skills": ["a/b testing", "sql", "figma", "roadmapping", "stakeholder management"],
        "summary": "decide what we build next and why",
        "duties": ["Own the roadmap for a product area",
                "Write clear specs and prioritize with engineering",
                "Run discovery interviews with customers",
                "Define success metrics and review experiment results"]},
    "ux-designer": {
        "titles": ["Product Designer", "UX Designer"],
        "skills": ["figma", "user research", "prototyping", "design systems"],
        "summary": "design simple experiences for complex workflows",
        "duties": ["Design user flows and high-fidelity screens in Figma",
                "Run usability tests and user research",
                "Contribute to our design system",
                "Partner with engineers through implementation"]},
    "dba": {
        "titles": ["Database Administrator", "Database Reliability Engineer"],
        "skills": ["postgresql", "mysql", "linux", "aws", "sql"],
        "summary": "keep our databases fast, safe and recoverable",
        "duties": ["Run and upgrade PostgreSQL and MySQL clusters",
                "Tune queries, indexes and vacuum settings",
                "Own backups, replication and disaster recovery",
                "Automate routine database operations"]},
    "search-engineer": {
        "titles": ["Search Engineer", "Relevance Engineer"],
        "skills": ["elasticsearch", "python", "java", "machine learning", "nlp"],
        "summary": "make sure customers find the right thing on the first try",
        "duties": ["Improve ranking quality for product search",
                "Build indexing pipelines and query understanding",
                "Run offline relevance evaluations and online tests",
                "Tune Elasticsearch clusters for latency"]},
    "engineering-manager": {
        "titles": ["Engineering Manager", "Software Development Manager"],
        "skills": ["java", "python", "aws", "hiring", "people management"],
        "summary": "lead a team that owns critical backend systems",
        "duties": ["Lead and grow a team of backend engineers",
                "Run planning, hiring and performance reviews",
                "Partner with product on roadmap and delivery",
                "Raise the bar on reliability and code quality"]},
    "technical-writer": {
        "titles": ["Technical Writer", "Documentation Engineer"],
        "skills": ["git", "rest api", "docs as code"],
        "summary": "make our APIs easy to learn and use",
        "duties": ["Write API references and getting-started guides",
                "Maintain docs-as-code pipelines",
                "Work with engineers to document new features",
                "Measure and improve documentation quality"]},
}

RELATED = {
    "data-engineer": ["analytics-engineer"], "analytics-engineer": ["data-engineer", "data-analyst"],
    "ml-engineer": ["genai", "data-scientist"], "genai": ["ml-engineer"],
    "data-scientist": ["ml-engineer", "data-analyst"], "data-analyst": ["analytics-engineer", "data-scientist"],
    "backend-python": ["fullstack"], "frontend": ["fullstack"], "fullstack": ["frontend", "backend-python"],
    "devops": ["cloud-architect"], "cloud-architect": ["devops"], "android": ["flutter"],
    "ios": ["flutter"], "flutter": ["android", "ios"], "search-engineer": ["ml-engineer"],
}

DISPLAY = {
    "python": "Python", "sql": "SQL", "spark": "Apache Spark", "airflow": "Airflow", "kafka": "Kafka",
    "aws": "AWS", "snowflake": "Snowflake", "bigquery": "BigQuery", "tableau": "Tableau",
    "power bi": "Power BI", "pytorch": "PyTorch", "docker": "Docker", "kubernetes": "Kubernetes",
    "llm": "large language models", "nlp": "NLP", "fastapi": "FastAPI", "a/b testing": "A/B testing",
    "excel": "advanced Excel", "django": "Django", "postgresql": "PostgreSQL", "redis": "Redis",
    "rest api": "REST APIs", "java": "Java", "spring boot": "Spring Boot", "mysql": "MySQL",
    "go": "Golang", "grpc": "gRPC", "javascript": "JavaScript", "typescript": "TypeScript",
    "react": "React", "html": "HTML", "css": "CSS", "graphql": "GraphQL", "figma": "Figma",
    "node.js": "Node.js", "mongodb": "MongoDB", "terraform": "Terraform", "ci/cd": "CI/CD",
    "linux": "Linux", "gcp": "GCP", "azure": "Azure", "selenium": "Selenium", "git": "Git",
    "kotlin": "Kotlin", "android": "Android", "swift": "Swift", "ios": "iOS", "flutter": "Flutter",
    "elasticsearch": "Elasticsearch",
}
# How feeds often spell skills in a skills column; the loader maps them back.
FEED_SPELLINGS = {"kubernetes": "K8s", "postgresql": "Postgres", "javascript": "JS",
                  "machine learning": "ML", "scikit-learn": "sklearn", "react": "ReactJS"}

COMPANIES = [
    ("Acme Analytics", "retail analytics"), ("Bluefin Labs", "logistics software"),
    ("Cobalt Systems", "industrial IoT"), ("Driftwood AI", "conversational AI"),
    ("Ember Health", "digital health"), ("Fernway Logistics", "freight"),
    ("Granite Fintech", "lending"), ("Harborline Retail", "e-commerce"),
    ("Indigo Mobility", "ride-sharing"), ("Juniper Learning", "online education"),
    ("Kestrel Secure", "cybersecurity"), ("Lattice Payments", "payments"),
    ("Marigold Foods", "food delivery"), ("Nimbus Cloudworks", "cloud infrastructure"),
    ("Orchid Insure", "insurance"), ("Pinecrest Media", "streaming media"),
    ("Quartzline Robotics", "warehouse robotics"), ("Riverstone Capital", "wealth management"),
    ("Saffron Travel", "travel booking"), ("Tidewater Energy", "renewable energy"),
    ("Umberlight Games", "mobile gaming"), ("Verdant Agritech", "agritech"),
    ("Willowmere HR", "HR software"), ("Xylo Telecom", "telecom"),
    ("Yellowfin Realty", "real estate"), ("Zephyr Commerce", "B2B commerce"),
    ("Aurora Biotech", "biotech research"), ("Basalt Data", "data infrastructure"),
    ("Cedar & Pine Studio", "digital product design"), ("Delta Ridge Bank", "digital banking"),
    ("Evergreen Couriers", "last-mile delivery"), ("Falcon Edge Security", "identity security"),
    ("Glacier Analytics", "marketing analytics"), ("Helios Solar Tech", "solar energy"),
    ("Ironbark Systems", "enterprise software"), ("Jadeport Shipping", "shipping"),
    ("Kiteleaf Health", "health insurance tech"), ("Lumora Search", "enterprise search"),
    ("Moonstone Media", "ad tech"), ("Opaline Learning", "upskilling"),
]
LEGAL_SUFFIXES = ["", "", " Pvt. Ltd.", " Inc.", " Ltd."]

# city key (what normalize_location returns) -> (share, display variants, currency)
CITIES = {
    "bangalore": (0.20, ["Bangalore", "Bengaluru, Karnataka", "Bengaluru, India"], "INR"),
    "hyderabad": (0.11, ["Hyderabad, Telangana", "Hyderabad"], "INR"),
    "pune": (0.10, ["Pune, Maharashtra", "Pune"], "INR"),
    "chennai": (0.08, ["Chennai, Tamil Nadu", "Chennai"], "INR"),
    "mumbai": (0.08, ["Mumbai, Maharashtra", "Mumbai"], "INR"),
    "gurgaon": (0.07, ["Gurugram, Haryana", "Gurgaon"], "INR"),
    "noida": (0.05, ["Noida, Uttar Pradesh", "Noida"], "INR"),
    "delhi": (0.04, ["New Delhi", "Delhi, India"], "INR"),
    "kolkata": (0.03, ["Kolkata, West Bengal"], "INR"),
    "remote": (0.12, ["Remote - India", "Remote"], "INR"),
    "new york": (0.03, ["New York, NY", "New York City"], "USD"),
    "san francisco": (0.03, ["San Francisco, CA"], "USD"),
    "austin": (0.03, ["Austin, TX"], "USD"),
    "seattle": (0.03, ["Seattle, WA"], "USD"),
}

LEVELS = {  # share, title prefixes, experience range, INR lakhs range, USD thousands range
    "junior": (0.20, ["Junior ", "Associate "], (0, 2), (4, 10), (70, 110)),
    "mid": (0.35, [""], (2, 5), (10, 24), (110, 160)),
    "senior": (0.30, ["Senior ", "Sr. "], (5, 9), (22, 45), (150, 210)),
    "lead": (0.15, ["Lead ", "Staff ", "Principal "], (8, 14), (40, 80), (190, 280)),
}
PAY_MULTIPLIER = {"genai": 1.25, "ml-engineer": 1.2, "cloud-architect": 1.2, "engineering-manager": 1.3,
                  "search-engineer": 1.15, "data-scientist": 1.1, "qa": 0.8, "data-analyst": 0.8,
                  "technical-writer": 0.75}

ABOUT = ["We are a team of builders who care about craft and fast feedback loops.",
         "We are profitable and growing quickly across the region.",
         "Our customers include some of the largest brands in the country.",
         "We work in small, autonomous teams with clear ownership."]
TEAMS = ["platform", "growth", "payments", "search", "core", "data", "mobile", "infrastructure", "marketplace"]
GENERIC_REQUIREMENTS = ["Clear written communication and a habit of documenting decisions.",
                        "Comfort working closely with product managers and designers.",
                        "An ownership mindset: you ship, measure and iterate.",
                        "Experience mentoring other engineers is a plus.",
                        "Curiosity about how the business works."]
BENEFITS = ["Health insurance for you and your family", "Flexible working hours",
            "Annual learning budget", "Employee stock options", "Paid parental leave",
            "Home office setup allowance", "Wellness reimbursement", "Generous paid time off"]
EXTRA_DUTIES = ["Mentor teammates and lead design reviews for new projects",
                "Drive cost reduction across the services you own",
                "Partner with the security team on compliance work"]

COLUMNS = ["job_id", "title", "company", "location", "work_mode", "experience_min", "experience_max",
           "salary_min", "salary_max", "currency", "posted_at", "skills", "description"]

# (query, primary family, level or None, city key)
QUERIES = [
    ("airflow and spark data pipelines job in pune", "data-engineer", None, "pune"),
    ("ETL developer jobs in Bengaluru", "data-engineer", None, "bangalore"),
    ("senior machine learning engineer pytorch bangalore", "ml-engineer", "senior", "bangalore"),
    ("applied ML role in hyderabad deploying models to production", "ml-engineer", None, "hyderabad"),
    ("remote generative AI engineer working on LLM applications", "genai", None, "remote"),
    ("data scientist with A/B testing experience in mumbai", "data-scientist", None, "mumbai"),
    ("SQL and Tableau analyst job in chennai", "data-analyst", None, "chennai"),
    ("dbt and snowflake analytics engineering role bangalore", "analytics-engineer", None, "bangalore"),
    ("python django backend developer pune", "backend-python", None, "pune"),
    ("java spring boot microservices hyderabad", "backend-java", None, "hyderabad"),
    ("golang backend engineer bangalore", "backend-go", None, "bangalore"),
    ("react UI developer hyderabad", "frontend", None, "hyderabad"),
    ("full stack node and react developer noida", "fullstack", None, "noida"),
    ("kubernetes terraform devops engineer gurugram", "devops", None, "gurgaon"),
    ("cloud architect for AWS and Azure migrations, remote", "cloud-architect", None, "remote"),
    ("application security engineer bangalore", "security", None, "bangalore"),
    ("selenium test automation engineer chennai", "qa", None, "chennai"),
    ("android kotlin developer pune", "android", None, "pune"),
    ("iOS swift developer bengaluru", "ios", None, "bangalore"),
    ("technical product manager mumbai", "product-manager", None, "mumbai"),
    ("product designer figma bangalore", "ux-designer", None, "bangalore"),
    ("postgresql database administrator hyderabad", "dba", None, "hyderabad"),
    ("search relevance engineer elasticsearch bangalore", "search-engineer", None, "bangalore"),
    ("engineering manager leading backend teams in pune", "engineering-manager", None, "pune"),
    ("senior data engineer new york", "data-engineer", "senior", "new york"),
    ("machine learning engineer san francisco", "ml-engineer", None, "san francisco"),
    ("junior frontend developer remote", "frontend", "junior", "remote"),
    ("lead devops engineer hyderabad", "devops", "lead", "hyderabad"),
]


@dataclass(frozen=True)
class GenJob:
    job_id: str
    family: str
    level: str
    city: str
    title: str
    company: str
    location: str
    work_mode: str
    experience_min: int | None
    experience_max: int | None
    salary_min: int | None
    salary_max: int | None
    currency: str
    posted_at: datetime
    skills: str
    description: str

    @property
    def key(self) -> str:
        return dedup_key(self.title, self.company, self.location)

    def row(self) -> dict:
        def blank(value):
            return "" if value is None else value

        return {
            "job_id": self.job_id, "title": self.title, "company": self.company,
            "location": self.location, "work_mode": self.work_mode,
            "experience_min": blank(self.experience_min), "experience_max": blank(self.experience_max),
            "salary_min": blank(self.salary_min), "salary_max": blank(self.salary_max),
            "currency": self.currency if self.salary_min is not None else "",
            "posted_at": self.posted_at.isoformat(timespec="seconds"),
            "skills": self.skills, "description": self.description,
        }


class Generator:
    def __init__(self, seed: int, as_of: datetime) -> None:
        self.rng = random.Random(seed)
        self.as_of = as_of
        self.counter = 0
        self.keys: set[str] = set()
        self.suffix = {name: self.rng.choice(LEGAL_SUFFIXES) for name, _ in COMPANIES}

    def _pick(self, table: dict) -> str:
        names = list(table)
        return self.rng.choices(names, weights=[table[n][0] for n in names])[0]

    def _description(self, company: str, industry: str, title: str, family: dict, skills: list[str],
                     experience_min: int | None) -> str:
        rng = self.rng
        show = [DISPLAY.get(s, s) for s in skills]
        duties = rng.sample(family["duties"], k=min(len(family["duties"]), rng.randint(3, 4)))
        if experience_min:
            first = f"{experience_min}+ years of experience with {show[0]} and {show[1]}."
        else:
            first = f"Familiarity with {show[0]} and {show[1]}; internships and projects count."
        requirements = [first, f"Hands-on experience with {' and '.join(show[2:4])}.",
                        rng.choice(GENERIC_REQUIREMENTS)]
        parts = [
            f"<p><strong>{company}</strong> builds {industry} products. {rng.choice(ABOUT)}</p>",
            "<h3>About the role</h3>",
            f"<p>As a {title} on our {rng.choice(TEAMS)} team, you will {family['summary']}.</p>",
            "<h3>What you'll do</h3><ul>" + "".join(f"<li>{d}.</li>" for d in duties) + "</ul>",
            "<h3>What we're looking for</h3><ul>" + "".join(f"<li>{r}</li>" for r in requirements) + "</ul>",
        ]
        if len(show) > 4:
            parts.append(f"<h3>Nice to have</h3><ul><li>Exposure to {show[4]}.</li></ul>")
        benefits = rng.sample(BENEFITS, k=3)
        parts.append("<h3>Benefits</h3><ul>" + "".join(f"<li>{b}</li>" for b in benefits) + "</ul>")
        return "\n".join(parts)

    def job(self, posted_within_days: int = 60) -> GenJob:
        rng = self.rng
        while True:
            family_name = rng.choice(list(FAMILIES))
            family = FAMILIES[family_name]
            level = self._pick(LEVELS)
            _, prefixes, (exp_lo, exp_hi), inr, usd = LEVELS[level]
            city = self._pick(CITIES)
            _, variants, currency = CITIES[city]
            base_company, industry = rng.choice(COMPANIES)
            company = base_company + self.suffix[base_company]
            title = rng.choice(prefixes) + rng.choice(family["titles"])
            location = rng.choice(variants)
            if dedup_key(title, company, location) not in self.keys:
                break

        skills = rng.sample(family["skills"], k=min(5, len(family["skills"])))
        experience = (max(0, exp_lo + rng.randint(-1, 1)), exp_hi + rng.randint(-1, 1))
        if rng.random() < 0.05:
            experience = (None, None)
        salary = (None, None)
        if rng.random() > 0.2:
            low, high = inr if currency == "INR" else usd
            unit = 100_000 if currency == "INR" else 1_000
            start = rng.uniform(low, high) * PAY_MULTIPLIER.get(family_name, 1.0)
            salary = (round(start, 1) * unit, round(start * rng.uniform(1.2, 1.6), 1) * unit)
            salary = (int(salary[0]), int(salary[1]))
        if city == "remote":
            work_mode = rng.choice(["Remote", "remote", ""])
        else:
            work_mode = rng.choices(["Hybrid", "On-site", "Onsite", "Remote", ""], [40, 25, 15, 10, 10])[0]
        skills_column = ""
        if rng.random() < 0.6:
            chosen = rng.sample(skills, k=rng.randint(3, len(skills)))
            skills_column = "|".join(FEED_SPELLINGS.get(s, s) if rng.random() < 0.5 else s for s in chosen)
        days_ago = min(posted_within_days, int(rng.expovariate(1 / 14)))
        posted_at = (self.as_of - timedelta(days=days_ago, hours=rng.randint(0, 23))).replace(microsecond=0)

        self.counter += 1
        job = GenJob(
            job_id=f"SYN-{self.counter:06d}", family=family_name, level=level, city=city,
            title=title, company=company, location=location, work_mode=work_mode,
            experience_min=experience[0], experience_max=experience[1],
            salary_min=salary[0], salary_max=salary[1], currency=currency, posted_at=posted_at,
            skills=skills_column,
            description=self._description(company, industry, title, family, skills, experience[0]),
        )
        self.keys.add(job.key)
        return job

    def duplicate_of(self, job: GenJob) -> GenJob:
        """The same job reposted with different formatting: it must share the dedup key."""
        self.counter += 1
        title = job.title.replace("Senior ", "Sr. ") if job.title.startswith("Senior ") else job.title.upper()
        base = next(name for name, _ in COMPANIES if job.company.startswith(name))
        company = base + (" Pvt Ltd" if self.suffix[base] == "" else "")
        others = [v for v in CITIES[job.city][1] if v != job.location]
        location = others[0] if others else job.location.split(",")[0].upper()
        duplicate = replace(job, job_id=f"SYN-{self.counter:06d}", title=title, company=company,
                            location=location, posted_at=job.posted_at - timedelta(days=3))
        assert duplicate.key == job.key, (duplicate.key, job.key)
        return duplicate


BAD_ROWS = [
    {"job_id": "BAD-1", "title": "", "company": "Acme Analytics", "location": "Pune", "posted_at": "2026-11-01"},
    {"job_id": "BAD-2", "title": "Data Engineer", "company": "Acme Analytics", "location": "Pune", "posted_at": "next week"},
    {"job_id": "BAD-3", "title": "Data Engineer", "company": "Bluefin Labs", "location": "Pune", "posted_at": "2026-11-01", "experience_min": "five"},
    {"job_id": "BAD-4", "title": "QA Engineer", "company": "Bluefin Labs", "location": "Pune", "posted_at": "2026-11-01", "work_mode": "sometimes"},
    {"job_id": "BAD-5", "title": "Designer", "company": "", "location": "Pune", "posted_at": "2026-11-01"},
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})


def grade(job: GenJob, family: str, level: str | None, city: str) -> int:
    if job.city != city:
        return 0
    if job.family == family:
        return 2 if level is None or job.level == level else 1
    return 1 if job.family in RELATED.get(family, []) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--as-of", default=None, help="ISO date the postings are relative to (default: today)")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    as_of = (datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(UTC)).replace(
        tzinfo=UTC, minute=0, second=0, microsecond=0)

    gen = Generator(args.seed, as_of)
    jobs = [gen.job() for _ in range(args.jobs)]
    rng = gen.rng
    originals = rng.sample(jobs, k=args.jobs // 50)  # 2% are posted twice
    duplicates = [gen.duplicate_of(j) for j in originals]
    v1_rows = [j.row() for j in jobs + duplicates] + BAD_ROWS
    rng.shuffle(v1_rows)

    # v2: a later snapshot of the same feed with known differences.
    singles = [j for j in jobs if j not in set(originals)]
    rng.shuffle(singles)
    n = args.jobs
    removed = singles[: n * 4 // 100]
    text_changed = singles[n * 4 // 100 : n * 7 // 100]
    with_salary = [j for j in singles[n * 7 // 100 :] if j.salary_max is not None]
    salary_changed = with_salary[: n * 3 // 100]
    reposted = [j for j in singles[n * 7 // 100 :] if j not in set(salary_changed)][: n * 2 // 100]
    new_jobs = [gen.job(posted_within_days=3) for _ in range(n * 5 // 100)]

    changed_ids = {}
    for job in text_changed:
        extra = rng.choice(EXTRA_DUTIES)
        changed_ids[job.job_id] = replace(job, description=job.description.replace("</ul>", f"<li>{extra}.</li></ul>", 1))
    for job in salary_changed:
        changed_ids[job.job_id] = replace(job, salary_max=int(job.salary_max * 1.1))
    for job in reposted:
        changed_ids[job.job_id] = replace(job, posted_at=as_of)
    removed_ids = {j.job_id for j in removed}
    v2_jobs = [changed_ids.get(j.job_id, j) for j in jobs if j.job_id not in removed_ids] + new_jobs
    v2_rows = [j.row() for j in v2_jobs + duplicates] + BAD_ROWS
    rng.shuffle(v2_rows)

    write_csv(args.out / "jobs_v1.csv", v1_rows)
    write_csv(args.out / "jobs_v2.csv", v2_rows)
    expected = {
        "v1": {"rows": len(v1_rows), "jobs": len(jobs), "rejected": len(BAD_ROWS),
               "duplicates_merged": len(duplicates)},
        "v2": {"new": len(new_jobs), "changed": len(changed_ids), "reembedded": len(text_changed),
               "reactivated": 0, "expired": len(removed),
               "unchanged": len(jobs) - len(removed) - len(changed_ids)},
    }
    (args.out / "expected_sync.json").write_text(json.dumps(expected, indent=2))

    # Labels come from the final (v2) state: removed jobs are expired and unsearchable.
    eval_path = args.out / "eval" / "queries_synthetic.jsonl"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(eval_path, "w", encoding="utf-8") as handle:
        for query, family, level, city in QUERIES:
            relevant = {j.job_id: g for j in v2_jobs if (g := grade(j, family, level, city)) > 0}
            if relevant:
                handle.write(json.dumps({"query": query, "relevant": relevant}) + "\n")
                written += 1

    print(f"wrote {args.out / 'jobs_v1.csv'} ({len(v1_rows)} rows) and {args.out / 'jobs_v2.csv'} ({len(v2_rows)} rows)")
    print(f"wrote {eval_path} ({written} labeled queries)")
    print("expected:", json.dumps(expected))


if __name__ == "__main__":
    main()
