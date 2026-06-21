"""
Generate 100,000 synthetic candidates for testing.
Run once: python generate_data.py
"""
import gzip, json, random
from datetime import datetime, timedelta

random.seed(42)

TITLES_SENIOR = [
    "Senior ML Engineer", "Staff ML Engineer", "Principal Data Scientist",
    "ML Platform Engineer", "Search Engineer", "Ranking Engineer",
    "Applied Scientist – Recommendations", "NLP Engineer", "MLOps Engineer",
]
TITLES_MID = [
    "ML Engineer", "Data Scientist", "Software Engineer – ML",
    "Research Engineer", "AI Engineer", "Backend Engineer",
]
TITLES_JUNIOR = [
    "Junior Data Scientist", "ML Intern", "Graduate Researcher",
    "Research Assistant", "Data Analyst",
]
COMPANIES_PRODUCT = ["Google", "Meta", "Amazon", "Netflix", "Spotify", "Airbnb", "Uber", "LinkedIn"]
COMPANIES_CONSULTING = ["Accenture", "Deloitte", "McKinsey", "BCG", "Infosys", "Wipro", "TCS"]
COMPANIES_RESEARCH = ["DeepMind", "OpenAI", "MIT CSAIL", "Stanford AI Lab", "CMU LTI"]

TARGET_SKILLS = [
    "information retrieval", "ranking systems", "recommendation systems",
    "nlp", "embeddings", "vector databases", "python", "production ml",
    "mlops", "faiss", "sentence transformers", "pytorch", "tensorflow",
    "ndcg", "map", "mrr", "a/b testing", "scikit-learn", "spark",
    "elasticsearch", "pinecone", "weaviate", "kafka", "kubeflow",
    "sagemaker", "mlflow", "learning to rank", "dense retrieval",
]
EXTRA_SKILLS = [
    "java", "sql", "docker", "kubernetes", "aws", "gcp", "azure",
    "react", "django", "fastapi", "postgres", "redis", "mongodb",
    "tableau", "power bi", "excel", "statistics", "r", "scala",
]

def rand_date(start_year=2015, end_year=2023):
    d = datetime(start_year, 1, 1) + timedelta(days=random.randint(0, (end_year - start_year) * 365))
    return d.strftime("%Y-%m-%d")

def build_career(profile_type):
    jobs = []
    year = random.randint(2010, 2018)
    num_jobs = random.randint(1, 5)
    for i in range(num_jobs):
        duration = random.randint(6, 36)
        start = datetime(year, random.randint(1, 12), 1)
        end_dt = start + timedelta(days=duration * 30)
        is_current = (i == num_jobs - 1) and random.random() < 0.7
        if profile_type == "consulting":
            company = random.choice(COMPANIES_CONSULTING)
            title = random.choice(["Consultant", "Senior Consultant", "Manager", "Associate"])
        elif profile_type == "research":
            company = random.choice(COMPANIES_RESEARCH)
            title = random.choice(TITLES_JUNIOR + ["PhD Researcher", "Postdoc"])
        elif profile_type == "senior":
            company = random.choice(COMPANIES_PRODUCT)
            title = random.choice(TITLES_SENIOR)
        else:
            company = random.choice(COMPANIES_PRODUCT + COMPANIES_CONSULTING)
            title = random.choice(TITLES_MID)

        desc_terms = random.sample(TARGET_SKILLS, k=random.randint(0, 5))
        description = f"Worked on {', '.join(desc_terms)} at scale." if desc_terms else "General software development."
        jobs.append({
            "title": title,
            "company": company,
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": None if is_current else end_dt.strftime("%Y-%m-%d"),
            "description": description,
            "is_current": is_current,
        })
        year = end_dt.year + 1
        if year > 2024:
            break
    return jobs

def build_candidate(idx):
    r = random.random()
    if r < 0.05:
        profile_type = "senior"
    elif r < 0.20:
        profile_type = "mid"
    elif r < 0.30:
        profile_type = "consulting"
    elif r < 0.38:
        profile_type = "research"
    else:
        profile_type = "mixed"

    career = build_career(profile_type)
    yoe = random.uniform(1, 15) if profile_type != "research" else random.uniform(2, 8)

    # Skills
    n_target = random.randint(0, len(TARGET_SKILLS)) if profile_type == "senior" else random.randint(0, 8)
    # Keyword stuffers: lots of target skills but shallow
    keyword_stuffer = random.random() < 0.03
    if keyword_stuffer:
        n_target = random.randint(15, len(TARGET_SKILLS))

    skills = [{"name": s, "years": round(random.uniform(0.5, yoe), 1), "endorsements": random.randint(0, 50)}
              for s in random.sample(TARGET_SKILLS, min(n_target, len(TARGET_SKILLS)))]
    skills += [{"name": s, "years": round(random.uniform(0.5, yoe), 1), "endorsements": random.randint(0, 10)}
               for s in random.sample(EXTRA_SKILLS, random.randint(0, 5))]

    headline_terms = random.sample(TARGET_SKILLS[:9], k=random.randint(0, 3))
    headline = f"{random.choice(TITLES_SENIOR if profile_type=='senior' else TITLES_MID)} | {' | '.join(headline_terms)}"

    summary_terms = random.sample(TARGET_SKILLS, k=random.randint(0, 6))
    summary = f"Experienced in {', '.join(summary_terms)}." if summary_terms else "Passionate about technology."

    last_active = datetime(2024, 1, 1) - timedelta(days=random.randint(0, 365))
    notice = random.choice([0, 15, 30, 60, 90, 120])

    # honeypot: suspiciously perfect signal + no real depth
    honeypot = random.random() < 0.01

    signals = {
        "open_to_work_flag": random.random() < 0.5,
        "recruiter_response_rate": round(random.uniform(0.0, 1.0), 2) if not honeypot else 0.99,
        "interview_completion_rate": round(random.uniform(0.0, 1.0), 2) if not honeypot else 0.99,
        "github_activity_score": round(random.uniform(0, 100), 1) if not honeypot else 99.9,
        "saved_by_recruiters_30d": random.randint(0, 20) if not honeypot else 99,
        "search_appearance_30d": random.randint(0, 200) if not honeypot else 9999,
        "last_active_date": last_active.strftime("%Y-%m-%d"),
        "notice_period_days": notice,
        "_honeypot": honeypot,
        "_keyword_stuffer": keyword_stuffer,
        "_profile_type": profile_type,
    }

    certs = []
    if random.random() < 0.3:
        cert_name = random.choice(["AWS ML Specialty", "GCP Professional ML Engineer",
                                   "Deep Learning Specialization", "MLOps Specialization"])
        issuer = "AWS" if "AWS" in cert_name else ("GCP" if "GCP" in cert_name else "Coursera")
        certs.append({"name": cert_name, "issuer": issuer, "year": random.randint(2018, 2024)})

    edu = [{"degree": random.choice(["B.Tech", "M.Tech", "PhD", "MS", "BE", "MBA"]),
             "field": random.choice(["Computer Science", "Electrical Engineering", "Statistics",
                                     "Mathematics", "Data Science"]),
             "institution": random.choice(["IIT Bombay", "Stanford", "MIT", "CMU", "IISC", "NTU"]),
             "year": random.randint(2005, 2022)}]

    return {
        "candidate_id": f"cand_{idx:06d}",
        "profile": {
            "headline": headline,
            "summary": summary,
            "location": random.choice(["Bangalore", "San Francisco", "New York", "London", "Berlin", "Singapore"]),
            "years_of_experience": round(yoe, 1),
        },
        "skills": skills,
        "career_history": career,
        "education": edu,
        "certifications": certs,
        "redrob_signals": signals,
    }

if __name__ == "__main__":
    import os
    out_path = os.path.join(os.path.dirname(__file__), "data", "candidates.jsonl.gz")
    print("Generating 100,000 candidates...")
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for i in range(100_000):
            f.write(json.dumps(build_candidate(i)) + "\n")
            if (i + 1) % 10_000 == 0:
                print(f"  {i+1:,} written")
    print(f"Done → {out_path}")
