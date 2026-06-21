"""
audit.py — Final ranking system audit.
Run: python audit.py
"""
import json, gzip, re
import pandas as pd

df = pd.read_csv("output/final_submission.csv")

# ── Load full candidate records for top 100 ───────────────────────────────
top_ids = set(df["candidate_id"])
top_map = {}
with gzip.open("data/candidates.jsonl.gz", "rt") as f:
    for line in f:
        c = json.loads(line)
        if c["candidate_id"] in top_ids:
            top_map[c["candidate_id"]] = c

# ── Build flat audit table ────────────────────────────────────────────────
AI_TITLES = re.compile(
    r"\b(ml|machine learning|data scientist|nlp|search|ranking|recommendation|"
    r"retrieval|embeddings|vector|mlops|ai|applied scientist|research engineer|"
    r"platform engineer)\b", re.I
)
CONSULTING_COS = {"accenture","deloitte","mckinsey","bcg","infosys","wipro","tcs","cognizant","capgemini"}
PRODUCT_COS    = {"google","meta","amazon","netflix","spotify","airbnb","uber","linkedin"}

rows = []
for _, row in df.iterrows():
    c = top_map.get(row["candidate_id"], {})
    sig     = c.get("redrob_signals", {})
    career  = c.get("career_history", [])
    skills  = [s.get("name","").lower() for s in c.get("skills",[])]
    current = next((j for j in career if j.get("is_current")), career[-1] if career else {})

    saved     = sig.get("saved_by_recruiters_30d", 0)
    resp      = sig.get("recruiter_response_rate", 0)
    interview = sig.get("interview_completion_rate", 0)
    github    = sig.get("github_activity_score", 0)

    is_honeypot = (
        saved > 50
        or (resp >= 0.98 and interview >= 0.98 and github >= 99)
        or sig.get("_honeypot", False)
    )

    title   = current.get("title", "")
    company = current.get("company", "")
    is_ai_title    = bool(AI_TITLES.search(title))
    is_consulting  = company.lower() in CONSULTING_COS
    is_product     = company.lower() in PRODUCT_COS
    profile_type   = sig.get("_profile_type", "unknown")

    rows.append({
        "rank": row["rank"], "candidate_id": row["candidate_id"],
        "score": row["score"], "title": title, "company": company,
        "yoe": c.get("profile",{}).get("years_of_experience", 0),
        "saved": saved, "resp": resp, "interview": interview, "github": github,
        "skill_count": len(skills), "profile_type": profile_type,
        "is_honeypot": is_honeypot, "is_ai_title": is_ai_title,
        "is_consulting": is_consulting, "is_product": is_product,
    })

adf = pd.DataFrame(rows)

SEP  = "=" * 70
sep  = "-" * 70

print(f"\n{SEP}")
print("  REDROB RANKING SYSTEM — FINAL AUDIT")
print(SEP)

# ── 1. Company-name bonuses ───────────────────────────────────────────────
print("\n[1] COMPANY-NAME BONUS CHECK")
print("    Scanning scoring.py and transform.py for hard-coded company logic...")
bonus_files = ["engine/scoring.py", "engine/transform.py", "engine/filters.py"]
company_bonus_found = False
for fp in bonus_files:
    with open(fp) as fh:
        src = fh.read()
    companies = ["google","meta","amazon","netflix","spotify","linkedin","airbnb"]
    hits = [co for co in companies if f'"{co}"' in src.lower() or f"'{co}'" in src.lower()]
    if hits:
        print(f"    WARNING  {fp}: found company references: {hits}")
        company_bonus_found = True
if not company_bonus_found:
    print("    PASS — No company-name bonuses found in scoring/transform/filters.")

co_dist = adf["company"].value_counts().head(8)
print(f"\n    Company distribution in top 100:")
for co, cnt in co_dist.items():
    bar = "#" * cnt
    print(f"      {co:<20} {cnt:>3}  {bar}")

# ── 2. Title-name bonuses ─────────────────────────────────────────────────
print(f"\n[2] TITLE-NAME BONUS CHECK")
title_bonus_found = False
for fp in bonus_files:
    with open(fp) as fh:
        src = fh.read()
    title_kws = ['"senior"','"staff"','"principal"','"google"','"ranking engineer"']
    hits = [kw for kw in title_kws if kw in src.lower()]
    if hits:
        # _SENIOR_RE in transform is for seniority ratio, not a direct bonus — flag but explain
        print(f"    NOTE  {fp}: title keywords found: {hits} (check if bonus or feature)")
        title_bonus_found = True
if not title_bonus_found:
    print("    PASS — No direct title-name score bonuses found.")

print(f"\n    Title distribution in top 100:")
for t, cnt in adf["title"].value_counts().head(8).items():
    print(f"      {t:<40} {cnt}")

# ── 3. Title-alone leakage ────────────────────────────────────────────────
print(f"\n[3] TITLE-ALONE LEAKAGE CHECK")
ai_pct = adf["is_ai_title"].mean() * 100
print(f"    Candidates with AI/ML title in top 100 : {ai_pct:.0f}%")
non_ai_title = adf[~adf["is_ai_title"]]
if len(non_ai_title):
    print(f"    Candidates WITHOUT AI title            : {len(non_ai_title)}")
    print(non_ai_title[["rank","title","company","score","profile_type"]].to_string(index=False))
else:
    print("    All top-100 candidates have AI/ML-relevant titles.")

# ── 4. Ranks 80-100 quality ───────────────────────────────────────────────
print(f"\n[4] RANKS 80-100 QUALITY CHECK")
tail = adf[adf["rank"] >= 80]
print(f"    Score range  : {tail.score.min():.2f} — {tail.score.max():.2f}")
print(f"    Avg YoE      : {tail.yoe.mean():.1f} yrs")
print(f"    Avg skills   : {tail.skill_count.mean():.1f}")
print(f"    AI titles    : {tail.is_ai_title.mean()*100:.0f}%")
print(f"    Profile types: {dict(tail.profile_type.value_counts())}")
print(f"\n    Sample ranks 80-100:")
print(tail[["rank","title","company","score","yoe"]].to_string(index=False))

# ── 5. Non-AI profiles in top 100 ────────────────────────────────────────
print(f"\n[5] NON-AI PROFILES IN TOP 100")
non_ai = adf[adf["profile_type"].isin(["consulting","research"])]
print(f"    Consulting-only profiles : {len(adf[adf['profile_type']=='consulting'])}")
print(f"    Research-only profiles   : {len(adf[adf['profile_type']=='research'])}")
if len(non_ai):
    print(non_ai[["rank","title","company","score","profile_type"]].to_string(index=False))
else:
    print("    PASS — No pure consulting or research-only profiles in top 100.")

# ── 6. Honeypot check ────────────────────────────────────────────────────
print(f"\n[6] HONEYPOT SURVIVORS IN TOP 100")
hp = adf[adf["is_honeypot"]]
print(f"    Honeypot candidates in top 100: {len(hp)}")
if len(hp):
    print("    FAIL:")
    print(hp[["rank","candidate_id","score","saved","resp","interview","github"]].to_string(index=False))
else:
    print("    PASS — Zero honeypots survived into top 100.")

# ── Score distribution ───────────────────────────────────────────────────
print(f"\n[7] SCORE DISTRIBUTION BY BUCKET")
print(f"    {'Bucket':<15} {'Avg':>6}  {'Min':>6}  {'Max':>6}  {'AI%':>5}")
buckets = [(1,10),(11,25),(26,50),(51,75),(76,100)]
for lo, hi in buckets:
    sub = adf[(adf["rank"]>=lo) & (adf["rank"]<=hi)]
    ai_p = sub.is_ai_title.mean()*100
    print(f"    Ranks {lo:>3}-{hi:<3}     {sub.score.mean():>6.2f}  "
          f"{sub.score.min():>6.2f}  {sub.score.max():>6.2f}  {ai_p:>4.0f}%")

print(f"\n{SEP}\n")
