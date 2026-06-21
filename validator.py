"""
validator.py — Official submission validator.
Checks every rule from data/submission_spec.md before final submission.
Run: python validator.py
"""
import pandas as pd
import json, gzip, sys

SUBMISSION = "output/final_submission.csv"
CANDIDATES = "data/candidates.jsonl.gz"

errors   = []
warnings = []
passed   = []

SEP = "=" * 65

def ok(msg):   passed.append(f"  PASS  {msg}")
def warn(msg): warnings.append(f"  WARN  {msg}")
def fail(msg): errors.append(f"  FAIL  {msg}")

# ── Load submission ───────────────────────────────────────────────────────
try:
    df = pd.read_csv(SUBMISSION)
    ok(f"File readable: {SUBMISSION}")
except Exception as e:
    fail(f"Cannot read submission: {e}")
    sys.exit(1)

# ── Rule 1: Exactly 100 rows ──────────────────────────────────────────────
if len(df) == 100:
    ok("Exactly 100 candidates")
else:
    fail(f"Expected 100 rows, got {len(df)}")

# ── Rule 2: Required columns ──────────────────────────────────────────────
required = {"rank", "candidate_id", "score", "reasoning"}
missing_cols = required - set(df.columns)
if not missing_cols:
    ok("All required columns present: rank, candidate_id, score, reasoning")
else:
    fail(f"Missing columns: {missing_cols}")

# ── Rule 3: Ranks are unique integers 1–100 ───────────────────────────────
ranks = sorted(df["rank"].tolist())
if ranks == list(range(1, 101)):
    ok("Ranks are unique integers 1–100")
else:
    fail(f"Rank sequence invalid: {ranks[:5]}...{ranks[-5:]}")

# ── Rule 4: Scores in [0, 100] ────────────────────────────────────────────
out_of_range = df[(df["score"] < 0) | (df["score"] > 100)]
if len(out_of_range) == 0:
    ok(f"All scores in [0, 100]  (min={df.score.min():.2f}, max={df.score.max():.2f})")
else:
    fail(f"{len(out_of_range)} scores outside [0, 100]")

# ── Rule 5: Scores are descending ────────────────────────────────────────
scores = df.sort_values("rank")["score"].tolist()
if scores == sorted(scores, reverse=True):
    ok("Scores are strictly descending by rank")
else:
    fail("Scores are NOT descending — ranking order is inconsistent")

# ── Rule 6: No empty reasoning ────────────────────────────────────────────
empty_reasoning = df[df["reasoning"].isna() | (df["reasoning"].str.strip() == "")]
if len(empty_reasoning) == 0:
    ok("All 100 candidates have non-empty reasoning")
else:
    fail(f"{len(empty_reasoning)} candidates have empty reasoning")

# ── Rule 7: Unique candidate IDs ─────────────────────────────────────────
if df["candidate_id"].nunique() == len(df):
    ok("All candidate_ids are unique")
else:
    dupes = df[df["candidate_id"].duplicated()]["candidate_id"].tolist()
    fail(f"Duplicate candidate_ids: {dupes}")

# ── Rule 8: All candidate IDs exist in source data ───────────────────────
top_ids = set(df["candidate_id"])
found_ids = set()
with gzip.open(CANDIDATES, "rt") as f:
    for line in f:
        c = json.loads(line)
        if c["candidate_id"] in top_ids:
            found_ids.add(c["candidate_id"])
missing_ids = top_ids - found_ids
if not missing_ids:
    ok("All 100 candidate_ids exist in candidates.jsonl.gz")
else:
    fail(f"{len(missing_ids)} candidate_ids not found in source: {list(missing_ids)[:5]}")

# ── Rule 9: No honeypots ──────────────────────────────────────────────────
honeypots = []
candidate_map = {}
with gzip.open(CANDIDATES, "rt") as f:
    for line in f:
        c = json.loads(line)
        if c["candidate_id"] in top_ids:
            candidate_map[c["candidate_id"]] = c

for cid, c in candidate_map.items():
    sig = c.get("redrob_signals", {})
    saved     = sig.get("saved_by_recruiters_30d", 0)
    resp      = sig.get("recruiter_response_rate", 0)
    interview = sig.get("interview_completion_rate", 0)
    github    = sig.get("github_activity_score", 0)
    if saved > 50 or (resp >= 0.98 and interview >= 0.98 and github >= 99):
        honeypots.append(cid)

if not honeypots:
    ok("Zero honeypot candidates in top 100")
else:
    fail(f"{len(honeypots)} honeypot(s) survived: {honeypots}")

# ── Rule 10: No pure consulting profiles ─────────────────────────────────
import re
CONSULTING_RE = re.compile(
    r"\b(accenture|deloitte|mckinsey|bcg|bain|infosys|wipro|tcs|cognizant|capgemini)\b", re.I
)
SENIOR_CONS_TITLE_RE = re.compile(r"\b(consultant|consulting|advisor)\b", re.I)

pure_consulting = []
for cid, c in candidate_map.items():
    career = c.get("career_history", [])
    if not career:
        continue
    total = len(career)
    cons  = sum(1 for j in career if CONSULTING_RE.search(j.get("company", "")))
    if cons / total > 0.8 and total >= 1:
        current = next((j for j in career if j.get("is_current")), career[-1])
        if SENIOR_CONS_TITLE_RE.search(current.get("title", "")):
            pure_consulting.append((cid, current.get("title"), current.get("company")))

if not pure_consulting:
    ok("No pure consulting-only profiles in top 100")
else:
    fail(f"{len(pure_consulting)} consulting profile(s) found: {pure_consulting}")

# ── Rule 11: Score gradient is smooth ────────────────────────────────────
buckets = [(1,10),(11,25),(26,50),(51,75),(76,100)]
avgs = []
for lo, hi in buckets:
    sub = df[(df["rank"] >= lo) & (df["rank"] <= hi)]
    avgs.append(sub["score"].mean())
if avgs == sorted(avgs, reverse=True):
    ok("Score gradient is smooth across rank buckets")
    for (lo, hi), avg in zip(buckets, avgs):
        passed.append(f"         Ranks {lo:>3}-{hi:<3}  avg={avg:.2f}")
else:
    warn("Score gradient has a non-monotonic bucket — check distribution")

# ── Rule 12: Reasoning quality spot-check ────────────────────────────────
expected_keys = ["career_fit", "consistency", "behavioral"]
top5 = df[df["rank"] <= 5]
missing_keys = []
for _, row in top5.iterrows():
    r = row["reasoning"]
    for k in expected_keys:
        if k not in r:
            missing_keys.append(f"rank {row['rank']} missing '{k}'")
if not missing_keys:
    ok("Top-5 reasoning strings contain all expected keys (career_fit, consistency, behavioral)")
else:
    warn(f"Reasoning gaps: {missing_keys}")

# ── Print report ──────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  OFFICIAL SUBMISSION VALIDATOR")
print(SEP)

print(f"\n  Checks passed  : {len(passed)}")
print(f"  Warnings       : {len(warnings)}")
print(f"  Errors         : {len(errors)}")

print(f"\n--- PASSED ({len(passed)}) ---")
for m in passed:
    print(m)

if warnings:
    print(f"\n--- WARNINGS ({len(warnings)}) ---")
    for m in warnings:
        print(m)

if errors:
    print(f"\n--- ERRORS ({len(errors)}) ---")
    for m in errors:
        print(m)
    print(f"\n{SEP}")
    print("  VERDICT: NOT READY — fix errors above before submitting")
    print(SEP)
    sys.exit(1)
else:
    print(f"\n{SEP}")
    print("  VERDICT: SUBMISSION READY")
    print(f"  File  : {SUBMISSION}")
    print(f"  Rows  : {len(df)}")
    print(f"  Score : {df.score.max():.2f} (rank 1)  ->  {df.score.min():.2f} (rank 100)")
    print(SEP)
