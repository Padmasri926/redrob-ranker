import csv
import logging
import os
import re
import time
from datetime import datetime

from sklearn.metrics.pairwise import cosine_similarity

from engine.filters  import hard_filter, soft_filter
from engine.ingest   import stream_candidates
from engine.metrics  import evaluate_ranking
from engine.scoring  import score_candidate
from engine.transform import (
    FeatureExtractor, build_text, _career_text_only,
    _career_features, _career_fit_score, _skill_depth,
    _profile_consistency, _keyword_stuffing,
)

logger = logging.getLogger(__name__)

CANDIDATES_FILE = "data/candidates.jsonl.gz"
SUBMISSION_FILE = "output/final_submission.csv"
REVIEW_FILE     = "output/top20_review.csv"
TOP_N           = 100
TOP_REVIEW      = 20
_NOW            = datetime.now()

DOMAIN_LABELS = {
    "search_retrieval": "Search / Information Retrieval experience",
    "ranking_ltr":      "Ranking / Learning-to-Rank experience",
    "recommendation":   "Recommendation systems experience",
    "nlp_embeddings":   "NLP / Embeddings experience",
    "vector_db":        "Vector database experience",
    "production_ml":    "Production ML / MLOps experience",
}


def _setup_logging():
    os.makedirs("output", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            logging.FileHandler("output/pipeline.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def _current_role(c: dict) -> tuple:
    career = c.get("career_history", [])
    if not career:
        return "", ""
    job = next((j for j in career if j.get("is_current")), career[-1])
    return job.get("title", ""), job.get("company", "")


def _behavioral_score(sig: dict) -> float:
    """Compute behavioral fit score from Redrob signals."""
    open_flag = 0.15 if sig.get("open_to_work_flag") else 0.0
    resp      = min(max(sig.get("recruiter_response_rate",  0.5), 0), 1)
    interview = min(max(sig.get("interview_completion_rate", 0.5), 0), 1)
    github    = min(max(sig.get("github_activity_score", 0) / 100, 0), 1)
    saved     = min(sig.get("saved_by_recruiters_30d", 0) / 20, 1)
    try:
        days   = (_NOW - datetime.strptime(sig.get("last_active_date","")[:10], "%Y-%m-%d")).days
        recency = max(0.0, 1.0 - days / 365)
    except Exception:
        recency = 0.5
    notice_days = sig.get("notice_period_days", 30)
    notice = 1.0 if notice_days <= 30 else (0.2 if notice_days >= 90
             else 1.0 - 0.8 * (notice_days - 30) / 60)
    return min(open_flag + 0.20*resp + 0.15*interview + 0.20*github
               + 0.10*saved + 0.10*recency + 0.10*notice, 1.0)


def _build_reasons(c: dict) -> list:
    """Human-readable bullet points explaining why a candidate ranked."""
    f   = c.get("_features", {})
    sig = c.get("redrob_signals", {})
    reasons = []

    for domain, label in DOMAIN_LABELS.items():
        if f.get(domain, 0.0) >= 0.3:
            reasons.append(label)

    if f.get("skill_count", 0) >= 3:
        reasons.append(f"{f['skill_count']} relevant skills (avg {f.get('avg_skill_years',0):.1f} yrs)")

    if f.get("seniority_score", 0.0) >= 0.5:
        reasons.append("Senior-level career progression")

    if f.get("yoe", 0) >= 5:
        reasons.append(f"{f['yoe']:.0f} years of experience")

    if sig.get("open_to_work_flag"):
        reasons.append("Open to work")
    if sig.get("recruiter_response_rate", 0) >= 0.7:
        reasons.append(f"High recruiter response rate ({sig['recruiter_response_rate']:.0%})")
    if sig.get("github_activity_score", 0) >= 60:
        reasons.append(f"Active GitHub ({sig['github_activity_score']:.0f}/100)")
    if sig.get("notice_period_days", 999) <= 30:
        reasons.append("Available immediately (notice <= 30 days)")
    if sig.get("saved_by_recruiters_30d", 0) >= 5:
        reasons.append(f"Saved by {sig['saved_by_recruiters_30d']} recruiters in last 30 days")
    if f.get("profile_consistency", 0) >= 0.75:
        reasons.append(f"High profile consistency ({f['profile_consistency']:.0%} skills backed by career)")

    if "penalties:" in c.get("_reasoning", ""):
        pen = c["_reasoning"].split("penalties:")[-1].strip()
        reasons.append(f"NOTE - penalties: {pen}")

    return reasons or ["No strong domain signals detected"]


def _print_top20(top20: list) -> None:
    print("\n" + "=" * 70)
    print(" TOP 20 CANDIDATE REVIEW")
    print("=" * 70)
    for rank, c in enumerate(top20, 1):
        f   = c.get("_features", {})
        sig = c.get("redrob_signals", {})
        title, company = _current_role(c)
        print(f"\nRank {rank}")
        print(f"  Candidate : {c['candidate_id']}")
        print(f"  Title     : {title or 'N/A'}")
        print(f"  Company   : {company or 'N/A'}")
        print(f"  YoE       : {f.get('yoe', 0):.1f} years")
        print(f"  Score     : {c.get('_score', 0):.2f} / 100")
        print(f"  career_fit     = {f.get('career_fit', 0):.3f}")
        print(f"  behavioral_fit = {_behavioral_score(sig):.3f}")
        print(f"  consistency    = {f.get('profile_consistency', 0):.3f}")
        print("  Reasons:")
        for r in _build_reasons(c):
            print(f"    * {r}")
        print("-" * 70)
    print()


def _write_top20_review(top20: list) -> None:
    fields = ["rank", "candidate_id", "current_title", "current_company",
              "years_of_experience", "final_score",
              "career_fit_score", "behavioral_fit_score", "consistency_score", "explanation"]
    with open(REVIEW_FILE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for rank, c in enumerate(top20, 1):
            f = c.get("_features", {})
            title, company = _current_role(c)
            w.writerow({
                "rank": rank,
                "candidate_id": c["candidate_id"],
                "current_title": title,
                "current_company": company,
                "years_of_experience": f.get("yoe", 0),
                "final_score": c.get("_score", 0.0),
                "career_fit_score":    round(f.get("career_fit", 0.0), 4),
                "behavioral_fit_score": round(_behavioral_score(c.get("redrob_signals", {})), 4),
                "consistency_score":   round(f.get("profile_consistency", 0.0), 4),
                "explanation": " | ".join(_build_reasons(c)),
            })
    logger.info("Top-20 review written -> %s", REVIEW_FILE)


def _diagnostic_report(top: list) -> None:
    patterns = {
        "Consulting profiles":      re.compile(r"\b(consultant|consulting|advisor)\b", re.I),
        "Search Engineers":         re.compile(r"\b(search engineer|search|information retrieval)\b", re.I),
        "Ranking Engineers":        re.compile(r"\b(ranking engineer|ranking|learning to rank)\b", re.I),
        "Recommendation Engineers": re.compile(r"\b(recommendation|recommender|recsys)\b", re.I),
        "NLP / ML Engineers":       re.compile(r"\b(nlp|ml engineer|machine learning|applied scientist|ai engineer|mlops)\b", re.I),
    }
    print("\n" + "-" * 50)
    print(" TOP-100 ROLE DIAGNOSTIC")
    print("-" * 50)
    for label, pat in patterns.items():
        count = sum(1 for c in top if pat.search(
            " ".join([j.get("title", "") for j in c.get("career_history", [])])
        ))
        print(f"  {label:<35} {count:>3}")
    print("-" * 50 + "\n")


def _write_submission(top: list) -> None:
    with open(SUBMISSION_FILE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "candidate_id", "score", "reasoning"])
        w.writeheader()
        for rank, c in enumerate(top, 1):
            w.writerow({
                "rank": rank,
                "candidate_id": c["candidate_id"],
                "score": c.get("_score", 0.0),
                "reasoning": c.get("_reasoning", ""),
            })
    logger.info("Submission written -> %s", SUBMISSION_FILE)


def _self_evaluate(scored: list) -> None:
    if not scored[0].get("redrob_signals", {}).get("_profile_type"):
        return
    labels = [1 if c.get("redrob_signals", {}).get("_profile_type") in ("senior", "mid") else 0
              for c in scored[:1000]]
    scores = [c.get("_score", 0.0) for c in scored[:1000]]
    m = evaluate_ranking(scores, labels, k=100)
    logger.info("Self-eval: NDCG@100=%.4f  MAP=%.4f  MRR=%.4f", m["ndcg@100"], m["map"], m["mrr"])


def run_pipeline() -> None:
    _setup_logging()
    t0 = time.time()
    logger.info("=== Redrob Ranking Pipeline START ===")

    # Step 1: Ingest
    candidates = list(stream_candidates(CANDIDATES_FILE))
    logger.info("Ingested %d candidates in %.1fs", len(candidates), time.time() - t0)

    # Step 2: Hard filter
    candidates = hard_filter(candidates)
    logger.info("%d candidates after hard filter", len(candidates))

    # Step 3: TF-IDF fit
    t1 = time.time()
    extractor = FeatureExtractor(max_features=8000)
    texts = [build_text(c) for c in candidates]
    extractor.fit(texts)

    # Step 4: Extract features in chunks of 10k
    featured = []
    for i in range(0, len(candidates), 10_000):
        chunk       = candidates[i: i + 10_000]
        chunk_texts = texts[i: i + 10_000]
        sims = cosine_similarity(
            extractor.vectorizer.transform(chunk_texts),
            extractor._jd_vec
        ).flatten()

        for c, sim in zip(chunk, sims):
            career = c.get("career_history", [])
            career_text = _career_text_only(career)
            c["_features"] = {
                "tfidf_jd_sim":      float(sim),
                "yoe":               float(c.get("profile", {}).get("years_of_experience") or 0),
                "stuffing_penalty":  _keyword_stuffing(c, career_text),
                "profile_consistency": _profile_consistency(c, career_text),
                **_career_features(career),
                **_skill_depth(c.get("skills", [])),
                **_career_fit_score(career),
            }
            featured.append(c)
    logger.info("Feature extraction done in %.1fs", time.time() - t1)

    # Step 5: Score + soft filter
    t2 = time.time()
    scored = [score_candidate(c) for c in featured]
    scored = soft_filter(scored)
    logger.info("Scoring done in %.1fs", time.time() - t2)

    # Step 6: Sort, write, display
    scored.sort(key=lambda c: c.get("_score", 0.0), reverse=True)
    top = scored[:TOP_N]

    _self_evaluate(scored)
    _write_submission(top)
    _diagnostic_report(top)
    _print_top20(top[:TOP_REVIEW])
    _write_top20_review(top[:TOP_REVIEW])

    logger.info("=== Pipeline COMPLETE in %.1fs ===", time.time() - t0)
    logger.info("Outputs: %s | %s | output/pipeline.log", SUBMISSION_FILE, REVIEW_FILE)
