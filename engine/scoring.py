import logging
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

_NOW          = datetime.now()
_YOE_CAP      = 12.0
_NOTICE_GOOD  = 30
_NOTICE_BAD   = 90
_INACTIVE_DAYS = 90

# Score weights (must sum to 1.0)
W_CAREER    = 0.35
W_SKILL     = 0.20
W_SENIORITY = 0.15
W_BEHAVIOR  = 0.20
W_TFIDF     = 0.10


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(v)))


def _yoe_score(yoe):
    return _clamp(np.log1p(yoe) / np.log1p(_YOE_CAP))


def _notice_score(days):
    if days <= _NOTICE_GOOD: return 1.0
    if days >= _NOTICE_BAD:  return 0.2
    return 1.0 - 0.8 * (days - _NOTICE_GOOD) / (_NOTICE_BAD - _NOTICE_GOOD)


def _recency_score(date_str):
    try:
        days = (_NOW - datetime.strptime(date_str[:10], "%Y-%m-%d")).days
        return _clamp(1.0 - days / 365)
    except Exception:
        return 0.5


def _is_honeypot(sig):
    return (
        sig.get("saved_by_recruiters_30d", 0) > 50
        or (sig.get("recruiter_response_rate", 0) >= 0.98
            and sig.get("interview_completion_rate", 0) >= 0.98
            and sig.get("github_activity_score", 0) >= 99)
    )


def _edu_bonus(education):
    bonus = 0.0
    for e in education:
        d = (e.get("degree") or "").lower()
        if "phd" in d or "doctorate" in d:          bonus += 0.30
        elif any(x in d for x in ("master", "ms", "m.tech", "msc")): bonus += 0.15
        elif any(x in d for x in ("bachelor", "b.tech", "be", "bsc")): bonus += 0.05
    return _clamp(bonus)


def _cert_bonus(certs):
    keywords = {"aws ml", "gcp ml", "deep learning", "mlops", "machine learning"}
    return _clamp(sum(0.1 for c in certs if any(k in (c.get("name") or "").lower() for k in keywords)))


def score_candidate(c: dict) -> dict:
    f   = c.get("_features", {})
    sig = c.get("redrob_signals", {})
    career = c.get("career_history", [])

    # Career fit — primary signal (35%)
    career_fit  = _clamp(f.get("career_fit", 0.0))
    consistency = _clamp(f.get("profile_consistency", 0.5))

    # Skill signal (20%) — discounted by consistency
    skill_raw    = 0.40 * _clamp(f.get("skill_coverage", 0.0)) \
                 + 0.30 * _clamp(f.get("avg_skill_years", 0.0) / 5.0) \
                 + 0.30 * _yoe_score(f.get("yoe", 0.0))
    skill_signal = _clamp(skill_raw * consistency)

    # Seniority (15%) — discounted for consulting profiles
    consulting_ratio = f.get("consulting_ratio", 0.0)
    seniority_base   = f.get("seniority_score", 0.0) - 0.4 * f.get("research_ratio", 0.0)
    seniority        = _clamp(seniority_base * (1.0 - 0.7 * consulting_ratio))

    # Behavioral fit (20%)
    behavioral = _clamp(
        (0.15 if sig.get("open_to_work_flag") else 0.0)
        + 0.20 * _clamp(sig.get("recruiter_response_rate",  0.5))
        + 0.15 * _clamp(sig.get("interview_completion_rate", 0.5))
        + 0.20 * _clamp(sig.get("github_activity_score", 0) / 100)
        + 0.10 * _clamp(sig.get("saved_by_recruiters_30d", 0) / 20)
        + 0.10 * _recency_score(sig.get("last_active_date", ""))
        + 0.10 * _notice_score(sig.get("notice_period_days", 30))
    )

    # TF-IDF (10%) — weak tiebreaker
    tfidf = _clamp(f.get("tfidf_jd_sim", 0.0) * 3.5)

    # Small production bonus
    prod_bonus = _clamp(0.5 * _edu_bonus(c.get("education", []))
                      + 0.5 * _cert_bonus(c.get("certifications", [])))

    raw = (W_CAREER    * career_fit
         + W_SKILL     * skill_signal
         + W_SENIORITY * seniority
         + W_BEHAVIOR  * behavioral
         + W_TFIDF     * tfidf
         + 0.05        * prod_bonus)

    # Penalties
    penalties = []
    total_pen = 0.0

    if _is_honeypot(sig):
        total_pen += 0.80; penalties.append("suspected honeypot")

    if f.get("stuffing_penalty", 0.0) > 0.5:
        total_pen += 0.30; penalties.append("keyword stuffing")

    if consistency < 0.25 and f.get("skill_count", 0) >= 5:
        total_pen += 0.20; penalties.append("profile inconsistency")

    if consulting_ratio > 0.8 and len(career) >= 1:
        if career_fit < 0.25:
            total_pen += 0.35; penalties.append("consulting-only (no AI/ML depth)")
        else:
            total_pen += 0.20; penalties.append("consulting-only (some AI/ML depth)")

    if f.get("research_ratio", 0.0) > 0.8 and len(career) >= 2:
        total_pen += 0.15; penalties.append("research-only profile")

    if f.get("has_timeline_gap"):
        total_pen += 0.08; penalties.append("timeline gap")

    if sig.get("recruiter_response_rate", 1.0) < 0.2:
        total_pen += 0.12; penalties.append("low response rate")

    if sig.get("notice_period_days", 0) > _NOTICE_BAD:
        total_pen += 0.05; penalties.append("long notice period")

    try:
        last = datetime.strptime(sig.get("last_active_date", "")[:10], "%Y-%m-%d")
        if (_NOW - last).days > _INACTIVE_DAYS * 2:
            total_pen += 0.10; penalties.append("inactive")
    except Exception:
        pass

    final_score = round(_clamp(raw - total_pen) * 100, 4)

    # Reasoning
    domains = ["search_retrieval", "ranking_ltr", "recommendation",
               "nlp_embeddings", "vector_db", "production_ml"]
    hits = [d.replace("_", "/") for d in domains if f.get(d, 0.0) > 0.3]

    reasoning = " | ".join([
        f"career_fit: {career_fit:.2f} ({', '.join(hits) or 'none'})",
        f"consistency: {consistency:.0%}",
        f"skill_signal: {skill_signal:.2f} ({f.get('skill_count', 0)} skills)",
        f"seniority: {seniority:.0%}",
        f"behavioral: {behavioral:.2f} | github={sig.get('github_activity_score',0):.0f} "
        f"resp={sig.get('recruiter_response_rate',0):.0%} notice={sig.get('notice_period_days',0)}d",
        f"tfidf: {tfidf:.2f}",
        f"YoE: {f.get('yoe', 0):.1f}yrs",
    ] + ([f"penalties: {'; '.join(penalties)}"] if penalties else []))

    c["_score"]     = final_score
    c["_reasoning"] = reasoning
    return c
