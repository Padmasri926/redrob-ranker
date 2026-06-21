import logging
from datetime import datetime

logger = logging.getLogger(__name__)
_NOW = datetime.now()


def hard_filter(candidates: list) -> list:
    """Remove candidates with no profile text, skills, or career history."""
    result = []
    for c in candidates:
        if not c.get("candidate_id"):
            continue
        has_content = (
            c.get("skills")
            or c.get("career_history")
            or c.get("profile", {}).get("headline")
            or c.get("profile", {}).get("summary")
        )
        if has_content:
            result.append(c)

    removed = len(candidates) - len(result)
    if removed:
        logger.info("Hard filter removed %d empty candidates", removed)
    return result


def soft_filter(candidates: list) -> list:
    """Zero out honeypots. Penalise profiles inactive > 2 years."""
    suppressed = 0
    for c in candidates:
        sig = c.get("redrob_signals", {})
        saved     = sig.get("saved_by_recruiters_30d", 0)
        resp      = sig.get("recruiter_response_rate", 0)
        interview = sig.get("interview_completion_rate", 0)
        github    = sig.get("github_activity_score", 0)

        if saved > 50 or (resp >= 0.98 and interview >= 0.98 and github >= 99):
            c["_score"]     = 0.0
            c["_reasoning"] = c.get("_reasoning", "") + " | SUPPRESSED: honeypot"
            suppressed += 1

        try:
            last = datetime.strptime(sig.get("last_active_date", "")[:10], "%Y-%m-%d")
            if (_NOW - last).days > 730:
                c["_score"] = max(c.get("_score", 0) - 20, 0)
        except Exception:
            pass

    if suppressed:
        logger.info("Soft filter suppressed %d honeypot candidates", suppressed)
    return candidates
