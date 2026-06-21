import re
import logging
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# 6 core domains we look for in job titles and descriptions
DOMAIN_PATTERNS = {
    "search_retrieval": [
        "information retrieval", "search engine", "search system", "search ranking",
        "search relevance", "query understanding", "document retrieval",
        "inverted index", "elasticsearch", "opensearch", "solr", "lucene",
        "semantic search", "dense retrieval", "sparse retrieval", "bm25",
    ],
    "ranking_ltr": [
        "learning to rank", "ranking model", "ranking system", "ltr",
        "pointwise", "pairwise", "listwise", "lambdamart",
        "ranking pipeline", "result ranking", "candidate ranking",
    ],
    "recommendation": [
        "recommendation system", "recommender", "collaborative filtering",
        "content-based filtering", "matrix factorization", "two-tower",
        "candidate generation", "item retrieval", "personalization",
        "feed ranking", "ads ranking", "click-through rate", "ctr prediction",
    ],
    "nlp_embeddings": [
        "natural language processing", "nlp", "text classification",
        "named entity recognition", "embeddings", "word2vec", "bert",
        "sentence transformer", "transformer", "language model",
        "dense vector", "text embedding", "faiss", "annoy",
        "approximate nearest neighbor",
    ],
    "vector_db": [
        "vector database", "vector store", "pinecone", "weaviate", "milvus",
        "qdrant", "chroma", "pgvector", "vector search", "similarity search",
    ],
    "production_ml": [
        "production ml", "ml pipeline", "model serving", "model deployment",
        "mlops", "feature store", "online inference", "real-time serving",
        "a/b test", "a/b testing", "model monitoring", "mlflow", "kubeflow",
        "sagemaker", "model registry", "ndcg", "mrr", "offline evaluation",
    ],
}

# Flat list of all domain terms used as the TF-IDF query
ALL_TERMS = [t for terms in DOMAIN_PATTERNS.values() for t in terms]
JD_QUERY  = " ".join(ALL_TERMS + ["python", "pytorch", "tensorflow", "scikit-learn", "spark"])

_SENIOR_RE     = re.compile(r"\b(staff|principal|senior|lead|head|director|vp|chief|architect)\b", re.I)
_RESEARCH_RE   = re.compile(r"\b(researcher|phd|postdoc|intern|assistant|graduate)\b", re.I)
_CONSULTING_RE = re.compile(r"\b(accenture|deloitte|mckinsey|bcg|infosys|wipro|tcs|cognizant|capgemini)\b", re.I)
DATE_FMTS      = ["%Y-%m-%d", "%Y-%m", "%Y"]


def _parse_date(s):
    if not s:
        return None
    for fmt in DATE_FMTS:
        try:
            return datetime.strptime(s[:len(fmt)], fmt)
        except ValueError:
            pass
    return None


def build_text(c: dict) -> str:
    """All candidate text joined — used for TF-IDF corpus."""
    p = c.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    parts += [s.get("name", "") for s in c.get("skills", [])]
    parts += [j.get("title", "") + " " + j.get("description", "") for j in c.get("career_history", [])]
    parts += [cert.get("name", "") for cert in c.get("certifications", [])]
    parts += [e.get("field", "") for e in c.get("education", [])]
    return " ".join(filter(None, parts)).lower()


def _career_text_only(career: list) -> str:
    """Only job titles + descriptions — no skills padding."""
    parts = [j.get("title", "") + " " + j.get("description", "") for j in career]
    return " ".join(filter(None, parts)).lower()


def _career_fit_score(career: list) -> dict:
    """
    Primary signal: scan actual job titles and descriptions.
    Title match = 2pts, description match = 1pt, cap 6pts per domain.
    Returns per-domain scores + combined career_fit.
    """
    scores = {d: 0.0 for d in DOMAIN_PATTERNS}
    for job in career:
        title = (job.get("title") or "").lower()
        desc  = (job.get("description") or "").lower()
        for domain, terms in DOMAIN_PATTERNS.items():
            scores[domain] += sum(2 for t in terms if t in title)
            scores[domain] += sum(1 for t in terms if t in desc)

    for d in scores:
        scores[d] = min(scores[d] / 6.0, 1.0)

    weights = {
        "search_retrieval": 0.20, "ranking_ltr": 0.20, "recommendation": 0.20,
        "nlp_embeddings":   0.15, "vector_db":   0.10, "production_ml":  0.15,
    }
    scores["career_fit"] = sum(scores[d] * weights[d] for d in weights)
    return scores


def _profile_consistency(c: dict, career_text: str) -> float:
    """Fraction of claimed target skills that appear in career text."""
    all_terms = set(ALL_TERMS)
    claimed = [s.get("name", "").lower() for s in c.get("skills", [])
               if s.get("name", "").lower() in all_terms]
    if not claimed:
        return 0.5
    return sum(1 for sk in claimed if sk in career_text) / len(claimed)


def _career_features(career: list) -> dict:
    """Seniority, consulting, research ratios + timeline gaps."""
    if not career:
        return {"seniority_score": 0.0, "consulting_ratio": 0.0,
                "research_ratio": 0.0, "has_timeline_gap": False, "total_months": 0}

    senior = research = consulting = 0
    intervals = []
    for job in career:
        title   = job.get("title", "")
        company = job.get("company", "")
        if _SENIOR_RE.search(title):     senior    += 1
        if _RESEARCH_RE.search(title):   research  += 1
        if _CONSULTING_RE.search(company): consulting += 1
        start = _parse_date(job.get("start_date"))
        end   = _parse_date(job.get("end_date")) or datetime.now()
        if start and end >= start:
            intervals.append((start, end))

    intervals.sort()
    total_months = max(sum((e - s).days / 30 for s, e in intervals), 1)
    has_gap = any((intervals[i][0] - intervals[i-1][1]).days > 180 for i in range(1, len(intervals)))
    n = len(career)
    return {
        "seniority_score":  min(senior    / n, 1.0),
        "consulting_ratio": min(consulting / n, 1.0),
        "research_ratio":   min(research   / n, 1.0),
        "has_timeline_gap": has_gap,
        "total_months":     total_months,
    }


def _skill_depth(skills: list) -> dict:
    """Coverage and average years for target skills."""
    all_terms = set(ALL_TERMS)
    matches = [s for s in skills if s.get("name", "").lower() in all_terms]
    if not matches:
        return {"skill_coverage": 0.0, "avg_skill_years": 0.0, "skill_count": 0}
    return {
        "skill_coverage":  min(len(matches) / 20, 1.0),
        "avg_skill_years": float(np.mean([s.get("years", 0) for s in matches])),
        "skill_count":     len(matches),
    }


def _keyword_stuffing(c: dict, career_text: str) -> float:
    """High skill claims with almost no career evidence AND shallow career."""
    total_months = _career_features(c.get("career_history", []))["total_months"]
    if total_months >= 12:
        return 0.0
    skill_hits  = sum(1 for s in c.get("skills", []) if s.get("name", "").lower() in set(ALL_TERMS))
    if skill_hits == 0:
        return 0.0
    career_hits = sum(1 for t in ALL_TERMS if t in career_text)
    return min(max(0.0, skill_hits - career_hits) / skill_hits, 1.0)


class FeatureExtractor:
    """Fits TF-IDF on the full candidate corpus."""

    def __init__(self, max_features=8000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=(1, 2),
            sublinear_tf=True, min_df=2, dtype=np.float32,
        )

    def fit(self, texts: list) -> None:
        logger.info("Fitting TF-IDF on %d texts ...", len(texts))
        self.vectorizer.fit(texts)
        self._jd_vec = self.vectorizer.transform([JD_QUERY])
        logger.info("TF-IDF vocab size: %d", len(self.vectorizer.vocabulary_))
