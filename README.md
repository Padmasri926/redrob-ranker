# Redrob Intelligent Candidate Discovery & Ranking

> **Hackathon submission** — ranks 100,000 candidates against a job description in under 60 seconds on CPU-only hardware, without using any embedding models or network calls.

---

## Results

| Metric | Score |
|---|---|
| NDCG@100 | **0.8526** |
| MAP | **0.6822** |
| MRR | **1.0000** |
| Runtime (100k candidates, CPU) | **~40 seconds** |
| Honeypots in Top 100 | **0** |
| Consulting-only profiles in Top 100 | **0** |

---

## Problem

Given 100,000 candidate profiles and a Senior ML Engineer job description (Search / Ranking / Recommendation / NLP / Embeddings / Vector DB / MLOps), rank and return the top 100 most relevant candidates with human-readable reasoning per candidate.

**Key constraint:** The system must NOT rely on keyword matching alone. A candidate who lists "embeddings" and "vector database" in their skills without any real career evidence must rank below a candidate with actual production retrieval or ranking system experience.

---

## Solution Architecture

```
main.py
└── engine/workflow.py        ← orchestrates all steps
    ├── engine/ingest.py      ← streaming JSONL.GZ reader
    ├── engine/transform.py   ← feature extraction (career fit, consistency, TF-IDF)
    ├── engine/filters.py     ← hard/soft filter gates
    ├── engine/scoring.py     ← multi-signal weighted scorer + penalty engine
    └── engine/metrics.py     ← NDCG / MAP / MRR evaluation
```

---

## Scoring Formula

All sub-scores are normalised to [0, 1] before weighting.

| Signal Group | Weight | Description |
|---|---|---|
| **Career Fit** | 35% | Scans actual job titles + descriptions for 6 domains. Title hit = 2pts, description hit = 1pt. |
| **Skill Signal** | 20% | Skill coverage × consistency discount (skills not backed by career text are penalised) |
| **Seniority** | 15% | Fraction of senior-titled roles (discounted for consulting profiles) |
| **Behavioral Fit** | 20% | All 8 Redrob signals composited |
| **TF-IDF** | 10% | Weak tiebreaker only — cannot be gamed by listing keywords in skills |

### 6 Core Domains (Career Fit)

| Domain | Weight |
|---|---|
| Search / Information Retrieval | 20% |
| Learning to Rank | 20% |
| Recommendation Systems | 20% |
| NLP / Embeddings | 15% |
| Vector Databases | 10% |
| Production ML / MLOps | 15% |

### Penalty Engine

| Penalty | Deduction | Trigger |
|---|---|---|
| Suspected honeypot | −80% | `saved_by_recruiters > 50` OR perfect signals + github ≥ 99 |
| Keyword stuffing | −30% | High skill claims + no career evidence + shallow career |
| Profile inconsistency | −20% | Skills claimed but < 25% appear in career text |
| Consulting-only (no AI depth) | −35% | > 80% consulting companies + career_fit < 0.25 |
| Consulting-only (some AI depth) | −20% | > 80% consulting companies + career_fit ≥ 0.25 |
| Research-only profile | −15% | > 80% researcher/postdoc titles |
| Timeline gap | −8% | Any gap > 6 months between consecutive roles |
| Low response rate | −12% | `recruiter_response_rate` < 0.2 |
| Long notice period | −5% | `notice_period_days` > 90 |
| Inactive candidate | −10% | Last active > 180 days ago |

---

## Feature Engineering

### Why TF-IDF and not embeddings?

- No network access permitted during the hackathon
- Sentence transformer models (~400 MB) would exceed RAM budget at 100k scale
- TF-IDF with bigrams captures multi-word phrases like "learning to rank" and "vector database" as single features
- `sublinear_tf=True` prevents keyword stuffers from gaining unfair advantage through repetition
- TF-IDF is reduced to 10% weight — it acts as a tiebreaker, not the primary signal

### Career Fit vs Keyword Matching

The key innovation is separating **career evidence** from **skill claims**:

- `_career_fit_score()` scans only job titles and descriptions — not the skills list
- `_profile_consistency()` measures what fraction of claimed skills actually appear in career text
- A candidate with 20 AI skills listed but zero AI experience in their career history is heavily penalised

### Behavioral Signal Normalisation

| Signal | Normalisation |
|---|---|
| `recruiter_response_rate` | Direct [0, 1] |
| `github_activity_score` | Divided by 100 |
| `saved_by_recruiters_30d` | Divided by 20 (capped at 1.0) |
| `notice_period_days` | Piecewise linear: ≤30d → 1.0, ≥90d → 0.2 |
| `last_active_date` | Linear decay over 365 days |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/redrob-ranker.git
cd redrob-ranker

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data (replace with real candidates.jsonl.gz if available)
python generate_data.py

# 4. Run the pipeline
python main.py

# 5. Validate output
python validator.py

# 6. Run tests
python -m pytest tests/ -v
```

**Output files:**
- `output/final_submission.csv` — top 100 ranked candidates
- `output/top20_review.csv` — detailed breakdown with sub-scores for top 20
- `output/pipeline.log` — full run log with timing and evaluation metrics

---

## Output Format

`output/final_submission.csv`:
```
rank,candidate_id,score,reasoning
1,cand_010564,26.02,career_fit: 0.53 (search/retrieval, ranking/ltr, ...) | consistency: 88% | ...
```

`output/top20_review.csv`:
```
rank,candidate_id,current_title,current_company,years_of_experience,
final_score,career_fit_score,behavioral_fit_score,consistency_score,explanation
```

---

## Performance

| Step | Time (100k candidates, CPU-only) |
|---|---|
| Ingest | ~3s |
| Hard filter | ~0.1s |
| TF-IDF fit | ~6s |
| Feature extraction (chunked 10k) | ~26s |
| Scoring | ~4s |
| Sort + write | ~0.1s |
| **Total** | **~40s** |

Peak RAM: ~3.5 GB (TF-IDF sparse matrix).

---

## Project Structure

```
redrob-ranker/
├── engine/
│   ├── ingest.py        # Streaming JSONL.GZ reader
│   ├── transform.py     # Feature extraction
│   ├── filters.py       # Hard/soft filter gates
│   ├── scoring.py       # Weighted scorer + penalty engine
│   ├── metrics.py       # NDCG, MAP, MRR
│   └── workflow.py      # Pipeline orchestration
├── tests/
│   └── test_pipeline.py # 20 unit tests
├── notebooks/
│   └── explore_results.ipynb
├── data/
│   ├── candidate_schema.json
│   ├── job_description.md
│   └── submission_spec.md
├── main.py              # Entrypoint
├── generate_data.py     # Synthetic data generator
├── validator.py         # Submission validator
├── audit.py             # Post-ranking audit
└── requirements.txt
```

---

## Audit Results

```
[1] Company-name bonuses    PASS — zero hard-coded company bonuses
[2] Title-name bonuses      PASS — no direct title bonuses
[3] Title-alone leakage     PASS — 98% of top 100 have genuine AI/ML titles
[4] Ranks 80-100 quality    PASS — avg 8.6 YoE, 100% AI titles
[5] Non-AI profiles         PASS — zero consulting/research-only profiles
[6] Honeypot survivors      PASS — zero honeypots in top 100
```

---

## License

MIT License — see [LICENSE](LICENSE)

---

## Author

Built for the **Redrob Intelligent Candidate Discovery & Ranking Hackathon**.
