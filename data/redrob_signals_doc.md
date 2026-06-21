# Redrob Behavioral Signals Documentation

## Signal Definitions

| Signal | Type | Range | Description |
|---|---|---|---|
| open_to_work_flag | boolean | true/false | Candidate has explicitly marked themselves as open to work |
| recruiter_response_rate | float | 0.0–1.0 | Fraction of recruiter messages the candidate responds to |
| interview_completion_rate | float | 0.0–1.0 | Fraction of scheduled interviews the candidate completes |
| github_activity_score | float | 0.0–100.0 | Normalized GitHub contribution score over last 12 months |
| saved_by_recruiters_30d | integer | 0–N | Number of times saved to recruiter shortlists in last 30 days |
| search_appearance_30d | integer | 0–N | Number of times candidate appeared in recruiter searches in last 30 days |
| last_active_date | string | ISO 8601 | Last date candidate was active on the platform |
| notice_period_days | integer | 0–180 | Candidate's current notice period in days |

## Interpretation Guidelines
- `recruiter_response_rate` < 0.2 → penalize (ghosting behavior)
- `interview_completion_rate` < 0.3 → penalize (unreliable)
- `notice_period_days` > 90 → soft penalty (long notice)
- `last_active_date` older than 90 days → penalize (inactive)
- `open_to_work_flag = true` → positive signal
- `github_activity_score` > 70 → strong positive signal for engineering roles
- `saved_by_recruiters_30d` > 5 → market validation signal
