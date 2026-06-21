# Submission Specification

## Output File: final_submission.csv

### Columns
| Column | Type | Description |
|---|---|---|
| rank | integer | 1-based rank (1 = best match) |
| candidate_id | string | Unique candidate identifier |
| score | float | Final composite score (0.0–100.0) |
| reasoning | string | Human-readable explanation of ranking |

### Rules
- Submit exactly 100 candidates
- Rank must be unique integers from 1 to 100
- Score must be between 0 and 100
- Reasoning must be non-empty string per candidate
- CSV must have header row
- File encoding: UTF-8
