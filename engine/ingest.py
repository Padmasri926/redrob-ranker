import gzip
import json
import logging

logger = logging.getLogger(__name__)


def stream_candidates(path: str):
    ok = bad = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not record.get("candidate_id"):
                bad += 1
                continue
            ok += 1
            yield record
    logger.info("Ingested %d candidates (%d skipped)", ok, bad)


def load_candidates(path: str) -> list:
    return list(stream_candidates(path))
