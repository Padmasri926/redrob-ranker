import numpy as np


def dcg_at_k(relevances, k):
    r = np.array(relevances[:k], dtype=float)
    if r.size == 0:
        return 0.0
    return float(np.sum(r / np.log2(np.arange(2, r.size + 2))))


def ndcg_at_k(relevances, k):
    ideal = dcg_at_k(sorted(relevances, reverse=True), k)
    return dcg_at_k(relevances, k) / ideal if ideal else 0.0


def average_precision(relevances):
    hits = total = 0
    for i, rel in enumerate(relevances, 1):
        if rel:
            hits  += 1
            total += hits / i
    return total / hits if hits else 0.0


def reciprocal_rank(relevances):
    for i, rel in enumerate(relevances, 1):
        if rel:
            return 1.0 / i
    return 0.0


def mean_average_precision(ranked_lists):
    return float(np.mean([average_precision(r) for r in ranked_lists]))


def mean_reciprocal_rank(ranked_lists):
    return float(np.mean([reciprocal_rank(r) for r in ranked_lists]))


def evaluate_ranking(scores, labels, k=100):
    order        = np.argsort(scores)[::-1]
    ranked       = [labels[i] for i in order]
    return {
        f"ndcg@{k}": ndcg_at_k(ranked, k),
        "map":        average_precision(ranked),
        "mrr":        reciprocal_rank(ranked),
    }
