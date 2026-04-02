"""
Core retrieval metrics for Composed Image Retrieval evaluation.

Provides single-query and batch-averaged implementations of standard
information-retrieval metrics: Recall@K, NDCG@K, and Mean Reciprocal Rank.
Also includes bootstrap confidence interval estimation.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-query metrics
# ---------------------------------------------------------------------------

def recall_at_k(retrieved_ids: list[str], target_id: str, k: int) -> float:
    """Check whether the target appears in the top-k retrieved results.

    Parameters
    ----------
    retrieved_ids : list[str]
        Ordered list of retrieved image IDs (most relevant first).
    target_id : str
        The ground-truth target image ID.
    k : int
        Cutoff rank.

    Returns
    -------
    float
        1.0 if *target_id* is found within the first *k* entries of
        *retrieved_ids*, 0.0 otherwise.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    return 1.0 if target_id in retrieved_ids[:k] else 0.0


def ndcg_at_k(retrieved_ids: list[str], target_id: str, k: int) -> float:
    """Compute NDCG@K with binary relevance (single relevant item).

    Because there is exactly one relevant item with relevance 1, the ideal
    DCG is ``1 / log2(1 + 1) = 1.0``.  The actual DCG is
    ``1 / log2(rank + 1)`` if the target is found within the top-k, else 0.

    Parameters
    ----------
    retrieved_ids : list[str]
        Ordered list of retrieved image IDs (most relevant first).
    target_id : str
        The ground-truth target image ID.
    k : int
        Cutoff rank.

    Returns
    -------
    float
        NDCG@K score in [0, 1].
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    top_k = retrieved_ids[:k]
    if target_id not in top_k:
        return 0.0

    # rank is 1-indexed
    rank = top_k.index(target_id) + 1
    # DCG = 1 / log2(rank + 1); ideal DCG = 1 / log2(2) = 1.0
    dcg = 1.0 / math.log2(rank + 1)
    idcg = 1.0  # best case: relevant item at rank 1 -> 1/log2(2) = 1.0
    return dcg / idcg


def mean_reciprocal_rank(retrieved_ids: list[str], target_id: str) -> float:
    """Compute the reciprocal rank of the target in the retrieved list.

    Parameters
    ----------
    retrieved_ids : list[str]
        Ordered list of retrieved image IDs (most relevant first).
    target_id : str
        The ground-truth target image ID.

    Returns
    -------
    float
        ``1 / rank`` if *target_id* is found, 0.0 otherwise.
    """
    try:
        rank = retrieved_ids.index(target_id) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# Batch (averaged) metrics
# ---------------------------------------------------------------------------

def batch_recall_at_k(
    all_retrieved: list[list[str]],
    all_targets: list[str],
    k: int,
) -> float:
    """Average Recall@K over a batch of queries.

    Parameters
    ----------
    all_retrieved : list[list[str]]
        Retrieved ID lists, one per query.
    all_targets : list[str]
        Ground-truth target IDs, one per query.
    k : int
        Cutoff rank.

    Returns
    -------
    float
        Mean Recall@K across all queries.
    """
    if len(all_retrieved) != len(all_targets):
        raise ValueError(
            f"Length mismatch: {len(all_retrieved)} retrieved lists vs "
            f"{len(all_targets)} targets"
        )
    if len(all_retrieved) == 0:
        logger.warning("batch_recall_at_k called with empty inputs")
        return 0.0

    scores = [
        recall_at_k(retrieved, target, k)
        for retrieved, target in zip(all_retrieved, all_targets)
    ]
    return float(np.mean(scores))


def batch_ndcg_at_k(
    all_retrieved: list[list[str]],
    all_targets: list[str],
    k: int,
) -> float:
    """Average NDCG@K over a batch of queries.

    Parameters
    ----------
    all_retrieved : list[list[str]]
        Retrieved ID lists, one per query.
    all_targets : list[str]
        Ground-truth target IDs, one per query.
    k : int
        Cutoff rank.

    Returns
    -------
    float
        Mean NDCG@K across all queries.
    """
    if len(all_retrieved) != len(all_targets):
        raise ValueError(
            f"Length mismatch: {len(all_retrieved)} retrieved lists vs "
            f"{len(all_targets)} targets"
        )
    if len(all_retrieved) == 0:
        logger.warning("batch_ndcg_at_k called with empty inputs")
        return 0.0

    scores = [
        ndcg_at_k(retrieved, target, k)
        for retrieved, target in zip(all_retrieved, all_targets)
    ]
    return float(np.mean(scores))


def batch_mrr(
    all_retrieved: list[list[str]],
    all_targets: list[str],
) -> float:
    """Average Mean Reciprocal Rank over a batch of queries.

    Parameters
    ----------
    all_retrieved : list[list[str]]
        Retrieved ID lists, one per query.
    all_targets : list[str]
        Ground-truth target IDs, one per query.

    Returns
    -------
    float
        Mean MRR across all queries.
    """
    if len(all_retrieved) != len(all_targets):
        raise ValueError(
            f"Length mismatch: {len(all_retrieved)} retrieved lists vs "
            f"{len(all_targets)} targets"
        )
    if len(all_retrieved) == 0:
        logger.warning("batch_mrr called with empty inputs")
        return 0.0

    scores = [
        mean_reciprocal_rank(retrieved, target)
        for retrieved, target in zip(all_retrieved, all_targets)
    ]
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------

def compute_confidence_interval(
    scores: list[float],
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: Optional[int] = 42,
) -> tuple[float, float, float]:
    """Compute a bootstrap confidence interval for the mean of *scores*.

    Uses the percentile method with *n_resamples* bootstrap resamples.

    Parameters
    ----------
    scores : list[float]
        Per-query metric scores (e.g., individual Recall@K values).
    confidence : float
        Confidence level in (0, 1), default 0.95 for a 95% CI.
    n_resamples : int
        Number of bootstrap resamples to draw.
    seed : int or None
        Random seed for reproducibility.  Pass *None* for non-deterministic
        behaviour.

    Returns
    -------
    tuple[float, float, float]
        ``(mean, lower_bound, upper_bound)`` where *lower_bound* and
        *upper_bound* define the confidence interval.
    """
    if not scores:
        logger.warning("compute_confidence_interval called with empty scores")
        return (0.0, 0.0, 0.0)

    arr = np.asarray(scores, dtype=np.float64)
    mean = float(np.mean(arr))

    if len(arr) == 1:
        # Single observation: no meaningful CI.
        return (mean, mean, mean)

    rng = np.random.default_rng(seed)
    alpha = 1.0 - confidence

    # Draw bootstrap resamples and compute the mean of each.
    bootstrap_means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        resample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_means[i] = resample.mean()

    lower = float(np.percentile(bootstrap_means, 100 * (alpha / 2)))
    upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))

    return (mean, lower, upper)
