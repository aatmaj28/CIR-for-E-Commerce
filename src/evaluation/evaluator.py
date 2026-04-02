"""
Full evaluation pipeline for Composed Image Retrieval approaches.

Orchestrates metric computation, per-category and per-modification-type
breakdowns, timing, confidence intervals, result comparison, and logging
to local files and optionally Weights & Biases.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (
    batch_mrr,
    batch_ndcg_at_k,
    batch_recall_at_k,
    compute_confidence_interval,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from src.utils.helpers import ensure_dir, save_json, timer_context

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """Container for evaluation results of a single (approach, variant, category, mod_type) slice.

    Attributes
    ----------
    approach : str
        Name of the approach (e.g. ``"approach1_fusion"``, ``"approach2_rerank"``).
    variant : str
        Configuration variant (e.g. ``"weighted_avg_alpha0.5"``).
    category : str
        Product category (``"dress"``, ``"shirt"``, ``"toptee"``, or ``"all"``).
    modification_type : str
        Modification type (``"color"``, ``"style"``, ``"shape"``, or ``"all"``).
    recall_at_10 : float
        Recall@10 score.
    recall_at_10_ci : tuple[float, float]
        95% confidence interval (lower, upper) for Recall@10.
    recall_at_50 : float
        Recall@50 score.
    recall_at_50_ci : tuple[float, float]
        95% confidence interval (lower, upper) for Recall@50.
    ndcg_at_50 : float
        NDCG@50 score.
    ndcg_at_50_ci : tuple[float, float]
        95% confidence interval (lower, upper) for NDCG@50.
    mrr : float
        Mean Reciprocal Rank.
    avg_latency_ms : float
        Average per-query latency in milliseconds.
    num_queries : int
        Number of evaluation queries in this slice.
    """

    approach: str
    variant: str
    category: str = "all"
    modification_type: str = "all"
    recall_at_10: float = 0.0
    recall_at_10_ci: tuple[float, float] = (0.0, 0.0)
    recall_at_50: float = 0.0
    recall_at_50_ci: tuple[float, float] = (0.0, 0.0)
    ndcg_at_50: float = 0.0
    ndcg_at_50_ci: tuple[float, float] = (0.0, 0.0)
    mrr: float = 0.0
    avg_latency_ms: float = 0.0
    num_queries: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary (JSON-safe)."""
        d = asdict(self)
        # Convert tuples to lists for JSON compatibility.
        for key in ("recall_at_10_ci", "recall_at_50_ci", "ndcg_at_50_ci"):
            d[key] = list(d[key])
        return d


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_MOD_TYPE_PATTERNS: dict[str, re.Pattern] = {
    "color": re.compile(
        r"\b(color|colour|shade|hue|lighter|darker|brighter|red|blue|green|"
        r"black|white|pink|yellow|purple|orange|gray|grey|brown|beige|navy|"
        r"maroon|teal|cream|gold|silver)\b",
        re.IGNORECASE,
    ),
    "style": re.compile(
        r"\b(style|pattern|print|floral|stripe|striped|plaid|polka|dot|"
        r"solid|graphic|logo|lace|embroidered|sequin|casual|formal|"
        r"elegant|sporty|vintage|modern|bohemian|minimalist)\b",
        re.IGNORECASE,
    ),
    "shape": re.compile(
        r"\b(length|longer|shorter|sleeve|sleeveless|v-neck|vneck|"
        r"round.?neck|collar|neckline|hem|hemline|fitted|loose|tight|"
        r"crop|cropped|maxi|mini|midi|wide|narrow|slim|baggy|flare)\b",
        re.IGNORECASE,
    ),
}


def _classify_modification(text: str) -> str:
    """Classify modification text into a coarse type.

    Returns the first matching type among ``"color"``, ``"style"``,
    ``"shape"``, or ``"other"`` if none match.
    """
    for mod_type, pattern in _MOD_TYPE_PATTERNS.items():
        if pattern.search(text):
            return mod_type
    return "other"


def _compute_slice_result(
    approach: str,
    variant: str,
    category: str,
    modification_type: str,
    all_retrieved: list[list[str]],
    all_targets: list[str],
    latencies_ms: list[float],
) -> EvaluationResult:
    """Compute all metrics for a single evaluation slice."""
    n = len(all_targets)
    if n == 0:
        return EvaluationResult(
            approach=approach,
            variant=variant,
            category=category,
            modification_type=modification_type,
            num_queries=0,
        )

    # Per-query scores for CI computation.
    r10_scores = [recall_at_k(r, t, 10) for r, t in zip(all_retrieved, all_targets)]
    r50_scores = [recall_at_k(r, t, 50) for r, t in zip(all_retrieved, all_targets)]
    ndcg50_scores = [ndcg_at_k(r, t, 50) for r, t in zip(all_retrieved, all_targets)]
    mrr_scores = [
        mean_reciprocal_rank(r, t) for r, t in zip(all_retrieved, all_targets)
    ]

    r10_mean, r10_lo, r10_hi = compute_confidence_interval(r10_scores)
    r50_mean, r50_lo, r50_hi = compute_confidence_interval(r50_scores)
    ndcg50_mean, ndcg50_lo, ndcg50_hi = compute_confidence_interval(ndcg50_scores)
    mrr_mean = float(np.mean(mrr_scores))
    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    return EvaluationResult(
        approach=approach,
        variant=variant,
        category=category,
        modification_type=modification_type,
        recall_at_10=r10_mean,
        recall_at_10_ci=(r10_lo, r10_hi),
        recall_at_50=r50_mean,
        recall_at_50_ci=(r50_lo, r50_hi),
        ndcg_at_50=ndcg50_mean,
        ndcg_at_50_ci=(ndcg50_lo, ndcg50_hi),
        mrr=mrr_mean,
        avg_latency_ms=avg_lat,
        num_queries=n,
    )


def _group_by_keys(
    items: list[dict[str, Any]],
    key_fields: list[str],
) -> dict[tuple, list[int]]:
    """Group item indices by the values of *key_fields*."""
    groups: dict[tuple, list[int]] = {}
    for idx, item in enumerate(items):
        key = tuple(item.get(f, "all") for f in key_fields)
        groups.setdefault(key, []).append(idx)
    return groups


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Orchestrates evaluation of Composed Image Retrieval approaches.

    Parameters
    ----------
    dataset :
        A FashionIQDataset instance (or any object exposing an iterable of
        query dicts with keys ``"candidate"``, ``"target"``, ``"captions"``,
        and ``"category"``).
    image_store : dict, optional
        Optional mapping from image ID to file path or PIL image, used for
        approaches that need to load images on the fly.
    """

    def __init__(self, dataset: Any, image_store: Optional[dict] = None) -> None:
        self.dataset = dataset
        self.image_store = image_store or {}

    # ------------------------------------------------------------------
    # Approach 1: CLIP Embedding Fusion
    # ------------------------------------------------------------------

    def evaluate_approach1(
        self,
        clip_encoder: Any,
        faiss_index: Any,
        fuser: Any,
        categories: list[str] | None = None,
        top_ks: list[int] | None = None,
        variant: str = "weighted_avg",
    ) -> list[EvaluationResult]:
        """Evaluate Approach 1 (CLIP embedding fusion + FAISS retrieval).

        Parameters
        ----------
        clip_encoder :
            A ``CLIPEncoder`` instance for encoding images and text.
        faiss_index :
            A ``FaissIndex`` instance already populated with candidate
            image embeddings.
        fuser :
            An embedding fusion callable: ``fuser(image_emb, text_emb)``
            returning a fused query embedding (numpy array or torch tensor).
        categories : list[str], optional
            Categories to evaluate.  Defaults to all available.
        top_ks : list[int], optional
            Top-K cutoffs.  Defaults to ``[10, 50]``.
        variant : str
            Variant label for the result (e.g. ``"weighted_avg_alpha0.5"``).

        Returns
        -------
        list[EvaluationResult]
            One result per (category, modification_type) slice, plus ``"all"``
            aggregates.
        """
        categories = categories or ["dress", "shirt", "toptee"]
        top_ks = top_ks or [10, 50]
        max_k = max(top_ks)

        approach_name = "approach1_fusion"
        query_records: list[dict[str, Any]] = []

        logger.info(
            "Evaluating %s variant=%s categories=%s top_ks=%s",
            approach_name, variant, categories, top_ks,
        )

        for sample in self.dataset:
            cat = sample.get("category", "unknown")
            if cat not in categories:
                continue

            target_id = sample["target"]
            captions = sample.get("captions", [])
            mod_text = " ".join(captions) if isinstance(captions, list) else str(captions)
            mod_type = _classify_modification(mod_text)

            # Encode reference image.
            ref_id = sample["candidate"]
            with timer_context() as t:
                # Get the reference image embedding.
                if hasattr(clip_encoder, "encode_image_from_pil") and ref_id in self.image_store:
                    img = self.image_store[ref_id]
                    if not isinstance(img, list):
                        img = [img]
                    image_emb = clip_encoder.encode_image_from_pil(img)
                else:
                    # Assume the caller has pre-computed embeddings accessible
                    # via the image_store as numpy arrays.
                    image_emb = self.image_store.get(ref_id)
                    if image_emb is None:
                        logger.warning("No embedding/image for %s, skipping", ref_id)
                        continue

                text_emb = clip_encoder.encode_text([mod_text])

                # Convert to numpy if needed.
                if isinstance(image_emb, torch.Tensor):
                    image_emb = image_emb.cpu().numpy()
                if isinstance(text_emb, torch.Tensor):
                    text_emb = text_emb.cpu().numpy()

                # Fuse.
                fused = fuser(image_emb.squeeze(), text_emb.squeeze())
                if isinstance(fused, torch.Tensor):
                    fused = fused.cpu().numpy()

                # Search.
                results = faiss_index.search(fused, max_k)
                retrieved_ids = [r[0] for r in results]

            query_records.append({
                "target": target_id,
                "retrieved": retrieved_ids,
                "category": cat,
                "modification_type": mod_type,
                "latency_ms": t.elapsed_ms,
            })

        return self._aggregate_results(approach_name, variant, query_records, categories)

    # ------------------------------------------------------------------
    # Approach 2: VLM Reranking
    # ------------------------------------------------------------------

    def evaluate_approach2(
        self,
        reranker_pipeline: Any,
        categories: list[str] | None = None,
        top_ks: list[int] | None = None,
        variant: str = "qwen2_5_vl",
    ) -> list[EvaluationResult]:
        """Evaluate Approach 2 (VLM-based reranking of initial candidates).

        Parameters
        ----------
        reranker_pipeline :
            A callable (or object with a ``rerank`` method) that accepts
            ``(reference_image, modification_text, candidate_ids)`` and
            returns a reranked list of candidate IDs.
        categories : list[str], optional
            Categories to evaluate.
        top_ks : list[int], optional
            Top-K cutoffs.
        variant : str
            Variant label for the result.

        Returns
        -------
        list[EvaluationResult]
        """
        categories = categories or ["dress", "shirt", "toptee"]
        top_ks = top_ks or [10, 50]

        approach_name = "approach2_rerank"
        query_records: list[dict[str, Any]] = []

        logger.info(
            "Evaluating %s variant=%s categories=%s",
            approach_name, variant, categories,
        )

        rerank_fn = (
            reranker_pipeline.rerank
            if hasattr(reranker_pipeline, "rerank")
            else reranker_pipeline
        )

        for sample in self.dataset:
            cat = sample.get("category", "unknown")
            if cat not in categories:
                continue

            target_id = sample["target"]
            captions = sample.get("captions", [])
            mod_text = " ".join(captions) if isinstance(captions, list) else str(captions)
            mod_type = _classify_modification(mod_text)

            ref_id = sample["candidate"]
            initial_candidates = sample.get("initial_candidates", [])

            with timer_context() as t:
                reranked = rerank_fn(ref_id, mod_text, initial_candidates)
                retrieved_ids = (
                    reranked if isinstance(reranked, list) else list(reranked)
                )

            query_records.append({
                "target": target_id,
                "retrieved": retrieved_ids,
                "category": cat,
                "modification_type": mod_type,
                "latency_ms": t.elapsed_ms,
            })

        return self._aggregate_results(approach_name, variant, query_records, categories)

    # ------------------------------------------------------------------
    # Approach 3: Textual Inversion
    # ------------------------------------------------------------------

    def evaluate_approach3(
        self,
        textinv_pipeline: Any,
        categories: list[str] | None = None,
        top_ks: list[int] | None = None,
        variant: str = "qwen2_5_vl_caption",
    ) -> list[EvaluationResult]:
        """Evaluate Approach 3 (textual inversion / caption-based retrieval).

        Parameters
        ----------
        textinv_pipeline :
            A callable (or object with a ``retrieve`` method) that accepts
            ``(reference_image_id, modification_text)`` and returns an
            ordered list of retrieved image IDs.
        categories : list[str], optional
            Categories to evaluate.
        top_ks : list[int], optional
            Top-K cutoffs.
        variant : str
            Variant label for the result.

        Returns
        -------
        list[EvaluationResult]
        """
        categories = categories or ["dress", "shirt", "toptee"]
        top_ks = top_ks or [10, 50]

        approach_name = "approach3_textinv"
        query_records: list[dict[str, Any]] = []

        logger.info(
            "Evaluating %s variant=%s categories=%s",
            approach_name, variant, categories,
        )

        retrieve_fn = (
            textinv_pipeline.retrieve
            if hasattr(textinv_pipeline, "retrieve")
            else textinv_pipeline
        )

        for sample in self.dataset:
            cat = sample.get("category", "unknown")
            if cat not in categories:
                continue

            target_id = sample["target"]
            captions = sample.get("captions", [])
            mod_text = " ".join(captions) if isinstance(captions, list) else str(captions)
            mod_type = _classify_modification(mod_text)
            ref_id = sample["candidate"]

            with timer_context() as t:
                retrieved_ids = retrieve_fn(ref_id, mod_text)
                if not isinstance(retrieved_ids, list):
                    retrieved_ids = list(retrieved_ids)

            query_records.append({
                "target": target_id,
                "retrieved": retrieved_ids,
                "category": cat,
                "modification_type": mod_type,
                "latency_ms": t.elapsed_ms,
            })

        return self._aggregate_results(approach_name, variant, query_records, categories)

    # ------------------------------------------------------------------
    # Result aggregation (shared)
    # ------------------------------------------------------------------

    def _aggregate_results(
        self,
        approach: str,
        variant: str,
        query_records: list[dict[str, Any]],
        categories: list[str],
    ) -> list[EvaluationResult]:
        """Aggregate per-query records into per-slice EvaluationResults.

        Produces results broken down by (category, modification_type) as well
        as ``"all"`` aggregates along each axis.
        """
        results: list[EvaluationResult] = []

        if not query_records:
            logger.warning("No query records to aggregate for %s/%s", approach, variant)
            return results

        # Collect unique modification types present.
        mod_types = sorted({r["modification_type"] for r in query_records})

        slices: list[tuple[str, str]] = []
        # Per-category, per-mod-type.
        for cat in categories:
            for mt in mod_types:
                slices.append((cat, mt))
            slices.append((cat, "all"))
        # All-category, per-mod-type.
        for mt in mod_types:
            slices.append(("all", mt))
        # Global aggregate.
        slices.append(("all", "all"))

        for cat_filter, mt_filter in slices:
            subset = [
                r for r in query_records
                if (cat_filter == "all" or r["category"] == cat_filter)
                and (mt_filter == "all" or r["modification_type"] == mt_filter)
            ]
            if not subset:
                continue

            all_retrieved = [r["retrieved"] for r in subset]
            all_targets = [r["target"] for r in subset]
            latencies = [r["latency_ms"] for r in subset]

            result = _compute_slice_result(
                approach=approach,
                variant=variant,
                category=cat_filter,
                modification_type=mt_filter,
                all_retrieved=all_retrieved,
                all_targets=all_targets,
                latencies_ms=latencies,
            )
            results.append(result)

        logger.info(
            "%s/%s: produced %d result slices from %d queries",
            approach, variant, len(results), len(query_records),
        )
        return results

    # ------------------------------------------------------------------
    # Comparison and persistence
    # ------------------------------------------------------------------

    def compare_approaches(
        self, results: list[EvaluationResult]
    ) -> pd.DataFrame:
        """Create a comparison DataFrame from a list of EvaluationResults.

        Parameters
        ----------
        results : list[EvaluationResult]
            Results from one or more approaches.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: approach, variant, category, mod_type,
            R@10, R@50, NDCG@50, MRR, latency_ms, num_queries.
        """
        rows: list[dict[str, Any]] = []
        for r in results:
            rows.append({
                "approach": r.approach,
                "variant": r.variant,
                "category": r.category,
                "mod_type": r.modification_type,
                "R@10": round(r.recall_at_10, 4),
                "R@10_CI": f"[{r.recall_at_10_ci[0]:.4f}, {r.recall_at_10_ci[1]:.4f}]",
                "R@50": round(r.recall_at_50, 4),
                "R@50_CI": f"[{r.recall_at_50_ci[0]:.4f}, {r.recall_at_50_ci[1]:.4f}]",
                "NDCG@50": round(r.ndcg_at_50, 4),
                "NDCG@50_CI": f"[{r.ndcg_at_50_ci[0]:.4f}, {r.ndcg_at_50_ci[1]:.4f}]",
                "MRR": round(r.mrr, 4),
                "latency_ms": round(r.avg_latency_ms, 2),
                "num_queries": r.num_queries,
            })

        df = pd.DataFrame(rows)
        logger.info("Comparison table: %d rows", len(df))
        return df

    def save_results(
        self,
        results: list[EvaluationResult],
        path: str,
    ) -> None:
        """Save evaluation results to both JSON and CSV files.

        Creates ``<path>.json`` and ``<path>.csv``.

        Parameters
        ----------
        results : list[EvaluationResult]
            Results to persist.
        path : str
            Base path (without extension).
        """
        ensure_dir(str(Path(path).parent))

        # JSON
        json_path = path + ".json"
        data = [r.to_dict() for r in results]
        save_json(data, json_path)
        logger.info("Saved %d results to %s", len(results), json_path)

        # CSV via the comparison DataFrame
        csv_path = path + ".csv"
        df = self.compare_approaches(results)
        df.to_csv(csv_path, index=False)
        logger.info("Saved comparison CSV to %s", csv_path)


# ---------------------------------------------------------------------------
# ResultsLogger (W&B + local)
# ---------------------------------------------------------------------------

class ResultsLogger:
    """Logs evaluation results to local files and optionally Weights & Biases.

    Parameters
    ----------
    project_name : str
        Project name for W&B (also used as a subdirectory for local logs).
    use_wandb : bool
        Whether to log to W&B.  If ``True`` but ``wandb`` is not installed,
        falls back to local-only logging with a warning.
    """

    def __init__(self, project_name: str, use_wandb: bool = True) -> None:
        self.project_name = project_name
        self.use_wandb = use_wandb
        self._wandb = None
        self._run = None

        if use_wandb:
            try:
                import wandb
                self._wandb = wandb
                self._run = wandb.init(
                    project=project_name,
                    reinit=True,
                )
                logger.info("W&B run initialized: %s", self._run.name)
            except ImportError:
                logger.warning(
                    "wandb is not installed; falling back to local-only logging"
                )
                self.use_wandb = False
            except Exception as exc:
                logger.warning("Failed to initialize W&B: %s", exc)
                self.use_wandb = False

        # Local log directory.
        self._log_dir = Path("results") / project_name
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._results_file = self._log_dir / "results.jsonl"

    def log_result(self, result: EvaluationResult) -> None:
        """Log a single EvaluationResult to W&B and/or a local JSONL file.

        Parameters
        ----------
        result : EvaluationResult
            The result to log.
        """
        record = result.to_dict()

        # Local: append to JSONL.
        with open(self._results_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        # W&B.
        if self.use_wandb and self._wandb is not None:
            flat: dict[str, Any] = {
                f"{result.approach}/{result.variant}/{result.category}/"
                f"{result.modification_type}/R@10": result.recall_at_10,
                f"{result.approach}/{result.variant}/{result.category}/"
                f"{result.modification_type}/R@50": result.recall_at_50,
                f"{result.approach}/{result.variant}/{result.category}/"
                f"{result.modification_type}/NDCG@50": result.ndcg_at_50,
                f"{result.approach}/{result.variant}/{result.category}/"
                f"{result.modification_type}/MRR": result.mrr,
                f"{result.approach}/{result.variant}/{result.category}/"
                f"{result.modification_type}/latency_ms": result.avg_latency_ms,
            }
            self._wandb.log(flat)

        logger.debug(
            "Logged result: %s/%s cat=%s mod=%s R@10=%.4f R@50=%.4f",
            result.approach,
            result.variant,
            result.category,
            result.modification_type,
            result.recall_at_10,
            result.recall_at_50,
        )

    def log_qualitative(
        self,
        query_info: dict[str, Any],
        retrieved_results: list[dict[str, Any]],
        approach: str,
    ) -> None:
        """Log a qualitative retrieval example with images.

        Parameters
        ----------
        query_info : dict
            Must contain keys ``"candidate"`` (reference image path or ID),
            ``"captions"`` (modification text), and ``"target"`` (ground-truth
            target ID).
        retrieved_results : list[dict]
            Ordered list of retrieved items, each a dict with at least
            ``"id"`` and optionally ``"image_path"`` and ``"score"``.
        approach : str
            Approach name for labelling.
        """
        # Local: save as JSON.
        qual_dir = self._log_dir / "qualitative" / approach
        qual_dir.mkdir(parents=True, exist_ok=True)

        record = {
            "query": query_info,
            "retrieved": retrieved_results,
            "approach": approach,
        }
        filename = f"query_{query_info.get('candidate', 'unknown')}.json"
        with open(qual_dir / filename, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, ensure_ascii=False)

        # W&B: log images if available.
        if self.use_wandb and self._wandb is not None:
            try:
                images = []
                captions_list = []

                # Reference image.
                ref_path = query_info.get("image_path")
                if ref_path:
                    images.append(self._wandb.Image(ref_path, caption="Reference"))

                # Target image.
                target_path = query_info.get("target_image_path")
                if target_path:
                    images.append(self._wandb.Image(target_path, caption="Target (GT)"))

                # Top retrieved.
                for i, item in enumerate(retrieved_results[:5]):
                    img_path = item.get("image_path")
                    if img_path:
                        score = item.get("score", "N/A")
                        is_target = item.get("id") == query_info.get("target")
                        label = f"Rank {i+1} (score={score})"
                        if is_target:
                            label += " [TARGET]"
                        images.append(self._wandb.Image(img_path, caption=label))

                if images:
                    mod_text = query_info.get("captions", "")
                    if isinstance(mod_text, list):
                        mod_text = " ".join(mod_text)
                    self._wandb.log({
                        f"qualitative/{approach}/{query_info.get('candidate', '')}": images,
                        f"qualitative/{approach}/modification": mod_text,
                    })
            except Exception as exc:
                logger.warning("Failed to log qualitative to W&B: %s", exc)

        logger.debug(
            "Logged qualitative example for %s (approach=%s)",
            query_info.get("candidate", "unknown"),
            approach,
        )

    def finish(self) -> None:
        """Finalize the W&B run (if active)."""
        if self._run is not None:
            self._run.finish()
            logger.info("W&B run finished.")
