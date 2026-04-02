#!/usr/bin/env python3
"""
Approach 1 -- CLIP Embedding Fusion.

Systematically evaluates all fusion strategies and alpha values defined in the
config for combining reference-image and modification-text embeddings, then
retrieves candidates from a pre-built FAISS index.

Usage
-----
    python scripts/run_approach1.py \
        --config configs/approach1_fusion.yaml \
        --data_dir data/fashion_iq \
        --index_path results/index/fashion_iq_clip \
        --output_dir results/approach1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))
# ---------------------------------------------------------------------------

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.models.clip_encoder import CLIPEncoder
from src.data import FashionIQDataset, get_dataloader
from src.retrieval.faiss_index import FaissIndex

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "cuda") -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA unavailable -- falling back to CPU.")
        return "cpu"
    return requested


# ---------------------------------------------------------------------------
# Embedding fusion strategies
# ---------------------------------------------------------------------------

def fuse_embeddings(
    img_emb: np.ndarray,
    txt_emb: np.ndarray,
    strategy: str,
    alpha: float = 0.5,
    pca_model=None,
) -> np.ndarray:
    """Fuse image and text embeddings into a single query vector.

    Parameters
    ----------
    img_emb, txt_emb : np.ndarray
        1-D or 2-D embeddings (same dimensionality D).
    strategy : str
        One of ``weighted_avg``, ``arithmetic``, ``element_wise_product``,
        ``concat_pca``.
    alpha : float
        Weight for ``weighted_avg``: ``alpha * img + (1-alpha) * txt``.
    pca_model : sklearn PCA, optional
        Pre-fitted PCA model for the ``concat_pca`` strategy.

    Returns
    -------
    np.ndarray
        Fused query embedding (1-D or 2-D matching input shape).
    """
    if strategy == "weighted_avg":
        fused = alpha * img_emb + (1.0 - alpha) * txt_emb
    elif strategy == "arithmetic":
        fused = img_emb + txt_emb
    elif strategy == "element_wise_product":
        fused = img_emb * txt_emb
    elif strategy == "concat_pca":
        if pca_model is None:
            raise ValueError("concat_pca requires a fitted PCA model.")
        concat = np.concatenate([img_emb, txt_emb], axis=-1)
        fused = pca_model.transform(
            concat.reshape(1, -1) if concat.ndim == 1 else concat
        )
        if img_emb.ndim == 1:
            fused = fused.squeeze(0)
    else:
        raise ValueError(f"Unknown fusion strategy: {strategy}")

    # L2-normalize the fused vector.
    norm = np.linalg.norm(fused, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return fused / norm


def fit_pca_model(
    img_embeddings: np.ndarray,
    txt_embeddings: np.ndarray,
    target_dim: int,
) -> object:
    """Fit a PCA model on concatenated image + text embeddings."""
    from sklearn.decomposition import PCA

    concat = np.concatenate([img_embeddings, txt_embeddings], axis=-1)
    pca = PCA(n_components=target_dim)
    pca.fit(concat)
    logger.info(
        "Fitted PCA: %d -> %d  (explained variance: %.3f)",
        concat.shape[1],
        target_dim,
        pca.explained_variance_ratio_.sum(),
    )
    return pca


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_recall_at_k(
    predictions: list[list[str]],
    ground_truths: list[str],
    k: int,
) -> float:
    """Compute Recall@K: fraction of queries where the ground-truth target
    appears in the top-K retrieved candidates."""
    hits = 0
    for pred_ids, gt_id in zip(predictions, ground_truths):
        if gt_id in pred_ids[:k]:
            hits += 1
    return hits / len(ground_truths) if ground_truths else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Approach 1: CLIP Embedding Fusion."
    )
    parser.add_argument("--config", type=str, default="configs/approach1_fusion.yaml")
    parser.add_argument("--data_dir", type=str, default="data/fashion_iq")
    parser.add_argument("--index_path", type=str, default="results/index/fashion_iq_clip",
                        help="Base path of the FAISS index (without .index extension).")
    parser.add_argument("--output_dir", type=str, default="results/approach1")
    parser.add_argument("--model_type", type=str, choices=["clip", "siglip"], default="clip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    setup_logging()
    logger.info("=== Approach 1: CLIP Embedding Fusion ===")

    # ---- Load config --------------------------------------------------------
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cuda"))
    batch_size = cfg.get("batch_size", 64)
    top_k_values = cfg.get("top_k", [10, 50])
    max_k = max(top_k_values)
    categories = cfg.get("dataset", {}).get("categories", ["dress", "shirt", "toptee"])
    split = cfg.get("dataset", {}).get("split", "val")

    # ---- Select model -------------------------------------------------------
    if args.model_type == "siglip":
        model_cfg = cfg.get("siglip_model", {})
    else:
        model_cfg = cfg["clip_model"]
    model_name = model_cfg["name"]
    pretrained = model_cfg.get("pretrained", None)

    # ---- Load encoder -------------------------------------------------------
    logger.info("Loading encoder: %s (pretrained=%s)", model_name, pretrained)
    encoder = CLIPEncoder(model_name=model_name, pretrained=pretrained, device=device)
    embedding_dim = encoder.get_embedding_dim()

    # ---- Load FAISS index ---------------------------------------------------
    logger.info("Loading FAISS index from %s ...", args.index_path)
    faiss_index = FaissIndex.load(args.index_path)
    logger.info("Index loaded: %d items, dim=%d", len(faiss_index), faiss_index.embedding_dim)

    # ---- Prepare output directory -------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Iterate over categories --------------------------------------------
    fusion_strategies = cfg.get("fusion_strategies",
                                ["weighted_avg", "arithmetic", "element_wise_product", "concat_pca"])
    alpha_range = cfg.get("alpha_range", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    all_results: list[dict] = []
    best_score = -1.0
    best_config: dict = {}

    for category in categories:
        logger.info("--- Category: %s ---", category)

        # ---- Load validation set --------------------------------------------
        dataset = FashionIQDataset(
            data_dir=args.data_dir,
            category=category,
            split=split,
            transform=encoder.get_preprocess(),
        )
        logger.info("Loaded %d queries for %s/%s", len(dataset), category, split)

        if len(dataset) == 0:
            logger.warning("No queries for category %s -- skipping.", category)
            continue

        # ---- Pre-encode all reference images and modification texts ----------
        logger.info("Pre-encoding reference images and modification texts ...")
        ref_image_tensors: list[torch.Tensor] = []
        mod_texts: list[str] = []
        ground_truths: list[str] = []

        for sample in tqdm(dataset, desc=f"Loading {category}", unit="query"):
            if sample is None:
                continue
            ref_image_tensors.append(sample["ref_image"])
            mod_texts.append(sample["mod_text"])
            ground_truths.append(sample["target_image_id"])

        # Encode reference images in batches.
        ref_images_tensor = torch.stack(ref_image_tensors)
        ref_embeddings = encoder.encode_image(
            ref_images_tensor, batch_size=batch_size
        ).cpu().numpy()

        # Encode modification texts in batches.
        txt_embeddings = encoder.encode_text(
            mod_texts, batch_size=batch_size
        ).cpu().numpy()

        logger.info("Encoded %d ref images and %d texts.", len(ref_embeddings), len(txt_embeddings))

        # ---- Optionally fit PCA model for concat_pca strategy ---------------
        pca_model = None
        if "concat_pca" in fusion_strategies:
            pca_model = fit_pca_model(ref_embeddings, txt_embeddings, target_dim=embedding_dim)

        # ---- Evaluate each fusion strategy / alpha combination --------------
        for strategy in fusion_strategies:
            alphas = alpha_range if strategy == "weighted_avg" else [None]

            for alpha in alphas:
                label = f"{strategy}" + (f"_a{alpha}" if alpha is not None else "")
                logger.info("  Evaluating: %s on %s", label, category)

                t0 = time.time()

                # Fuse embeddings for every query.
                fused = np.stack([
                    fuse_embeddings(
                        ref_embeddings[i],
                        txt_embeddings[i],
                        strategy=strategy,
                        alpha=alpha if alpha is not None else 0.5,
                        pca_model=pca_model,
                    )
                    for i in range(len(ref_embeddings))
                ])

                # Batch search.
                search_results = faiss_index.batch_search(fused, top_k=max_k)
                predictions = [[rid for rid, _ in res] for res in search_results]

                t_elapsed = time.time() - t0

                # Compute metrics.
                metrics: dict = {}
                for k in top_k_values:
                    r_at_k = compute_recall_at_k(predictions, ground_truths, k)
                    metrics[f"recall@{k}"] = round(r_at_k, 4)

                result_entry = {
                    "approach": "approach1",
                    "category": category,
                    "strategy": strategy,
                    "alpha": alpha,
                    "model_type": args.model_type,
                    "metrics": metrics,
                    "num_queries": len(ground_truths),
                    "latency_s": round(t_elapsed, 2),
                }
                all_results.append(result_entry)

                # Track best configuration by average Recall@10.
                r10 = metrics.get("recall@10", 0.0)
                if r10 > best_score:
                    best_score = r10
                    best_config = {
                        "strategy": strategy,
                        "alpha": alpha,
                        "model_type": args.model_type,
                        "category": category,
                        "recall@10": r10,
                    }

                logger.info("    %s  |  latency=%.2fs", metrics, t_elapsed)

    # ---- Save all results ---------------------------------------------------
    results_path = output_dir / "approach1_results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    logger.info("Results saved to %s", results_path)

    # ---- Save best config ---------------------------------------------------
    best_path = output_dir / "best_config.json"
    with open(best_path, "w", encoding="utf-8") as fh:
        json.dump(best_config, fh, indent=2)
    logger.info("Best config saved to %s", best_path)

    # ---- Print summary table ------------------------------------------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    header = f"{'Category':<12} {'Strategy':<25} {'Alpha':>6} "
    for k in top_k_values:
        header += f"{'R@' + str(k):>8} "
    header += f"{'Time(s)':>8}"
    logger.info(header)
    logger.info("-" * 80)

    for r in all_results:
        alpha_str = f"{r['alpha']:.1f}" if r["alpha"] is not None else "  -  "
        line = f"{r['category']:<12} {r['strategy']:<25} {alpha_str:>6} "
        for k in top_k_values:
            val = r["metrics"].get(f"recall@{k}", 0.0)
            line += f"{val:>8.4f} "
        line += f"{r['latency_s']:>8.2f}"
        logger.info(line)

    logger.info("-" * 80)
    logger.info("Best config: %s", best_config)
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
