#!/usr/bin/env python3
"""
Approach 2 -- VLM Reranking Pipeline.

Takes top-K candidates from an initial embedding-fusion retrieval (Approach 1)
and reranks them using a Vision-Language Model (Qwen2.5-VL, InternVL, or
GPT-4o) that can jointly reason over the reference image, modification text,
and each candidate image.

Usage
-----
    python scripts/run_approach2.py \
        --config configs/approach2_rerank.yaml \
        --data_dir data/fashion_iq \
        --index_path results/index/fashion_iq_clip \
        --output_dir results/approach2 \
        --reranker qwen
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
from PIL import Image
from tqdm import tqdm

from src.models.clip_encoder import CLIPEncoder
from src.models.vlm_reranker import QwenVLReranker, GPT4oReranker, GeminiReranker
from src.data import FashionIQDataset, FashionIQCatalog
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
# Fusion helper (reused from approach 1)
# ---------------------------------------------------------------------------

def fuse_embeddings(
    img_emb: np.ndarray,
    txt_emb: np.ndarray,
    strategy: str,
    alpha: float = 0.5,
) -> np.ndarray:
    """Fuse image and text embeddings into a single query vector."""
    if strategy == "weighted_avg":
        fused = alpha * img_emb + (1.0 - alpha) * txt_emb
    elif strategy == "arithmetic":
        fused = img_emb + txt_emb
    elif strategy == "element_wise_product":
        fused = img_emb * txt_emb
    else:
        raise ValueError(f"Unsupported fusion strategy for reranking baseline: {strategy}")

    norm = np.linalg.norm(fused, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return fused / norm


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_recall_at_k(
    predictions: list[list[str]],
    ground_truths: list[str],
    k: int,
) -> float:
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
        description="Run Approach 2: VLM Reranking Pipeline."
    )
    parser.add_argument("--config", type=str, default="configs/approach2_rerank.yaml")
    parser.add_argument("--data_dir", type=str, default="data/fashion_iq")
    parser.add_argument("--index_path", type=str, default="results/index/fashion_iq_clip",
                        help="Base path of the FAISS index (without .index extension).")
    parser.add_argument("--output_dir", type=str, default="results/approach2")
    parser.add_argument(
        "--reranker",
        type=str,
        choices=["qwen", "internvl", "gpt4o", "gemini"],
        default="qwen",
        help="Which VLM reranker to use.",
    )
    parser.add_argument("--best_config", type=str, default=None,
                        help="Path to Approach 1 best_config.json (overrides config).")
    parser.add_argument("--max_queries", type=int, default=None,
                        help="Max queries per category to rerank (for faster evaluation).")
    parser.add_argument("--rerank_top_k", type=int, default=None,
                        help="Override initial_top_k for reranking (fewer candidates = faster).")
    return parser.parse_args()


def _load_reranker(reranker_name: str, cfg: dict, device: str):
    """Instantiate the requested VLM reranker from the config."""
    rerankers_cfg = cfg.get("rerankers", {})

    if reranker_name == "qwen":
        rcfg = rerankers_cfg.get("qwen2_5_vl", {})
        return QwenVLReranker(
            model_name=rcfg.get("model_name", "Qwen/Qwen2.5-VL-7B-Instruct"),
            device=device,
            dtype=rcfg.get("dtype", "float16"),
            max_new_tokens=rcfg.get("max_new_tokens", 64),
            batch_size=rcfg.get("batch_size", 4),
            quantization=rcfg.get("quantization"),
        )
    elif reranker_name == "internvl":
        # InternVL uses the same local interface pattern as Qwen.
        # If a dedicated class is added later, swap it here.
        rcfg = rerankers_cfg.get("internvl", {})
        return QwenVLReranker(
            model_name=rcfg.get("model_name", "OpenGVLab/InternVL2_5-8B"),
            device=device,
            dtype=rcfg.get("dtype", "float16"),
            max_new_tokens=rcfg.get("max_new_tokens", 64),
            batch_size=rcfg.get("batch_size", 4),
            quantization=rcfg.get("quantization"),
        )
    elif reranker_name == "gpt4o":
        rcfg = rerankers_cfg.get("gpt4o", {})
        return GPT4oReranker(
            model_name=rcfg.get("model_name", "gpt-4o"),
            max_new_tokens=rcfg.get("max_new_tokens", 64),
        )
    elif reranker_name == "gemini":
        return GeminiReranker(model_name="gemini-2.5-flash")
    else:
        raise ValueError(f"Unknown reranker: {reranker_name}")


def _load_candidate_image(image_id: str, data_dir: str) -> Image.Image:
    """Load a candidate image by its Fashion-IQ image ID.

    Searches the images directory for common extensions.
    """
    images_dir = Path(data_dir) / "images"
    for ext in (".jpg", ".jpeg", ".png"):
        path = images_dir / f"{image_id}{ext}"
        if path.exists():
            return Image.open(path).convert("RGB")
    # Fall back to a glob search.
    matches = list(images_dir.glob(f"{image_id}.*"))
    if matches:
        return Image.open(matches[0]).convert("RGB")
    raise FileNotFoundError(f"Could not find image for ID '{image_id}' in {images_dir}")


def main() -> None:
    args = parse_args()

    setup_logging()
    logger.info("=== Approach 2: VLM Reranking Pipeline ===")
    logger.info("Reranker: %s", args.reranker)

    # ---- Load config --------------------------------------------------------
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cuda"))

    initial_cfg = cfg.get("initial_retrieval", {})
    initial_top_k = args.rerank_top_k or cfg.get("initial_top_k", 50)
    final_top_k_values = cfg.get("final_top_k", [10, 50])
    max_final_k = max(final_top_k_values)
    max_queries = args.max_queries  # None means all
    categories = cfg.get("dataset", {}).get("categories", ["dress", "shirt", "toptee"])
    split = cfg.get("dataset", {}).get("split", "val")

    # ---- Determine initial retrieval fusion config --------------------------
    if args.best_config and Path(args.best_config).exists():
        with open(args.best_config, "r") as fh:
            best = json.load(fh)
        fusion_strategy = best.get("strategy", "weighted_avg")
        fusion_alpha = best.get("alpha", 0.5)
        logger.info("Using best Approach 1 config from %s: strategy=%s alpha=%s",
                     args.best_config, fusion_strategy, fusion_alpha)
    else:
        fusion_strategy = initial_cfg.get("fusion_strategy", "weighted_avg")
        fusion_alpha = initial_cfg.get("alpha", 0.5)
        logger.info("Using config defaults: strategy=%s alpha=%s",
                     fusion_strategy, fusion_alpha)

    # ---- Load Approach 1 CLIP encoder for initial retrieval -----------------
    a1_config_path = initial_cfg.get("config", "configs/approach1_fusion.yaml")
    a1_cfg = load_config(a1_config_path)
    clip_model_cfg = a1_cfg["clip_model"]

    # For API-based rerankers (gpt4o, gemini), load CLIP on CPU to save memory
    clip_device = "cpu" if args.reranker in ("gpt4o", "gemini") else device
    logger.info("Loading CLIP on %s (reranker=%s)", clip_device, args.reranker)
    encoder = CLIPEncoder(
        model_name=clip_model_cfg["name"],
        pretrained=clip_model_cfg.get("pretrained"),
        device=clip_device,
    )
    batch_size = 8 if clip_device == "cpu" else a1_cfg.get("batch_size", 64)

    # ---- Load FAISS index ---------------------------------------------------
    logger.info("Loading FAISS index from %s ...", args.index_path)
    faiss_index = FaissIndex.load(args.index_path)
    logger.info("Index loaded: %d items", len(faiss_index))

    # ---- VLM reranker will be loaded after CLIP encoding (to save VRAM) ------
    reranker = None

    # ---- Prepare output directory -------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []

    # ========================================================================
    # Phase 1: Encode all categories with CLIP on GPU
    # ========================================================================
    images_dir = Path(args.data_dir) / "images"
    category_data: dict = {}

    for category in categories:
        logger.info("--- [Phase 1] Encoding category: %s ---", category)

        dataset = FashionIQDataset(
            data_dir=args.data_dir,
            category=category,
            split=split,
            transform=encoder.get_preprocess(),
        )
        logger.info("Loaded %d queries for %s/%s", len(dataset), category, split)

        if len(dataset) == 0:
            logger.warning("No queries for %s -- skipping.", category)
            continue

        ref_image_tensors: list[torch.Tensor] = []
        mod_texts: list[str] = []
        ground_truths: list[str] = []
        ref_image_ids: list[str] = []

        for si, sample in enumerate(dataset):
            if sample is None:
                continue
            ref_image_tensors.append(sample["ref_image"])
            mod_texts.append(sample["mod_text"])
            ground_truths.append(sample["target_image_id"])
            ref_image_ids.append(sample["ref_image_id"])
            if max_queries and len(mod_texts) >= max_queries:
                break

        ref_images_tensor = torch.stack(ref_image_tensors)
        ref_embeddings = encoder.encode_image(
            ref_images_tensor, batch_size=batch_size
        ).cpu().numpy()
        txt_embeddings = encoder.encode_text(
            mod_texts, batch_size=batch_size
        ).cpu().numpy()

        # Initial retrieval
        logger.info("Running initial retrieval (strategy=%s, alpha=%s, top_k=%d) ...",
                     fusion_strategy, fusion_alpha, initial_top_k)
        t_retrieval_start = time.time()
        fused = np.stack([
            fuse_embeddings(ref_embeddings[i], txt_embeddings[i],
                            strategy=fusion_strategy, alpha=fusion_alpha)
            for i in range(len(ref_embeddings))
        ])
        initial_results = faiss_index.batch_search(fused, top_k=initial_top_k)
        initial_predictions = [[rid for rid, _ in res] for res in initial_results]
        t_retrieval = time.time() - t_retrieval_start

        before_metrics: dict = {}
        for k in final_top_k_values:
            r_at_k = compute_recall_at_k(initial_predictions, ground_truths, k)
            before_metrics[f"recall@{k}"] = round(r_at_k, 4)
        logger.info("Before reranking: %s", before_metrics)

        category_data[category] = {
            "mod_texts": mod_texts,
            "ground_truths": ground_truths,
            "ref_image_ids": ref_image_ids,
            "initial_predictions": initial_predictions,
            "before_metrics": before_metrics,
            "t_retrieval": t_retrieval,
        }

    # ========================================================================
    # Phase 2: Free CLIP, load VLM reranker
    # ========================================================================
    logger.info("Freeing GPU memory: moving CLIP to CPU ...")
    encoder.model = encoder.model.cpu()
    del ref_images_tensor, ref_embeddings, txt_embeddings, fused
    torch.cuda.empty_cache()

    logger.info("Loading VLM reranker: %s ...", args.reranker)
    reranker = _load_reranker(args.reranker, cfg, device)
    logger.info("Reranker loaded.")

    # ========================================================================
    # Phase 3: Rerank all categories with VLM
    # ========================================================================
    for category in categories:
        if category not in category_data:
            continue

        cdata = category_data[category]
        mod_texts = cdata["mod_texts"]
        ground_truths = cdata["ground_truths"]
        ref_image_ids = cdata["ref_image_ids"]
        initial_predictions = cdata["initial_predictions"]
        before_metrics = cdata["before_metrics"]
        t_retrieval = cdata["t_retrieval"]

        logger.info("--- [Phase 3] Reranking category: %s ---", category)
        logger.info("Reranking %d queries with %s (candidates per query: %d) ...",
                     len(mod_texts), args.reranker, initial_top_k)

        reranked_predictions: list[list[str]] = []
        t_rerank_start = time.time()

        for qi in tqdm(range(len(mod_texts)), desc=f"Reranking {category}", unit="query"):
            candidate_ids = initial_predictions[qi]

            # Load reference image as PIL from disk.
            ref_path = images_dir / f"{ref_image_ids[qi]}.jpg"
            if not ref_path.exists():
                reranked_predictions.append(candidate_ids[:max_final_k])
                continue
            ref_pil = Image.open(ref_path).convert("RGB")

            # Load candidate images.
            candidate_pils: list[Image.Image] = []
            valid_ids: list[str] = []
            for cid in candidate_ids:
                try:
                    cand_img = _load_candidate_image(cid, args.data_dir)
                    candidate_pils.append(cand_img)
                    valid_ids.append(cid)
                except FileNotFoundError:
                    pass

            if not candidate_pils:
                reranked_predictions.append(candidate_ids[:max_final_k])
                continue

            # Score candidates using VLM.
            scores = reranker.score_batch(
                ref_image=ref_pil,
                mod_text=mod_texts[qi],
                candidate_images=candidate_pils,
            )

            # Sort by score descending.
            scored = sorted(zip(valid_ids, scores), key=lambda x: x[1], reverse=True)
            reranked_ids = [sid for sid, _ in scored]
            reranked_predictions.append(reranked_ids[:max_final_k])

        t_rerank = time.time() - t_rerank_start

        # ---- Compute after-reranking metrics ---------------------------------
        after_metrics: dict = {}
        for k in final_top_k_values:
            r_at_k = compute_recall_at_k(reranked_predictions, ground_truths, k)
            after_metrics[f"recall@{k}"] = round(r_at_k, 4)

        logger.info("After reranking:  %s", after_metrics)

        result_entry = {
            "approach": "approach2",
            "reranker": args.reranker,
            "category": category,
            "fusion_strategy": fusion_strategy,
            "fusion_alpha": fusion_alpha,
            "initial_top_k": initial_top_k,
            "before_reranking": before_metrics,
            "after_reranking": after_metrics,
            "num_queries": len(ground_truths),
            "retrieval_latency_s": round(t_retrieval, 2),
            "rerank_latency_s": round(t_rerank, 2),
            "total_latency_s": round(t_retrieval + t_rerank, 2),
        }
        all_results.append(result_entry)

        # ---- Save after each category (so partial results survive crashes) ---
        results_path = output_dir / f"approach2_{args.reranker}_results.json"
        with open(results_path, "w", encoding="utf-8") as fh:
            json.dump(all_results, fh, indent=2)
        logger.info("Partial results saved to %s (%d categories done)", results_path, len(all_results))

        # ---- Print comparison -----------------------------------------------
        logger.info("")
        logger.info("  Comparison for %s:", category)
        for k in final_top_k_values:
            bk = before_metrics.get(f"recall@{k}", 0.0)
            ak = after_metrics.get(f"recall@{k}", 0.0)
            delta = ak - bk
            sign = "+" if delta >= 0 else ""
            logger.info("    Recall@%d:  %.4f -> %.4f  (%s%.4f)", k, bk, ak, sign, delta)
        logger.info("    Retrieval time : %.2f s", t_retrieval)
        logger.info("    Reranking time : %.2f s", t_rerank)

    # ---- Save all results ---------------------------------------------------
    results_path = output_dir / f"approach2_{args.reranker}_results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    logger.info("Results saved to %s", results_path)

    # ---- Print overall summary ----------------------------------------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY -- Approach 2 (%s reranker)", args.reranker)
    logger.info("=" * 80)
    header = f"{'Category':<12} {'Stage':<18} "
    for k in final_top_k_values:
        header += f"{'R@' + str(k):>8} "
    header += f"{'Time(s)':>10}"
    logger.info(header)
    logger.info("-" * 80)

    for r in all_results:
        # Before
        line_b = f"{r['category']:<12} {'Before reranking':<18} "
        for k in final_top_k_values:
            line_b += f"{r['before_reranking'].get(f'recall@{k}', 0.0):>8.4f} "
        line_b += f"{r['retrieval_latency_s']:>10.2f}"
        logger.info(line_b)

        # After
        line_a = f"{'':<12} {'After reranking':<18} "
        for k in final_top_k_values:
            line_a += f"{r['after_reranking'].get(f'recall@{k}', 0.0):>8.4f} "
        line_a += f"{r['total_latency_s']:>10.2f}"
        logger.info(line_a)

    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)
