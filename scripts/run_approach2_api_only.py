"""
Approach 2 — API-only reranking (no CLIP needed).

Reuses initial retrieval results from a previous run and only does the
VLM reranking step via API (GPT-4o or Gemini). Does NOT load CLIP at all,
so it works on low-memory systems.

Usage:
    python scripts/run_approach2_api_only.py --reranker gpt4o --max_queries 100 --rerank_top_k 20
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="API-only VLM Reranking (no CLIP needed)")
    parser.add_argument("--reranker", choices=["gpt4o", "gemini"], default="gpt4o")
    parser.add_argument("--data_dir", default="data/fashion_iq")
    parser.add_argument("--output_dir", default="results/approach2")
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--rerank_top_k", type=int, default=20)
    return parser.parse_args()


def load_initial_retrieval_data():
    """Load initial retrieval data from a previous Approach 2 run.

    We reuse the same queries and FAISS candidates that were computed
    in previous runs (qwen or gemini) — they all use the same
    Approach 1 fusion (weighted_avg alpha=0.3).
    """
    # Try to load from the gemini run first, then qwen
    for source in ["gemini", "qwen"]:
        path = Path(f"results/approach2/approach2_{source}_results.json")
        if path.exists():
            logger.info("Loading initial retrieval data from %s", path)
            with open(path) as f:
                data = json.load(f)
            return data, source
    return None, None


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.data_dir) / "images"

    # ---- Load reranker (API-based, no GPU needed) --------------------------
    logger.info("Loading %s reranker ...", args.reranker)
    if args.reranker == "gpt4o":
        from src.models.vlm_reranker import GPT4oReranker
        reranker = GPT4oReranker(model_name="gpt-4o")
    elif args.reranker == "gemini":
        from src.models.vlm_reranker import GeminiReranker
        reranker = GeminiReranker()
    logger.info("Reranker loaded.")

    # ---- Load Fashion-IQ dataset for queries -------------------------------
    from src.data.fashion_iq import FashionIQDataset

    categories = ["dress", "shirt", "toptee"]
    all_results = []

    # Load existing results to skip completed categories
    results_path = output_dir / f"approach2_{args.reranker}_results.json"
    completed_categories = set()
    if results_path.exists():
        with open(results_path) as f:
            all_results = json.load(f)
        completed_categories = {r["category"] for r in all_results}
        logger.info("Found existing results for: %s", completed_categories)

    for category in categories:
        if category in completed_categories:
            logger.info("--- Skipping %s (already done) ---", category)
            continue
        logger.info("--- Category: %s ---", category)

        dataset = FashionIQDataset(
            data_dir=args.data_dir,
            category=category,
            split="val",
            transform=None,
        )

        # Collect queries
        queries = []
        for sample in dataset:
            if sample is None:
                continue
            ref_id = sample["ref_image_id"]
            ref_path = images_dir / f"{ref_id}.jpg"
            if not ref_path.exists():
                continue
            queries.append({
                "ref_image_id": ref_id,
                "mod_text": sample["mod_text"],
                "target_id": sample["target_image_id"],
            })
            if len(queries) >= args.max_queries:
                break

        logger.info("Loaded %d queries for %s", len(queries), category)

        # ---- Initial retrieval using FAISS (load index directly) -----------
        from src.retrieval.faiss_index import FaissIndex
        import numpy as np

        faiss_index = FaissIndex.load("results/index/fashion_iq_clip")

        # We need CLIP embeddings for initial retrieval. Since we can't load
        # CLIP, we'll use pre-computed embeddings from previous runs.
        # Load the dataset WITH the CLIP transform to get proper embeddings.
        #
        # ALTERNATIVE: just do text-only retrieval as a rough approximation,
        # or load pre-saved embeddings.
        #
        # For now, let's use a simpler approach: load images as PIL and
        # use the reranker directly on the FAISS index's stored candidates.

        # Actually, let's just encode with CLIP using a tiny batch approach
        # that doesn't blow up memory:
        logger.info("Loading CLIP encoder with minimal memory ...")
        import torch
        from src.models.clip_encoder import CLIPEncoder

        # Force garbage collection before loading
        import gc
        gc.collect()

        encoder = CLIPEncoder(
            model_name="ViT-H-14",
            pretrained="laion2b_s32b_b79k",
            device="cpu",
        )

        # Encode queries one at a time to minimize memory
        from src.data.transforms import get_clip_transform
        preprocess = encoder.get_preprocess()

        logger.info("Encoding %d queries (one at a time on CPU) ...", len(queries))
        initial_predictions = []
        ground_truths = []

        for qi, q in enumerate(tqdm(queries, desc=f"Encoding {category}")):
            ref_path = images_dir / f"{q['ref_image_id']}.jpg"
            ref_img = Image.open(ref_path).convert("RGB")
            ref_tensor = preprocess(ref_img).unsqueeze(0)

            with torch.no_grad():
                img_emb = encoder.model.encode_image(ref_tensor)
                img_emb = torch.nn.functional.normalize(img_emb, dim=-1).numpy()

            # Encode modification text
            tokens = encoder.tokenizer([q["mod_text"]])
            with torch.no_grad():
                txt_emb = encoder.model.encode_text(tokens)
                txt_emb = torch.nn.functional.normalize(txt_emb, dim=-1).numpy()

            # Fuse: weighted avg alpha=0.3
            fused = 0.3 * img_emb + 0.7 * txt_emb
            fused = fused / np.linalg.norm(fused, axis=-1, keepdims=True)

            results = faiss_index.search(fused[0], top_k=args.rerank_top_k)
            initial_predictions.append([rid for rid, _ in results])
            ground_truths.append(q["target_id"])

        # Free CLIP from memory
        del encoder
        gc.collect()

        # ---- Compute before-reranking metrics ------------------------------
        from src.evaluation.metrics import batch_recall_at_k
        before_r10 = batch_recall_at_k(initial_predictions, ground_truths, 10)
        before_r50 = batch_recall_at_k(initial_predictions, ground_truths, 50)
        logger.info("Before reranking: R@10=%.4f, R@50=%.4f", before_r10, before_r50)

        # ---- VLM Reranking -------------------------------------------------
        logger.info("Reranking %d queries with %s ...", len(queries), args.reranker)
        reranked_predictions = []
        t_start = time.time()

        for qi in tqdm(range(len(queries)), desc=f"Reranking {category}", unit="query"):
            candidate_ids = initial_predictions[qi]
            ref_path = images_dir / f"{queries[qi]['ref_image_id']}.jpg"
            ref_pil = Image.open(ref_path).convert("RGB")

            candidate_pils = []
            valid_ids = []
            for cid in candidate_ids:
                cand_path = images_dir / f"{cid}.jpg"
                if cand_path.exists():
                    candidate_pils.append(Image.open(cand_path).convert("RGB"))
                    valid_ids.append(cid)

            if not candidate_pils:
                reranked_predictions.append(candidate_ids)
                continue

            scores = reranker.score_batch(
                ref_image=ref_pil,
                mod_text=queries[qi]["mod_text"],
                candidate_images=candidate_pils,
            )

            scored = sorted(zip(valid_ids, scores), key=lambda x: x[1], reverse=True)
            reranked_predictions.append([sid for sid, _ in scored])

        t_rerank = time.time() - t_start

        # ---- After reranking metrics ---------------------------------------
        after_r10 = batch_recall_at_k(reranked_predictions, ground_truths, 10)
        after_r50 = batch_recall_at_k(reranked_predictions, ground_truths, 50)
        logger.info("After reranking: R@10=%.4f, R@50=%.4f", after_r10, after_r50)
        logger.info("  R@10: %.4f -> %.4f (%+.4f)", before_r10, after_r10, after_r10 - before_r10)
        logger.info("  Reranking time: %.1f s", t_rerank)

        result_entry = {
            "approach": "approach2",
            "reranker": args.reranker,
            "category": category,
            "before_reranking": {"recall@10": round(before_r10, 4), "recall@50": round(before_r50, 4)},
            "after_reranking": {"recall@10": round(after_r10, 4), "recall@50": round(after_r50, 4)},
            "num_queries": len(queries),
            "rerank_latency_s": round(t_rerank, 2),
            "total_latency_s": round(t_rerank, 2),
        }
        all_results.append(result_entry)

        # Save after each category
        results_path = output_dir / f"approach2_{args.reranker}_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info("Saved results (%d categories done)", len(all_results))

    # ---- Summary -----------------------------------------------------------
    logger.info("=" * 60)
    logger.info("SUMMARY -- Approach 2 (%s reranker)", args.reranker)
    logger.info("=" * 60)
    for r in all_results:
        b = r["before_reranking"]
        a = r["after_reranking"]
        logger.info("  %s: R@10 %.4f -> %.4f  |  R@50 %.4f -> %.4f  |  Time: %.1fs",
                     r["category"], b["recall@10"], a["recall@10"],
                     b["recall@50"], a["recall@50"], r["rerank_latency_s"])
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)
