#!/usr/bin/env python3
"""
Build a FAISS index from Fashion-IQ catalog images.

Encodes all catalog images using a CLIP or SigLIP model and stores the
resulting FAISS index to disk for downstream retrieval scripts.

Usage
-----
    python scripts/build_index.py \
        --config configs/approach1_fusion.yaml \
        --data_dir data/fashion_iq \
        --output_dir results/index \
        --model_type clip
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Allow imports from project root regardless of where the script is invoked.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.models.clip_encoder import CLIPEncoder
from src.data import FashionIQCatalog
from src.retrieval.faiss_index import FaissIndex

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a human-friendly format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(path: str) -> dict:
    """Load a YAML configuration file and return as a dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "cuda") -> str:
    """Return *requested* if available, otherwise fall back to cpu."""
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable -- falling back to CPU.")
        return "cpu"
    return requested


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from Fashion-IQ catalog images."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/approach1_fusion.yaml",
        help="Path to the Approach 1 config YAML.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/fashion_iq",
        help="Root directory of the Fashion-IQ dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/index",
        help="Directory where the FAISS index will be saved.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["clip", "siglip"],
        default="clip",
        help="Which encoder to use: 'clip' (ViT-H-14) or 'siglip'.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override the batch size from the config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    setup_logging()
    logger.info("=== Build FAISS Index ===")

    # ---- Load config --------------------------------------------------------
    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    device = get_device(cfg.get("device", "cuda"))
    batch_size = args.batch_size or cfg.get("batch_size", 64)
    index_type = cfg.get("faiss_index_type", "IndexFlatIP")

    # ---- Select model -------------------------------------------------------
    if args.model_type == "siglip":
        model_cfg = cfg.get("siglip_model", {})
        model_name = model_cfg["name"]
        pretrained = model_cfg.get("pretrained", None)
    else:
        model_cfg = cfg["clip_model"]
        model_name = model_cfg["name"]
        pretrained = model_cfg.get("pretrained", None)

    logger.info("Model type: %s  |  name: %s  |  pretrained: %s",
                args.model_type, model_name, pretrained)

    # ---- Load encoder -------------------------------------------------------
    encoder = CLIPEncoder(model_name=model_name, pretrained=pretrained, device=device)
    embedding_dim = encoder.get_embedding_dim()
    logger.info("Encoder loaded. Embedding dim = %d", embedding_dim)

    # ---- Load catalog images ------------------------------------------------
    logger.info("Loading Fashion-IQ catalog from %s ...", args.data_dir)
    catalog = FashionIQCatalog(
        data_dir=args.data_dir,
        categories=cfg.get("dataset", {}).get("categories", ["dress", "shirt", "toptee"]),
        transform=encoder.get_preprocess(),
    )
    logger.info("Catalog size: %d images", len(catalog))

    if len(catalog) == 0:
        logger.error("No catalog images found. Check --data_dir and dataset structure.")
        sys.exit(1)

    # ---- Encode all images in batches ---------------------------------------
    logger.info("Encoding catalog images (batch_size=%d) ...", batch_size)
    all_embeddings: list[np.ndarray] = []
    all_ids: list[str] = []

    t_start = time.time()

    def collate_skip_none(batch):
        """Filter out None entries from missing images, then collate."""
        batch = [item for item in batch if item is not None]
        if not batch:
            return None
        images = torch.stack([item[0] for item in batch])
        image_ids = [item[1] for item in batch]
        return images, image_ids

    loader = torch.utils.data.DataLoader(
        catalog,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # use 0 workers to avoid multiprocessing issues with missing files
        pin_memory=(device == "cuda"),
        collate_fn=collate_skip_none,
    )

    for batch in tqdm(loader, desc="Encoding images", unit="batch"):
        if batch is None:
            continue
        images, image_ids = batch

        embeddings = encoder.encode_image(images, batch_size=images.size(0))
        all_embeddings.append(embeddings.cpu().numpy())
        all_ids.extend(image_ids)

    t_encode = time.time() - t_start
    logger.info("Encoding completed in %.1f s", t_encode)

    # ---- Build FAISS index --------------------------------------------------
    logger.info("Building FAISS index (type=%s) ...", index_type)
    embeddings_np = np.concatenate(all_embeddings, axis=0).astype(np.float32)

    faiss_index = FaissIndex(embedding_dim=embedding_dim, index_type=index_type)
    faiss_index.add(embeddings_np, all_ids)

    # ---- Save index ---------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_base_path = str(output_dir / f"fashion_iq_{args.model_type}")
    faiss_index.save(index_base_path)

    t_total = time.time() - t_start

    # ---- Summary ------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Index build complete")
    logger.info("  Images indexed  : %d", len(faiss_index))
    logger.info("  Embedding dim   : %d", embedding_dim)
    logger.info("  Index type      : %s", index_type)
    logger.info("  Model           : %s (%s)", model_name, args.model_type)
    logger.info("  Saved to        : %s", index_base_path)
    logger.info("  Encode time     : %.1f s", t_encode)
    logger.info("  Total time      : %.1f s", t_total)
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
