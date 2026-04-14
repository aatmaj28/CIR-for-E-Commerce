"""
Approach 1b: Learned Fusion — trains a lightweight MLP to combine
CLIP image and text embeddings, then evaluates on the val set.

This addresses feedback about exploring learnable weighting mechanisms
in the fusion stage to narrow the accuracy gap with VLM reranking.

Usage:
    python scripts/run_learned_fusion.py --data_dir data/fashion_iq \
        --index_path results/index/fashion_iq_clip --output_dir results/approach1b
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.clip_encoder import CLIPEncoder
from src.data.fashion_iq import FashionIQDataset
from src.retrieval.faiss_index import FaissIndex
from src.evaluation.metrics import batch_recall_at_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---- Learned Fusion Models ------------------------------------------------

class LinearFusion(nn.Module):
    """Learnable linear projection: q = W * [e_img; e_txt] + b"""
    def __init__(self, embed_dim=1024):
        super().__init__()
        self.proj = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, img_emb, txt_emb):
        combined = torch.cat([img_emb, txt_emb], dim=-1)
        fused = self.proj(combined)
        return F.normalize(fused, dim=-1)


class MLPFusion(nn.Module):
    """Two-layer MLP fusion with residual connection."""
    def __init__(self, embed_dim=1024, hidden_dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, img_emb, txt_emb):
        combined = torch.cat([img_emb, txt_emb], dim=-1)
        h = self.dropout(self.relu(self.fc1(combined)))
        fused = self.fc2(h)
        return F.normalize(fused, dim=-1)


class GatedFusion(nn.Module):
    """Gated fusion: learns a per-dimension gate to blend image and text."""
    def __init__(self, embed_dim=1024):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )

    def forward(self, img_emb, txt_emb):
        combined = torch.cat([img_emb, txt_emb], dim=-1)
        g = self.gate(combined)  # per-dimension gate in [0, 1]
        fused = g * img_emb + (1 - g) * txt_emb
        return F.normalize(fused, dim=-1)


# ---- Training --------------------------------------------------------------

def train_fusion_model(model, train_img_embs, train_txt_embs, target_embs,
                       epochs=30, batch_size=256, lr=1e-3, device="cpu"):
    """Train fusion model with cosine similarity loss.

    Loss: maximize cosine similarity between fused query and target embedding,
    minimize similarity with random negatives (in-batch negatives).
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    dataset = TensorDataset(
        torch.FloatTensor(train_img_embs),
        torch.FloatTensor(train_txt_embs),
        torch.FloatTensor(target_embs),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for img_emb, txt_emb, tgt_emb in loader:
            img_emb = img_emb.to(device)
            txt_emb = txt_emb.to(device)
            tgt_emb = tgt_emb.to(device)

            fused = model(img_emb, txt_emb)

            # InfoNCE-style contrastive loss with in-batch negatives
            # Similarity of fused query with all targets in the batch
            sim_matrix = torch.matmul(fused, tgt_emb.T)  # (B, B)
            temperature = 0.07
            sim_matrix = sim_matrix / temperature

            # Diagonal = positive pairs, off-diagonal = negatives
            labels = torch.arange(sim_matrix.size(0), device=device)
            loss = F.cross_entropy(sim_matrix, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info("  Epoch %d/%d  loss=%.4f  lr=%.6f",
                        epoch + 1, epochs, avg_loss, scheduler.get_last_lr()[0])

    model.eval()
    return model


# ---- Main -------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Learned Fusion for CIR")
    parser.add_argument("--data_dir", default="data/fashion_iq")
    parser.add_argument("--index_path", default="results/index/fashion_iq_clip")
    parser.add_argument("--output_dir", default="results/approach1b")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def encode_dataset(encoder, dataset, desc="Encoding"):
    """Encode all reference images, modification texts, and target images."""
    ref_tensors, mod_texts, target_ids, ref_ids = [], [], [], []

    for sample in tqdm(dataset, desc=desc, unit="query"):
        if sample is None:
            continue
        ref_tensors.append(sample["ref_image"])
        mod_texts.append(sample["mod_text"])
        target_ids.append(sample["target_image_id"])
        ref_ids.append(sample["ref_image_id"])

    # Encode reference images
    ref_stack = torch.stack(ref_tensors)
    ref_embs = encoder.encode_image(ref_stack, batch_size=64).cpu().numpy()

    # Encode modification texts
    txt_embs = encoder.encode_text(mod_texts, batch_size=64).cpu().numpy()

    return ref_embs, txt_embs, target_ids, ref_ids


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("=== Learned Fusion for Composed Image Retrieval ===")
    logger.info("Device: %s", device)

    # ---- Load CLIP encoder --------------------------------------------------
    logger.info("Loading CLIP encoder ...")
    encoder = CLIPEncoder(
        model_name="ViT-H-14",
        pretrained="laion2b_s32b_b79k",
        device=device,
    )
    embed_dim = encoder.get_embedding_dim()

    # ---- Load FAISS index ---------------------------------------------------
    faiss_index = FaissIndex.load(args.index_path)
    logger.info("FAISS index: %d items", len(faiss_index))

    # ---- Encode training set ------------------------------------------------
    categories = ["dress", "shirt", "toptee"]
    all_train_ref, all_train_txt, all_train_targets = [], [], []

    logger.info("Encoding training set ...")
    for cat in categories:
        train_ds = FashionIQDataset(
            data_dir=args.data_dir, category=cat, split="train",
            transform=encoder.get_preprocess(),
        )
        ref_embs, txt_embs, target_ids, _ = encode_dataset(encoder, train_ds, f"Train {cat}")
        all_train_ref.append(ref_embs)
        all_train_txt.append(txt_embs)

        # Encode target images to get target embeddings
        for tid in tqdm(target_ids, desc=f"Target {cat}", unit="img"):
            img_path = Path(args.data_dir) / "images" / f"{tid}.jpg"
            if img_path.exists():
                from PIL import Image
                img = Image.open(img_path).convert("RGB")
                tgt_emb = encoder.encode_image_from_pil([img], batch_size=1).cpu().numpy()
                all_train_targets.append(tgt_emb[0])
            else:
                all_train_targets.append(np.zeros(embed_dim))

    train_ref = np.concatenate(all_train_ref, axis=0)
    train_txt = np.concatenate(all_train_txt, axis=0)
    train_tgt = np.stack(all_train_targets[:len(train_ref)])

    # Filter out zero target embeddings (missing images)
    valid_mask = np.linalg.norm(train_tgt, axis=1) > 0.1
    train_ref = train_ref[valid_mask]
    train_txt = train_txt[valid_mask]
    train_tgt = train_tgt[valid_mask]
    logger.info("Training samples: %d (after filtering missing targets)", len(train_ref))

    # ---- Train fusion models ------------------------------------------------
    fusion_models = {
        "linear": LinearFusion(embed_dim),
        "mlp": MLPFusion(embed_dim),
        "gated": GatedFusion(embed_dim),
    }

    trained_models = {}
    for name, model in fusion_models.items():
        logger.info("Training %s fusion model (%d params) ...",
                     name, sum(p.numel() for p in model.parameters()))
        trained = train_fusion_model(
            model, train_ref, train_txt, train_tgt,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            device=device,
        )
        trained_models[name] = trained

    # ---- Evaluate on validation set -----------------------------------------
    all_results = []

    # Also evaluate weighted_avg baseline for comparison
    logger.info("\nEvaluating on validation set ...")

    for cat in categories:
        logger.info("--- Category: %s ---", cat)
        val_ds = FashionIQDataset(
            data_dir=args.data_dir, category=cat, split="val",
            transform=encoder.get_preprocess(),
        )
        ref_embs, txt_embs, target_ids, _ = encode_dataset(encoder, val_ds, f"Val {cat}")

        # Baseline: weighted_avg alpha=0.3
        fused_baseline = 0.3 * ref_embs + 0.7 * txt_embs
        fused_baseline = fused_baseline / np.linalg.norm(fused_baseline, axis=1, keepdims=True)
        baseline_results = faiss_index.batch_search(fused_baseline, top_k=50)
        baseline_preds = [[rid for rid, _ in res] for res in baseline_results]
        baseline_r10 = batch_recall_at_k(baseline_preds, target_ids, 10)
        baseline_r50 = batch_recall_at_k(baseline_preds, target_ids, 50)
        logger.info("  Baseline (weighted_avg a=0.3): R@10=%.4f  R@50=%.4f", baseline_r10, baseline_r50)

        all_results.append({
            "approach": "approach1b",
            "category": cat,
            "strategy": "weighted_avg_baseline",
            "metrics": {"recall@10": round(baseline_r10, 4), "recall@50": round(baseline_r50, 4)},
            "num_queries": len(target_ids),
        })

        # Learned fusion models
        for name, model in trained_models.items():
            model.eval()
            with torch.no_grad():
                ref_t = torch.FloatTensor(ref_embs).to(device)
                txt_t = torch.FloatTensor(txt_embs).to(device)
                fused = model(ref_t, txt_t).cpu().numpy()

            t_start = time.time()
            results = faiss_index.batch_search(fused, top_k=50)
            latency = time.time() - t_start

            predictions = [[rid for rid, _ in res] for res in results]
            r10 = batch_recall_at_k(predictions, target_ids, 10)
            r50 = batch_recall_at_k(predictions, target_ids, 50)

            delta = r10 - baseline_r10
            logger.info("  %s fusion: R@10=%.4f (%+.4f)  R@50=%.4f  latency=%.2fs",
                         name, r10, delta, r50, latency)

            all_results.append({
                "approach": "approach1b",
                "category": cat,
                "strategy": f"learned_{name}",
                "metrics": {"recall@10": round(r10, 4), "recall@50": round(r50, 4)},
                "num_queries": len(target_ids),
                "latency_s": round(latency, 2),
            })

    # ---- Save results -------------------------------------------------------
    results_path = output_dir / "approach1b_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("\nResults saved to %s", results_path)

    # ---- Save best model ----------------------------------------------------
    best_name = None
    best_avg = 0
    for name in trained_models:
        avg_r10 = np.mean([
            r["metrics"]["recall@10"] for r in all_results
            if r["strategy"] == f"learned_{name}"
        ])
        if avg_r10 > best_avg:
            best_avg = avg_r10
            best_name = name

    if best_name:
        model_path = output_dir / f"best_fusion_{best_name}.pt"
        torch.save(trained_models[best_name].state_dict(), model_path)
        logger.info("Best model: %s (avg R@10=%.4f), saved to %s", best_name, best_avg, model_path)

    # ---- Summary ------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info("%-12s %-25s %8s %8s", "Category", "Strategy", "R@10", "R@50")
    logger.info("-" * 70)
    for r in all_results:
        logger.info("%-12s %-25s %8.4f %8.4f",
                     r["category"], r["strategy"],
                     r["metrics"]["recall@10"], r["metrics"]["recall@50"])
    logger.info("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)
