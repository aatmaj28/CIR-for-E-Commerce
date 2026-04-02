#!/usr/bin/env python3
"""
Comprehensive evaluation and comparison across all approaches.

Loads result JSON files from each approach, generates comparison tables
(CSV) and publication-quality figures (PDF/PNG).

Usage
-----
    python scripts/evaluate.py \
        --results_dir results \
        --output_dir results
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))
# ---------------------------------------------------------------------------

import numpy as np
import pandas as pd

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


# ---------------------------------------------------------------------------
# Result loading
# ---------------------------------------------------------------------------

def _load_approach1_results(results_dir: Path) -> list[dict]:
    """Load Approach 1 result entries."""
    path = results_dir / "approach1" / "approach1_results.json"
    if not path.exists():
        logger.warning("Approach 1 results not found at %s", path)
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_approach2_results(results_dir: Path) -> list[dict]:
    """Load all Approach 2 result files (one per reranker)."""
    pattern = str(results_dir / "approach2" / "approach2_*_results.json")
    entries: list[dict] = []
    for fp in sorted(glob.glob(pattern)):
        with open(fp, "r", encoding="utf-8") as fh:
            entries.extend(json.load(fh))
    if not entries:
        logger.warning("No Approach 2 results found under %s/approach2/", results_dir)
    return entries


def _load_approach3_results(results_dir: Path) -> list[dict]:
    """Load all Approach 3 result files (one per captioner/modifier combo)."""
    pattern = str(results_dir / "approach3" / "approach3_*_results.json")
    entries: list[dict] = []
    for fp in sorted(glob.glob(pattern)):
        with open(fp, "r", encoding="utf-8") as fh:
            entries.extend(json.load(fh))
    if not entries:
        logger.warning("No Approach 3 results found under %s/approach3/", results_dir)
    return entries


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def build_overall_table(
    a1: list[dict], a2: list[dict], a3: list[dict],
) -> pd.DataFrame:
    """Build an overall comparison table: approach x metric (averaged across categories)."""
    rows: list[dict] = []

    # -- Approach 1: pick best strategy per category, then average.
    if a1:
        # Group by (strategy, alpha) and average metrics across categories.
        from collections import defaultdict
        grouped: dict[str, list[dict]] = defaultdict(list)
        for r in a1:
            label = r["strategy"] + (f"_a{r['alpha']}" if r["alpha"] is not None else "")
            grouped[label].append(r)

        for label, entries in grouped.items():
            avg_metrics: dict[str, float] = {}
            all_metric_keys = set()
            for e in entries:
                all_metric_keys.update(e["metrics"].keys())
            for mk in all_metric_keys:
                vals = [e["metrics"].get(mk, 0.0) for e in entries]
                avg_metrics[mk] = np.mean(vals)

            avg_latency = np.mean([e.get("latency_s", 0.0) for e in entries])

            row = {"approach": f"A1: {label}", **{k: round(v, 4) for k, v in avg_metrics.items()},
                   "latency_s": round(avg_latency, 2)}
            rows.append(row)

    # -- Approach 2: one row per reranker.
    if a2:
        from collections import defaultdict
        grouped_a2: dict[str, list[dict]] = defaultdict(list)
        for r in a2:
            grouped_a2[r.get("reranker", "unknown")].append(r)

        for reranker, entries in grouped_a2.items():
            avg_metrics = {}
            all_keys = set()
            for e in entries:
                all_keys.update(e.get("after_reranking", {}).keys())
            for mk in all_keys:
                vals = [e.get("after_reranking", {}).get(mk, 0.0) for e in entries]
                avg_metrics[mk] = np.mean(vals)

            avg_latency = np.mean([e.get("total_latency_s", 0.0) for e in entries])

            row = {"approach": f"A2: {reranker}", **{k: round(v, 4) for k, v in avg_metrics.items()},
                   "latency_s": round(avg_latency, 2)}
            rows.append(row)

    # -- Approach 3: one row per (captioner, modifier) combo.
    if a3:
        from collections import defaultdict
        grouped_a3: dict[str, list[dict]] = defaultdict(list)
        for r in a3:
            label = f"{r.get('captioner', '?')}+{r.get('modifier', '?')}"
            grouped_a3[label].append(r)

        for label, entries in grouped_a3.items():
            avg_metrics = {}
            all_keys = set()
            for e in entries:
                all_keys.update(e.get("metrics", {}).keys())
            for mk in all_keys:
                vals = [e.get("metrics", {}).get(mk, 0.0) for e in entries]
                avg_metrics[mk] = np.mean(vals)

            avg_latency = np.mean([e.get("total_latency_s", 0.0) for e in entries])

            row = {"approach": f"A3: {label}", **{k: round(v, 4) for k, v in avg_metrics.items()},
                   "latency_s": round(avg_latency, 2)}
            rows.append(row)

    return pd.DataFrame(rows)


def build_by_category_table(
    a1: list[dict], a2: list[dict], a3: list[dict],
) -> pd.DataFrame:
    """Build a per-category comparison table."""
    rows: list[dict] = []

    # Approach 1: best strategy per category.
    if a1:
        from collections import defaultdict
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for r in a1:
            by_cat[r["category"]].append(r)

        for cat, entries in by_cat.items():
            # Pick best by recall@10.
            best = max(entries, key=lambda e: e["metrics"].get("recall@10", 0.0))
            label = best["strategy"] + (f"_a{best['alpha']}" if best["alpha"] is not None else "")
            row = {
                "approach": f"A1: {label}",
                "category": cat,
                **{k: v for k, v in best["metrics"].items()},
                "latency_s": best.get("latency_s", 0.0),
            }
            rows.append(row)

    # Approach 2.
    for r in a2:
        row = {
            "approach": f"A2: {r.get('reranker', '?')}",
            "category": r.get("category", "?"),
            **{k: v for k, v in r.get("after_reranking", {}).items()},
            "latency_s": r.get("total_latency_s", 0.0),
        }
        rows.append(row)

    # Approach 3.
    for r in a3:
        label = f"{r.get('captioner', '?')}+{r.get('modifier', '?')}"
        row = {
            "approach": f"A3: {label}",
            "category": r.get("category", "?"),
            **{k: v for k, v in r.get("metrics", {}).items()},
            "latency_s": r.get("total_latency_s", 0.0),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def build_alpha_sweep_table(a1: list[dict]) -> pd.DataFrame:
    """Build a table of weighted_avg results across alpha values and categories."""
    rows = [
        {
            "category": r["category"],
            "alpha": r["alpha"],
            **{k: v for k, v in r["metrics"].items()},
        }
        for r in a1
        if r["strategy"] == "weighted_avg" and r["alpha"] is not None
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot generation
# ---------------------------------------------------------------------------

def generate_plots(
    overall_df: pd.DataFrame,
    by_cat_df: pd.DataFrame,
    alpha_df: pd.DataFrame,
    a1: list[dict],
    a2: list[dict],
    a3: list[dict],
    figures_dir: Path,
) -> None:
    """Generate all comparison figures and save to *figures_dir*."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", font_scale=1.1)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Bar chart: Recall@10 across approaches -------------------------
    if not overall_df.empty and "recall@10" in overall_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_df = overall_df.sort_values("recall@10", ascending=True)
        colors = []
        for label in sorted_df["approach"]:
            if label.startswith("A1"):
                colors.append("#4C72B0")
            elif label.startswith("A2"):
                colors.append("#DD8452")
            else:
                colors.append("#55A868")

        ax.barh(sorted_df["approach"], sorted_df["recall@10"], color=colors)
        ax.set_xlabel("Recall@10")
        ax.set_title("Recall@10 Comparison Across Approaches")
        ax.set_xlim(0, 1.0)

        for i, (val, label) in enumerate(zip(sorted_df["recall@10"], sorted_df["approach"])):
            ax.text(val + 0.005, i, f"{val:.4f}", va="center", fontsize=9)

        plt.tight_layout()
        fig.savefig(figures_dir / "recall_at_10_comparison.png", dpi=150, bbox_inches="tight")
        fig.savefig(figures_dir / "recall_at_10_comparison.pdf", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved recall@10 comparison chart.")

    # ---- 2. Heatmap: Performance by category x approach ---------------------
    if not by_cat_df.empty and "recall@10" in by_cat_df.columns:
        pivot = by_cat_df.pivot_table(
            index="approach", columns="category", values="recall@10", aggfunc="max"
        )
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(10, max(6, len(pivot) * 0.6)))
            sns.heatmap(
                pivot, annot=True, fmt=".4f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, vmin=0, vmax=1.0,
            )
            ax.set_title("Recall@10 by Category and Approach")
            ax.set_ylabel("")
            plt.tight_layout()
            fig.savefig(figures_dir / "category_heatmap.png", dpi=150, bbox_inches="tight")
            fig.savefig(figures_dir / "category_heatmap.pdf", bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved category heatmap.")

    # ---- 3. Heatmap: Performance by modification type x approach ------------
    # (Modification type data would need to be embedded in results; generate
    #  a placeholder note if not available.)
    logger.info("Modification-type heatmap: requires per-mod-type breakdowns in results.")

    # ---- 4. Latency comparison bar chart ------------------------------------
    if not overall_df.empty and "latency_s" in overall_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_df = overall_df.sort_values("latency_s", ascending=True)
        colors = []
        for label in sorted_df["approach"]:
            if label.startswith("A1"):
                colors.append("#4C72B0")
            elif label.startswith("A2"):
                colors.append("#DD8452")
            else:
                colors.append("#55A868")

        ax.barh(sorted_df["approach"], sorted_df["latency_s"], color=colors)
        ax.set_xlabel("Average Latency (seconds)")
        ax.set_title("Latency Comparison Across Approaches")

        for i, (val, label) in enumerate(zip(sorted_df["latency_s"], sorted_df["approach"])):
            ax.text(val + 0.1, i, f"{val:.2f}s", va="center", fontsize=9)

        plt.tight_layout()
        fig.savefig(figures_dir / "latency_comparison.png", dpi=150, bbox_inches="tight")
        fig.savefig(figures_dir / "latency_comparison.pdf", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved latency comparison chart.")

    # ---- 5. Alpha sweep plot for Approach 1 ---------------------------------
    if not alpha_df.empty and "recall@10" in alpha_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        categories = alpha_df["category"].unique()
        palette = sns.color_palette("husl", len(categories))

        for i, cat in enumerate(sorted(categories)):
            cat_data = alpha_df[alpha_df["category"] == cat].sort_values("alpha")
            ax.plot(
                cat_data["alpha"], cat_data["recall@10"],
                marker="o", label=cat, color=palette[i], linewidth=2,
            )

        # Also plot mean across categories.
        mean_data = alpha_df.groupby("alpha")["recall@10"].mean().reset_index()
        ax.plot(
            mean_data["alpha"], mean_data["recall@10"],
            marker="s", label="Average", color="black",
            linewidth=2.5, linestyle="--",
        )

        ax.set_xlabel("Alpha (image weight)")
        ax.set_ylabel("Recall@10")
        ax.set_title("Approach 1: Alpha Sweep (Weighted Average Fusion)")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)

        plt.tight_layout()
        fig.savefig(figures_dir / "alpha_sweep.png", dpi=150, bbox_inches="tight")
        fig.savefig(figures_dir / "alpha_sweep.pdf", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved alpha sweep plot.")

    # ---- 6. Recall@10 vs Recall@50 scatter ----------------------------------
    if not overall_df.empty and "recall@10" in overall_df.columns and "recall@50" in overall_df.columns:
        fig, ax = plt.subplots(figsize=(8, 8))
        for _, row in overall_df.iterrows():
            if row["approach"].startswith("A1"):
                color = "#4C72B0"
            elif row["approach"].startswith("A2"):
                color = "#DD8452"
            else:
                color = "#55A868"
            ax.scatter(row["recall@10"], row["recall@50"], color=color, s=80, zorder=5)
            ax.annotate(
                row["approach"], (row["recall@10"], row["recall@50"]),
                textcoords="offset points", xytext=(5, 5), fontsize=7,
            )

        ax.set_xlabel("Recall@10")
        ax.set_ylabel("Recall@50")
        ax.set_title("Recall@10 vs Recall@50")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        plt.tight_layout()
        fig.savefig(figures_dir / "recall10_vs_recall50.png", dpi=150, bbox_inches="tight")
        fig.savefig(figures_dir / "recall10_vs_recall50.pdf", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved Recall@10 vs Recall@50 scatter.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comprehensive evaluation and comparison across all approaches."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Root directory containing approach1/, approach2/, approach3/ result files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory where figures/ and tables/ subdirectories will be created.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    setup_logging()
    logger.info("=== Comprehensive Evaluation ===")

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load all results ---------------------------------------------------
    logger.info("Loading results from %s ...", results_dir)
    a1 = _load_approach1_results(results_dir)
    a2 = _load_approach2_results(results_dir)
    a3 = _load_approach3_results(results_dir)

    total = len(a1) + len(a2) + len(a3)
    logger.info("Loaded result entries: A1=%d  A2=%d  A3=%d  (total=%d)",
                len(a1), len(a2), len(a3), total)

    if total == 0:
        logger.error(
            "No result files found. Run the approach scripts first and "
            "ensure results are saved under %s/approach*/.", results_dir
        )
        sys.exit(1)

    # ---- Build tables -------------------------------------------------------
    logger.info("Building comparison tables ...")

    overall_df = build_overall_table(a1, a2, a3)
    by_cat_df = build_by_category_table(a1, a2, a3)
    alpha_df = build_alpha_sweep_table(a1)

    # Save CSV files.
    if not overall_df.empty:
        overall_path = tables_dir / "overall_comparison.csv"
        overall_df.to_csv(overall_path, index=False)
        logger.info("Saved: %s", overall_path)

    if not by_cat_df.empty:
        by_cat_path = tables_dir / "by_category_comparison.csv"
        by_cat_df.to_csv(by_cat_path, index=False)
        logger.info("Saved: %s", by_cat_path)

    if not alpha_df.empty:
        alpha_path = tables_dir / "alpha_sweep.csv"
        alpha_df.to_csv(alpha_path, index=False)
        logger.info("Saved: %s", alpha_path)

    # ---- Generate plots -----------------------------------------------------
    logger.info("Generating plots ...")
    generate_plots(overall_df, by_cat_df, alpha_df, a1, a2, a3, figures_dir)

    # ---- Print summary to console -------------------------------------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("OVERALL COMPARISON")
    logger.info("=" * 80)

    if not overall_df.empty:
        # Format and print.
        display_cols = [c for c in ["approach", "recall@10", "recall@50", "latency_s"]
                        if c in overall_df.columns]
        summary = overall_df[display_cols].copy()
        if "recall@10" in summary.columns:
            summary = summary.sort_values("recall@10", ascending=False)
        logger.info("\n%s", summary.to_string(index=False))
    else:
        logger.info("No overall comparison data available.")

    logger.info("")
    logger.info("=" * 80)
    logger.info("BY CATEGORY")
    logger.info("=" * 80)

    if not by_cat_df.empty:
        display_cols = [c for c in ["approach", "category", "recall@10", "recall@50", "latency_s"]
                        if c in by_cat_df.columns]
        summary = by_cat_df[display_cols].copy()
        if "recall@10" in summary.columns:
            summary = summary.sort_values(["category", "recall@10"], ascending=[True, False])
        logger.info("\n%s", summary.to_string(index=False))
    else:
        logger.info("No per-category data available.")

    if not alpha_df.empty:
        logger.info("")
        logger.info("=" * 80)
        logger.info("ALPHA SWEEP (Approach 1 weighted_avg)")
        logger.info("=" * 80)
        alpha_pivot = alpha_df.pivot_table(index="alpha", columns="category", values="recall@10")
        if not alpha_pivot.empty:
            alpha_pivot["mean"] = alpha_pivot.mean(axis=1)
            logger.info("\n%s", alpha_pivot.to_string())

            best_alpha = alpha_pivot["mean"].idxmax()
            logger.info("\nBest alpha = %.1f  (mean Recall@10 = %.4f)",
                        best_alpha, alpha_pivot.loc[best_alpha, "mean"])

    # ---- Output locations ---------------------------------------------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("Output locations:")
    logger.info("  Figures : %s", figures_dir.resolve())
    logger.info("  Tables  : %s", tables_dir.resolve())
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
