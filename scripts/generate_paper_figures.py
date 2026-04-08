"""
Generate publication-quality figures for the paper.
Run: python scripts/generate_paper_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---- Style ----------------------------------------------------------------
matplotlib.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
})

OUT_DIR = Path("results/paper_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    """Load all result JSON files."""
    a1 = json.load(open("results/approach1/approach1_results.json"))
    a2_qwen = json.load(open("results/approach2/approach2_qwen_results.json"))
    a2_gemini = json.load(open("results/approach2/approach2_gemini_results.json"))
    a2_gpt4o = json.load(open("results/approach2/approach2_gpt4o_results.json"))
    a3_qwen = json.load(open("results/approach3/approach3_qwen_qwen_results.json"))
    a3_gemini = json.load(open("results/approach3/approach3_gemini_gemini_results.json"))
    a3_gpt4o = json.load(open("results/approach3/approach3_gpt4o_gpt4o_results.json"))
    return a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o


def fig1_alpha_sweep(a1):
    """Figure 1: Alpha sweep for Approach 1 weighted average fusion."""
    categories = ["dress", "shirt", "toptee"]
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"dress": "#E74C3C", "shirt": "#3498DB", "toptee": "#2ECC71"}

    for cat in categories:
        r10_vals = []
        for alpha in alphas:
            for entry in a1:
                if (entry.get("category") == cat and
                    entry.get("strategy") == "weighted_avg" and
                    abs(entry.get("alpha", -1) - alpha) < 0.01):
                    r10_vals.append(entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)))
                    break
        ax.plot(alphas, r10_vals, "o-", color=colors[cat], label=cat.capitalize(),
                linewidth=2, markersize=7)

    # Average line
    avg_vals = []
    for alpha in alphas:
        vals = []
        for cat in categories:
            for entry in a1:
                if (entry.get("category") == cat and
                    entry.get("strategy") == "weighted_avg" and
                    abs(entry.get("alpha", -1) - alpha) < 0.01):
                    vals.append(entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)))
                    break
        avg_vals.append(np.mean(vals))
    ax.plot(alphas, avg_vals, "s--", color="black", label="Average",
            linewidth=2.5, markersize=8)

    # Mark best alpha
    best_idx = np.argmax(avg_vals)
    ax.axvline(x=alphas[best_idx], color="gray", linestyle=":", alpha=0.5)
    ax.annotate(f"Best: α={alphas[best_idx]}", xy=(alphas[best_idx], avg_vals[best_idx]),
                xytext=(alphas[best_idx] + 0.1, avg_vals[best_idx] + 0.02),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="gray"))

    ax.set_xlabel("Alpha (Image Weight)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Effect of Fusion Weight on Retrieval Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.05, 0.95)

    fig.savefig(OUT_DIR / "fig1_alpha_sweep.png")
    fig.savefig(OUT_DIR / "fig1_alpha_sweep.pdf")
    plt.close()
    print("  Saved fig1_alpha_sweep")


def fig2_approach_comparison(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o):
    """Figure 2: Main comparison bar chart — R@10 across all approaches."""
    categories = ["dress", "shirt", "toptee"]

    # Build data
    approaches = {
        "Fusion\n(CLIP α=0.3)": {},
        "Rerank\n(Qwen-3B)": {},
        "Rerank\n(Gemini)": {},
        "Rerank\n(GPT-4o)": {},
        "TextInv\n(Qwen-3B)": {},
        "TextInv\n(Gemini)": {},
        "TextInv\n(GPT-4o)": {},
    }

    # Approach 1 best (weighted_avg alpha=0.3)
    for entry in a1:
        if entry.get("strategy") == "weighted_avg" and abs(entry.get("alpha", -1) - 0.3) < 0.01:
            approaches["Fusion\n(CLIP α=0.3)"][entry["category"]] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))

    # Approach 2
    for entry in a2_qwen:
        approaches["Rerank\n(Qwen-3B)"][entry["category"]] = entry["after_reranking"]["recall@10"]
    for entry in a2_gemini:
        approaches["Rerank\n(Gemini)"][entry["category"]] = entry["after_reranking"]["recall@10"]
    for entry in a2_gpt4o:
        approaches["Rerank\n(GPT-4o)"][entry["category"]] = entry["after_reranking"]["recall@10"]

    # Approach 3
    for entry in a3_qwen:
        approaches["TextInv\n(Qwen-3B)"][entry["category"]] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))
    for entry in a3_gemini:
        approaches["TextInv\n(Gemini)"][entry["category"]] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))
    for entry in a3_gpt4o:
        approaches["TextInv\n(GPT-4o)"][entry["category"]] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))

    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(approaches))
    width = 0.22
    colors = {"dress": "#E74C3C", "shirt": "#3498DB", "toptee": "#2ECC71"}

    for i, cat in enumerate(categories):
        vals = [approaches[app].get(cat, 0) for app in approaches]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=cat.capitalize(),
                      color=colors[cat], edgecolor="white", linewidth=0.5)
        # Value labels
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xlabel("Approach & Model")
    ax.set_ylabel("Recall@10")
    ax.set_title("Retrieval Accuracy Across All Approaches and Models")
    ax.set_xticks(x)
    ax.set_xticklabels(approaches.keys(), fontsize=9)
    ax.legend(title="Category")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 0.5)

    fig.savefig(OUT_DIR / "fig2_approach_comparison.png")
    fig.savefig(OUT_DIR / "fig2_approach_comparison.pdf")
    plt.close()
    print("  Saved fig2_approach_comparison")


def fig3_reranking_improvement(a1, a2_qwen, a2_gemini, a2_gpt4o):
    """Figure 3: Before vs after reranking comparison."""
    categories = ["dress", "shirt", "toptee"]
    models = ["Qwen-3B", "Gemini 2.5", "GPT-4o"]
    data_sources = [a2_qwen, a2_gemini, a2_gpt4o]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for idx, (cat, ax) in enumerate(zip(categories, axes)):
        before_vals = []
        after_vals = []
        for src in data_sources:
            for entry in src:
                if entry["category"] == cat:
                    before_vals.append(entry["before_reranking"]["recall@10"])
                    after_vals.append(entry["after_reranking"]["recall@10"])
                    break

        x = np.arange(len(models))
        width = 0.35

        bars1 = ax.bar(x - width/2, before_vals, width, label="Before Reranking",
                       color="#BDC3C7", edgecolor="white")
        bars2 = ax.bar(x + width/2, after_vals, width, label="After Reranking",
                       color="#3498DB", edgecolor="white")

        # Delta labels
        for i, (b, a) in enumerate(zip(before_vals, after_vals)):
            delta = a - b
            color = "#27AE60" if delta > 0 else "#E74C3C" if delta < 0 else "#7F8C8D"
            sign = "+" if delta >= 0 else ""
            ax.text(i, max(a, b) + 0.01, f"{sign}{delta:.2f}", ha="center",
                    fontsize=9, fontweight="bold", color=color)

        ax.set_title(cat.capitalize(), fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_ylim(0, 0.5)
        ax.grid(True, axis="y", alpha=0.3)
        if idx == 0:
            ax.set_ylabel("Recall@10")
            ax.legend(fontsize=9)

    fig.suptitle("VLM Reranking: Before vs After (Approach 2)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_reranking_improvement.png")
    fig.savefig(OUT_DIR / "fig3_reranking_improvement.pdf")
    plt.close()
    print("  Saved fig3_reranking_improvement")


def fig4_textual_inversion_comparison(a3_qwen, a3_gemini, a3_gpt4o):
    """Figure 4: Textual inversion across models."""
    categories = ["dress", "shirt", "toptee"]
    models = ["Qwen-3B", "Gemini 2.5", "GPT-4o"]
    data_sources = [a3_qwen, a3_gemini, a3_gpt4o]
    colors = ["#E74C3C", "#F39C12", "#3498DB"]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(categories))
    width = 0.25

    for i, (model, src, color) in enumerate(zip(models, data_sources, colors)):
        vals = []
        for cat in categories:
            for entry in src:
                if entry["category"] == cat:
                    vals.append(entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)))
                    break
        bars = ax.bar(x + (i - 1) * width, vals, width, label=model, color=color,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Category")
    ax.set_ylabel("Recall@10")
    ax.set_title("Textual Inversion Pipeline: Impact of Model Quality (Approach 3)")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in categories])
    ax.legend(title="VLM / LLM")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 0.3)

    fig.savefig(OUT_DIR / "fig4_textual_inversion.png")
    fig.savefig(OUT_DIR / "fig4_textual_inversion.pdf")
    plt.close()
    print("  Saved fig4_textual_inversion")


def fig5_latency_vs_accuracy(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o):
    """Figure 5: Pareto frontier — latency vs accuracy scatter."""
    points = []

    # Approach 1 best
    a1_filtered = [e for e in a1 if e.get("strategy") == "weighted_avg" and abs(e.get("alpha", -1) - 0.3) < 0.01]
    a1_r10 = np.mean([e["metrics"]["recall@10"] for e in a1_filtered])
    a1_lat = np.mean([e["latency_s"] for e in a1_filtered])
    points.append(("Fusion (CLIP)", a1_lat, a1_r10, "#2ECC71", "s", 120))

    # Approach 2
    for name, data, color in [("Rerank (Qwen-3B)", a2_qwen, "#E74C3C"),
                               ("Rerank (Gemini)", a2_gemini, "#9B59B6"),
                               ("Rerank (GPT-4o)", a2_gpt4o, "#3498DB")]:
        r10 = np.mean([e["after_reranking"]["recall@10"] for e in data])
        lat = np.mean([e["total_latency_s"] for e in data])
        points.append((name, lat, r10, color, "^", 120))

    # Approach 3
    for name, data, color in [("TextInv (Qwen-3B)", a3_qwen, "#E67E22"),
                               ("TextInv (Gemini)", a3_gemini, "#1ABC9C"),
                               ("TextInv (GPT-4o)", a3_gpt4o, "#34495E")]:
        r10 = np.mean([e.get("metrics", e).get("recall@10", e.get("recall@10", 0)) for e in data])
        lat = np.mean([e.get("total_latency_s", e.get("latency_s", 300)) for e in data])
        points.append((name, lat, r10, color, "o", 120))

    fig, ax = plt.subplots(figsize=(10, 7))

    for name, lat, r10, color, marker, size in points:
        ax.scatter(lat, r10, c=color, marker=marker, s=size, zorder=5, edgecolors="black", linewidth=0.5)
        # Offset label to avoid overlap
        offset_x = 0.05
        offset_y = 0.005
        ax.annotate(name, (lat, r10), textcoords="offset points",
                    xytext=(10, 5), fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5))

    ax.set_xscale("log")
    ax.set_xlabel("Average Latency per Query (seconds, log scale)")
    ax.set_ylabel("Average Recall@10")
    ax.set_title("Accuracy vs. Latency Trade-off Across All Approaches")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.05, 0.4)

    fig.savefig(OUT_DIR / "fig5_latency_vs_accuracy.png")
    fig.savefig(OUT_DIR / "fig5_latency_vs_accuracy.pdf")
    plt.close()
    print("  Saved fig5_latency_vs_accuracy")


def fig6_fusion_strategies(a1):
    """Figure 6: Comparison of all fusion strategies."""
    strategies = ["weighted_avg", "arithmetic", "element_wise_product", "concat_pca"]
    strategy_labels = ["Weighted Avg\n(best α=0.3)", "Arithmetic\nAddition", "Element-wise\nProduct", "Concat\n+ PCA"]
    categories = ["dress", "shirt", "toptee"]
    colors = {"dress": "#E74C3C", "shirt": "#3498DB", "toptee": "#2ECC71"}

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(strategies))
    width = 0.22

    for i, cat in enumerate(categories):
        vals = []
        for strat in strategies:
            found = False
            for entry in a1:
                if entry.get("category") == cat and entry.get("strategy") == strat:
                    if strat == "weighted_avg" and abs(entry.get("alpha", -1) - 0.3) < 0.01:
                        vals.append(entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)))
                        found = True
                        break
                    elif strat != "weighted_avg":
                        vals.append(entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)))
                        found = True
                        break
            if not found:
                vals.append(0)

        bars = ax.bar(x + (i - 1) * width, vals, width, label=cat.capitalize(),
                      color=colors[cat], edgecolor="white")
        for bar, val in zip(bars, vals):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Fusion Strategy")
    ax.set_ylabel("Recall@10")
    ax.set_title("Comparison of Embedding Fusion Strategies (Approach 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(strategy_labels, fontsize=9)
    ax.legend(title="Category")
    ax.grid(True, axis="y", alpha=0.3)

    fig.savefig(OUT_DIR / "fig6_fusion_strategies.png")
    fig.savefig(OUT_DIR / "fig6_fusion_strategies.pdf")
    plt.close()
    print("  Saved fig6_fusion_strategies")


def fig7_heatmap(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o):
    """Figure 7: Heatmap of R@10 across all approaches and categories."""
    categories = ["dress", "shirt", "toptee"]
    approaches = [
        "Fusion (CLIP α=0.3)",
        "Rerank (Qwen-3B)",
        "Rerank (Gemini 2.5)",
        "Rerank (GPT-4o)",
        "TextInv (Qwen-3B)",
        "TextInv (Gemini 2.5)",
        "TextInv (GPT-4o)",
    ]

    data = np.zeros((len(approaches), len(categories)))

    # Fill data
    for j, cat in enumerate(categories):
        for entry in a1:
            if entry.get("strategy") == "weighted_avg" and abs(entry.get("alpha", -1) - 0.3) < 0.01 and entry["category"] == cat:
                data[0, j] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))
        for entry in a2_qwen:
            if entry["category"] == cat:
                data[1, j] = entry["after_reranking"]["recall@10"]
        for entry in a2_gemini:
            if entry["category"] == cat:
                data[2, j] = entry["after_reranking"]["recall@10"]
        for entry in a2_gpt4o:
            if entry["category"] == cat:
                data[3, j] = entry["after_reranking"]["recall@10"]
        for entry in a3_qwen:
            if entry["category"] == cat:
                data[4, j] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))
        for entry in a3_gemini:
            if entry["category"] == cat:
                data[5, j] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))
        for entry in a3_gpt4o:
            if entry["category"] == cat:
                data[6, j] = entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0))

    fig, ax = plt.subplots(figsize=(8, 7))

    sns.heatmap(data, annot=True, fmt=".3f", cmap="YlOrRd",
                xticklabels=[c.capitalize() for c in categories],
                yticklabels=approaches,
                ax=ax, vmin=0, vmax=0.45,
                linewidths=1, linecolor="white",
                annot_kws={"fontsize": 11, "fontweight": "bold"})

    ax.set_title("Recall@10 Across All Approaches and Categories", fontsize=13)
    ax.set_xlabel("Category", fontsize=12)
    ax.set_ylabel("")

    fig.savefig(OUT_DIR / "fig7_heatmap.png")
    fig.savefig(OUT_DIR / "fig7_heatmap.pdf")
    plt.close()
    print("  Saved fig7_heatmap")


def fig8_recall_at_50(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o):
    """Figure 8: R@50 comparison (broader retrieval quality)."""
    categories = ["dress", "shirt", "toptee"]

    approaches_data = {
        "Fusion (α=0.3)": {},
        "Rerank (Qwen-3B)": {},
        "Rerank (Gemini)": {},
        "Rerank (GPT-4o)": {},
        "TextInv (Qwen-3B)": {},
        "TextInv (Gemini)": {},
        "TextInv (GPT-4o)": {},
    }

    for entry in a1:
        if entry.get("strategy") == "weighted_avg" and abs(entry.get("alpha", -1) - 0.3) < 0.01:
            approaches_data["Fusion (α=0.3)"][entry["category"]] = entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0))
    for entry in a2_qwen:
        approaches_data["Rerank (Qwen-3B)"][entry["category"]] = entry["after_reranking"]["recall@50"]
    for entry in a2_gemini:
        approaches_data["Rerank (Gemini)"][entry["category"]] = entry["after_reranking"]["recall@50"]
    for entry in a2_gpt4o:
        approaches_data["Rerank (GPT-4o)"][entry["category"]] = entry["after_reranking"]["recall@50"]
    for entry in a3_qwen:
        approaches_data["TextInv (Qwen-3B)"][entry["category"]] = entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0))
    for entry in a3_gemini:
        approaches_data["TextInv (Gemini)"][entry["category"]] = entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0))
    for entry in a3_gpt4o:
        approaches_data["TextInv (GPT-4o)"][entry["category"]] = entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0))

    # Average R@50
    avg_r50 = {}
    for app, cats in approaches_data.items():
        avg_r50[app] = np.mean(list(cats.values())) if cats else 0

    # Sort by average
    sorted_apps = sorted(avg_r50, key=avg_r50.get, reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors_map = {
        "Fusion (α=0.3)": "#2ECC71",
        "Rerank (Qwen-3B)": "#E74C3C",
        "Rerank (Gemini)": "#9B59B6",
        "Rerank (GPT-4o)": "#3498DB",
        "TextInv (Qwen-3B)": "#E67E22",
        "TextInv (Gemini)": "#1ABC9C",
        "TextInv (GPT-4o)": "#34495E",
    }

    y = np.arange(len(sorted_apps))
    vals = [avg_r50[app] for app in sorted_apps]
    bars = ax.barh(y, vals, color=[colors_map[app] for app in sorted_apps],
                   edgecolor="white", height=0.6)

    for bar, val in zip(bars, vals):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels(sorted_apps)
    ax.set_xlabel("Average Recall@50")
    ax.set_title("Recall@50 Comparison (Broader Retrieval Quality)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.savefig(OUT_DIR / "fig8_recall_at_50.png")
    fig.savefig(OUT_DIR / "fig8_recall_at_50.pdf")
    plt.close()
    print("  Saved fig8_recall_at_50")


def table1_main_results(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o):
    """Generate main results table as CSV and formatted string."""
    rows = []

    # Approach 1
    for cat in ["dress", "shirt", "toptee"]:
        for entry in a1:
            if entry.get("strategy") == "weighted_avg" and abs(entry.get("alpha", -1) - 0.3) < 0.01 and entry["category"] == cat:
                rows.append({
                    "Approach": "1. Embedding Fusion",
                    "Model": "CLIP ViT-H-14 (α=0.3)",
                    "Category": cat,
                    "R@10": entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)),
                    "R@50": entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0)),
                    "Latency (s)": round(entry["latency_s"], 2),
                })

    # Approach 2
    for name, data in [("Qwen2.5-VL-3B", a2_qwen), ("Gemini 2.5 Flash", a2_gemini), ("GPT-4o", a2_gpt4o)]:
        for entry in data:
            rows.append({
                "Approach": "2. VLM Reranking",
                "Model": name,
                "Category": entry["category"],
                "R@10": entry["after_reranking"]["recall@10"],
                "R@50": entry["after_reranking"]["recall@50"],
                "Latency (s)": round(entry["total_latency_s"], 2),
            })

    # Approach 3
    for name, data in [("Qwen2.5-VL-3B", a3_qwen), ("Gemini 2.5 Flash", a3_gemini), ("GPT-4o", a3_gpt4o)]:
        for entry in data:
            rows.append({
                "Approach": "3. Textual Inversion",
                "Model": name,
                "Category": entry["category"],
                "R@10": entry.get("metrics", entry).get("recall@10", entry.get("recall@10", 0)),
                "R@50": entry.get("metrics", entry).get("recall@50", entry.get("recall@50", 0)),
                "Latency (s)": round(entry.get("total_latency_s", entry.get("latency_s", 0)), 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "table1_all_results.csv", index=False)

    # Also create a pivot summary
    summary_rows = []
    for approach_model in df.groupby(["Approach", "Model"]):
        (approach, model), group = approach_model
        summary_rows.append({
            "Approach": approach,
            "Model": model,
            "dress R@10": group[group["Category"] == "dress"]["R@10"].values[0] if len(group[group["Category"] == "dress"]) > 0 else "-",
            "shirt R@10": group[group["Category"] == "shirt"]["R@10"].values[0] if len(group[group["Category"] == "shirt"]) > 0 else "-",
            "toptee R@10": group[group["Category"] == "toptee"]["R@10"].values[0] if len(group[group["Category"] == "toptee"]) > 0 else "-",
            "Avg R@10": round(group["R@10"].mean(), 4),
            "Avg Latency": round(group["Latency (s)"].mean(), 1),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "table1_summary.csv", index=False)
    print("  Saved table1_all_results.csv and table1_summary.csv")
    print("\n  Summary Table:")
    print(summary_df.to_string(index=False).encode("ascii", "replace").decode())


def main():
    print("Loading results ...")
    a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o = load_results()
    print(f"  A1: {len(a1)} entries, A2: {len(a2_qwen)+len(a2_gemini)+len(a2_gpt4o)} entries, A3: {len(a3_qwen)+len(a3_gemini)+len(a3_gpt4o)} entries")

    print("\nGenerating figures ...")
    fig1_alpha_sweep(a1)
    fig2_approach_comparison(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o)
    fig3_reranking_improvement(a1, a2_qwen, a2_gemini, a2_gpt4o)
    fig4_textual_inversion_comparison(a3_qwen, a3_gemini, a3_gpt4o)
    fig5_latency_vs_accuracy(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o)
    fig6_fusion_strategies(a1)
    fig7_heatmap(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o)
    fig8_recall_at_50(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o)

    print("\nGenerating tables ...")
    table1_main_results(a1, a2_qwen, a2_gemini, a2_gpt4o, a3_qwen, a3_gemini, a3_gpt4o)

    print(f"\nAll figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
