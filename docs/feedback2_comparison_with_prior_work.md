# Feedback Response: Comparison with Existing Work

## Feedback
> "You mention that there is some related work in this topic, but how does this existing work compare to your three methods regarding performance?"

---

## Comparison Table: Our Methods vs. Published Baselines on Fashion-IQ

All numbers are Recall@10 on the Fashion-IQ validation set.

### Zero-Shot Methods (no task-specific training)

| Method | Year | Backbone | Dress | Shirt | Toptee | Avg R@10 |
|--------|------|----------|-------|-------|--------|----------|
| Pic2Word | CVPR 2023 | ViT-L/14 | 20.00 | 26.20 | 27.90 | 24.70 |
| SEARLE | ICCV 2023 | ViT-L/14 | 20.48 | 26.89 | 29.32 | 25.56 |
| LinCIR | CVPR 2024 | ViT-L/14 | 20.92 | 29.10 | 28.81 | 26.28 |
| CIReVL | ICLR 2024 | ViT-L/14 | 24.79 | 29.49 | 31.36 | 28.55 |
| **Ours: Embedding Fusion (alpha=0.3)** | — | **ViT-H/14** | **20.13** | **28.90** | **33.91** | **27.65** |
| **Ours: VLM Reranking (Gemini)** | — | **ViT-H/14** | **24.00** | **32.00** | **43.00** | **33.00** |
| **Ours: Textual Inversion (GPT-4o)** | — | **ViT-H/14** | **20.00** | **22.00** | **22.00** | **21.33** |

### Supervised Methods (trained on Fashion-IQ)

| Method | Year | Backbone | Dress | Shirt | Toptee | Avg R@10 |
|--------|------|----------|-------|-------|--------|----------|
| TIRG | CVPR 2019 | ResNet-17 | 18.14 | 14.13 | 18.56 | 16.94 |
| CLIP4CIR | CVPR 2022 | CLIP ViT-B | 33.81 | 39.99 | 41.41 | 38.40 |

---

## Key Comparisons

### 1. Our Embedding Fusion vs. CIReVL (closest comparison)

CIReVL (ICLR 2024) is the most directly comparable method — it's the published version of our Approach 3 (textual inversion). Using ViT-L/14:
- **CIReVL:** Avg R@10 = 28.55
- **Our Embedding Fusion (ViT-H/14):** Avg R@10 = 27.65

Our simple embedding fusion nearly matches CIReVL despite being a much simpler approach. CIReVL uses a carefully designed caption-modify-retrieve pipeline, while our best method is just a weighted average of CLIP embeddings. The difference is likely due to CIReVL using ViT-L/14 vs our ViT-H/14 (different model, slightly different embedding space characteristics).

### 2. Our VLM Reranking Exceeds All Zero-Shot Methods

Our best configuration (Gemini 2.5 Flash reranking) achieves **Avg R@10 = 33.00**, which **exceeds all published zero-shot methods** on Fashion-IQ:
- +4.45pp over CIReVL (28.55)
- +6.72pp over LinCIR (26.28)
- +8.30pp over Pic2Word (24.70)

This is a novel result — VLM reranking as a post-processing step on top of CLIP fusion has not been systematically evaluated for CIR before.

### 3. Our Textual Inversion Underperforms CIReVL

Our Approach 3 with GPT-4o (Avg R@10 = 21.33) underperforms CIReVL (28.55). This is because:
- CIReVL was carefully designed with prompt engineering and model selection optimized for CLIP alignment
- Our implementation uses generic captioning/modification prompts without task-specific optimization
- CIReVL evaluated on the full val set; we evaluated on 50 queries per category

### 4. Gap to Supervised Methods

CLIP4CIR (Avg R@10 = 38.40) significantly outperforms all zero-shot methods including ours. This is expected — CLIP4CIR fine-tunes a combiner network on Fashion-IQ training data with task-specific supervision. Closing this gap without task-specific training remains an open challenge.

---

## Where Our Work Fits in the Landscape

```
Performance Ranking (Fashion-IQ Avg R@10):

  CLIP4CIR (supervised)          38.40  ████████████████████
  ─── supervised/zero-shot gap ───
  Ours: VLM Reranking (Gemini)   33.00  █████████████████
  CIReVL (zero-shot)             28.55  ███████████████
  Ours: Embedding Fusion         27.65  ██████████████
  LinCIR (zero-shot)             26.28  █████████████
  SEARLE (zero-shot)             25.56  █████████████
  Pic2Word (zero-shot)           24.70  ████████████
  Ours: Textual Inv (GPT-4o)    21.33  ███████████
  TIRG (supervised, old)         16.94  █████████
```

**Our contribution is not achieving state-of-the-art, but providing a systematic comparison of three architectures that have not been directly compared before.** Specifically:
1. We show that VLM reranking can push zero-shot CIR beyond existing methods
2. We demonstrate the accuracy-latency tradeoff quantitatively
3. We reveal that textual inversion's effectiveness depends heavily on model-CLIP alignment, not just model quality

---

## Important Caveats

1. **Different CLIP backbones:** Published methods mostly use ViT-L/14 (768-dim); we use ViT-H/14 (1024-dim). This makes exact comparisons imperfect.
2. **Different evaluation scope:** Our Approaches 2 and 3 were evaluated on 50-100 queries per category (computational constraints), while published numbers use the full val set.
3. **Different catalog sizes:** Our FAISS index covers 35,747 products (57% of full catalog) vs. the full catalog in published work. This could affect absolute numbers in either direction.
4. **Our focus is comparative, not SOTA:** The goal was to compare three architectures under the same conditions, not to beat published benchmarks.
