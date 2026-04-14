# Project Documentation: Multimodal Composed Image Retrieval for E-Commerce

## CS6180 - Foundations of Generative AI - Spring 2026
**Team:** Sai Ritish Reddy Musku, Chandan Gowda Keelara Shivanna, Aatmaj Amol Salunke

---

## 1. Project Goal

Investigate how Vision-Language Models (VLMs) can retrieve relevant products when combining an image query with natural language attribute modifications in a retail search task (Composed Image Retrieval / CIR).

**Research Questions:**
1. How do different retrieval architectures compare in accuracy for composed queries?
2. How does performance vary across modification types and product categories?
3. What are the trade-offs between retrieval quality, latency, and scalability?

---

## 2. What We Planned (Original Proposal)

Three approaches to compare:

- **Approach 1 - CLIP Embedding Fusion (Baseline):** Encode reference image and modification text with CLIP, combine via weighted averaging, retrieve from FAISS index.
- **Approach 2 - VLM Reranking:** Use Approach 1 to get initial candidates, then have a VLM score each candidate for relevance.
- **Approach 3 - Textual Inversion (CIReVL-style):** Use a VLM to caption the reference image, an LLM to apply the modification to the caption, then retrieve using the modified text.

**Planned models:** OpenCLIP ViT-L/14, LLaVA-v1.6, Qwen-VL, GPT-4o
**Planned dataset:** Fashion-IQ benchmark

---

## 3. What We Actually Did

### 3.1 Infrastructure & Setup

- Built complete modular codebase (38+ Python files)
- Set up on NVIDIA RTX 4060 (8GB VRAM), 16GB RAM, Windows 11
- Used 4-bit quantization (bitsandbytes NF4) to fit models in 8GB VRAM
- All code pushed to GitHub: https://github.com/aatmaj28/Composed-Image-Retrieval-for-E-Commerce

### 3.2 Dataset

- **Fashion-IQ** benchmark: dress, shirt, toptee categories
- Downloaded 42,458 product images (34K from Amazon URLs + 8.4K from HuggingFace)
- 100% coverage on validation split (6,016 queries, all images present)
- ~57% coverage on full catalog (some Amazon URLs expired)
- Built FAISS index with 35,747 product embeddings (CLIP ViT-H-14, 1024-dim)

### 3.3 Models Used

**Upgraded from proposal to stronger/more practical models:**

| Component | Proposed | Actual | Reason |
|-----------|----------|--------|--------|
| CLIP encoder | ViT-L/14 | **ViT-H-14** | Stronger embeddings (1024-dim vs 768-dim) |
| Local VLM | LLaVA-v1.6 | **Qwen2.5-VL-3B (4-bit)** | Fits in 8GB VRAM with quantization |
| Local LLM | unspecified | **Qwen2.5-3B (4-bit)** | Fits in 8GB VRAM |
| Frontier VLM 1 | GPT-4o only | **Gemini 2.5 Flash** | Free/cheap API, strong vision |
| Frontier VLM 2 | GPT-4o | **GPT-4o** | As planned |

### 3.4 Experiments Run

| Experiment | Queries Evaluated | Runtime |
|-----------|-------------------|---------|
| Approach 1: CLIP Fusion (9 alpha values + 3 other strategies) | Full val set (~6K per category) | ~5 min |
| Approach 2: Reranking with Qwen-3B | 100 per category, top-20 candidates | ~9 hours |
| Approach 2: Reranking with Gemini 2.5 Flash | 100 per category, top-20 candidates | ~8 hours |
| Approach 2: Reranking with GPT-4o | 100 per category, top-20 candidates | ~3 hours |
| Approach 3: Textual Inversion with Qwen-3B | 50 per category | ~6 hours |
| Approach 3: Textual Inversion with Gemini 2.5 Flash | 50 per category | ~45 min |
| Approach 3: Textual Inversion with GPT-4o | 50 per category | ~30 min |
| Learned Fusion (feedback experiment) | Full val set (~6K per category) | ~35 min |

---

## 4. Results

### 4.1 Main Results Table

| Approach | Model | dress R@10 | shirt R@10 | toptee R@10 | Avg R@10 | Avg Latency |
|----------|-------|-----------|-----------|------------|---------|-------------|
| 1. Embedding Fusion (alpha=0.3) | CLIP ViT-H-14 | 0.201 | 0.289 | 0.339 | **0.276** | 0.5s |
| 2. VLM Reranking | Qwen2.5-VL-3B | 0.220 | 0.320 | 0.370 | **0.303** | 11,033s |
| 2. VLM Reranking | Gemini 2.5 Flash | 0.240 | 0.320 | 0.430 | **0.330** | 11,458s |
| 2. VLM Reranking | GPT-4o | 0.240 | 0.310 | 0.410 | **0.320** | 3,064s |
| 3. Textual Inversion | Qwen2.5-VL-3B | 0.140 | 0.120 | 0.180 | **0.147** | 3,230s |
| 3. Textual Inversion | Gemini 2.5 Flash | 0.080 | 0.140 | 0.120 | **0.113** | 922s |
| 3. Textual Inversion | GPT-4o | 0.200 | 0.220 | 0.220 | **0.213** | 275s |

### 4.2 Approach 1 — Alpha Sweep Results

| Alpha | dress R@10 | shirt R@10 | toptee R@10 | Mean R@10 |
|-------|-----------|-----------|------------|-----------|
| 0.1 (90% text) | 0.151 | 0.245 | 0.260 | 0.219 |
| 0.2 | 0.191 | 0.291 | 0.334 | 0.272 |
| **0.3** | **0.201** | **0.289** | **0.339** | **0.276** |
| 0.4 | 0.171 | 0.263 | 0.293 | 0.242 |
| 0.5 (equal) | 0.126 | 0.218 | 0.237 | 0.194 |
| 0.7 | 0.060 | 0.136 | 0.127 | 0.107 |
| 0.9 (90% image) | 0.034 | 0.096 | 0.083 | 0.071 |

**Finding:** Text-heavy fusion (alpha=0.3, meaning 30% image + 70% text) is optimal. The modification text carries more retrieval signal than the reference image.

### 4.3 Fusion Strategy Comparison

| Strategy | Avg R@10 | Status |
|----------|---------|--------|
| Weighted Average (alpha=0.3) | 0.276 | Best |
| Arithmetic Addition | 0.194 | Equivalent to alpha=0.5 |
| Element-wise Product | 0.001 | Complete failure |
| Concatenation + PCA | 0.000 | Complete failure |

**Finding:** Only weighted averaging works. Element-wise product destroys information (near-zero values kill the signal). Concat+PCA loses directional information CLIP encodes.

### 4.4 Reranking Improvement (Approach 2)

| Reranker | dress delta | shirt delta | toptee delta |
|----------|------------|------------|-------------|
| Qwen-3B | +0.00 | +0.00 | +0.04 |
| Gemini 2.5 Flash | +0.02 | +0.00 | **+0.10** |
| GPT-4o | +0.02 | -0.01 | +0.08 |

**Finding:** Reranking primarily helps toptee category (+4% to +10%). Dress and shirt see minimal/no improvement. Frontier models (Gemini, GPT-4o) provide larger gains than the local 3B model.

### 4.5 Textual Inversion Comparison (Approach 3)

| Model | Avg R@10 | Observation |
|-------|---------|-------------|
| GPT-4o | 0.213 | Best — outputs align well with CLIP text encoder |
| Qwen-3B | 0.147 | Middle — simpler but adequate captions |
| Gemini 2.5 Flash | 0.113 | Worst — too verbose, misaligned with CLIP |

**Surprising Finding:** Gemini (the newest, most capable model) performed WORST. Better VLM does NOT equal better retrieval in textual inversion. The bottleneck is alignment between generated text and CLIP's expected input distribution, not caption quality.

---

## 5. Feedback Experiment: Learned Fusion

### 5.1 What Was Suggested

> "Have you explored introducing learnable weighting or attention mechanisms directly in the fusion stage to narrow the accuracy gap with reranking, while achieving a better trade-off between speed and accuracy?"

### 5.2 What We Implemented

Three learnable fusion architectures, trained on Fashion-IQ's training set (~5,769 samples) with InfoNCE contrastive loss:

1. **Linear Fusion:** Single linear projection: q = W * [img_emb; txt_emb] + b (2.1M params)
2. **MLP Fusion:** Two-layer network with ReLU and dropout (3.1M params)
3. **Gated Fusion:** Per-dimension learnable gate: q = g * img + (1-g) * txt, where g = sigmoid(W * [img; txt]) (2.1M params)

Training details:
- Optimizer: Adam (lr=1e-3, weight_decay=1e-5)
- Scheduler: Cosine annealing over 30 epochs
- Loss: InfoNCE with in-batch negatives (temperature=0.07)
- Batch size: 256

### 5.3 Results

| Strategy | dress R@10 | shirt R@10 | toptee R@10 | Avg R@10 | vs Baseline |
|----------|-----------|-----------|------------|---------|-------------|
| **Baseline (weighted_avg alpha=0.3)** | **0.201** | **0.289** | **0.339** | **0.276** | — |
| Learned Gated | 0.179 | 0.242 | 0.271 | 0.231 | -0.045 |
| Learned Linear | 0.170 | 0.164 | 0.197 | 0.177 | -0.099 |
| Learned MLP | 0.127 | 0.133 | 0.162 | 0.141 | -0.135 |

**ALL learned models underperformed the simple weighted average baseline.**

### 5.4 Analysis — Why Learned Fusion Failed

1. **Insufficient training data:** Only ~5,769 usable training samples (43% of images missing from the catalog). Deep learning fusion heads need orders of magnitude more data.

2. **Overfitting signal:** MLP (most parameters, 3.1M) performed worst. Gated (simplest architecture, closest to weighted average) performed best. Classic sign of overfitting on small data.

3. **CLIP's embedding space is already well-structured:** CLIP was pre-trained on 2 billion image-text pairs to align visual and textual representations. A simple linear blend leverages this pre-trained alignment. Training a new projection on 5K samples disrupts this structure rather than improving it.

4. **The gated model validates the baseline:** The gated model essentially tries to learn per-dimension alpha values (instead of a single scalar alpha). That it came closest to the baseline confirms that the weighted-average paradigm is fundamentally sound — the issue is not the fusion architecture but rather the limited data available to learn from.

### 5.5 Conclusion on Feedback

Learnable fusion mechanisms do not improve over simple weighted averaging given the constraints of this task (pretrained CLIP, limited training data, no CLIP fine-tuning). Closing the gap with VLM reranking likely requires either:
- **Much larger training data** (100K+ examples)
- **Fine-tuning CLIP itself** for the CIR task (not just a fusion head)
- **Task-specific architectures** like CLIP4CIR that modify CLIP's internal representations

This is a valuable negative result that reinforces our main finding: simple CLIP embedding fusion is a surprisingly strong and hard-to-beat baseline.

---

## 6. Key Findings Summary

1. **Simple fusion is hard to beat:** Weighted-average CLIP embedding fusion (alpha=0.3) provides the best accuracy-to-latency ratio at 0.5s/query.

2. **VLM reranking gives targeted gains:** Frontier VLMs improve retrieval by up to +10pp R@10 on specific categories (toptee), but at 10,000x latency cost.

3. **Textual inversion is fundamentally limited:** The caption-then-retrieve paradigm consistently underperforms direct embedding fusion, regardless of model quality.

4. **Better VLM ≠ better retrieval:** Model-retriever alignment matters more than raw model capability (Gemini worst for textual inversion, GPT-4o best).

5. **Learned fusion doesn't help with limited data:** Training fusion heads on small datasets disrupts CLIP's pre-trained embedding structure.

6. **Category-dependent effects:** Toptee benefits most from reranking (more visual diversity requires fine-grained VLM reasoning).

---

## 7. Technical Details

### 7.1 Hardware
- NVIDIA RTX 4060 (8GB VRAM)
- 16GB RAM
- Windows 11
- All local models run with 4-bit NF4 quantization via bitsandbytes

### 7.2 Software Stack
- Python 3.11, PyTorch, OpenCLIP, HuggingFace Transformers
- FAISS (IndexFlatIP for cosine similarity)
- Gradio (interactive demo)
- Google Generative AI SDK (Gemini), OpenAI SDK (GPT-4o)

### 7.3 Challenges Encountered
- 54% of Amazon product image URLs were dead — supplemented with HuggingFace mirror
- Qwen2.5-VL-7B didn't fit in 8GB VRAM even with 4-bit quantization — downgraded to 3B
- Windows paging file issues when loading CLIP + VLM simultaneously — resolved by sequential loading and CPU offloading
- Gemini API deprecated `google.generativeai` package during the project
- Silent crashes on Windows due to OS-level OOM — added error handling and checkpoint saving

### 7.4 Deliverables
- Complete codebase on GitHub (configs, src modules, scripts, notebooks, demo)
- 7 model configurations evaluated across 3 approaches
- 8 publication-quality figures
- LaTeX paper draft ready for Overleaf
- Interactive Gradio demo
- This documentation

---

## 8. Files & Directory Structure

```
results/
  approach1/           — CLIP fusion results (full val set, all strategies)
  approach1b/          — Learned fusion results (feedback experiment)
  approach2/           — VLM reranking results (Qwen-3B, Gemini, GPT-4o)
  approach3/           — Textual inversion results (Qwen-3B, Gemini, GPT-4o)
  figures/             — Evaluation charts
  paper_figures/       — Publication-quality figures (8 figures + tables)
  tables/              — CSV comparison tables

scripts/
  build_index.py       — Build FAISS index
  run_approach1.py     — Embedding fusion experiments
  run_approach2.py     — VLM reranking experiments
  run_approach3.py     — Textual inversion experiments
  run_learned_fusion.py — Learned fusion (feedback experiment)
  generate_paper_figures.py — Publication figure generation
  evaluate.py          — Comparative evaluation
  download_images.py   — Fashion-IQ image downloader

paper/
  main.tex             — Complete LaTeX paper for Overleaf
```

---

## 9. How to Reproduce

```bash
# Setup
python -m venv venv && venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Data
python scripts/download_images.py --output_dir data/fashion_iq/images

# Experiments
python scripts/build_index.py --data_dir data/fashion_iq --output_dir results/index
python scripts/run_approach1.py --data_dir data/fashion_iq --index_path results/index/fashion_iq_clip --output_dir results/approach1
python scripts/run_approach2.py --reranker qwen --max_queries 100 --rerank_top_k 20
python scripts/run_approach3.py --captioner qwen --modifier qwen --max_queries 50
python scripts/run_learned_fusion.py --output_dir results/approach1b
python scripts/evaluate.py --results_dir results --output_dir results
python scripts/generate_paper_figures.py
```
