# Multimodal Composed Image Retrieval for E-Commerce

**CS6180 -- Foundations of Generative AI -- Spring 2026**

**Team:** Sai Ritish Reddy Musku, Chandan Gowda Keelara Shivanna, Aatmaj Amol Salunke

A systematic comparison of three VLM-based retrieval architectures for composed image retrieval (CIR) in fashion e-commerce: embedding fusion, VLM reranking, and textual inversion.

## Introduction & Motivation

When shopping online, we often think: *"I want something like this shirt, but in red"* or *"similar to this dress but shorter."* Today's e-commerce search engines can handle text queries ("red shirt") or visual similarity ("find similar items"), but they can't combine the two — take a reference product image and apply a natural language modification to find the right match. This problem is known as **Composed Image Retrieval (CIR)**.

> **Composed Image Retrieval (CIR):** Given a reference product image and a natural language modification (e.g., "make it red", "shorter sleeves"), retrieve the most relevant product from a catalog.

CIR is hard because the system must simultaneously understand what the reference image looks like, what the user wants to change, and how to combine both signals to find the right product from tens of thousands of candidates.

With the rise of Vision-Language Models (VLMs) like CLIP, GPT-4o, and Gemini, we now have models that can jointly reason about images and text. But there are fundamentally different ways to use these models for CIR — and it's unclear which architecture works best, and what the trade-offs are.

**Our approach:** Rather than proposing a single new method, we designed this project as a **systematic comparison study**. We implemented three distinct retrieval architectures and tested each one with multiple models (local 3B-parameter models and frontier APIs) to answer:

1. **Does combining image + text embeddings directly work?** (Approach 1: Embedding Fusion)
2. **Can a VLM improve results by visually reasoning about candidates?** (Approach 2: VLM Reranking)
3. **What if we convert the image to text first, then do text-only retrieval?** (Approach 3: Textual Inversion)
4. **Can we learn a better fusion strategy from data?** (Feedback Experiment: Learned Fusion)

We evaluated all approaches on the Fashion-IQ benchmark across three product categories (dress, shirt, toptee) using seven model configurations, generating a comprehensive picture of the accuracy-latency trade-offs in VLM-powered multimodal search.

## Results

| Approach | Model | dress R@10 | shirt R@10 | toptee R@10 | Avg R@10 | Latency |
|----------|-------|-----------|-----------|------------|---------|---------|
| **1. Embedding Fusion** (alpha=0.3) | CLIP ViT-H-14 | 0.201 | 0.289 | 0.339 | **0.276** | ~0.5s |
| **2. VLM Reranking** | Qwen2.5-VL-3B | 0.220 | 0.320 | 0.370 | **0.303** | ~110s |
| **2. VLM Reranking** | Gemini 2.5 Flash | 0.240 | 0.320 | 0.430 | **0.330** | ~115s |
| **2. VLM Reranking** | GPT-4o | 0.240 | 0.310 | 0.410 | **0.320** | ~31s |
| **3. Textual Inversion** | Qwen2.5-VL-3B | 0.140 | 0.120 | 0.180 | **0.147** | ~65s |
| **3. Textual Inversion** | Gemini 2.5 Flash | 0.080 | 0.140 | 0.120 | **0.113** | ~18s |
| **3. Textual Inversion** | GPT-4o | 0.200 | 0.220 | 0.220 | **0.213** | ~5.5s |

Key findings:
- Weighted average fusion at alpha=0.3 (text-heavy) consistently outperforms other fusion strategies
- VLM reranking with Gemini 2.5 Flash achieves the best accuracy (Avg R@10=0.330) but at 10,000x latency
- Textual inversion underperforms direct fusion regardless of model quality -- information bottleneck in caption step
- Better VLM does not equal better retrieval: Gemini underperforms Qwen-3B for textual inversion
- Learned fusion models (linear, MLP, gated) failed to beat simple weighted average -- CLIP's pretrained space is already optimal for linear fusion

## Code Structure

```
composed-image-retrieval/
|
|-- configs/                          # Experiment configuration files
|   |-- approach1_fusion.yaml         # CLIP embedding fusion settings (alpha, strategies)
|   |-- approach2_rerank.yaml         # VLM reranking settings (model configs, top-K)
|   |-- approach3_textinv.yaml        # Textual inversion settings (captioner, modifier)
|
|-- src/                              # Core source modules
|   |-- data/
|   |   |-- fashion_iq.py             # Fashion-IQ dataset loader (FashionIQDataset, FashionIQCatalog)
|   |   |-- transforms.py             # Image transforms for CLIP/SigLIP models
|   |
|   |-- models/
|   |   |-- clip_encoder.py           # OpenCLIP ViT-H-14 encoder wrapper (image + text encoding)
|   |   |-- vlm_reranker.py           # VLM rerankers (QwenVLReranker, GPT4oReranker, GeminiReranker)
|   |   |-- vlm_captioner.py          # VLM captioners (QwenVLCaptioner, GPT4oCaptioner, GeminiCaptioner)
|   |   |-- llm_modifier.py           # LLM text modifiers (LocalLLMModifier, APIModifier, GeminiModifier)
|   |
|   |-- retrieval/
|   |   |-- faiss_index.py            # FAISS index wrapper (build, search, save/load)
|   |   |-- fusion.py                 # Embedding fusion strategies (weighted avg, arithmetic, etc.)
|   |   |-- reranker.py               # Reranking pipeline (initial retrieval + VLM scoring)
|   |   |-- textual_inv.py            # Textual inversion pipeline (caption -> modify -> retrieve)
|   |
|   |-- evaluation/
|   |   |-- metrics.py                # Recall@K, NDCG, MRR, bootstrap confidence intervals
|   |   |-- evaluator.py              # Full evaluation pipeline with W&B logging
|   |
|   |-- utils/
|       |-- helpers.py                # Seed, device, config loading, timing utilities
|
|-- scripts/                          # Executable experiment scripts
|   |-- download_images.py            # Download Fashion-IQ images from Amazon URLs
|   |-- build_index.py                # Build FAISS index from catalog images
|   |-- run_approach1.py              # Run embedding fusion experiments (alpha sweep, all strategies)
|   |-- run_approach2.py              # Run VLM reranking experiments (Qwen/Gemini/GPT-4o)
|   |-- run_approach2_api_only.py     # API-only reranking for low-memory systems
|   |-- run_approach3.py              # Run textual inversion experiments
|   |-- run_learned_fusion.py         # Learned fusion experiment (feedback response)
|   |-- evaluate.py                   # Comparative evaluation & chart generation
|   |-- generate_paper_figures.py     # Publication-quality figure generation
|
|-- notebooks/                        # Analysis Jupyter notebooks
|   |-- 01_data_exploration.ipynb     # Dataset statistics, modification type distribution
|   |-- 02_approach1_analysis.ipynb   # Alpha sweep, fusion strategy comparison
|   |-- 03_approach2_analysis.ipynb   # Before/after reranking analysis
|   |-- 04_approach3_analysis.ipynb   # Caption quality, textual inversion analysis
|   |-- 05_comparative_results.ipynb  # Cross-approach comparison, Pareto frontier
|   |-- 06_qualitative_analysis.ipynb # Retrieved image examples, failure analysis
|
|-- demo/
|   |-- app.py                        # Gradio interactive demo (upload image + modify -> retrieve)
|
|-- docs/                             # Project documentation
|   |-- project_documentation.md      # Comprehensive project writeup
|   |-- feedback2_comparison_with_prior_work.md  # Comparison with published baselines
|
|-- paper/
|   |-- main.tex                      # LaTeX paper draft
|   |-- neurips_2026.tex              # NeurIPS template
|
|-- results/                          # Experiment outputs (JSON results, figures, tables)
|-- data/                             # Dataset (images + annotations, not tracked in git)
|-- requirements.txt                  # Python dependencies with versions
```

## Libraries and Versions

| Library | Version | Purpose |
|---------|---------|---------|
| torch | 2.5.1+cu121 | Deep learning framework |
| torchvision | 0.20.1+cu121 | Image transforms |
| open_clip_torch | 3.3.0 | CLIP ViT-H-14 encoder |
| transformers | 5.4.0 | Qwen2.5-VL, Qwen2.5 model loading |
| faiss-cpu | 1.13.2 | Vector similarity search |
| bitsandbytes | 0.49.2 | 4-bit model quantization |
| openai | 2.30.0 | GPT-4o API |
| google-generativeai | 0.8.6 | Gemini 2.5 Flash API |
| gradio | 6.10.0 | Interactive demo UI |
| matplotlib | 3.10.8 | Visualization |
| seaborn | 0.13.2 | Statistical plots |
| scikit-learn | 1.8.0 | PCA, metrics |
| Pillow | 12.1.1 | Image processing |
| numpy | 2.4.3 | Numerical computing |
| pandas | 3.0.2 | Data manipulation |

Full list with versions in `requirements.txt`.

## Three Approaches

### Approach 1: CLIP Embedding Fusion (Baseline)
Encode the reference image and modification text separately using CLIP (ViT-H-14, 1024-dim). Combine both embeddings via weighted averaging (alpha * image + (1-alpha) * text). Retrieve nearest neighbors from a FAISS index. Also evaluated: arithmetic addition, element-wise product, concat+PCA, and three learned fusion models (linear, MLP, gated).

### Approach 2: VLM Reranking
Retrieve top-K candidates using Approach 1, then present each candidate alongside the reference image and modification text to a VLM. The VLM scores each candidate's relevance on a 1-5 scale. Tested with Qwen2.5-VL-3B (local, 4-bit), Gemini 2.5 Flash (API), and GPT-4o (API).

### Approach 3: Textual Inversion (CIReVL-style)
Use a VLM to caption the reference image, an LLM to apply the modification to the caption, then encode the modified text with CLIP for retrieval. Tested with Qwen2.5-VL-3B + Qwen2.5-3B (local), Gemini 2.5 Flash (API), and GPT-4o (API).

## Setup & Reproduction

### 1. Create Environment

```bash
python -m venv venv
venv\Scripts\activate           # Windows
source venv/bin/activate        # Linux/Mac

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Download Fashion-IQ Dataset

```bash
# Annotations
mkdir -p data/fashion_iq/annotations && cd data/fashion_iq/annotations
git clone https://github.com/XiaoxiaoGuo/fashion-iq.git temp_fiq
cp temp_fiq/captions/cap.*.json . && cp temp_fiq/image_splits/split.*.json .
rm -rf temp_fiq && cd ../../..

# Images
python scripts/download_images.py --output_dir data/fashion_iq/images --workers 16
```

### 3. API Keys (for frontier model experiments)

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-your-key"
$env:GEMINI_API_KEY="your-key"

# Linux/Mac
export OPENAI_API_KEY=sk-your-key
export GEMINI_API_KEY=your-key
```

### 4. Run Experiments

```bash
# Build FAISS index (~25 min)
python scripts/build_index.py --data_dir data/fashion_iq --output_dir results/index

# Approach 1: Embedding Fusion (~5 min, full val set)
python scripts/run_approach1.py --data_dir data/fashion_iq --index_path results/index/fashion_iq_clip --output_dir results/approach1

# Approach 2: VLM Reranking (local: ~9h, API: ~3h)
python scripts/run_approach2.py --reranker qwen --max_queries 100 --rerank_top_k 20
python scripts/run_approach2_api_only.py --reranker gpt4o --max_queries 100 --rerank_top_k 20

# Approach 3: Textual Inversion (local: ~6h, API: ~30min)
python scripts/run_approach3.py --captioner gpt4o --modifier gpt4o --max_queries 50

# Learned Fusion (feedback experiment, ~35min)
python scripts/run_learned_fusion.py --output_dir results/approach1b

# Evaluation & Figures
python scripts/evaluate.py --results_dir results --output_dir results
python scripts/generate_paper_figures.py

# Interactive Demo
python demo/app.py --light
```

## Interactive Demo (Gradio)

The project includes a **Gradio web app** that lets you visually test all three retrieval approaches side by side. Upload a reference product image, type a modification (e.g., "make it red", "shorter sleeves"), and compare retrieved results across Embedding Fusion, VLM Reranking, and Textual Inversion.

### Running the Demo

**Approach 1 only (no API key needed):**
```bash
python demo/app.py --light
```
This loads only the CLIP embedding fusion approach. Fast, runs on CPU/GPU, no API key required.

**All 3 approaches with Gemini API:**
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-gemini-api-key-here"
python demo/app.py --light

# Linux/Mac
GEMINI_API_KEY=your-gemini-api-key-here python demo/app.py --light
```

**All 3 approaches with OpenAI API:**
```bash
# Windows PowerShell
$env:OPENAI_API_KEY="your-openai-api-key-here"
python demo/app.py --light

# Linux/Mac
OPENAI_API_KEY=your-openai-api-key-here python demo/app.py --light
```

Once running, open **http://127.0.0.1:7860** in your browser.

| Approach | How It Works in the Demo | Requires |
|----------|------------------------|----------|
| **1. Embedding Fusion** | CLIP encodes image + text, fuses, searches FAISS (~1s) | Nothing (runs locally) |
| **2. VLM Reranking** | Takes Approach 1 results, sends to Gemini/GPT-4o for scoring (~30-60s) | `GEMINI_API_KEY` or `OPENAI_API_KEY` |
| **3. Textual Inversion** | Gemini/GPT-4o captions the image, modifies text, CLIP retrieves (~15-20s) | `GEMINI_API_KEY` or `OPENAI_API_KEY` |

Get your API keys from:
- **Gemini:** https://aistudio.google.com/apikey (free tier available)
- **GPT-4o:** https://platform.openai.com/api-keys

## Hardware

| Component | VRAM | Notes |
|-----------|------|-------|
| CLIP ViT-H-14 | ~2GB | Embedding encoder |
| Qwen2.5-VL-3B (4-bit) | ~2GB | Local VLM for reranking/captioning |
| Qwen2.5-3B (4-bit) | ~2GB | Local LLM for text modification |

Tested on: NVIDIA RTX 4060 (8GB VRAM), 16GB RAM, Windows 11.

## Key References

- Wu et al., "Fashion IQ: A New Dataset Towards Retrieving Images by Relative Natural Language Feedback." *CVPR*, 2021.
- Karthik et al., "Vision-by-Language for Training-Free Compositional Image Retrieval" (CIReVL), *ICLR*, 2024.
- Saito et al., "Pic2Word: Mapping Pictures to Words for Zero-shot Composed Image Retrieval." *CVPR*, 2023.
- Baldrati et al., "Zero-Shot Composed Image Retrieval with Textual Inversion" (SEARLE), *ICCV*, 2023.
- Baldrati et al., "Effective Conditioned and Composed Image Retrieval Combining CLIP-based Features" (CLIP4CIR), *CVPR*, 2022.
