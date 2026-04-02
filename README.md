# Multimodal Composed Image Retrieval for E-Commerce

**CS6180 -- Foundations of Generative AI -- Spring 2026**

**Team:** Sai Ritish Reddy Musku, Chandan Gowda Keelara Shivanna, Aatmaj Amol Salunke

A systematic comparison of three VLM-based retrieval architectures for composed image retrieval (CIR) in fashion e-commerce: embedding fusion, VLM reranking, and textual inversion.

> **Composed Image Retrieval (CIR):** Given a reference product image and a natural language modification (e.g., "make it red", "shorter sleeves"), retrieve the most relevant product from a catalog.

## Results

| Approach | dress R@10 | shirt R@10 | toptee R@10 | Avg R@10 | Latency |
|----------|-----------|-----------|------------|---------|---------|
| **1. Embedding Fusion** (CLIP, alpha=0.3) | 0.201 | 0.289 | 0.339 | **0.276** | ~0.5s |
| **2. VLM Reranking** (Qwen2.5-VL-3B) | 0.220 | 0.320 | 0.370 | **0.303** | ~110s |
| **3. Textual Inversion** (Qwen2.5-VL-3B) | 0.140 | 0.120 | 0.180 | **0.147** | ~65s |

Key findings:
- Weighted average fusion at alpha=0.2-0.3 (text-heavy) consistently outperforms other fusion strategies
- VLM reranking provides modest gains (+4% R@10 on toptee) but at 10,000x latency cost
- Textual inversion loses visual information during the caption step, resulting in lower retrieval accuracy
- Element-wise product and concat+PCA fusion strategies are ineffective for this task

## Project Structure

```
configs/                        # YAML experiment configs
src/
  data/                         # Fashion-IQ dataset loader & transforms
  models/                       # CLIP encoder, VLM reranker, captioner, LLM modifier
  retrieval/                    # FAISS index, fusion strategies, reranking & textual inversion pipelines
  evaluation/                   # Recall@K, NDCG, MRR metrics & evaluation pipeline
  utils/                        # Seed, device, config, timing utilities
scripts/
  download_images.py            # Download Fashion-IQ images from Amazon URLs
  build_index.py                # Build FAISS index from catalog images
  run_approach1.py              # Run embedding fusion experiments
  run_approach2.py              # Run VLM reranking experiments
  run_approach3.py              # Run textual inversion experiments
  evaluate.py                   # Comparative evaluation & plot generation
notebooks/                      # 6 analysis notebooks (data exploration, per-approach, comparative)
demo/
  app.py                        # Gradio interactive demo
```

## Three Approaches

### Approach 1: CLIP Embedding Fusion (Baseline)
Encode the reference image and modification text separately using CLIP (ViT-H-14). Combine both embeddings via fusion strategies (weighted average, arithmetic addition, element-wise product, concat+PCA) into a single query vector. Retrieve nearest neighbors from a FAISS index.

### Approach 2: VLM Reranking
Retrieve top-K candidates using Approach 1, then present each candidate alongside the reference image and modification text to a Vision-Language Model (Qwen2.5-VL-3B). The VLM scores each candidate's relevance on a 1-5 scale.

### Approach 3: Textual Inversion (CIReVL-style)
Use a VLM to generate a detailed textual description of the reference image, then use an LLM to apply the user's modification to that description. Retrieve products using the modified text query against CLIP embeddings. This decomposes the problem into perception -> modification -> retrieval.

## Setup

### 1. Create Environment

```bash
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Linux/Mac

# Install PyTorch with CUDA first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### 2. Download Fashion-IQ Dataset

**Annotations:**
```bash
mkdir -p data/fashion_iq/annotations
cd data/fashion_iq/annotations
git clone https://github.com/XiaoxiaoGuo/fashion-iq.git temp_fiq
cp temp_fiq/captions/cap.*.json .
cp temp_fiq/image_splits/split.*.json .
rm -rf temp_fiq
cd ../../..
```

**Images** (two methods):
```bash
# Method 1: Download from Amazon URLs (~42K images)
python scripts/download_images.py --output_dir data/fashion_iq/images --workers 16

# Method 2: Supplement with HuggingFace val split (ensures 100% val coverage)
python -c "
from datasets import load_dataset
from pathlib import Path
from tqdm import tqdm
ds = load_dataset('royokong/fashioniq_val_imgs', split='val')
save_dir = Path('data/fashion_iq/images')
save_dir.mkdir(parents=True, exist_ok=True)
for row in tqdm(ds, desc='Saving'):
    path = save_dir / f'{row[\"id\"]}.jpg'
    if not path.exists():
        row['img'].save(path, 'JPEG')
"
```

### 3. Set Up API Keys (Optional)

For GPT-4o experiments:
```bash
export OPENAI_API_KEY=sk-your-key-here   # Linux/Mac
set OPENAI_API_KEY=sk-your-key-here      # Windows
```

## Running Experiments

```bash
# Step 1: Build FAISS index (~25 min on GPU)
python scripts/build_index.py --config configs/approach1_fusion.yaml \
    --data_dir data/fashion_iq --output_dir results/index

# Step 2: Approach 1 - Embedding Fusion (~5 min)
python scripts/run_approach1.py --config configs/approach1_fusion.yaml \
    --data_dir data/fashion_iq --index_path results/index/fashion_iq_clip \
    --output_dir results/approach1

# Step 3: Approach 2 - VLM Reranking (~7 hours for 100 queries)
python scripts/run_approach2.py --config configs/approach2_rerank.yaml \
    --data_dir data/fashion_iq --index_path results/index/fashion_iq_clip \
    --output_dir results/approach2 --reranker qwen \
    --best_config results/approach1/best_config.json \
    --max_queries 100 --rerank_top_k 20

# Step 4: Approach 3 - Textual Inversion (~3 hours for 50 queries)
python scripts/run_approach3.py --config configs/approach3_textinv.yaml \
    --data_dir data/fashion_iq --index_path results/index/fashion_iq_clip \
    --output_dir results/approach3 --captioner qwen --modifier qwen \
    --max_queries 50

# Step 5: Generate evaluation charts & tables
python scripts/evaluate.py --results_dir results --output_dir results

# Step 6: Launch interactive demo
python demo/app.py --light   # Approach 1 only (fast, low VRAM)
python demo/app.py           # All approaches
```

## Hardware Requirements

All local VLM/LLM models use 4-bit quantization (bitsandbytes NF4), enabling them to run on consumer GPUs.

| Component | VRAM | Notes |
|-----------|------|-------|
| CLIP ViT-H-14 | ~2GB | Embedding encoder |
| Qwen2.5-VL-3B (4-bit) | ~2GB | VLM for reranking/captioning |
| Qwen2.5-3B (4-bit) | ~2GB | LLM for text modification |

Tested on: NVIDIA RTX 4060 (8GB VRAM), 16GB RAM, Windows 11.

## Evaluation Metrics

- **Recall@K** (K=10, 50): Is the target in the top-K results?
- **NDCG@50**: Normalized Discounted Cumulative Gain
- **MRR**: Mean Reciprocal Rank
- **Per-category breakdown**: dress, shirt, toptee
- **Latency**: Wall-clock time per query
- **Bootstrap confidence intervals** (95%)

## Key References

- Wu et al., "Fashion IQ: A New Dataset Towards Retrieving Images by Relative Natural Language Feedback." *CVPR*, 2021.
- Karthik et al., "Vision-by-Language for Training-Free Compositional Image Retrieval" (CIReVL), *ICLR*, 2024.
- Liu et al., "DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations." *CVPR*, 2016.
