#!/usr/bin/env python3
"""
Approach 3 -- Textual Inversion Pipeline.

Converts composed image retrieval into a text-only retrieval problem:
  1. Caption the reference image with a VLM.
  2. Merge the caption with the modification text using an LLM.
  3. Encode the merged description with CLIP and retrieve via FAISS.

Usage
-----
    python scripts/run_approach3.py \
        --config configs/approach3_textinv.yaml \
        --data_dir data/fashion_iq \
        --index_path results/index/fashion_iq_clip \
        --output_dir results/approach3 \
        --captioner qwen \
        --modifier qwen
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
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
from src.data import FashionIQDataset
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
# Captioner classes
# ---------------------------------------------------------------------------

CAPTION_PROMPT_BRIEF = (
    "Describe this clothing item in one sentence, focusing on the type, "
    "color, and pattern."
)

CAPTION_PROMPT_DETAILED = (
    "Describe this clothing item in detail. Include the type of garment, "
    "color, pattern, material, fit/silhouette, sleeve length, neckline, "
    "and any decorative elements. Be precise and specific."
)

MODIFIER_PROMPT = (
    "You are given a description of a reference clothing item and a "
    "modification request. Produce a single coherent description of the "
    "TARGET clothing item that incorporates the requested modification.\n\n"
    "Reference description: {caption}\n"
    "Modification: {mod_text}\n\n"
    "Write the target description in one paragraph. Be specific and "
    "include all visual attributes. Output ONLY the description, no "
    "preamble."
)


class QwenCaptioner:
    """Local Qwen2.5-VL based image captioner."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        max_new_tokens: int = 256,
        quantization: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(dtype, torch.float16)

        logger.info("Loading captioner: %s on %s (%s, quantization=%s)",
                     model_name, device, dtype, quantization or "none")
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        load_kwargs = {"torch_dtype": self.torch_dtype, "device_map": device}
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, **load_kwargs,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_name)

    def caption(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[image], padding=True, return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


class GPT4oCaptioner:
    """GPT-4o API-based image captioner."""

    def __init__(
        self,
        model_name: str = "gpt-4o",
        max_new_tokens: int = 256,
    ) -> None:
        import openai

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for GPT-4o captioner.")
        self.client = openai.OpenAI(api_key=api_key)

    def caption(self, image: Image.Image, prompt: str) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=self.max_new_tokens,
        )
        return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Modifier classes
# ---------------------------------------------------------------------------

class QwenModifier:
    """Local Qwen2.5-Instruct based text modifier."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        max_new_tokens: int = 256,
        quantization: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(dtype, torch.float16)

        logger.info("Loading modifier: %s on %s (%s, quantization=%s)",
                     model_name, device, dtype, quantization or "none")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        load_kwargs = {"torch_dtype": self.torch_dtype, "device_map": device}
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_kwargs,
        )
        self.model.eval()

    def modify(self, caption: str, mod_text: str) -> str:
        prompt = MODIFIER_PROMPT.format(caption=caption, mod_text=mod_text)
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()


class GPT4oModifier:
    """GPT-4o API-based text modifier."""

    def __init__(
        self,
        model_name: str = "gpt-4o",
        max_new_tokens: int = 256,
    ) -> None:
        import openai

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for GPT-4o modifier.")
        self.client = openai.OpenAI(api_key=api_key)

    def modify(self, caption: str, mod_text: str) -> str:
        prompt = MODIFIER_PROMPT.format(caption=caption, mod_text=mod_text)
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_new_tokens,
        )
        return (response.choices[0].message.content or "").strip()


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
        description="Run Approach 3: Textual Inversion Pipeline."
    )
    parser.add_argument("--config", type=str, default="configs/approach3_textinv.yaml")
    parser.add_argument("--data_dir", type=str, default="data/fashion_iq")
    parser.add_argument("--index_path", type=str, default="results/index/fashion_iq_clip",
                        help="Base path of the FAISS index (without .index extension).")
    parser.add_argument("--output_dir", type=str, default="results/approach3")
    parser.add_argument(
        "--captioner",
        type=str,
        choices=["qwen", "gpt4o", "gemini"],
        default="qwen",
        help="Which VLM to use for image captioning.",
    )
    parser.add_argument(
        "--modifier",
        type=str,
        choices=["qwen", "gpt4o", "gemini"],
        default="qwen",
        help="Which LLM to use for caption+modification merging.",
    )
    parser.add_argument("--model_type", type=str, choices=["clip", "siglip"], default="clip",
                        help="CLIP model variant for final text-to-image retrieval.")
    parser.add_argument("--max_queries", type=int, default=None,
                        help="Max queries per category (for faster evaluation).")
    return parser.parse_args()


def _build_captioner(name: str, cfg: dict, device: str):
    """Instantiate the selected captioner."""
    captioner_cfg = cfg.get("captioner", {})
    if name == "qwen":
        qcfg = captioner_cfg.get("qwen2_5_vl", {})
        return QwenCaptioner(
            model_name=qcfg.get("model", "Qwen/Qwen2.5-VL-3B-Instruct"),
            device=device,
            dtype=qcfg.get("dtype", "float16"),
            max_new_tokens=qcfg.get("max_new_tokens", 256),
            quantization=qcfg.get("quantization"),
        )
    elif name == "gpt4o":
        gcfg = captioner_cfg.get("gpt4o", {})
        return GPT4oCaptioner(
            model_name=gcfg.get("model", "gpt-4o"),
            max_new_tokens=gcfg.get("max_new_tokens", 256),
        )
    elif name == "gemini":
        from src.models.vlm_captioner import GeminiCaptioner
        return GeminiCaptioner(model_name="gemini-2.5-flash", mode="detailed")
    else:
        raise ValueError(f"Unknown captioner: {name}")


def _build_modifier(name: str, cfg: dict, device: str):
    """Instantiate the selected modifier."""
    modifier_cfg = cfg.get("modifier", {})
    if name == "qwen":
        qcfg = modifier_cfg.get("qwen2_5_instruct", {})
        return QwenModifier(
            model_name=qcfg.get("model", "Qwen/Qwen2.5-7B-Instruct"),
            device=device,
            dtype=qcfg.get("dtype", "float16"),
            max_new_tokens=qcfg.get("max_new_tokens", 256),
            quantization=qcfg.get("quantization"),
        )
    elif name == "gpt4o":
        gcfg = modifier_cfg.get("gpt4o", {})
        return GPT4oModifier(
            model_name=gcfg.get("model", "gpt-4o"),
            max_new_tokens=gcfg.get("max_new_tokens", 256),
        )
    elif name == "gemini":
        from src.models.llm_modifier import GeminiModifier
        return GeminiModifier(model_name="gemini-2.5-flash")
    else:
        raise ValueError(f"Unknown modifier: {name}")


def main() -> None:
    args = parse_args()

    setup_logging()
    logger.info("=== Approach 3: Textual Inversion Pipeline ===")
    logger.info("Captioner: %s  |  Modifier: %s  |  Retrieval model: %s",
                args.captioner, args.modifier, args.model_type)

    # ---- Load config --------------------------------------------------------
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cuda"))
    batch_size = cfg.get("batch_size", 32)
    top_k_values = cfg.get("top_k", [10, 50])
    max_k = max(top_k_values)
    categories = cfg.get("dataset", {}).get("categories", ["dress", "shirt", "toptee"])
    split = cfg.get("dataset", {}).get("split", "val")
    caption_detail = cfg.get("caption_detail", "detailed")

    # ---- Select caption prompt ----------------------------------------------
    caption_prompt = (
        CAPTION_PROMPT_DETAILED if caption_detail == "detailed"
        else CAPTION_PROMPT_BRIEF
    )
    logger.info("Caption detail level: %s", caption_detail)

    # ---- Save CLIP config for later (load after VLMs are done) ---------------
    retrieval_model_cfg = cfg.get("retrieval_model", {})
    if args.model_type == "siglip":
        model_cfg = retrieval_model_cfg.get("siglip_model", {})
    else:
        model_cfg = retrieval_model_cfg.get("clip_model", cfg.get("clip_model", {}))

    clip_model_name = model_cfg["name"]
    clip_pretrained = model_cfg.get("pretrained", None)

    # ---- Load FAISS index ---------------------------------------------------
    logger.info("Loading FAISS index from %s ...", args.index_path)
    faiss_index = FaissIndex.load(args.index_path)
    logger.info("Index loaded: %d items", len(faiss_index))

    # ---- Load captioner (VLM) -----------------------------------------------
    logger.info("Loading captioner (%s) ...", args.captioner)
    captioner = _build_captioner(args.captioner, cfg, device)
    logger.info("Captioner loaded.")

    # ---- Prepare output directory -------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    all_intermediates: list[dict] = []
    images_dir = Path(args.data_dir) / "images"
    max_queries = args.max_queries

    # ========================================================================
    # Phase 1: Caption all images with VLM (captioner on GPU)
    # ========================================================================
    category_data: dict = {}
    modifier = None

    for category in categories:
        logger.info("--- [Phase 1] Captioning category: %s ---", category)

        dataset = FashionIQDataset(
            data_dir=args.data_dir,
            category=category,
            split=split,
            transform=None,  # No CLIP transform needed — we load PIL images
        )
        logger.info("Loaded %d queries for %s/%s", len(dataset), category, split)

        if len(dataset) == 0:
            logger.warning("No queries for %s -- skipping.", category)
            continue

        captions: list[str] = []
        mod_texts: list[str] = []
        ground_truths: list[str] = []
        t_caption_start = time.time()

        query_count = 0
        total_to_process = min(len(dataset), max_queries) if max_queries else len(dataset)
        for qi in tqdm(range(len(dataset)), desc=f"Caption {category}", unit="query", total=total_to_process):
            sample = dataset[qi]
            if sample is None:
                continue

            ref_id = sample["ref_image_id"]
            mod_text = sample["mod_text"]

            # Load reference image as PIL from disk
            ref_path = images_dir / f"{ref_id}.jpg"
            if not ref_path.exists():
                continue

            ref_pil = Image.open(ref_path).convert("RGB")

            # Stage 1: Caption
            caption = captioner.caption(ref_pil, caption_prompt)
            captions.append(caption)
            mod_texts.append(mod_text)
            ground_truths.append(sample["target_image_id"])

            query_count += 1
            if max_queries and query_count >= max_queries:
                break

        t_caption = time.time() - t_caption_start
        logger.info("Captioned %d queries in %.1f s", len(captions), t_caption)

        category_data[category] = {
            "captions": captions,
            "mod_texts": mod_texts,
            "ground_truths": ground_truths,
            "t_caption": t_caption,
        }

    # ---- Save intermediate results after Phase 1 ----------------------------
    _intermediate_path = output_dir / f"approach3_{args.captioner}_{args.modifier}_intermediates.json"
    _inter_data = {"phase": "captioning_done", "data": [
        {"category": cat, "captions": cd["captions"], "mod_texts": cd["mod_texts"],
         "ground_truths": cd["ground_truths"]}
        for cat, cd in category_data.items()
    ]}
    with open(_intermediate_path, "w", encoding="utf-8") as fh:
        json.dump(_inter_data, fh, indent=2)
    logger.info("Phase 1 intermediates saved to %s", _intermediate_path)

    # ========================================================================
    # Phase 2: Free captioner, load modifier (text-only LLM, smaller)
    # ========================================================================
    logger.info("Freeing captioner from GPU ...")
    del captioner
    torch.cuda.empty_cache()

    logger.info("Loading modifier (%s) ...", args.modifier)
    modifier = _build_modifier(args.modifier, cfg, device)
    logger.info("Modifier loaded.")

    for category in categories:
        if category not in category_data:
            continue
        cdata = category_data[category]
        logger.info("--- [Phase 2] Modifying captions for %s ---", category)

        modified_descriptions: list[str] = []
        t_mod_start = time.time()
        for i in tqdm(range(len(cdata["captions"])), desc=f"Modify {category}", unit="query"):
            modified = modifier.modify(cdata["captions"][i], cdata["mod_texts"][i])
            modified_descriptions.append(modified)

            all_intermediates.append({
                "category": category,
                "query_idx": i,
                "caption": cdata["captions"][i],
                "mod_text": cdata["mod_texts"][i],
                "modified_description": modified,
            })

        t_mod = time.time() - t_mod_start
        logger.info("Modified %d descriptions in %.1f s", len(modified_descriptions), t_mod)
        cdata["modified_descriptions"] = modified_descriptions
        cdata["t_modify"] = t_mod

    # ---- Save intermediate results after Phase 2 ----------------------------
    _inter_data2 = {"phase": "modification_done", "data": [
        {"category": cat, "captions": cd["captions"], "mod_texts": cd["mod_texts"],
         "ground_truths": cd["ground_truths"],
         "modified_descriptions": cd.get("modified_descriptions", [])}
        for cat, cd in category_data.items()
    ]}
    with open(_intermediate_path, "w", encoding="utf-8") as fh:
        json.dump(_inter_data2, fh, indent=2)
    logger.info("Phase 2 intermediates saved to %s", _intermediate_path)

    # ========================================================================
    # Phase 3: Free modifier, load CLIP for text-to-image retrieval
    # ========================================================================
    logger.info("Freeing modifier from GPU ...")
    del modifier
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)  # Give GPU time to fully release memory

    logger.info("Loading CLIP encoder: %s (pretrained=%s)", clip_model_name, clip_pretrained)
    try:
        encoder = CLIPEncoder(model_name=clip_model_name, pretrained=clip_pretrained, device=device)
    except Exception:
        logger.warning("Failed to load CLIP on GPU, trying CPU ...")
        encoder = CLIPEncoder(model_name=clip_model_name, pretrained=clip_pretrained, device="cpu")

    for category in categories:
        if category not in category_data:
            continue
        cdata = category_data[category]
        ground_truths = cdata["ground_truths"]
        modified_descriptions = cdata["modified_descriptions"]

        logger.info("--- [Phase 3] Retrieving for %s ---", category)
        t_retrieval_start = time.time()

        txt_embeddings = encoder.encode_text(
            modified_descriptions, batch_size=batch_size
        ).cpu().numpy()

        search_results = faiss_index.batch_search(txt_embeddings, top_k=max_k)
        predictions = [[rid for rid, _ in res] for res in search_results]

        t_retrieval = time.time() - t_retrieval_start
        t_total = cdata["t_caption"] + cdata.get("t_modify", 0) + t_retrieval

        # ---- Compute metrics -------------------------------------------------
        metrics: dict = {}
        for k in top_k_values:
            r_at_k = compute_recall_at_k(predictions, ground_truths, k)
            metrics[f"recall@{k}"] = round(r_at_k, 4)

        logger.info("Results for %s: %s", category, metrics)

        result_entry = {
            "approach": "approach3",
            "category": category,
            "captioner": args.captioner,
            "modifier": args.modifier,
            "caption_detail": caption_detail,
            "model_type": args.model_type,
            "metrics": metrics,
            "num_queries": len(ground_truths),
            "caption_latency_s": round(t_caption, 2),
            "retrieval_latency_s": round(t_retrieval, 2),
            "total_latency_s": round(t_total, 2),
        }
        all_results.append(result_entry)

    # ---- Save all results ---------------------------------------------------
    results_path = output_dir / f"approach3_{args.captioner}_{args.modifier}_results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    logger.info("Results saved to %s", results_path)

    # ---- Save intermediate outputs (captions, modifications) ----------------
    intermediates_path = output_dir / f"approach3_{args.captioner}_{args.modifier}_intermediates.json"
    with open(intermediates_path, "w", encoding="utf-8") as fh:
        json.dump(all_intermediates, fh, indent=2, ensure_ascii=False)
    logger.info("Intermediate outputs saved to %s", intermediates_path)

    # ---- Print summary ------------------------------------------------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY -- Approach 3 (captioner=%s, modifier=%s)", args.captioner, args.modifier)
    logger.info("=" * 80)
    header = f"{'Category':<12} "
    for k in top_k_values:
        header += f"{'R@' + str(k):>8} "
    header += f"{'Cap(s)':>8} {'Ret(s)':>8} {'Total(s)':>10}"
    logger.info(header)
    logger.info("-" * 80)

    for r in all_results:
        line = f"{r['category']:<12} "
        for k in top_k_values:
            line += f"{r['metrics'].get(f'recall@{k}', 0.0):>8.4f} "
        line += f"{r['caption_latency_s']:>8.2f} "
        line += f"{r['retrieval_latency_s']:>8.2f} "
        line += f"{r['total_latency_s']:>10.2f}"
        logger.info(line)

    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
