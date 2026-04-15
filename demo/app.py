"""
Multimodal Composed Image Retrieval -- Gradio Demo
===================================================

Interactive side-by-side comparison of three CIR approaches:

    1. Embedding Fusion (CLIP/SigLIP weighted average)
    2. VLM Reranking   (Qwen2.5-VL or GPT-4o reranks initial candidates)
    3. Textual Inversion (caption -> modify -> text-to-image retrieval)

Launch
------
    python demo/app.py            # full mode -- loads all approaches
    python demo/app.py --light    # light mode -- Approach 1 only (low VRAM)

The UI lets users upload a reference product image, type a modification
query, and compare top-6 retrieved results from each approach.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import numpy as np
import pandas as pd
import PIL.Image
import torch
import yaml

# ---------------------------------------------------------------------------
# Path setup -- allow imports from the project root ``src/`` package.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.clip_encoder import CLIPEncoder  # noqa: E402
from src.retrieval.faiss_index import FaissIndex  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("demo")

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data" / "fashion_iq"
IMAGE_DIR = DATA_DIR / "images"
INDEX_DIR = PROJECT_ROOT / "results" / "index"

# ---------------------------------------------------------------------------
# Placeholder example images (replace paths with real Fashion-IQ images)
# ---------------------------------------------------------------------------
EXAMPLE_IMAGES: list[str] = [
    str(IMAGE_DIR / "B000A2AQQ2.jpg"),
    str(IMAGE_DIR / "B0006TKVL2.jpg"),
    str(IMAGE_DIR / "B000AL7LJA.jpg"),
    str(IMAGE_DIR / "B000AYIARE.jpg"),
    str(IMAGE_DIR / "B000B5RH8G.jpg"),
    str(IMAGE_DIR / "B000BCVAPA.jpg"),
    str(IMAGE_DIR / "B000BGFKQM.jpg"),
    str(IMAGE_DIR / "B000BJPQ0A.jpg"),
]

EXAMPLE_QUERIES: list[str] = [
    "make it red",
    "shorter sleeves",
    "add a floral pattern",
    "more formal style",
    "change to a v-neck",
    "make it longer",
    "solid color without graphics",
    "lighter and more casual",
]

# ---------------------------------------------------------------------------
# Global model handles -- populated by ``load_models()``
# ---------------------------------------------------------------------------
clip_encoder: Optional[CLIPEncoder] = None
faiss_index: Optional[FaissIndex] = None
vlm_reranker: Optional[Any] = None       # BaseReranker subclass
textual_inv_captioner: Optional[Any] = None
textual_inv_modifier: Optional[Any] = None

LIGHT_MODE: bool = False  # set by CLI

# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> dict:
    """Load a YAML config file and return a dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Model / index loading
# ---------------------------------------------------------------------------

def _choose_device() -> str:
    """Return 'cuda' when a GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models() -> None:
    """Initialise all models and the FAISS retrieval index.

    In ``--light`` mode only Approach 1 (CLIP fusion) is loaded.
    Failures in optional components (VLM reranker, captioner) are caught
    so the demo can still run with the remaining approaches.
    """
    global clip_encoder, faiss_index
    global vlm_reranker, textual_inv_captioner, textual_inv_modifier

    device = _choose_device()
    logger.info("Selected device: %s", device)

    # ---- Approach 1: CLIP encoder ----------------------------------------
    cfg1 = _load_yaml(CONFIG_DIR / "approach1_fusion.yaml")
    clip_model_name = cfg1["clip_model"]["name"]
    clip_pretrained = cfg1["clip_model"]["pretrained"]

    logger.info("Loading CLIP encoder (%s) ...", clip_model_name)
    try:
        clip_encoder = CLIPEncoder(
            model_name=clip_model_name,
            pretrained=clip_pretrained,
            device=device,
        )
        logger.info("CLIP encoder ready.")
    except Exception:
        logger.exception("Failed to load CLIP encoder -- Approach 1 will be unavailable.")
        clip_encoder = None

    # ---- FAISS index -----------------------------------------------------
    index_base_path = str(INDEX_DIR / "fashion_iq_clip")
    try:
        faiss_index = FaissIndex.load(index_base_path)
        logger.info("FAISS index loaded (%d items).", len(faiss_index))
    except FileNotFoundError:
        logger.warning(
            "FAISS index not found at %s. Retrieval will return empty results. "
            "Run the indexing script first.",
            index_base_path,
        )
        faiss_index = None
    except Exception:
        logger.exception("Error loading FAISS index.")
        faiss_index = None

    if LIGHT_MODE:
        logger.info("Light mode -- loading API-based models for Approach 2 & 3 ...")
        # Use Gemini API (no GPU needed) for reranking and textual inversion
        import os
        gemini_key = os.environ.get("GEMINI_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY")

        if gemini_key:
            try:
                from src.models.vlm_reranker import GeminiReranker
                vlm_reranker = GeminiReranker(model_name="gemini-2.5-flash", api_key=gemini_key)
                logger.info("Gemini reranker loaded (API-based).")
            except Exception:
                logger.exception("Failed to load Gemini reranker.")
                vlm_reranker = None

            try:
                from src.models.vlm_captioner import GeminiCaptioner
                from src.models.llm_modifier import GeminiModifier
                _captioner = GeminiCaptioner(model_name="gemini-2.5-flash", api_key=gemini_key, mode="detailed")
                _modifier = GeminiModifier(model_name="gemini-2.5-flash", api_key=gemini_key)
                # Wrap in dict format expected by existing approach 3 code
                textual_inv_captioner = {"api": True, "instance": _captioner}
                textual_inv_modifier = {"api": True, "instance": _modifier}
                logger.info("Gemini captioner + modifier loaded (API-based).")
            except Exception:
                logger.exception("Failed to load Gemini captioner/modifier.")
                textual_inv_captioner = None
                textual_inv_modifier = None
        elif openai_key:
            try:
                from src.models.vlm_reranker import GPT4oReranker
                vlm_reranker = GPT4oReranker(model_name="gpt-4o", api_key=openai_key)
                logger.info("GPT-4o reranker loaded (API-based).")
            except Exception:
                logger.exception("Failed to load GPT-4o reranker.")
                vlm_reranker = None
        else:
            logger.info("No GEMINI_API_KEY or OPENAI_API_KEY set -- Approach 2 & 3 unavailable.")
        return

    # ---- Approach 2: VLM reranker ----------------------------------------
    cfg2 = _load_yaml(CONFIG_DIR / "approach2_rerank.yaml")
    try:
        qwen_cfg = cfg2["rerankers"]["qwen2_5_vl"]
        from src.models.vlm_reranker import QwenVLReranker  # noqa: E402

        logger.info("Loading VLM reranker (%s) ...", qwen_cfg["model_name"])
        vlm_reranker = QwenVLReranker(
            model_name=qwen_cfg["model_name"],
            device=device,
            dtype=qwen_cfg.get("dtype", "float16"),
            max_new_tokens=qwen_cfg.get("max_new_tokens", 64),
            batch_size=qwen_cfg.get("batch_size", 4),
            quantization=qwen_cfg.get("quantization"),
        )
        logger.info("VLM reranker ready.")
    except Exception:
        logger.exception(
            "Failed to load VLM reranker -- Approach 2 will be unavailable."
        )
        vlm_reranker = None

    # ---- Approach 3: Captioner + modifier --------------------------------
    cfg3 = _load_yaml(CONFIG_DIR / "approach3_textinv.yaml")
    try:
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        # Captioner (Qwen2.5-VL)
        cap_cfg = cfg3["captioner"]["qwen2_5_vl"]
        logger.info("Loading captioner (%s) ...", cap_cfg["model"])

        from transformers import Qwen2VLForConditionalGeneration, BitsAndBytesConfig

        cap_dtype = getattr(torch, cap_cfg.get("dtype", "float16"), torch.float16)
        cap_load_kwargs = {
            "torch_dtype": cap_dtype,
            "device_map": device,
        }
        if cap_cfg.get("quantization") == "4bit":
            cap_load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=cap_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            cap_load_kwargs["device_map"] = "auto"
            logger.info("Captioner using 4-bit quantization")

        textual_inv_captioner = {
            "model": Qwen2VLForConditionalGeneration.from_pretrained(
                cap_cfg["model"], **cap_load_kwargs,
            ),
            "processor": AutoProcessor.from_pretrained(cap_cfg["model"]),
            "max_new_tokens": cap_cfg.get("max_new_tokens", 256),
        }
        textual_inv_captioner["model"].eval()
        logger.info("Captioner ready.")

        # Modifier (Qwen2.5-Instruct text LLM)
        mod_cfg = cfg3["modifier"]["qwen2_5_instruct"]
        logger.info("Loading modifier LLM (%s) ...", mod_cfg["model"])
        mod_dtype = getattr(torch, mod_cfg.get("dtype", "float16"), torch.float16)
        mod_load_kwargs = {
            "torch_dtype": mod_dtype,
            "device_map": device,
        }
        if mod_cfg.get("quantization") == "4bit":
            mod_load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=mod_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            mod_load_kwargs["device_map"] = "auto"
            logger.info("Modifier using 4-bit quantization")

        textual_inv_modifier = {
            "model": AutoModelForCausalLM.from_pretrained(
                mod_cfg["model"], **mod_load_kwargs,
            ),
            "tokenizer": AutoTokenizer.from_pretrained(mod_cfg["model"]),
            "max_new_tokens": mod_cfg.get("max_new_tokens", 256),
        }
        textual_inv_modifier["model"].eval()
        logger.info("Modifier LLM ready.")

    except Exception:
        logger.exception(
            "Failed to load captioner/modifier -- Approach 3 will be unavailable."
        )
        textual_inv_captioner = None
        textual_inv_modifier = None


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def _image_id_to_path(image_id: str) -> str:
    """Map an image ID to its filesystem path."""
    return str(IMAGE_DIR / f"{image_id}.jpg")


def _load_result_image(image_id: str) -> Optional[PIL.Image.Image]:
    """Load a result image by ID; return None on failure."""
    path = _image_id_to_path(image_id)
    try:
        return PIL.Image.open(path).convert("RGB")
    except Exception:
        logger.warning("Could not load result image: %s", path)
        return None


def _results_to_gallery(
    results: list[tuple[str, float]],
) -> list[tuple[PIL.Image.Image, str]]:
    """Convert (image_id, score) pairs to (PIL image, caption) for Gradio Gallery."""
    gallery_items: list[tuple[PIL.Image.Image, str]] = []
    for image_id, score in results:
        img = _load_result_image(image_id)
        if img is not None:
            gallery_items.append((img, f"{image_id}\nscore: {score:.4f}"))
    return gallery_items


def _placeholder_gallery(message: str) -> list[tuple[PIL.Image.Image, str]]:
    """Return a single-item gallery with a placeholder message image."""
    placeholder = PIL.Image.new("RGB", (224, 224), color=(60, 60, 60))
    return [(placeholder, message)]


# ---------------------------------------------------------------------------
# Approach 1: Embedding Fusion
# ---------------------------------------------------------------------------

def run_approach1(
    ref_image: PIL.Image.Image,
    mod_text: str,
    alpha: float = 0.5,
    top_k: int = 6,
) -> list[tuple[str, float]]:
    """Fuse CLIP image + text embeddings and search FAISS."""
    if clip_encoder is None or faiss_index is None:
        return []

    img_emb = clip_encoder.encode_image_from_pil([ref_image])  # (1, D)
    txt_emb = clip_encoder.encode_text([mod_text])              # (1, D)

    # Weighted average fusion
    fused = alpha * img_emb + (1.0 - alpha) * txt_emb
    fused = torch.nn.functional.normalize(fused, dim=-1)

    query_np = fused.cpu().numpy().astype(np.float32)
    results = faiss_index.search(query_np.squeeze(0), top_k=top_k)
    return results


# ---------------------------------------------------------------------------
# Approach 2: VLM Reranking
# ---------------------------------------------------------------------------

def run_approach2(
    ref_image: PIL.Image.Image,
    mod_text: str,
    initial_top_k: int = 50,
    final_top_k: int = 6,
) -> list[tuple[str, float]]:
    """Retrieve candidates via Approach 1, then rerank with the VLM."""
    if vlm_reranker is None:
        return []

    # Initial retrieval
    initial_results = run_approach1(ref_image, mod_text, top_k=initial_top_k)
    if not initial_results:
        return []

    # Load candidate images
    candidate_ids = [r[0] for r in initial_results]
    candidate_images: list[PIL.Image.Image] = []
    valid_ids: list[str] = []
    for cid in candidate_ids:
        img = _load_result_image(cid)
        if img is not None:
            candidate_images.append(img)
            valid_ids.append(cid)

    if not candidate_images:
        return []

    # Score with VLM
    scores = vlm_reranker.score_batch(ref_image, mod_text, candidate_images)

    # Sort by VLM score (descending)
    scored = list(zip(valid_ids, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:final_top_k]


# ---------------------------------------------------------------------------
# Approach 3: Textual Inversion
# ---------------------------------------------------------------------------

CAPTION_PROMPT = (
    "Describe this clothing product image in detail. Include the type of "
    "garment, color, pattern, style, material, neckline, sleeve length, "
    "and any other notable attributes. Be specific and concise."
)

MERGE_PROMPT_TEMPLATE = (
    "You are given a detailed description of a clothing product and a "
    "modification request. Produce a single coherent description of the "
    "target product that incorporates the requested changes.\n\n"
    "Original description: {caption}\n\n"
    "Modification: {mod_text}\n\n"
    "Target product description:"
)


def _generate_caption(ref_image: PIL.Image.Image) -> str:
    """Use the captioner VLM to describe the reference image."""
    if textual_inv_captioner is None:
        return ""

    # API-based captioner (Gemini/GPT-4o)
    if textual_inv_captioner.get("api"):
        try:
            return textual_inv_captioner["instance"].caption(ref_image, CAPTION_PROMPT)
        except Exception as e:
            logger.warning("API caption failed: %s", e)
            return ""

    model = textual_inv_captioner["model"]
    processor = textual_inv_captioner["processor"]
    max_tokens = textual_inv_captioner["max_new_tokens"]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": ref_image},
                {"type": "text", "text": CAPTION_PROMPT},
            ],
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text_prompt], images=[ref_image], padding=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens)

    generated = output_ids[:, inputs["input_ids"].shape[1]:]
    caption = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return caption.strip()


def _merge_caption(caption: str, mod_text: str) -> str:
    """Use the modifier LLM to merge the caption with the modification."""
    if textual_inv_modifier is None:
        return ""

    # API-based modifier (Gemini/GPT-4o)
    if textual_inv_modifier.get("api"):
        try:
            return textual_inv_modifier["instance"].modify(caption, mod_text)
        except Exception as e:
            logger.warning("API modify failed: %s", e)
            return ""

    model = textual_inv_modifier["model"]
    tokenizer = textual_inv_modifier["tokenizer"]
    max_tokens = textual_inv_modifier["max_new_tokens"]

    prompt = MERGE_PROMPT_TEMPLATE.format(caption=caption, mod_text=mod_text)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens)

    generated = output_ids[:, inputs["input_ids"].shape[1]:]
    merged = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    return merged.strip()


def run_approach3(
    ref_image: PIL.Image.Image,
    mod_text: str,
    top_k: int = 6,
) -> tuple[list[tuple[str, float]], str, str]:
    """Caption the image, merge with modification, then do text-only retrieval.

    Returns
    -------
    results : list of (image_id, score)
    caption : str -- generated caption of the reference image
    modified_caption : str -- merged caption incorporating the modification
    """
    if (
        clip_encoder is None
        or faiss_index is None
        or textual_inv_captioner is None
        or textual_inv_modifier is None
    ):
        return [], "", ""

    # Stage 1: caption
    caption = _generate_caption(ref_image)
    logger.info("Generated caption: %s", caption[:120])

    # Stage 2: merge
    modified_caption = _merge_caption(caption, mod_text)
    logger.info("Modified caption: %s", modified_caption[:120])

    # Stage 3: text-only retrieval
    txt_emb = clip_encoder.encode_text([modified_caption])
    txt_emb = torch.nn.functional.normalize(txt_emb, dim=-1)
    query_np = txt_emb.cpu().numpy().astype(np.float32)
    results = faiss_index.search(query_np.squeeze(0), top_k=top_k)
    return results, caption, modified_caption


# ---------------------------------------------------------------------------
# Main search function (called by Gradio)
# ---------------------------------------------------------------------------

APPROACH_LABELS = [
    "Approach 1 -- Embedding Fusion",
    "Approach 2 -- VLM Reranking",
    "Approach 3 -- Textual Inversion",
]


def search_fn(
    image: Optional[PIL.Image.Image],
    modification_text: str,
    selected_approaches: list[str],
):
    """Run the selected approaches and return results for the UI.

    Returns a tuple of:
        gallery_1, gallery_2, gallery_3,
        caption_text, modified_caption_text,
        metrics_dataframe
    """
    # Defaults (empty / placeholder)
    gallery_1 = _placeholder_gallery("Not selected")
    gallery_2 = _placeholder_gallery("Not selected")
    gallery_3 = _placeholder_gallery("Not selected")
    caption_text = ""
    modified_caption_text = ""
    metrics_rows: list[dict[str, Any]] = []

    if image is None:
        msg = "Please upload a reference image."
        return (
            _placeholder_gallery(msg),
            _placeholder_gallery(msg),
            _placeholder_gallery(msg),
            "",
            "",
            pd.DataFrame(),
        )

    if not modification_text.strip():
        msg = "Please enter a modification query."
        return (
            _placeholder_gallery(msg),
            _placeholder_gallery(msg),
            _placeholder_gallery(msg),
            "",
            "",
            pd.DataFrame(),
        )

    ref_image = image.convert("RGB") if isinstance(image, PIL.Image.Image) else image

    # ---- Approach 1 ------------------------------------------------------
    if APPROACH_LABELS[0] in selected_approaches:
        if clip_encoder is None or faiss_index is None:
            gallery_1 = _placeholder_gallery("Approach not available (CLIP or index not loaded)")
            metrics_rows.append({"Approach": "1 - Embedding Fusion", "Latency (s)": "N/A"})
        else:
            t0 = time.perf_counter()
            results_1 = run_approach1(ref_image, modification_text)
            elapsed_1 = time.perf_counter() - t0
            if results_1:
                gallery_1 = _results_to_gallery(results_1)
            else:
                gallery_1 = _placeholder_gallery("No results (index may be empty)")
            metrics_rows.append({"Approach": "1 - Embedding Fusion", "Latency (s)": f"{elapsed_1:.3f}"})

    # ---- Approach 2 ------------------------------------------------------
    if APPROACH_LABELS[1] in selected_approaches:
        if vlm_reranker is None:
            gallery_2 = _placeholder_gallery("Approach not available (VLM reranker not loaded)")
            metrics_rows.append({"Approach": "2 - VLM Reranking", "Latency (s)": "N/A"})
        else:
            t0 = time.perf_counter()
            results_2 = run_approach2(ref_image, modification_text)
            elapsed_2 = time.perf_counter() - t0
            if results_2:
                gallery_2 = _results_to_gallery(results_2)
            else:
                gallery_2 = _placeholder_gallery("No results")
            metrics_rows.append({"Approach": "2 - VLM Reranking", "Latency (s)": f"{elapsed_2:.3f}"})

    # ---- Approach 3 ------------------------------------------------------
    if APPROACH_LABELS[2] in selected_approaches:
        if textual_inv_captioner is None or textual_inv_modifier is None:
            gallery_3 = _placeholder_gallery("Approach not available (captioner/modifier not loaded)")
            metrics_rows.append({"Approach": "3 - Textual Inversion", "Latency (s)": "N/A"})
        else:
            t0 = time.perf_counter()
            results_3, caption_text, modified_caption_text = run_approach3(
                ref_image, modification_text
            )
            elapsed_3 = time.perf_counter() - t0
            if results_3:
                gallery_3 = _results_to_gallery(results_3)
            else:
                gallery_3 = _placeholder_gallery("No results")
            metrics_rows.append({"Approach": "3 - Textual Inversion", "Latency (s)": f"{elapsed_3:.3f}"})

    metrics_df = pd.DataFrame(metrics_rows) if metrics_rows else pd.DataFrame()

    return gallery_1, gallery_2, gallery_3, caption_text, modified_caption_text, metrics_df


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_demo() -> tuple:
    """Construct and return the Gradio Blocks application."""

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    ).set(
        body_background_fill="linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%)",
        body_background_fill_dark="linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%)",
        block_background_fill="rgba(30, 30, 60, 0.7)",
        block_background_fill_dark="rgba(30, 30, 60, 0.7)",
        block_border_width="1px",
        block_border_color="rgba(99, 102, 241, 0.2)",
        block_label_text_color="#c7d2fe",
        block_label_text_color_dark="#c7d2fe",
        body_text_color="#e2e8f0",
        body_text_color_dark="#e2e8f0",
        button_primary_background_fill="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #818cf8 0%, #a78bfa 100%)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="rgba(99, 102, 241, 0.15)",
        button_secondary_background_fill_dark="rgba(99, 102, 241, 0.15)",
        button_secondary_text_color="#c7d2fe",
        button_secondary_text_color_dark="#c7d2fe",
        input_background_fill="rgba(15, 15, 40, 0.6)",
        input_background_fill_dark="rgba(15, 15, 40, 0.6)",
        input_border_color="rgba(99, 102, 241, 0.3)",
        input_border_color_dark="rgba(99, 102, 241, 0.3)",
        shadow_drop="0 4px 20px rgba(0, 0, 0, 0.3)",
        shadow_drop_lg="0 8px 30px rgba(0, 0, 0, 0.4)",
    )

    custom_css = """
            .main-header {
                text-align: center;
                padding: 20px 0 5px 0;
            }
            .main-header h1 {
                background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2.2em !important;
                font-weight: 800 !important;
                letter-spacing: -0.5px;
                margin-bottom: 0 !important;
            }
            .main-desc {
                text-align: center;
                color: #94a3b8 !important;
                font-size: 1.05em !important;
                margin-bottom: 20px !important;
                font-weight: 400;
            }
            .section-header h2 {
                color: #c7d2fe !important;
                font-weight: 700 !important;
                border-bottom: 2px solid rgba(99, 102, 241, 0.3);
                padding-bottom: 8px;
            }
            .approach-header h3 {
                color: #a5b4fc !important;
                font-weight: 600 !important;
                font-size: 1em !important;
            }
            .caption-box textarea {
                font-size: 0.85em;
                color: #cbd5e1 !important;
                background: rgba(15, 15, 40, 0.4) !important;
                border: 1px solid rgba(99, 102, 241, 0.2) !important;
                border-radius: 8px !important;
            }
            .divider { border-top: 1px solid rgba(99, 102, 241, 0.15) !important; margin: 16px 0 !important; }
            .gr-button-secondary {
                border: 1px solid rgba(99, 102, 241, 0.3) !important;
                border-radius: 20px !important;
                transition: all 0.2s ease !important;
            }
            .gr-button-secondary:hover {
                background: rgba(99, 102, 241, 0.25) !important;
                border-color: rgba(129, 140, 248, 0.5) !important;
            }
            footer { opacity: 0.3 !important; }
        """

    with gr.Blocks() as demo:
        # ---- Header ------------------------------------------------------
        gr.Markdown(
            "# Multimodal Composed Image Retrieval Demo",
            elem_classes=["main-header"],
        )
        gr.Markdown(
            "Upload a reference product image and describe how you'd like "
            "to modify it. Compare three different retrieval approaches "
            "side by side.",
            elem_classes=["main-desc"],
        )

        # ---- Input Panel -------------------------------------------------
        with gr.Row():
            with gr.Column(scale=1):
                ref_image = gr.Image(
                    label="Reference Product Image",
                    type="pil",
                    height=280,
                )
                mod_text = gr.Textbox(
                    label="Modification Query",
                    placeholder='e.g. "make it red", "shorter sleeves", "add floral pattern"',
                    lines=2,
                )
                approaches_cbg = gr.CheckboxGroup(
                    choices=APPROACH_LABELS,
                    value=APPROACH_LABELS,  # all selected by default
                    label="Approaches to Run",
                )
                search_btn = gr.Button("Search", variant="primary", size="lg")

            with gr.Column(scale=1):
                gr.Markdown("### Example Reference Images")
                gr.Markdown(
                    "_Click an image to load it as the reference "
                    "(requires Fashion-IQ images in `data/fashion_iq/images/`)._"
                )
                # Filter to only existing example images
                existing_examples = [p for p in EXAMPLE_IMAGES if Path(p).exists()]
                if existing_examples:
                    example_gallery = gr.Gallery(
                        value=existing_examples,
                        label="Example Images",
                        columns=4,
                        rows=2,
                        height=280,
                        object_fit="contain",
                        allow_preview=False,
                    )
                else:
                    gr.Markdown(
                        "_No example images found. Download the Fashion-IQ "
                        "dataset and place images in `data/fashion_iq/images/`._"
                    )
                    example_gallery = None

                gr.Markdown("### Example Queries")
                example_query_btns: list[gr.Button] = []
                with gr.Row():
                    for query in EXAMPLE_QUERIES[:4]:
                        btn = gr.Button(query, size="sm", variant="secondary")
                        example_query_btns.append(btn)
                with gr.Row():
                    for query in EXAMPLE_QUERIES[4:]:
                        btn = gr.Button(query, size="sm", variant="secondary")
                        example_query_btns.append(btn)

        gr.Markdown("", elem_classes=["divider"])

        # ---- Results Panel (three columns) --------------------------------
        gr.Markdown("## Retrieval Results", elem_classes=["section-header"])

        with gr.Row(equal_height=True):
            with gr.Column():
                gr.Markdown("### Approach 1 -- Embedding Fusion", elem_classes=["approach-header"])
                gallery_1 = gr.Gallery(
                    label="Top-6 Retrieved (Fusion)",
                    columns=3,
                    rows=2,
                    height=360,
                    object_fit="contain",
                )

            with gr.Column():
                gr.Markdown("### Approach 2 -- VLM Reranking", elem_classes=["approach-header"])
                gallery_2 = gr.Gallery(
                    label="Top-6 Retrieved (Reranked)",
                    columns=3,
                    rows=2,
                    height=360,
                    object_fit="contain",
                )

            with gr.Column():
                gr.Markdown("### Approach 3 -- Textual Inversion", elem_classes=["approach-header"])
                gallery_3 = gr.Gallery(
                    label="Top-6 Retrieved (Text Inversion)",
                    columns=3,
                    rows=2,
                    height=360,
                    object_fit="contain",
                )
                caption_box = gr.Textbox(
                    label="Generated Caption",
                    interactive=False,
                    lines=3,
                    elem_classes=["caption-box"],
                )
                modified_caption_box = gr.Textbox(
                    label="Modified Caption",
                    interactive=False,
                    lines=3,
                    elem_classes=["caption-box"],
                )

        gr.Markdown("", elem_classes=["divider"])

        # ---- Metrics Panel ------------------------------------------------
        gr.Markdown("## Query Latency", elem_classes=["section-header"])
        metrics_table = gr.Dataframe(
            headers=["Approach", "Latency (s)"],
            label="Timing",
            interactive=False,
            row_count=(1, "dynamic"),
        )

        # ---- Event wiring ------------------------------------------------

        search_btn.click(
            fn=search_fn,
            inputs=[ref_image, mod_text, approaches_cbg],
            outputs=[
                gallery_1,
                gallery_2,
                gallery_3,
                caption_box,
                modified_caption_box,
                metrics_table,
            ],
        )

        # Wire example query buttons to populate the text box.
        for btn, query in zip(example_query_btns, EXAMPLE_QUERIES):
            btn.click(fn=lambda q=query: q, inputs=[], outputs=[mod_text])

        # Wire example gallery clicks to populate the reference image.
        if example_gallery is not None:

            def _select_example_image(evt: gr.SelectData):
                """Load the clicked example image into the reference input."""
                idx = evt.index
                if 0 <= idx < len(existing_examples):
                    try:
                        return PIL.Image.open(existing_examples[idx]).convert("RGB")
                    except Exception:
                        logger.warning("Could not load example image at index %d", idx)
                return None

            example_gallery.select(
                fn=_select_example_image,
                inputs=[],
                outputs=[ref_image],
            )

        # ---- Footer ----------------------------------------------------------
        gr.Markdown("", elem_classes=["divider"])
        gr.HTML(
            """
            <div style="text-align: center; padding: 16px 0 8px 0; opacity: 0.7;">
                <p style="color: #a5b4fc; font-size: 0.95em; font-weight: 600; margin-bottom: 4px;">
                    CS6180 — Foundations of Generative AI | Spring 2026 | Northeastern University
                </p>
                <p style="color: #94a3b8; font-size: 0.85em; margin: 0;">
                    Built by Sai Ritish Reddy Musku · Chandan Gowda Keelara Shivanna · Aatmaj Amol Salunke
                </p>
            </div>
            """
        )

    return demo, theme, custom_css


# ---------------------------------------------------------------------------
# CLI + entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Composed Image Retrieval -- Gradio Demo",
    )
    parser.add_argument(
        "--light",
        action="store_true",
        help="Light mode: only load Approach 1 (CLIP fusion). "
             "Use this on machines without enough VRAM for VLMs.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio server (default: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=False,
        help="Create a publicly shareable Gradio link.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    global LIGHT_MODE
    LIGHT_MODE = args.light
    if LIGHT_MODE:
        logger.info("Running in LIGHT mode (Approach 1 only).")

    logger.info("Loading models and index ...")
    load_models()
    logger.info("Model loading complete. Building UI ...")

    demo, theme, custom_css = build_demo()
    demo.launch(
        server_port=args.port,
        share=args.share,
        theme=theme,
        css=custom_css,
    )


if __name__ == "__main__":
    main()
