# =============================================================================
# VLM-based Image Captioners
# =============================================================================
# Used in Approach 3 (Textual Inversion) to convert a reference image into a
# detailed textual description that can later be merged with the modification
# text by an LLM.
# =============================================================================

from __future__ import annotations

import base64
import io
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import PIL.Image
import torch

logger = logging.getLogger(__name__)

# ---- Prompt templates ------------------------------------------------------

BRIEF_PROMPT = (
    "Describe this fashion product in one sentence, focusing on its "
    "key visual attributes."
)

DETAILED_PROMPT = (
    "Describe this fashion product in detail. Include the following attributes:\n"
    "- Type of garment\n"
    "- Color(s)\n"
    "- Pattern/print\n"
    "- Material/fabric (if visible)\n"
    "- Length/fit\n"
    "- Style (casual, formal, sporty, etc.)\n"
    "- Notable design elements (buttons, zippers, collar type, etc.)\n\n"
    "Be specific and factual. Describe only what you see."
)


def _get_prompt(mode: str) -> str:
    """Return the caption prompt for the given *mode* (``brief`` or ``detailed``)."""
    if mode == "brief":
        return BRIEF_PROMPT
    if mode == "detailed":
        return DETAILED_PROMPT
    raise ValueError(f"Unknown caption mode: {mode!r}. Use 'brief' or 'detailed'.")


def _pil_to_base64(image: PIL.Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---- Base class ------------------------------------------------------------

class BaseCaptioner(ABC):
    """Abstract base for image captioners."""

    @abstractmethod
    def caption(self, image: PIL.Image.Image) -> str:
        """Generate a textual caption for *image*."""


# ---- Qwen2.5-VL local captioner -------------------------------------------

class QwenVLCaptioner(BaseCaptioner):
    """Captioner powered by Qwen2.5-VL-7B-Instruct running locally.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    device : str
        Torch device string.
    dtype : str
        Model precision.
    max_new_tokens : int
        Maximum tokens for the generated caption.
    mode : str
        ``"brief"`` for a one-sentence caption, ``"detailed"`` for a
        comprehensive multi-attribute description.
    quantization : str or None
        Set to ``"4bit"`` to load model in 4-bit precision via bitsandbytes
        (reduces VRAM from ~16GB to ~4.5GB). Set to ``None`` for full precision.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        mode: str = "detailed",
        quantization: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.mode = mode

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        logger.info(
            "Loading %s on %s (%s, quantization=%s)",
            model_name, device, dtype, quantization or "none",
        )

        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        load_kwargs = {
            "torch_dtype": self.torch_dtype,
            "device_map": device,
        }

        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
            logger.info("Using 4-bit quantization (bitsandbytes NF4)")

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, **load_kwargs,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_name)

    # ------------------------------------------------------------------ #

    def caption(self, image: PIL.Image.Image) -> str:
        prompt_text = _get_prompt(self.mode)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        caption_text = self.processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()

        logger.debug("Caption (%s): %s", self.mode, caption_text[:120])
        return caption_text


# ---- GPT-4o API captioner --------------------------------------------------

class GPT4oCaptioner(BaseCaptioner):
    """Captioner that uses the OpenAI GPT-4o API.

    Parameters
    ----------
    model_name : str
        OpenAI model identifier.
    api_key : str, optional
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    max_new_tokens : int
        Maximum tokens for the generated caption.
    mode : str
        ``"brief"`` or ``"detailed"``.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        max_new_tokens: int = 256,
        mode: str = "detailed",
        max_retries: int = 5,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.mode = mode
        self.max_retries = max_retries

        import openai

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key provided.  Pass api_key= or set OPENAI_API_KEY."
            )
        self.client = openai.OpenAI(api_key=resolved_key)

    # ------------------------------------------------------------------ #

    def caption(self, image: PIL.Image.Image) -> str:
        prompt_text = _get_prompt(self.mode)
        img_b64 = _pil_to_base64(image)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_b64}",
                            "detail": "low",
                        },
                    },
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_new_tokens,
                )
                caption_text = (response.choices[0].message.content or "").strip()
                logger.debug("Caption (%s): %s", self.mode, caption_text[:120])
                return caption_text
            except Exception as exc:
                logger.warning(
                    "OpenAI API error (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for GPT-4o captioner.")
                    return ""
                time.sleep(backoff)
                backoff *= 2

        return ""  # unreachable


# ---- Gemini API captioner ---------------------------------------------------

class GeminiCaptioner(BaseCaptioner):
    """Captioner that uses the Google Gemini API.

    Parameters
    ----------
    model_name : str
        Gemini model identifier (e.g. ``"gemini-2.0-flash"``).
    api_key : str, optional
        Google AI API key. Falls back to ``GEMINI_API_KEY`` env var.
    mode : str
        ``"brief"`` or ``"detailed"``.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        mode: str = "detailed",
        max_retries: int = 5,
    ) -> None:
        self.model_name = model_name
        self.mode = mode
        self.max_retries = max_retries

        import google.generativeai as genai

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No Gemini API key provided. Pass api_key= or set GEMINI_API_KEY."
            )
        genai.configure(api_key=resolved_key)
        self.model = genai.GenerativeModel(model_name)
        logger.info("Gemini captioner ready (%s, mode=%s)", model_name, mode)

    def caption(self, image: PIL.Image.Image, prompt: Optional[str] = None) -> str:
        prompt_text = prompt if prompt else _get_prompt(self.mode)

        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.model.generate_content([image, prompt_text])
                caption_text = (response.text or "").strip()
                logger.debug("Caption (%s): %s", self.mode, caption_text[:120])
                return caption_text
            except Exception as exc:
                logger.warning(
                    "Gemini API error (attempt %d/%d): %s",
                    attempt, self.max_retries, exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for Gemini captioner.")
                    return ""
                time.sleep(backoff)
                backoff *= 2

        return ""
