# =============================================================================
# VLM-based Candidate Rerankers
# =============================================================================
# After an initial retrieval stage (e.g. CLIP fusion) returns a set of
# candidate images, these rerankers use a Vision-Language Model to score
# how well each candidate matches the user's intent (reference image +
# modification text).
# =============================================================================

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Optional

import PIL.Image
import torch

logger = logging.getLogger(__name__)

# ---- Shared prompt template ------------------------------------------------

RERANKER_PROMPT = (
    'You are evaluating product search results. '
    'The user has a reference product image and wants to find something '
    'similar but with this modification: "{mod_text}"\n\n'
    'Reference product: [image1]\n'
    'Candidate product: [image2]\n\n'
    'Rate how well the candidate matches the user\'s intent '
    '(reference + modification) on a scale of 1-5:\n'
    '1 = Completely irrelevant\n'
    '2 = Same category but wrong attributes\n'
    '3 = Partially matches the modification\n'
    '4 = Good match with minor differences\n'
    '5 = Excellent match\n\n'
    'Respond with ONLY a JSON object: '
    '{{"score": <1-5>, "reason": "<brief explanation>"}}'
)


# ---- Helpers ---------------------------------------------------------------

def _pil_to_base64(image: PIL.Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image as a base64 string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_score(text: str) -> float:
    """Extract a numeric score from the model's text response.

    Attempts JSON parsing first, then falls back to regex extraction.
    Returns 1.0 (worst) if parsing fails.
    """
    # Try JSON first.
    try:
        data = json.loads(text)
        return float(data["score"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass

    # Try to find JSON embedded in surrounding text.
    json_match = re.search(r"\{.*?\}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return float(data["score"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    # Last resort: look for a bare digit 1-5.
    digit_match = re.search(r"[1-5]", text)
    if digit_match:
        return float(digit_match.group())

    logger.warning("Could not parse score from response: %s", text[:200])
    return 1.0


# ---- Base class ------------------------------------------------------------

class BaseReranker(ABC):
    """Abstract base for VLM rerankers."""

    @abstractmethod
    def score(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> float:
        """Return a relevance score (1-5) for a single candidate."""

    def score_batch(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_images: list[PIL.Image.Image],
    ) -> list[float]:
        """Score a list of candidates.  Default loops over ``score``."""
        return [self.score(ref_image, mod_text, img) for img in candidate_images]


# ---- Qwen2.5-VL local reranker --------------------------------------------

class QwenVLReranker(BaseReranker):
    """Reranker powered by Qwen2.5-VL-7B-Instruct running locally.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    device : str
        Torch device string.
    dtype : str
        Model precision (``"bfloat16"``, ``"float16"``, ``"float32"``).
    max_new_tokens : int
        Maximum tokens the model may generate for each scoring response.
    batch_size : int
        Number of candidates to score concurrently (used by ``score_batch``).
    quantization : str or None
        Set to ``"4bit"`` to load model in 4-bit precision via bitsandbytes
        (reduces VRAM from ~16GB to ~4.5GB). Set to ``None`` for full precision.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 64,
        batch_size: int = 8,
        quantization: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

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

    def _build_messages(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> list[dict]:
        """Build the chat messages list expected by the Qwen processor."""
        prompt = RERANKER_PROMPT.format(mod_text=mod_text)
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": ref_image},
                    {"type": "image", "image": candidate_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _generate(self, messages: list[dict]) -> str:
        """Run the model on a single set of messages and return the text."""
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Collect PIL images from the messages for the processor.
        images: list[PIL.Image.Image] = []
        for msg in messages:
            for part in msg["content"]:
                if part.get("type") == "image":
                    images.append(part["image"])

        inputs = self.processor(
            text=[text_prompt],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        # Decode only the newly generated tokens.
        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    # ------------------------------------------------------------------ #

    def score(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> float:
        messages = self._build_messages(ref_image, mod_text, candidate_image)
        response = self._generate(messages)
        return _parse_score(response)

    def score_batch(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_images: list[PIL.Image.Image],
    ) -> list[float]:
        """Score candidates in batches.

        Since Qwen2.5-VL does not natively support batched multi-image
        chat completions, we iterate in chunks of ``self.batch_size``
        (each chunk still scores one candidate at a time but keeps GPU
        utilisation steady).
        """
        scores: list[float] = []
        for i in range(0, len(candidate_images), self.batch_size):
            chunk = candidate_images[i : i + self.batch_size]
            for cand in chunk:
                scores.append(self.score(ref_image, mod_text, cand))
        return scores


# ---- GPT-4o API reranker ---------------------------------------------------

class GPT4oReranker(BaseReranker):
    """Reranker that uses the OpenAI GPT-4o API.

    Parameters
    ----------
    model_name : str
        OpenAI model identifier (e.g. ``"gpt-4o"``).
    api_key : str, optional
        OpenAI API key.  Falls back to the ``OPENAI_API_KEY`` env var.
    max_new_tokens : int
        Maximum tokens for the response.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        max_new_tokens: int = 64,
        max_retries: int = 5,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries

        import openai

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key provided.  Pass api_key= or set OPENAI_API_KEY."
            )
        self.client = openai.OpenAI(api_key=resolved_key)

    # ------------------------------------------------------------------ #

    def _call_api(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> str:
        """Send the scoring request to the OpenAI API with retry logic."""
        ref_b64 = _pil_to_base64(ref_image)
        cand_b64 = _pil_to_base64(candidate_image)
        prompt = RERANKER_PROMPT.format(mod_text=mod_text)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{ref_b64}",
                            "detail": "low",
                        },
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{cand_b64}",
                            "detail": "low",
                        },
                    },
                    {"type": "text", "text": prompt},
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
                return response.choices[0].message.content or ""
            except Exception as exc:
                logger.warning(
                    "OpenAI API error (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for GPT-4o reranker.")
                    return ""
                time.sleep(backoff)
                backoff *= 2  # exponential back-off

        return ""  # unreachable, keeps type-checker happy

    # ------------------------------------------------------------------ #

    def score(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> float:
        response = self._call_api(ref_image, mod_text, candidate_image)
        return _parse_score(response)

    def score_batch(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_images: list[PIL.Image.Image],
    ) -> list[float]:
        """Score candidates sequentially (API calls are already batched
        at the HTTP level by the OpenAI client)."""
        return [self.score(ref_image, mod_text, img) for img in candidate_images]


# ---- Gemini API reranker ----------------------------------------------------

class GeminiReranker(BaseReranker):
    """Reranker that uses the Google Gemini API.

    Parameters
    ----------
    model_name : str
        Gemini model identifier (e.g. ``"gemini-2.0-flash"``).
    api_key : str, optional
        Google AI API key. Falls back to ``GEMINI_API_KEY`` env var.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        max_retries: int = 5,
    ) -> None:
        self.model_name = model_name
        self.max_retries = max_retries

        import google.generativeai as genai

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No Gemini API key provided. Pass api_key= or set GEMINI_API_KEY."
            )
        genai.configure(api_key=resolved_key)
        self.model = genai.GenerativeModel(model_name)
        logger.info("Gemini reranker ready (%s)", model_name)

    def score(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_image: PIL.Image.Image,
    ) -> float:
        prompt = RERANKER_PROMPT.format(mod_text=mod_text)

        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.model.generate_content(
                    [ref_image, candidate_image, prompt],
                )
                return _parse_score(response.text or "")
            except Exception as exc:
                logger.warning(
                    "Gemini API error (attempt %d/%d): %s",
                    attempt, self.max_retries, exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for Gemini reranker.")
                    return 1.0
                time.sleep(backoff)
                backoff *= 2

        return 1.0

    def score_batch(
        self,
        ref_image: PIL.Image.Image,
        mod_text: str,
        candidate_images: list[PIL.Image.Image],
    ) -> list[float]:
        return [self.score(ref_image, mod_text, img) for img in candidate_images]
