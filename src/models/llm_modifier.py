# =============================================================================
# LLM-based Text Modifier
# =============================================================================
# Used in Approach 3 (Textual Inversion) to merge an image caption with a
# modification request, producing a single target description suitable for
# text-to-image retrieval with CLIP/SigLIP.
# =============================================================================

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# ---- Prompt template -------------------------------------------------------

MODIFIER_PROMPT = (
    "You are modifying a product description based on a user's request.\n\n"
    "Original description: {description}\n"
    "Requested modification: {modification}\n\n"
    "Write the modified product description. Keep all attributes from the "
    "original except those that should change based on the modification. "
    "Output ONLY the modified description, nothing else."
)


# ---- Base class ------------------------------------------------------------

class BaseModifier(ABC):
    """Abstract base for text modifiers."""

    @abstractmethod
    def modify(self, description: str, modification: str) -> str:
        """Return a new description reflecting the requested *modification*."""


# ---- Local LLM modifier ---------------------------------------------------

class LocalLLMModifier(BaseModifier):
    """Modifier powered by a local HuggingFace text-generation model.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (e.g. ``"Qwen/Qwen2.5-7B-Instruct"``).
    device : str
        Torch device string.
    dtype : str
        Model precision.
    max_new_tokens : int
        Maximum tokens for the generated description.
    quantization : str or None
        Set to ``"4bit"`` to load model in 4-bit precision via bitsandbytes
        (reduces VRAM from ~16GB to ~4GB). Set to ``None`` for full precision.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        quantization: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens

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

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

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

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_kwargs,
        )
        self.model.eval()

    # ------------------------------------------------------------------ #

    def modify(self, description: str, modification: str) -> str:
        prompt = MODIFIER_PROMPT.format(
            description=description,
            modification=modification,
        )

        messages = [
            {"role": "user", "content": prompt},
        ]

        text_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            text_input, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        result = self.tokenizer.decode(
            generated[0], skip_special_tokens=True
        ).strip()

        logger.debug("Modified description: %s", result[:120])
        return result


# ---- API-based modifier (OpenAI) ------------------------------------------

class APIModifier(BaseModifier):
    """Modifier that uses the OpenAI chat completions API.

    Parameters
    ----------
    model_name : str
        OpenAI model identifier (e.g. ``"gpt-4o"``).
    api_key : str, optional
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    max_new_tokens : int
        Maximum tokens for the generated description.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        max_new_tokens: int = 256,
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

    def modify(self, description: str, modification: str) -> str:
        prompt = MODIFIER_PROMPT.format(
            description=description,
            modification=modification,
        )

        messages = [
            {"role": "user", "content": prompt},
        ]

        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_new_tokens,
                )
                result = (response.choices[0].message.content or "").strip()
                logger.debug("Modified description: %s", result[:120])
                return result
            except Exception as exc:
                logger.warning(
                    "OpenAI API error (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for API modifier.")
                    return ""
                time.sleep(backoff)
                backoff *= 2

        return ""  # unreachable


# ---- Gemini API modifier ---------------------------------------------------

class GeminiModifier(BaseModifier):
    """Modifier that uses the Google Gemini API.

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
        logger.info("Gemini modifier ready (%s)", model_name)

    def modify(self, description: str, modification: str) -> str:
        prompt = MODIFIER_PROMPT.format(
            description=description, modification=modification,
        )

        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.model.generate_content(prompt)
                result = (response.text or "").strip()
                logger.debug("Modified description: %s", result[:120])
                return result
            except Exception as exc:
                logger.warning(
                    "Gemini API error (attempt %d/%d): %s",
                    attempt, self.max_retries, exc,
                )
                if attempt == self.max_retries:
                    logger.error("All retries exhausted for Gemini modifier.")
                    return ""
                time.sleep(backoff)
                backoff *= 2

        return ""
