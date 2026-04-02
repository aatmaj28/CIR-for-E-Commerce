"""
Textual Inversion pipeline for Composed Image Retrieval (Approach 3).

Inspired by the CIReVL paper, this pipeline converts a composed image
retrieval query into a pure text retrieval problem:

1. A **VLM captioner** generates a detailed caption for the reference image.
2. An **LLM modifier** merges the caption with the user's modification text to
   produce a target description that incorporates the desired changes.
3. The target description is encoded with **CLIP / SigLIP** and used for
   nearest-neighbour search in the FAISS index of candidate image embeddings.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.retrieval.faiss_index import FaissIndex

logger = logging.getLogger(__name__)


class TextualInversionPipeline:
    """End-to-end caption-modify-retrieve pipeline.

    Parameters
    ----------
    captioner : object
        A VLM captioner (from ``src.models.vlm_captioner``) with a
        ``caption(image: PIL.Image) -> str`` method.
    modifier : object
        An LLM modifier (from ``src.models.llm_modifier``) with a
        ``modify(caption: str, mod_text: str) -> str`` method.
    clip_encoder : object
        A CLIP / SigLIP encoder (from ``src.models.clip_encoder``) with an
        ``encode_text(text: str | list[str]) -> np.ndarray`` method.
    faiss_index : FaissIndex
        Pre-built FAISS index of candidate image embeddings.
    """

    def __init__(
        self,
        captioner: Any,
        modifier: Any,
        clip_encoder: Any,
        faiss_index: FaissIndex,
    ) -> None:
        self.captioner = captioner
        self.modifier = modifier
        self.clip_encoder = clip_encoder
        self.faiss_index = faiss_index

        logger.info(
            "TextualInversionPipeline created  captioner=%s  modifier=%s  "
            "encoder=%s  index_size=%d",
            type(captioner).__name__,
            type(modifier).__name__,
            type(clip_encoder).__name__,
            len(faiss_index),
        )

    # ------------------------------------------------------------------
    # Single query
    # ------------------------------------------------------------------

    def retrieve(
        self,
        ref_image: Image.Image,
        mod_text: str,
        top_k: int = 10,
    ) -> tuple[list[tuple[str, float]], dict[str, str]]:
        """Run the full textual-inversion pipeline for one query.

        Parameters
        ----------
        ref_image : PIL.Image.Image
            The reference (source) image.
        mod_text : str
            The user's modification instruction.
        top_k : int
            Number of results to return.

        Returns
        -------
        results : list[tuple[str, float]]
            ``(image_id, score)`` pairs sorted descending.
        intermediates : dict[str, str]
            Dictionary with keys ``"original_caption"`` and
            ``"modified_caption"`` for downstream analysis / debugging.
        """
        intermediates: dict[str, str] = {}

        # Step 1: caption the reference image.
        t0 = time.perf_counter()
        try:
            original_caption = self.captioner.caption(ref_image)
        except Exception:
            logger.exception("Captioning failed; using empty caption.")
            original_caption = ""
        t_caption = time.perf_counter() - t0
        intermediates["original_caption"] = original_caption

        # Step 2: modify the caption with the user's instruction.
        t1 = time.perf_counter()
        try:
            modified_caption = self.modifier.modify(original_caption, mod_text)
        except Exception:
            logger.exception(
                "Caption modification failed; falling back to concatenation."
            )
            modified_caption = f"{original_caption} {mod_text}"
        t_modify = time.perf_counter() - t1
        intermediates["modified_caption"] = modified_caption

        # Step 3: encode the modified caption with CLIP.
        t2 = time.perf_counter()
        text_embedding = self.clip_encoder.encode_text(modified_caption)
        # Ensure shape is (d,) for single-query search.
        text_embedding = np.asarray(text_embedding, dtype=np.float32).ravel()
        t_encode = time.perf_counter() - t2

        # Step 4: FAISS search.
        t3 = time.perf_counter()
        results = self.faiss_index.search(text_embedding, top_k=top_k)
        t_search = time.perf_counter() - t3

        logger.info(
            "Textual-inversion retrieve  caption=%.3fs  modify=%.3fs  "
            "encode=%.3fs  search=%.3fs  results=%d",
            t_caption,
            t_modify,
            t_encode,
            t_search,
            len(results),
        )

        return results, intermediates

    # ------------------------------------------------------------------
    # Batch query
    # ------------------------------------------------------------------

    def retrieve_batch(
        self,
        ref_images: list[Image.Image],
        mod_texts: list[str],
        top_k: int = 10,
    ) -> list[tuple[list[tuple[str, float]], dict[str, str]]]:
        """Run the textual-inversion pipeline for a batch of queries.

        Captions are cached so that the same reference image (identified by
        Python object identity) is only captioned once -- common when the same
        source image appears with different modification texts.

        Parameters
        ----------
        ref_images : list[PIL.Image.Image]
            Reference images (length *n*).
        mod_texts : list[str]
            Modification instructions (length *n*).
        top_k : int
            Number of results per query.

        Returns
        -------
        list[tuple[list[tuple[str, float]], dict[str, str]]]
            One ``(results, intermediates)`` pair per query.
        """
        n = len(ref_images)
        if n != len(mod_texts):
            raise ValueError(
                f"Number of images ({n}) and modification texts "
                f"({len(mod_texts)}) must match."
            )

        # --- Stage 1: caption all unique reference images ---
        caption_cache: dict[int, str] = {}  # id(image) -> caption
        unique_images = {id(img): img for img in ref_images}

        logger.info(
            "Captioning %d unique reference images (out of %d queries)...",
            len(unique_images),
            n,
        )
        for img_id, img in tqdm(
            unique_images.items(), desc="Captioning", unit="img"
        ):
            try:
                caption_cache[img_id] = self.captioner.caption(img)
            except Exception:
                logger.exception(
                    "Captioning failed for image id=%d; using empty caption.",
                    img_id,
                )
                caption_cache[img_id] = ""

        # --- Stage 2: modify captions ---
        modified_captions: list[str] = []
        original_captions: list[str] = []

        for img, mod_text in tqdm(
            zip(ref_images, mod_texts),
            total=n,
            desc="Modifying captions",
            unit="query",
        ):
            original = caption_cache[id(img)]
            original_captions.append(original)
            try:
                modified = self.modifier.modify(original, mod_text)
            except Exception:
                logger.exception(
                    "Caption modification failed; falling back to concatenation."
                )
                modified = f"{original} {mod_text}"
            modified_captions.append(modified)

        # --- Stage 3: batch-encode modified captions ---
        logger.info("Encoding %d modified captions with CLIP...", n)
        t_enc_start = time.perf_counter()
        text_embeddings = self.clip_encoder.encode_text(modified_captions)
        text_embeddings = np.asarray(text_embeddings, dtype=np.float32)
        if text_embeddings.ndim == 1:
            # Single caption edge case.
            text_embeddings = text_embeddings.reshape(1, -1)
        t_enc = time.perf_counter() - t_enc_start
        logger.info("CLIP encoding done in %.2fs", t_enc)

        # --- Stage 4: batch FAISS search ---
        t_search_start = time.perf_counter()
        all_search_results = self.faiss_index.batch_search(
            text_embeddings, top_k=top_k
        )
        t_search = time.perf_counter() - t_search_start
        logger.info("FAISS batch search done in %.2fs", t_search)

        # --- Assemble outputs ---
        outputs: list[tuple[list[tuple[str, float]], dict[str, str]]] = []
        for i in range(n):
            intermediates = {
                "original_caption": original_captions[i],
                "modified_caption": modified_captions[i],
            }
            outputs.append((all_search_results[i], intermediates))

        return outputs

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"TextualInversionPipeline("
            f"captioner={type(self.captioner).__name__}, "
            f"modifier={type(self.modifier).__name__}, "
            f"encoder={type(self.clip_encoder).__name__}, "
            f"index_size={len(self.faiss_index)})"
        )
