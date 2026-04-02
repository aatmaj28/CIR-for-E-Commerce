"""
VLM-based reranking pipeline for Composed Image Retrieval (Approach 2).

The pipeline works in two stages:
1. **Initial retrieval** -- fuse image + text embeddings (Approach 1) and
   search the FAISS index to get a broad set of candidates.
2. **Reranking** -- a Vision-Language Model scores each candidate against the
   (reference image, modification text) pair, and candidates are re-sorted by
   the VLM score.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.retrieval.faiss_index import FaissIndex
from src.retrieval.fusion import EmbeddingFuser

logger = logging.getLogger(__name__)


class RerankerPipeline:
    """Two-stage retrieve-then-rerank pipeline.

    Parameters
    ----------
    initial_retriever : object | None
        Optional convenience object with a ``retrieve(query_emb, top_k)``
        method.  When *None*, the caller must pass a fuser + index to
        :pymeth:`retrieve` directly.
    reranker_model : object
        A VLM reranker (from ``src.models.vlm_reranker``) that exposes a
        ``score(ref_image, mod_text, candidate_image) -> float`` method.
    initial_top_k : int
        How many candidates to pull from the FAISS index before reranking.
    """

    def __init__(
        self,
        initial_retriever: Any | None,
        reranker_model: Any,
        initial_top_k: int = 50,
    ) -> None:
        self.initial_retriever = initial_retriever
        self.reranker_model = reranker_model
        self.initial_top_k = initial_top_k

        logger.info(
            "RerankerPipeline created  initial_top_k=%d  reranker=%s",
            initial_top_k,
            type(reranker_model).__name__,
        )

    # ------------------------------------------------------------------
    # Single query
    # ------------------------------------------------------------------

    def retrieve(
        self,
        ref_image: Image.Image,
        mod_text: str,
        image_emb: np.ndarray,
        text_emb: np.ndarray,
        fuser: EmbeddingFuser,
        index: FaissIndex,
        image_store: dict[str, Any],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Run the full retrieve-then-rerank pipeline for one query.

        Parameters
        ----------
        ref_image : PIL.Image.Image
            The reference (source) image.
        mod_text : str
            The user's modification instruction.
        image_emb : np.ndarray
            CLIP/SigLIP embedding of the reference image, shape ``(d,)``.
        text_emb : np.ndarray
            CLIP/SigLIP embedding of the modification text, shape ``(d,)``.
        fuser : EmbeddingFuser
            Embedding fusion strategy to combine *image_emb* and *text_emb*.
        index : FaissIndex
            The FAISS index holding the candidate gallery embeddings.
        image_store : dict[str, Any]
            Mapping from ``image_id`` to either a ``PIL.Image.Image`` or a
            file-system path (str / Path) that can be opened with ``Image.open``.
        top_k : int
            Number of results to return after reranking.

        Returns
        -------
        list[tuple[str, float]]
            Reranked ``(image_id, vlm_score)`` pairs sorted descending.
        """
        # --- Stage 1: initial retrieval via embedding fusion + FAISS ---
        t0 = time.perf_counter()
        fused_emb = fuser.fuse(image_emb, text_emb)
        candidates = index.search(fused_emb, top_k=self.initial_top_k)
        t_retrieval = time.perf_counter() - t0

        if not candidates:
            logger.warning("Initial retrieval returned no candidates.")
            return []

        logger.debug(
            "Stage 1 retrieved %d candidates in %.3fs",
            len(candidates),
            t_retrieval,
        )

        # --- Stage 2: VLM reranking ---
        t1 = time.perf_counter()
        scored: list[tuple[str, float]] = []

        for cand_id, _faiss_score in candidates:
            candidate_image = self._load_image(cand_id, image_store)
            if candidate_image is None:
                logger.warning(
                    "Could not load image for candidate %s; skipping.", cand_id
                )
                continue

            try:
                vlm_score = self.reranker_model.score(
                    ref_image, mod_text, candidate_image
                )
                scored.append((cand_id, float(vlm_score)))
            except Exception:
                logger.exception(
                    "VLM scoring failed for candidate %s; assigning score 0.",
                    cand_id,
                )
                scored.append((cand_id, 0.0))

        t_rerank = time.perf_counter() - t1

        # Sort descending by VLM score and trim.
        scored.sort(key=lambda x: x[1], reverse=True)
        results = scored[:top_k]

        logger.info(
            "Retrieve-rerank complete  "
            "initial=%.3fs (%d cands)  rerank=%.3fs (%d scored)  "
            "returned=%d",
            t_retrieval,
            len(candidates),
            t_rerank,
            len(scored),
            len(results),
        )

        return results

    # ------------------------------------------------------------------
    # Batch query
    # ------------------------------------------------------------------

    def retrieve_batch(
        self,
        ref_images: list[Image.Image],
        mod_texts: list[str],
        image_embs: np.ndarray,
        text_embs: np.ndarray,
        fuser: EmbeddingFuser,
        index: FaissIndex,
        image_store: dict[str, Any],
        top_k: int = 10,
    ) -> list[list[tuple[str, float]]]:
        """Run retrieve-then-rerank for a batch of queries.

        Parameters mirror :pymeth:`retrieve`; embedding arrays have shape
        ``(n, d)`` and list inputs have length *n*.

        Returns
        -------
        list[list[tuple[str, float]]]
            One reranked result list per query.
        """
        n = len(ref_images)
        if not (n == len(mod_texts) == image_embs.shape[0] == text_embs.shape[0]):
            raise ValueError(
                "All batch inputs must have the same length / leading dimension."
            )

        total_retrieval_time = 0.0
        total_rerank_time = 0.0
        all_results: list[list[tuple[str, float]]] = []

        for i in tqdm(range(n), desc="Reranker pipeline", unit="query"):
            t0 = time.perf_counter()
            fused_emb = fuser.fuse(image_embs[i], text_embs[i])
            candidates = index.search(fused_emb, top_k=self.initial_top_k)
            t_retrieval = time.perf_counter() - t0
            total_retrieval_time += t_retrieval

            t1 = time.perf_counter()
            scored: list[tuple[str, float]] = []

            for cand_id, _faiss_score in candidates:
                candidate_image = self._load_image(cand_id, image_store)
                if candidate_image is None:
                    continue
                try:
                    vlm_score = self.reranker_model.score(
                        ref_images[i], mod_texts[i], candidate_image
                    )
                    scored.append((cand_id, float(vlm_score)))
                except Exception:
                    logger.exception(
                        "VLM scoring failed for candidate %s.", cand_id
                    )
                    scored.append((cand_id, 0.0))

            t_rerank = time.perf_counter() - t1
            total_rerank_time += t_rerank

            scored.sort(key=lambda x: x[1], reverse=True)
            all_results.append(scored[:top_k])

        logger.info(
            "Batch reranking complete  n=%d  "
            "total_retrieval=%.2fs  total_rerank=%.2fs  "
            "avg_retrieval=%.3fs  avg_rerank=%.3fs",
            n,
            total_retrieval_time,
            total_rerank_time,
            total_retrieval_time / max(n, 1),
            total_rerank_time / max(n, 1),
        )

        return all_results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_image(
        image_id: str, image_store: dict[str, Any]
    ) -> Image.Image | None:
        """Resolve an image ID to a PIL Image.

        *image_store* values can be:
        - ``PIL.Image.Image`` instances (returned as-is)
        - ``str`` or ``pathlib.Path`` file paths (opened with ``Image.open``)
        """
        entry = image_store.get(image_id)
        if entry is None:
            return None

        if isinstance(entry, Image.Image):
            return entry

        # Treat as a file path.
        try:
            return Image.open(str(entry)).convert("RGB")
        except Exception:
            logger.exception("Failed to open image at %s", entry)
            return None

    def __repr__(self) -> str:
        return (
            f"RerankerPipeline(initial_top_k={self.initial_top_k}, "
            f"reranker={type(self.reranker_model).__name__})"
        )
