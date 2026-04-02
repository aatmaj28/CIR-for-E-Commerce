"""
Embedding fusion strategies for Composed Image Retrieval (Approach 1).

Given an image embedding and a text embedding (both from CLIP / SigLIP), this
module combines them into a single query embedding using one of several
strategies:

- **WEIGHTED_AVG**: ``alpha * image + (1 - alpha) * text``
- **ARITHMETIC**: ``image + text``
- **ELEMENT_WISE_PRODUCT**: ``image * text`` (Hadamard product)
- **CONCAT_PCA**: ``PCA(concat(image, text))`` reduced back to the original
  dimensionality

All outputs are L2-normalized so that downstream FAISS inner-product search
gives cosine similarity.
"""

from __future__ import annotations

import logging
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class FusionStrategy(Enum):
    """Supported fusion methods for combining image and text embeddings."""

    WEIGHTED_AVG = "weighted_avg"
    ARITHMETIC = "arithmetic"
    ELEMENT_WISE_PRODUCT = "element_wise_product"
    CONCAT_PCA = "concat_pca"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis (handles batched input)."""
    if x.ndim == 1:
        norm = np.linalg.norm(x)
        return x / max(norm, 1e-12)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


class EmbeddingFuser:
    """Fuses image and text embeddings into a single composed query vector.

    Parameters
    ----------
    strategy : FusionStrategy
        Which fusion method to use.
    alpha : float
        Blending weight for :pyattr:`FusionStrategy.WEIGHTED_AVG`.  Higher
        values give more weight to the image embedding.  Ignored by other
        strategies.
    embedding_dim : int | None
        Required only for :pyattr:`FusionStrategy.CONCAT_PCA` so the PCA
        component knows the target dimensionality.
    """

    def __init__(
        self,
        strategy: FusionStrategy,
        alpha: float = 0.5,
        embedding_dim: int | None = None,
    ) -> None:
        self.strategy = strategy
        self.alpha = alpha
        self.embedding_dim = embedding_dim

        # PCA model, lazily fitted via `fit_pca`.
        self._pca = None

        if strategy == FusionStrategy.CONCAT_PCA and embedding_dim is None:
            raise ValueError(
                "embedding_dim must be provided when using CONCAT_PCA strategy"
            )

        logger.info(
            "EmbeddingFuser created  strategy=%s  alpha=%.2f  dim=%s",
            strategy.value,
            alpha,
            embedding_dim,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fuse(
        self, image_emb: np.ndarray, text_emb: np.ndarray
    ) -> np.ndarray:
        """Fuse a single pair of embeddings.

        Parameters
        ----------
        image_emb : np.ndarray
            1-D array of shape ``(d,)``.
        text_emb : np.ndarray
            1-D array of shape ``(d,)``.

        Returns
        -------
        np.ndarray
            L2-normalized fused embedding of the same shape.
        """
        image_emb = np.asarray(image_emb, dtype=np.float32).ravel()
        text_emb = np.asarray(text_emb, dtype=np.float32).ravel()

        if self.strategy == FusionStrategy.WEIGHTED_AVG:
            fused = self.alpha * image_emb + (1 - self.alpha) * text_emb

        elif self.strategy == FusionStrategy.ARITHMETIC:
            fused = image_emb + text_emb

        elif self.strategy == FusionStrategy.ELEMENT_WISE_PRODUCT:
            fused = image_emb * text_emb

        elif self.strategy == FusionStrategy.CONCAT_PCA:
            fused = self._apply_pca(
                np.concatenate([image_emb, text_emb])[np.newaxis]
            ).ravel()

        else:
            raise ValueError(f"Unknown fusion strategy: {self.strategy}")

        return _l2_normalize(fused)

    def batch_fuse(
        self, image_embs: np.ndarray, text_embs: np.ndarray
    ) -> np.ndarray:
        """Fuse batches of image and text embeddings.

        Parameters
        ----------
        image_embs : np.ndarray
            Array of shape ``(n, d)``.
        text_embs : np.ndarray
            Array of shape ``(n, d)``.

        Returns
        -------
        np.ndarray
            L2-normalized fused embeddings of shape ``(n, d)`` (or
            ``(n, embedding_dim)`` for CONCAT_PCA).
        """
        image_embs = np.asarray(image_embs, dtype=np.float32)
        text_embs = np.asarray(text_embs, dtype=np.float32)

        if image_embs.shape != text_embs.shape:
            raise ValueError(
                f"Shape mismatch: image_embs {image_embs.shape} vs "
                f"text_embs {text_embs.shape}"
            )

        if self.strategy == FusionStrategy.WEIGHTED_AVG:
            fused = self.alpha * image_embs + (1 - self.alpha) * text_embs

        elif self.strategy == FusionStrategy.ARITHMETIC:
            fused = image_embs + text_embs

        elif self.strategy == FusionStrategy.ELEMENT_WISE_PRODUCT:
            fused = image_embs * text_embs

        elif self.strategy == FusionStrategy.CONCAT_PCA:
            concatenated = np.concatenate([image_embs, text_embs], axis=1)
            fused = self._apply_pca(concatenated)

        else:
            raise ValueError(f"Unknown fusion strategy: {self.strategy}")

        return _l2_normalize(fused)

    # ------------------------------------------------------------------
    # PCA helpers (only relevant for CONCAT_PCA)
    # ------------------------------------------------------------------

    def fit_pca(
        self, image_embs: np.ndarray, text_embs: np.ndarray
    ) -> None:
        """Fit the PCA projection on a set of training embeddings.

        This **must** be called before :pymeth:`fuse` or :pymeth:`batch_fuse`
        when using the :pyattr:`FusionStrategy.CONCAT_PCA` strategy.

        Parameters
        ----------
        image_embs : np.ndarray
            Training image embeddings, shape ``(n, d)``.
        text_embs : np.ndarray
            Training text embeddings, shape ``(n, d)``.
        """
        if self.strategy != FusionStrategy.CONCAT_PCA:
            logger.warning(
                "fit_pca called but strategy is %s; nothing to do.",
                self.strategy.value,
            )
            return

        from sklearn.decomposition import PCA

        concatenated = np.concatenate(
            [
                np.asarray(image_embs, dtype=np.float32),
                np.asarray(text_embs, dtype=np.float32),
            ],
            axis=1,
        )

        n_components = self.embedding_dim
        logger.info(
            "Fitting PCA  n_samples=%d  input_dim=%d  n_components=%d",
            concatenated.shape[0],
            concatenated.shape[1],
            n_components,
        )

        self._pca = PCA(n_components=n_components)
        self._pca.fit(concatenated)

        explained = self._pca.explained_variance_ratio_.sum()
        logger.info(
            "PCA fitted  explained_variance=%.4f", explained
        )

    def _apply_pca(self, concatenated: np.ndarray) -> np.ndarray:
        """Project concatenated embeddings through the fitted PCA."""
        if self._pca is None:
            raise RuntimeError(
                "PCA has not been fitted yet. Call fit_pca() with training "
                "data before using the CONCAT_PCA fusion strategy."
            )
        return self._pca.transform(concatenated).astype(np.float32)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"EmbeddingFuser(strategy={self.strategy.value!r}, "
            f"alpha={self.alpha}, dim={self.embedding_dim})"
        )
