# =============================================================================
# CLIPEncoder -- Unified CLIP / SigLIP encoder wrapper
# =============================================================================
# Provides a single interface for encoding images and text via any model
# supported by the open_clip library (ViT-H-14, SigLIP, etc.).
# All embeddings are L2-normalized so cosine similarity == inner product.
# =============================================================================

from __future__ import annotations

import logging
import math
from typing import Optional

import open_clip
import PIL.Image
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class CLIPEncoder:
    """Wraps an open_clip model for image and text encoding.

    Parameters
    ----------
    model_name : str
        Architecture identifier recognised by ``open_clip.create_model_and_transforms``
        (e.g. ``"ViT-H-14"``, ``"ViT-SO400M-14-SigLIP-384"``).
    pretrained : str, optional
        Pretrained checkpoint tag (e.g. ``"laion2b_s32b_b79k"``).  When
        *None* the model is initialised with random weights.
    device : str
        Torch device string, typically ``"cuda"`` or ``"cpu"``.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model_name = model_name
        self.pretrained = pretrained

        logger.info(
            "Loading open_clip model %s (pretrained=%s) on %s",
            model_name,
            pretrained,
            device,
        )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        self.model.eval()

        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Cache the embedding dimensionality once so callers do not need to
        # probe the model internals.
        self._embedding_dim: int = self.model.visual.output_dim  # type: ignore[union-attr]
        logger.info("Embedding dim = %d", self._embedding_dim)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def get_embedding_dim(self) -> int:
        """Return the dimensionality of the output embeddings."""
        return self._embedding_dim

    def get_preprocess(self):
        """Return the image preprocessing transform expected by the model."""
        return self.preprocess

    # ------------------------------------------------------------------
    # Encoding methods
    # ------------------------------------------------------------------

    def encode_image(
        self,
        images: torch.Tensor,
        batch_size: int = 64,
    ) -> torch.Tensor:
        """Encode a batch of preprocessed image tensors.

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape ``(N, C, H, W)`` already passed through
            ``self.preprocess``.
        batch_size : int
            Maximum number of images to encode in a single forward pass
            to avoid GPU OOM.

        Returns
        -------
        torch.Tensor
            L2-normalised image embeddings of shape ``(N, D)``.
        """
        images = images.to(self.device)
        all_embeds: list[torch.Tensor] = []

        n_batches = math.ceil(images.size(0) / batch_size)
        for i in range(n_batches):
            batch = images[i * batch_size : (i + 1) * batch_size]
            with torch.no_grad(), self._autocast():
                embeds = self.model.encode_image(batch)
            embeds = F.normalize(embeds, dim=-1)
            all_embeds.append(embeds)

        return torch.cat(all_embeds, dim=0)

    def encode_text(
        self,
        texts: list[str],
        batch_size: int = 64,
    ) -> torch.Tensor:
        """Tokenize and encode a list of text strings.

        Parameters
        ----------
        texts : list[str]
            Raw text strings (e.g. modification captions).
        batch_size : int
            Maximum number of texts per forward pass.

        Returns
        -------
        torch.Tensor
            L2-normalised text embeddings of shape ``(N, D)``.
        """
        all_embeds: list[torch.Tensor] = []

        n_batches = math.ceil(len(texts) / batch_size)
        for i in range(n_batches):
            batch_texts = texts[i * batch_size : (i + 1) * batch_size]
            tokens = self.tokenizer(batch_texts).to(self.device)
            with torch.no_grad(), self._autocast():
                embeds = self.model.encode_text(tokens)
            embeds = F.normalize(embeds, dim=-1)
            all_embeds.append(embeds)

        return torch.cat(all_embeds, dim=0)

    def encode_image_from_pil(
        self,
        pil_images: list[PIL.Image.Image],
        batch_size: int = 64,
    ) -> torch.Tensor:
        """Apply the model's preprocessing to PIL images and encode them.

        Parameters
        ----------
        pil_images : list[PIL.Image.Image]
            Raw PIL images (any size/mode).
        batch_size : int
            Maximum number of images per forward pass.

        Returns
        -------
        torch.Tensor
            L2-normalised image embeddings of shape ``(N, D)``.
        """
        tensors = torch.stack([self.preprocess(img) for img in pil_images])
        return self.encode_image(tensors, batch_size=batch_size)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _autocast(self):
        """Return an autocast context manager when running on CUDA."""
        if self.device.type == "cuda":
            return torch.cuda.amp.autocast()
        # On CPU return a no-op context manager.
        return torch.inference_mode(mode=False)
