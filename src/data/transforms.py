"""
Image transforms for Composed Image Retrieval.

Provides transform pipelines for CLIP/SigLIP models (via open_clip) and
a lightweight display transform for visualization without normalization.
"""

from __future__ import annotations

import logging
from typing import Callable

import open_clip
from torchvision import transforms

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CLIP / SigLIP model transforms
# ---------------------------------------------------------------------------

def get_clip_transform(model_name: str, pretrained: str | None = None) -> Callable:
    """Return the preprocessing transform expected by an OpenCLIP model.

    This delegates to ``open_clip.create_model_and_transforms`` so that the
    returned transform exactly matches the resolution, normalization, and
    interpolation the model was trained with.

    Parameters
    ----------
    model_name:
        OpenCLIP architecture identifier, e.g. ``"ViT-H-14"`` or
        ``"ViT-SO400M-14-SigLIP-384"``.
    pretrained:
        Optional pretrained checkpoint tag, e.g. ``"laion2b_s32b_b79k"``.
        When *None* the default (or first available) checkpoint is used,
        which is sufficient to retrieve the correct transform.

    Returns
    -------
    Callable
        A ``torchvision.transforms.Compose`` pipeline that converts a PIL
        image to a normalised tensor ready for the model.
    """
    logger.info(
        "Loading CLIP transform for model=%s pretrained=%s", model_name, pretrained
    )
    _, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    return preprocess


# ---------------------------------------------------------------------------
# Display / visualization transform
# ---------------------------------------------------------------------------

def get_display_transform(image_size: int = 224) -> Callable:
    """Return a minimal transform for human-friendly visualization.

    The returned pipeline resizes the image and converts it to a tensor in
    [0, 1] range -- no normalization is applied so the image looks correct
    when rendered with ``matplotlib`` or ``torchvision.utils``.

    Parameters
    ----------
    image_size:
        Target spatial resolution (square crop).

    Returns
    -------
    Callable
        A ``torchvision.transforms.Compose`` pipeline.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
