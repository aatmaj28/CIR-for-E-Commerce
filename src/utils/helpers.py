"""
General-purpose utility functions for the Composed Image Retrieval project.

Provides helpers for reproducibility, device selection, image loading,
configuration, logging, timing, and file I/O.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Generator

import numpy as np
import PIL.Image
import torch
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, PyTorch (CPU + CUDA).

    Parameters
    ----------
    seed : int
        The seed value to use across all RNG backends.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Deterministic algorithms may hurt performance but improve
        # reproducibility.  Enable only when needed.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device() -> str:
    """Return ``"cuda"`` if a CUDA GPU is available, otherwise ``"cpu"``.

    Returns
    -------
    str
        Torch device string.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)
    return device


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def load_image(path: str) -> PIL.Image.Image:
    """Load an image from *path* and convert to RGB.

    Parameters
    ----------
    path : str
        Path to an image file (JPEG, PNG, etc.).

    Returns
    -------
    PIL.Image.Image
        The image in RGB mode.

    Raises
    ------
    FileNotFoundError
        If the image file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = PIL.Image.open(path).convert("RGB")
    return img


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    path : str
        Path to a ``.yaml`` or ``.yml`` file.

    Returns
    -------
    dict
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    logger.info("Loaded config from %s", path)
    return config


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger with a consistent format.

    Parameters
    ----------
    level : str
        Logging level name (``"DEBUG"``, ``"INFO"``, ``"WARNING"``, etc.).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("Logging configured at level %s", level.upper())


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

class _TimerResult:
    """Mutable container returned by :func:`timer_context` to hold elapsed ms."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0


@contextlib.contextmanager
def timer_context() -> Generator[_TimerResult, None, None]:
    """Context manager that measures wall-clock time in milliseconds.

    Usage::

        with timer_context() as t:
            do_expensive_work()
        print(f"Took {t.elapsed_ms:.1f} ms")

    Yields
    ------
    _TimerResult
        An object whose ``elapsed_ms`` attribute is populated when the
        context exits.
    """
    result = _TimerResult()
    start = time.perf_counter()
    try:
        yield result
    finally:
        result.elapsed_ms = (time.perf_counter() - start) * 1000.0


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> None:
    """Create directory (and parents) if it does not already exist.

    Parameters
    ----------
    path : str
        Directory path to ensure.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: Any, path: str) -> None:
    """Serialize *data* to a JSON file with 2-space indentation.

    Parent directories are created automatically.

    Parameters
    ----------
    data : Any
        A JSON-serializable object (dict, list, etc.).
    path : str
        Destination file path.
    """
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    logger.debug("Saved JSON to %s", path)


def load_json(path: str) -> Any:
    """Load and parse a JSON file.

    Parameters
    ----------
    path : str
        Path to a ``.json`` file.

    Returns
    -------
    Any
        The parsed JSON object.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    logger.debug("Loaded JSON from %s", path)
    return data
