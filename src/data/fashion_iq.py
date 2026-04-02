"""
Fashion-IQ dataset loader for Composed Image Retrieval.

The Fashion-IQ benchmark provides triplets of (reference image, modification
text, target image) across three clothing categories -- dress, shirt, and
toptee.  This module implements:

* **FashionIQDataset** -- a ``torch.utils.data.Dataset`` that yields composed
  retrieval triplets for training or evaluation.
* **FashionIQCatalog** -- a ``torch.utils.data.Dataset`` over *all* catalog
  images (union of every split/category) used to build the retrieval index.
* **classify_modification_type** -- lightweight keyword-based classifier that
  tags a modification caption with a semantic type (color, pattern, ...).
* **get_dataloader** -- thin convenience wrapper around ``DataLoader``.

Expected directory layout
-------------------------
::

    <data_dir>/
        annotations/
            cap.dress.train.json
            cap.dress.val.json
            cap.shirt.train.json
            ...
            split.dress.train.json
            split.dress.val.json
            ...
        images/
            B000A2AQQ2.jpg
            ...
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Generator, Sequence

from PIL import Image
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# The three canonical Fashion-IQ categories.
CATEGORIES: list[str] = ["dress", "shirt", "toptee"]


# =========================================================================== #
# Modification-type classification
# =========================================================================== #

# Keyword pools -- order matters: first match wins.
_MODIFICATION_KEYWORDS: dict[str, list[str]] = {
    "color": [
        "color", "colour", "red", "blue", "green", "yellow", "black", "white",
        "pink", "purple", "orange", "brown", "gray", "grey", "beige", "navy",
        "maroon", "tan", "cream", "gold", "silver", "teal", "magenta",
        "turquoise", "coral", "lavender", "burgundy", "olive", "pastel",
        "neon", "bright", "dark", "light", "darker", "lighter", "brighter",
        "multicolor", "multi-color", "colorful",
    ],
    "pattern": [
        "pattern", "print", "stripe", "striped", "stripes", "plaid", "polka",
        "dot", "dots", "floral", "flower", "check", "checked", "checkered",
        "solid", "graphic", "logo", "animal", "leopard", "camo", "camouflage",
        "abstract", "geometric", "paisley", "tie-dye", "tie dye", "herringbone",
    ],
    "style": [
        "style", "casual", "formal", "vintage", "modern", "sporty", "elegant",
        "bohemian", "boho", "preppy", "edgy", "classic", "trendy", "chic",
        "feminine", "masculine", "professional", "fancy", "simple", "plain",
        "dressy", "conservative", "glamorous",
    ],
    "shape": [
        "shape", "fit", "slim", "loose", "tight", "baggy", "fitted",
        "oversized", "relaxed", "flared", "a-line", "bodycon", "wrap",
        "straight", "tapered", "wide", "narrow", "form-fitting",
        "neckline", "v-neck", "crew", "scoop", "collar", "round neck",
        "off-shoulder", "halter", "strapless", "backless",
    ],
    "length": [
        "length", "long", "longer", "short", "shorter", "midi", "mini",
        "maxi", "knee", "ankle", "floor", "cropped", "crop", "full-length",
        "half", "three-quarter", "3/4",
    ],
    "material": [
        "material", "fabric", "cotton", "silk", "satin", "lace", "leather",
        "denim", "chiffon", "velvet", "wool", "knit", "knitted", "crochet",
        "linen", "polyester", "mesh", "sheer", "tulle", "sequin", "sequined",
        "suede", "jersey", "fleece", "tweed",
    ],
}

# Pre-compile a single regex per type for fast matching.
_MODIFICATION_PATTERNS: dict[str, re.Pattern[str]] = {
    mod_type: re.compile(
        r"\b(" + "|".join(re.escape(kw) for kw in keywords) + r")\b",
        re.IGNORECASE,
    )
    for mod_type, keywords in _MODIFICATION_KEYWORDS.items()
}


def classify_modification_type(caption: str) -> str:
    """Classify a modification caption into a semantic type via keyword matching.

    Scans *caption* against keyword lists for each type and returns the first
    match.  If no keywords match, ``"other"`` is returned.

    Parameters
    ----------
    caption:
        A natural-language modification caption, e.g.
        ``"is more blue and has shorter sleeves"``.

    Returns
    -------
    str
        One of ``"color"``, ``"pattern"``, ``"style"``, ``"shape"``,
        ``"length"``, ``"material"``, or ``"other"``.
    """
    for mod_type, pattern in _MODIFICATION_PATTERNS.items():
        if pattern.search(caption):
            return mod_type
    return "other"


# =========================================================================== #
# Annotation helpers
# =========================================================================== #

def _load_json(path: Path) -> Any:
    """Load a JSON file, raising ``FileNotFoundError`` with a clear message."""
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_categories(category: str) -> list[str]:
    """Return a list of category strings from a user-supplied value.

    Accepts ``"dress"``, ``"shirt"``, ``"toptee"``, or ``"all"`` (which
    expands to all three).
    """
    if category == "all":
        return list(CATEGORIES)
    if category not in CATEGORIES:
        raise ValueError(
            f"Unknown category '{category}'. Expected one of {CATEGORIES} or 'all'."
        )
    return [category]


def _load_image(path: Path) -> Image.Image | None:
    """Open an image, returning *None* (with a warning) on failure."""
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load image %s: %s", path, exc)
        return None


# =========================================================================== #
# FashionIQDataset
# =========================================================================== #

class FashionIQDataset(Dataset):
    """PyTorch Dataset for Fashion-IQ composed retrieval triplets.

    Each sample consists of a reference image, a target image, and a pair of
    human-written modification captions describing the difference.

    Parameters
    ----------
    data_dir:
        Root directory of the Fashion-IQ dataset (must contain
        ``annotations/`` and ``images/`` subdirectories).
    category:
        One of ``"dress"``, ``"shirt"``, ``"toptee"``, or ``"all"`` to load
        all three categories combined.
    split:
        ``"train"`` or ``"val"``.
    transform:
        Optional image transform applied to both reference and target images.
    """

    def __init__(
        self,
        data_dir: str | Path,
        category: str = "all",
        split: str = "val",
        transform: Callable | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.categories = _resolve_categories(category)
        self.split = split
        self.transform = transform

        self._annotation_dir = self.data_dir / "annotations"
        self._image_dir = self.data_dir / "images"

        # Collect triplet annotations from all requested categories.
        self._triplets: list[dict[str, Any]] = []
        # Collect all image IDs referenced in the split files.
        self._all_image_ids: set[str] = set()

        for cat in self.categories:
            self._load_category(cat)

        logger.info(
            "FashionIQDataset: loaded %d triplets, %d unique image IDs "
            "(categories=%s, split=%s)",
            len(self._triplets),
            len(self._all_image_ids),
            self.categories,
            self.split,
        )

    # ---- internal loading ------------------------------------------------- #

    def _load_category(self, category: str) -> None:
        """Load annotations and image-ID lists for a single category."""
        # --- caption / triplet annotations --------------------------------- #
        cap_path = self._annotation_dir / f"cap.{category}.{self.split}.json"
        try:
            cap_data: list[dict[str, Any]] = _load_json(cap_path)
        except FileNotFoundError:
            logger.warning("Skipping category '%s': %s", category, cap_path)
            return

        for entry in cap_data:
            self._triplets.append(
                {
                    "candidate": entry["candidate"],
                    "target": entry["target"],
                    "captions": entry["captions"],
                    "category": category,
                }
            )

        # --- split image-ID list ------------------------------------------ #
        split_path = self._annotation_dir / f"split.{category}.{self.split}.json"
        try:
            split_ids: list[str] = _load_json(split_path)
            self._all_image_ids.update(split_ids)
        except FileNotFoundError:
            logger.warning(
                "Split ID file not found (%s); falling back to IDs from "
                "caption annotations.",
                split_path,
            )
            # Fall back: collect IDs from the caption annotation entries.
            for entry in cap_data:
                self._all_image_ids.add(entry["candidate"])
                self._all_image_ids.add(entry["target"])

    # ---- Dataset interface ------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._triplets)

    def __getitem__(self, index: int) -> dict[str, Any] | None:
        triplet = self._triplets[index]

        ref_path = self._image_dir / f"{triplet['candidate']}.jpg"
        tgt_path = self._image_dir / f"{triplet['target']}.jpg"

        ref_image = _load_image(ref_path)
        tgt_image = _load_image(tgt_path)

        if ref_image is None or tgt_image is None:
            logger.warning(
                "Skipping index %d: missing image(s) (ref=%s, tgt=%s)",
                index,
                ref_path,
                tgt_path,
            )
            return None

        if self.transform is not None:
            ref_image = self.transform(ref_image)
            tgt_image = self.transform(tgt_image)

        captions: list[str] = triplet["captions"]
        mod_text = " ".join(captions)

        return {
            "ref_image": ref_image,
            "ref_image_id": triplet["candidate"],
            "target_image": tgt_image,
            "target_image_id": triplet["target"],
            "captions": captions,
            "mod_text": mod_text,
            "category": triplet["category"],
        }

    # ---- public helpers --------------------------------------------------- #

    def get_all_image_ids(self) -> list[str]:
        """Return all unique image IDs for the loaded split/categories.

        The IDs come from the ``split.<cat>.<split>.json`` files (or, when
        those are absent, from the caption annotation entries).
        """
        return sorted(self._all_image_ids)

    def get_all_images(
        self,
    ) -> Generator[tuple[str, Image.Image], None, None]:
        """Yield ``(image_id, PIL.Image)`` for every catalog image.

        Useful for building a FAISS retrieval index.  Images that cannot be
        loaded are silently skipped (a warning is logged).
        """
        for image_id in sorted(self._all_image_ids):
            path = self._image_dir / f"{image_id}.jpg"
            img = _load_image(path)
            if img is not None:
                yield image_id, img


# =========================================================================== #
# FashionIQCatalog
# =========================================================================== #

class FashionIQCatalog(Dataset):
    """Dataset over all Fashion-IQ catalog images for building an index.

    Collects every unique image ID across *all* splits and the requested
    categories so the retrieval index covers the full catalog.

    Parameters
    ----------
    data_dir:
        Root directory of the Fashion-IQ dataset.
    categories:
        List of categories to include, e.g. ``["dress", "shirt", "toptee"]``.
    transform:
        Optional image transform applied to each image.
    """

    SPLITS: list[str] = ["train", "val"]

    def __init__(
        self,
        data_dir: str | Path,
        categories: Sequence[str] | None = None,
        transform: Callable | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.categories = list(categories) if categories is not None else list(CATEGORIES)
        self.transform = transform

        self._annotation_dir = self.data_dir / "annotations"
        self._image_dir = self.data_dir / "images"

        self._image_ids: list[str] = self._collect_image_ids()

        logger.info(
            "FashionIQCatalog: %d unique images (categories=%s)",
            len(self._image_ids),
            self.categories,
        )

    def _collect_image_ids(self) -> list[str]:
        """Union all image IDs across splits and categories."""
        ids: set[str] = set()

        for cat in self.categories:
            for split in self.SPLITS:
                # Try the dedicated split file first.
                split_path = self._annotation_dir / f"split.{cat}.{split}.json"
                try:
                    split_ids: list[str] = _load_json(split_path)
                    ids.update(split_ids)
                    continue
                except FileNotFoundError:
                    pass

                # Fall back to caption annotation file.
                cap_path = self._annotation_dir / f"cap.{cat}.{split}.json"
                try:
                    cap_data: list[dict[str, Any]] = _load_json(cap_path)
                    for entry in cap_data:
                        ids.add(entry["candidate"])
                        ids.add(entry["target"])
                except FileNotFoundError:
                    logger.warning(
                        "No annotation files found for category=%s split=%s",
                        cat,
                        split,
                    )

        return sorted(ids)

    # ---- Dataset interface ------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._image_ids)

    def __getitem__(self, index: int) -> tuple[Any, str] | None:
        image_id = self._image_ids[index]
        path = self._image_dir / f"{image_id}.jpg"

        img = _load_image(path)
        if img is None:
            return None

        if self.transform is not None:
            img = self.transform(img)

        return img, image_id

    # ---- public helpers --------------------------------------------------- #

    @property
    def image_ids(self) -> list[str]:
        """Sorted list of all catalog image IDs."""
        return list(self._image_ids)


# =========================================================================== #
# DataLoader helper
# =========================================================================== #

def _collate_skip_none(batch: list[Any]) -> list[Any]:
    """Custom collate that filters out ``None`` entries.

    When an image file is missing, the corresponding ``__getitem__`` returns
    ``None``.  This collate function strips those entries so the batch only
    contains valid samples.  The downstream code must handle variable-size
    batches.
    """
    return [item for item in batch if item is not None]


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = False,
) -> DataLoader:
    """Create a ``DataLoader`` with sane defaults for this project.

    Parameters
    ----------
    dataset:
        A ``FashionIQDataset`` or ``FashionIQCatalog`` instance.
    batch_size:
        Mini-batch size.
    num_workers:
        Number of background data-loading workers.
    shuffle:
        Whether to shuffle every epoch (typically *True* for training,
        *False* for evaluation).

    Returns
    -------
    DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate_skip_none,
    )
