"""
FAISS index wrapper for efficient similarity search over image embeddings.

Supports inner-product search (equivalent to cosine similarity when embeddings
are L2-normalized) with save/load functionality and ID mapping.
"""

import json
import logging
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FaissIndex:
    """Wrapper around a FAISS index with image-ID bookkeeping.

    Parameters
    ----------
    embedding_dim : int
        Dimensionality of the embeddings to index.
    index_type : str
        FAISS index factory string.  Defaults to ``"IndexFlatIP"`` (brute-force
        inner product), which is equivalent to cosine similarity when all
        embeddings are L2-normalized before insertion.
    """

    def __init__(self, embedding_dim: int, index_type: str = "IndexFlatIP") -> None:
        self.embedding_dim = embedding_dim
        self.index_type = index_type

        if index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(embedding_dim)
        elif index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(embedding_dim)
        else:
            self.index = faiss.index_factory(embedding_dim, index_type)

        # Maps internal FAISS sequential ids -> external image ids.
        self.id_map: list[str] = []

        logger.info(
            "Created FAISS index  type=%s  dim=%d", index_type, embedding_dim
        )

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add(self, embeddings: np.ndarray, ids: list[str]) -> None:
        """Add embeddings with associated image IDs to the index.

        Parameters
        ----------
        embeddings : np.ndarray
            Array of shape ``(n, embedding_dim)`` with dtype ``float32``.
            Embeddings are L2-normalized in-place before adding so that inner
            product scores correspond to cosine similarity.
        ids : list[str]
            Parallel list of image identifiers (same length as *embeddings*).
        """
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings of shape (n, {self.embedding_dim}), "
                f"got {embeddings.shape}"
            )
        if len(ids) != embeddings.shape[0]:
            raise ValueError(
                f"Number of ids ({len(ids)}) does not match number of "
                f"embeddings ({embeddings.shape[0]})"
            )

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)
        self.id_map.extend(ids)

        logger.debug("Added %d embeddings (total: %d)", len(ids), len(self))

    def search(
        self, query_embedding: np.ndarray, top_k: int
    ) -> list[tuple[str, float]]:
        """Search the index with a single query vector.

        Parameters
        ----------
        query_embedding : np.ndarray
            1-D array of shape ``(embedding_dim,)`` or 2-D of shape
            ``(1, embedding_dim)``.
        top_k : int
            Number of nearest neighbours to retrieve.

        Returns
        -------
        list[tuple[str, float]]
            List of ``(image_id, score)`` tuples sorted by descending score.
        """
        if len(self) == 0:
            logger.warning("Search called on an empty index; returning [].")
            return []

        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )
        faiss.normalize_L2(query)

        # Clamp top_k to index size to avoid FAISS errors.
        effective_k = min(top_k, len(self))
        scores, indices = self.index.search(query, effective_k)

        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                # FAISS returns -1 for unfilled slots.
                continue
            results.append((self.id_map[int(idx)], float(score)))

        return results

    def batch_search(
        self, query_embeddings: np.ndarray, top_k: int
    ) -> list[list[tuple[str, float]]]:
        """Batch search the index with multiple query vectors.

        Parameters
        ----------
        query_embeddings : np.ndarray
            Array of shape ``(n, embedding_dim)``.
        top_k : int
            Number of nearest neighbours per query.

        Returns
        -------
        list[list[tuple[str, float]]]
            One result list per query.
        """
        if len(self) == 0:
            logger.warning("Batch search called on an empty index.")
            return [[] for _ in range(query_embeddings.shape[0])]

        queries = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        faiss.normalize_L2(queries)

        effective_k = min(top_k, len(self))
        scores, indices = self.index.search(queries, effective_k)

        all_results: list[list[tuple[str, float]]] = []
        for row_indices, row_scores in zip(indices, scores):
            row: list[tuple[str, float]] = []
            for idx, score in zip(row_indices, row_scores):
                if idx == -1:
                    continue
                row.append((self.id_map[int(idx)], float(score)))
            all_results.append(row)

        return all_results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the FAISS index and ID mapping to disk.

        Creates two files:
        - ``<path>.index`` -- the serialized FAISS index
        - ``<path>.ids.json`` -- the JSON-encoded ID mapping and metadata
        """
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        index_path = str(path_obj) + ".index"
        ids_path = str(path_obj) + ".ids.json"

        faiss.write_index(self.index, index_path)

        meta = {
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "id_map": self.id_map,
        }
        with open(ids_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh)

        logger.info(
            "Saved FAISS index (%d items) to %s", len(self), index_path
        )

    @classmethod
    def load(cls, path: str) -> "FaissIndex":
        """Load a previously saved FAISS index from disk.

        Parameters
        ----------
        path : str
            Base path (without extension).  The method expects
            ``<path>.index`` and ``<path>.ids.json``.

        Returns
        -------
        FaissIndex
            Fully populated index ready for search.
        """
        index_path = path + ".index"
        ids_path = path + ".ids.json"

        with open(ids_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

        instance = cls.__new__(cls)
        instance.embedding_dim = meta["embedding_dim"]
        instance.index_type = meta["index_type"]
        instance.id_map = meta["id_map"]
        instance.index = faiss.read_index(index_path)

        logger.info(
            "Loaded FAISS index (%d items) from %s", len(instance), index_path
        )
        return instance

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.index.ntotal

    def __repr__(self) -> str:
        return (
            f"FaissIndex(dim={self.embedding_dim}, type={self.index_type!r}, "
            f"n={len(self)})"
        )
