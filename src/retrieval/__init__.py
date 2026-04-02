"""Retrieval module for Composed Image Retrieval."""

from src.retrieval.faiss_index import FaissIndex
from src.retrieval.fusion import EmbeddingFuser, FusionStrategy
from src.retrieval.reranker import RerankerPipeline
from src.retrieval.textual_inv import TextualInversionPipeline

__all__ = [
    "FaissIndex",
    "EmbeddingFuser",
    "FusionStrategy",
    "RerankerPipeline",
    "TextualInversionPipeline",
]
