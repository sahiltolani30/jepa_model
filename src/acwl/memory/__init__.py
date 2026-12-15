"""Episodic memory primitives, spatial keys, surprise scoring, and retrieval for ACWL M3."""

from acwl.memory.episodic import (
    EpisodicMemoryRecord,
    EpisodicMemoryStore,
    outcome_similarity,
)
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.ops import accum_dtype, safe_masked_softmax
from acwl.memory.retriever import (
    MemoryQueryMetadata,
    MemoryRetriever,
    RetrievedMemoryBatch,
)
from acwl.memory.surprise import SurpriseScoreResult, SurpriseScorer

__all__ = [
    "EpisodicMemoryRecord",
    "EpisodicMemoryStore",
    "MemoryQueryMetadata",
    "MemoryRetriever",
    "RetrievedMemoryBatch",
    "SurpriseScoreResult",
    "SurpriseScorer",
    "accum_dtype",
    "compute_outcome_delta",
    "outcome_similarity",
    "project_spatial_key",
    "safe_masked_softmax",
]
