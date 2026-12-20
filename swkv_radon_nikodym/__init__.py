"""Exact causal min(W, L-j) and finite-tau exponential-decay Radon-Nikodym KV scoring."""

from .core import (
    exp_decay_exposure,
    naive_exposure,
    score_kv_positions,
    select_top_k_indices,
    uniform_sliding_exposure,
    verify_bundled_evidence,
)

__all__ = [
    "exp_decay_exposure",
    "naive_exposure",
    "score_kv_positions",
    "select_top_k_indices",
    "uniform_sliding_exposure",
    "verify_bundled_evidence",
]
