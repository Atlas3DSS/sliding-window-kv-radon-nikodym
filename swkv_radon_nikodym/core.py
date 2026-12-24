"""Pure-stdlib sliding-window Radon-Nikodym exposure denominators and KV eviction scoring."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence


def naive_exposure(length: int, pos: int) -> float:
    """Return unclipped causal exposure L - j (biased on sliding-window layers)."""
    if pos < 0 or pos >= length:
        raise ValueError(f"Position {pos} out of bounds for length {length}.")
    return float(length - pos)


def uniform_sliding_exposure(length: int, pos: int, window: Optional[int]) -> float:
    """Return exact uniform causal exposure min(W, L - j), or L - j on full layers."""
    rem = naive_exposure(length, pos)
    if window is None:
        return rem
    if window < 1:
        raise ValueError("window must be >= 1 or None.")
    return float(min(window, int(rem)))


def exp_decay_exposure(
    length: int,
    pos: int,
    window: Optional[int],
    tau: Optional[float],
) -> float:
    """Return exact geometric sum_{d=0}^{M_j - 1} exp(-d/tau) for M_j = min(W, L - j)."""
    m = uniform_sliding_exposure(length, pos, window)
    if tau is None or math.isinf(tau):
        return m
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive or None/inf.")
    r = math.exp(-1.0 / tau)
    if abs(1.0 - r) < 1e-12:
        return m
    return (1.0 - (r ** m)) / (1.0 - r)


def score_kv_positions(
    attn_masses: Sequence[float],
    window: Optional[int] = None,
    tau: Optional[float] = None,
) -> List[float]:
    """Compute Radon-Nikodym exposure-normalized KV importance scores for all positions."""
    length = len(attn_masses)
    if length == 0:
        return []
    if window is not None and window < 1:
        raise ValueError("window must be >= 1 or None.")
    if tau is None or math.isinf(tau):
        if window is None or window >= length:
            return [float(mass) / float(length - pos) for pos, mass in enumerate(attn_masses)]
        sat_end = length - window
        w_f = float(window)
        scores = [float(attn_masses[pos]) / w_f for pos in range(sat_end)]
        scores.extend(float(attn_masses[pos]) / float(length - pos) for pos in range(sat_end, length))
        return scores
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive or None/inf.")
    r = math.exp(-1.0 / tau)
    one_minus_r = 1.0 - r
    if abs(one_minus_r) < 1e-12:
        return score_kv_positions(attn_masses, window=window, tau=None)
    if window is None or window >= length:
        return [
            float(mass) / ((1.0 - (r ** float(length - pos))) / one_minus_r)
            for pos, mass in enumerate(attn_masses)
        ]
    sat_end = length - window
    denom_w = (1.0 - (r ** float(window))) / one_minus_r
    scores = [float(attn_masses[pos]) / denom_w for pos in range(sat_end)]
    scores.extend(
        float(attn_masses[pos]) / ((1.0 - (r ** float(length - pos))) / one_minus_r)
        for pos in range(sat_end, length)
    )
    return scores


def select_top_k_indices(
    attn_masses: Sequence[float],
    keep_k: int,
    window: Optional[int] = None,
    tau: Optional[float] = None,
    protect_sinks: int = 4,
    protect_recent: int = 32,
) -> List[int]:
    """Select sorted KV indices to retain under protected sink/recent + exposure-normalized middle."""
    length = len(attn_masses)
    if keep_k >= length:
        return list(range(length))
    if keep_k <= 0:
        return []
    sinks_end = min(protect_sinks, length)
    recent_start = max(0, length - protect_recent)
    pinned = set(range(sinks_end))
    pinned.update(range(recent_start, length))
    if len(pinned) >= keep_k:
        return sorted(pinned)[:keep_k]
    scores = score_kv_positions(attn_masses, window=window, tau=tau)
    need = keep_k - len(pinned)
    if sinks_end < recent_start:
        middle_iter = range(sinks_end, recent_start)
    else:
        middle_iter = [i for i in range(length) if i not in pinned]
    best_mid = heapq.nsmallest(need, middle_iter, key=lambda i: (-scores[i], i))
    return sorted(pinned.union(best_mid))


def verify_bundled_evidence(evidence_dir: pathlib.Path) -> Dict[str, Any]:
    """Verify 1:1 PREREG SHA-256 linkage and non-certifying caveats in evidence_dir."""
    preregs: Dict[str, str] = {}
    for p in sorted(evidence_dir.glob("PREREG_*.json")):
        preregs[hashlib.sha256(p.read_bytes()).hexdigest()] = p.name

    checked: List[Dict[str, Any]] = []
    for r in sorted(evidence_dir.glob("pvft_*_results.json")):
        data = json.loads(r.read_text(encoding="utf-8"))
        pin = data.get("prereg_sha256", "")
        if pin not in preregs:
            raise ValueError(f"{r.name}: prereg_sha256 {pin!r} does not match any bundled PREREG.")
        if data.get("certifies_zero_unknowns") is not False:
            raise ValueError(f"{r.name}: certifies_zero_unknowns must be strictly False.")
        checked.append(
            {
                "study_id": data.get("study_id"),
                "results_file": r.name,
                "prereg_file": preregs[pin],
                "prereg_sha256": pin,
                "verdicts": data.get("verdicts", {}),
            }
        )
    if len(checked) != len(preregs):
        raise ValueError("Bundled PREREG and results counts must match 1:1.")
    return {"certifies_zero_unknowns": False, "n_studies": len(checked), "studies": checked}
