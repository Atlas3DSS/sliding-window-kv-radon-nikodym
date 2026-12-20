# CENTAUR Protocol: Causal Sliding-Window Exposure & Decay Kernels

This mid-layer reference accompanies [README.md](README.md) and ties back to [Atlas3DSS/frm-tools](https://github.com/Atlas3DSS/frm-tools) and [Atlas3DSS/unlv-masters-thesis](https://github.com/Atlas3DSS/unlv-masters-thesis) (Track 02 & Track 07, subtype `FRM-Measure-KV-Eviction`).

## 1. Exact Radon-Nikodym Exposure Denominators

For a causal prefix of length `L` and a sliding-window layer with window size `W`, key token `j` (`0 <= j < L`) can only be queried by positions `t in [j, min(L - 1, j + W - 1)]`, giving exact causal opportunity count:

```text
M_j = min(W, L - j)
```

Under a uniform exposure prior, the unbiased exposure-normalized score is `D_j / min(W, L - j)`. Under an exponential recency-decay kernel with time constant `tau > 0`, the exact geometric-series exposure integral is:

```text
E_j(tau) = sum_{d=0}^{M_j - 1} exp(-d / tau) = (1 - exp(-M_j / tau)) / (1 - exp(-1 / tau))
```

As `tau -> infinity`, `E_j(tau) -> M_j = min(W, L - j)`. On full-attention layers (`window is None`), `M_j = L - j` identically (`0.000000` perturbation).

## 2. Bundled Pre-Registered Live-Silicon Vaults (`evidence/`)

| Study ID | Receipt | Key Measured Outcomes (`Gemma-4-E4B-it`, `W=512`, `25%` KV) |
|---|---|---|
| `PVFT-SLIDING-WINDOW-KV-MINW-FIX-01` | `att-5937c7d4` | `3/3 PASS`: cut reverse-recency skew `-72.37%` (`2.79x -> 1.50x`), cut NLL `-0.14471` nats (`10/12` docs), `0.000000` diff on all 7 full-attention layers. |
| `PVFT-SWKV-DECAY-A4-SIMPLEX-RANK-A5-01` | `att-12640f87` | Part A (`A4`): monotonic sharpening with finite `tau`: `tau=32` (`5.69835`) < `tau=64` (`5.71301`) < `tau=128` (`5.72473`) < `tau=512` (`5.72703`) < `uniform min(W,L-j)` (`5.74298`) < `naive L-j` (`5.86393`). |

## 3. Caveats

- Frozen pre-registration files are kept byte-identical to their pinned `prereg_sha256` hashes.
- `certifies_zero_unknowns: false`.
