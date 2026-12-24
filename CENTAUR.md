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

Hardware for both studies: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` VRAM), `torch.bfloat16`, `attn_implementation="eager"` (peak VRAM/host RAM not logged in original runs).

| Study ID | Receipt | Verdict | Wall Time | Key Measured Outcomes (`google/gemma-4-E4B-it`, `W=512`, `25%` KV, `N=12` FineWeb-Edu docs) |
|---|---|---|---:|---|
| `PVFT-SLIDING-WINDOW-KV-MINW-FIX-01` | `att-5937c7d4` | **`3/3 PASS`** (`SW1`, `SW2`, `SW3`) | `118.11 s` | Cut reverse-recency skew `-72.37%` (`2.79x -> 1.50x`); cut NLL **`-0.14471 ± 0.06450 SE`** nats (`SD=0.22342`, `median=-0.13209`, `IQR=0.21118`, range `-0.63831` to `+0.22994`, `10/12` docs); `0.000000` diff on all 7 full-attention layers. |
| `PVFT-SWKV-DECAY-A4-SIMPLEX-RANK-A5-01` | `att-12640f87` | **`0/3 PASS`** (`SA1 FLOP`, `SA2 FLOP`, `SA3 FLOP`) | `621.32 s` | **Part A (`SA1 FLOP`, `A4` — non-monotonic across `tau`):** `tau=32` (`5.69835`) < `tau=64` (`5.71301`) < `tau=128` (`5.72473`) < `tau=512` (`5.72703`) < `uniform min(W,L-j)` (`5.74298`) < **`tau=256` (`5.75190`, non-monotonic dip above uniform)** < `naive L-j` (`5.86393`). `SA1` scored `FLOP` because uniform `min(W,L-j)` trailed `tau=32` by `0.04463 > 0.02` nats. **Part B (`SA2 FLOP`, `A5`):** convex simplex routing broke at high rank `r >= 4` (`r=8` / `r=16` `0/12` beat base). **Part C (`SA3 FLOP`, `A9`):** `k=64` (`2.125 KB`) `Gemma-4-E4B <-> Qwen3.5-4B` INT4 teleport scored `9/12` (`Gemma->Qwen`) and `7/12` (`Qwen->Gemma`), failing the `>=9/12` bidirectional gate. |

## 3. Caveats & Provenance

- Frozen pre-registration files are kept byte-identical to their pinned `prereg_sha256` hashes. Specifically, `evidence/PREREG_SLIDING_WINDOW_KV_MINW_FIX_01.json:8` historically contains `"model_dir": "/mnt/storage/models/gemma-4-E4B-it"`, corresponding to canonical Hugging Face model ID `google/gemma-4-E4B-it`; future preregistrations must record canonical Hugging Face IDs and revision SHAs instead of private local mount paths.
- `certifies_zero_unknowns: false`.
