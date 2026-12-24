# Sliding-Window KV Radon-Nikodym Scoring

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

> **Credit first ([ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)):** Built on classical Radon-Nikodym measure normalization and open sliding-window attention work. FRM spin-out (`FRM-Measure-KV-Eviction`, UNLV Tracks `02` & `07`) tied to [Atlas3DSS/frm-tools](https://github.com/Atlas3DSS/frm-tools), [Atlas3DSS/unlv-masters-thesis](https://github.com/Atlas3DSS/unlv-masters-thesis), [Atlas3DSS/quotient-manifold-bridges](https://github.com/Atlas3DSS/quotient-manifold-bridges), and [Atlas3DSS/frm-experiment-viewer](https://github.com/Atlas3DSS/frm-experiment-viewer).

## Plain-English Overview

A zero-dependency Python 3.10+ reference library and sealed live-silicon evidence package correcting KV-cache exposure bias on sliding-window attention layers:

- **Exact causal exposure (`att-5937c7d4`, `3/3 PASS`):** Dividing cumulative attention by naive `(L - j)` penalizes older tokens that can only ever be attended inside window `W`. Replacing `(L - j)` with `min(W, L - j)` on `google/gemma-4-E4B-it` (`W=512`, `25%` KV, `N=12` FineWeb-Edu docs) cut reverse-recency skew **`-72.37%`** (`2.79x -> 1.50x`), improved held-out NLL **`-0.14471 ± 0.06450 SE` nats** (`SD = 0.22342`, `median = -0.13209`, `IQR = 0.21118` (`[-0.21452, -0.00333]`), range `-0.63831` to `+0.22994`, `10/12` doc wins), and kept **`0.000000`** diff on all 7 full-attention layers.
- **Finite-`tau` recency-decay kernel (`att-12640f87`, `0/3 PASS` — `SA1/SA2/SA3 FLOP`):** Integrating exact exponential exposure `sum_{d=0}^{min(W,L-j)-1} exp(-d/tau)` at `tau=32` reached **`5.69835` NLL**, beating uniform `min(W, L-j)` (`5.74298`) by **`-0.04463` nats** (`-0.16558` vs naive `5.86393`), **non-monotonically** across the sweep (`tau=256` rose to `5.75190 > uniform 5.74298`; see full `0/3 PASS` FLOP breakdown in [CENTAUR.md](CENTAUR.md)).

## Hardware, Compute & Overhead (`C3`)

- **GPU & Precision:** `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` VRAM), `torch.bfloat16`, `attn_implementation="eager"` (`google/gemma-4-E4B-it` 42 layers: 35 sliding `W=512` + 7 full; `L_prefix=1536`, `L_tail=128`, `keep_budget=384` = `25%` KV; Part B/C of Study 2 also evaluates `Qwen/Qwen3.5-4B` in `torch.bfloat16`).
- **Wall Times & Memory:** Study 1 (`PVFT-SLIDING-WINDOW-KV-MINW-FIX-01`): **`118.11 s`**; Study 2 (`PVFT-SWKV-DECAY-A4-SIMPLEX-RANK-A5-01`, Parts A+B+C): **`621.32 s`**. Peak GPU VRAM and peak host RAM were not logged in the original runs.
- **KV-Cache Byte & Latency Overhead:** Exposure normalization stores only a 1D float64 denominator vector of length `L` (`12 KB` at `L=1536`, `0` extra bytes in the retained `384`-token KV cache). Computing cumulative attention masses requires eager attention weights during prefill; per-token decode latency overhead was not separately microbenchmarked in the bundled runs.
- **Frozen Prereg Path Provenance (`C5`):** `evidence/PREREG_SLIDING_WINDOW_KV_MINW_FIX_01.json:8` is kept byte-identical to its pinned `prereg_sha256` (`a093638bc3e4...`) and historically records `"model_dir": "/mnt/storage/models/gemma-4-E4B-it"`, which maps to canonical Hugging Face model ID `google/gemma-4-E4B-it`. Future preregistrations must record canonical Hugging Face model IDs + revision SHAs instead of private local mount paths.

## Target System & Reproduce

POSIX, Linux, macOS, or Windows with Python `3.10+`, CPU-only, stdlib-only.

```bash
sha256sum --strict -c SHA256SUMS.txt
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
python3 -B -m swkv_radon_nikodym.cli audit-evidence
python3 -B -m swkv_radon_nikodym.cli compare --length 1536 --window 512 --tau 32
```

## Technical Reference

- [CENTAUR.md](CENTAUR.md): Exact measure derivation, closed-form decay denominator, and bundled Blackwell receipts.
- [AGENT.md](AGENT.md): Python API, CLI options, and `evidence/` SHA pins.
- [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md), [LICENSE](LICENSE), [SHA256SUMS.txt](SHA256SUMS.txt).

## What We Cannot Say

Bundled live-silicon sweeps tested `Gemma-4-E4B-it` (`W=512`, `25%` KV retention, `L=1536+128` FineWeb-Edu); passing these tests cannot certify zero unknown confounds, cannot establish whether optimal `tau*` scales linearly with `W` across Mistral or Longformer architectures, and does not certify downstream reasoning accuracy.

- `certifies_zero_unknowns: false`
