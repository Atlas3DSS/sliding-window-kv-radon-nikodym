# Sliding-Window KV Radon-Nikodym Scoring

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

> **Credit first ([ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)):** Built on classical Radon-Nikodym measure normalization and open sliding-window attention work. FRM spin-out (`FRM-Measure-KV-Eviction`, UNLV Tracks `02` & `07`) tied to [Atlas3DSS/frm-tools](https://github.com/Atlas3DSS/frm-tools), [Atlas3DSS/unlv-masters-thesis](https://github.com/Atlas3DSS/unlv-masters-thesis), [Atlas3DSS/quotient-manifold-bridges](https://github.com/Atlas3DSS/quotient-manifold-bridges), and [Atlas3DSS/frm-experiment-viewer](https://github.com/Atlas3DSS/frm-experiment-viewer).

## Plain-English Overview

A zero-dependency Python 3.10+ reference library and sealed live-silicon evidence package correcting KV-cache exposure bias on sliding-window attention layers:

- **Exact causal exposure (`att-5937c7d4`, `3/3 PASS`):** Dividing cumulative attention by naive `(L - j)` penalizes older tokens that can only ever be attended inside window `W`. Replacing `(L - j)` with `min(W, L - j)` on `Gemma-4-E4B-it` (`W=512`, `25%` KV) cut reverse-recency skew **`-72.37%`** (`2.79x -> 1.50x`), improved held-out NLL **`-0.14471` nats** (`10/12` docs), and kept **`0.000000`** diff on all 7 full-attention layers.
- **Finite-`tau` recency-decay kernel (`att-12640f87`, Blackwell):** Integrating exact exponential exposure `sum_{d=0}^{min(W,L-j)-1} exp(-d/tau)` at `tau=32` reached **`5.69835` NLL**, beating uniform `min(W, L-j)` (`5.74298`) by an extra **`-0.04463` nats** (`-0.16558` vs naive `5.86393`).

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
