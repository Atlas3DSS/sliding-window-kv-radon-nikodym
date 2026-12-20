# AGENT Contract: API, CLI, & Verification

## 1. Python API (`swkv_radon_nikodym`)

- `naive_exposure(length, pos)`: legacy `(length - pos)` denominator.
- `uniform_sliding_exposure(length, pos, window)`: exact `min(window, length - pos)` (or `length - pos` if `window is None`).
- `exp_decay_exposure(length, pos, window, tau)`: closed-form geometric integral `sum_{d=0}^{min(W,L-j)-1} exp(-d/tau)`.
- `score_kv_positions(attn_masses, window=None, tau=None)`: returns normalized importance scores across positions `0..L-1`, leaving full-attention layers bit-identical to naive `L - j` when `window is None` and `tau is None`.
- `verify_bundled_evidence(evidence_dir)`: checks 1:1 `PREREG -> results` SHA-256 linkage.

## 2. CLI Subcommands

Entry point: `python3 -B -m swkv_radon_nikodym.cli <command>`.

| Command | Behavior | Exit Code |
|---|---|---|
| `audit-evidence` | Verifies 2/2 bundled PREREG SHA-256 links and reports NLL table | `0` |
| `compare --length 1536 --window 512 --tau 32` | Compares naive, `min(W,L-j)`, and `exp_tau` exposure weights across token positions | `0` |

## 3. Verification Suite

```bash
sha256sum --strict -c SHA256SUMS.txt
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

- `certifies_zero_unknowns: false`.
