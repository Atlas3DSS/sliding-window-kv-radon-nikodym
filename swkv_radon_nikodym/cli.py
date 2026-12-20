"""CLI entry point for sliding-window-kv-radon-nikodym."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import List, Optional

from .core import (
    exp_decay_exposure,
    naive_exposure,
    uniform_sliding_exposure,
    verify_bundled_evidence,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def main(argv: Optional[List[str]] = None) -> int:
    """Parse CLI arguments and dispatch subcommands."""
    parser = argparse.ArgumentParser(prog="swkv-rn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit-evidence", help="Verify bundled 1:1 PREREG SHA-256 links.")
    p_cmp = sub.add_parser("compare", help="Compare naive, min(W,L-j), and exp_tau exposures.")
    p_cmp.add_argument("--length", type=int, default=1536)
    p_cmp.add_argument("--window", type=int, default=512)
    p_cmp.add_argument("--tau", type=float, default=32.0)

    args = parser.parse_args(argv)
    if args.cmd == "audit-evidence":
        print(json.dumps(verify_bundled_evidence(REPO_ROOT / "evidence"), indent=2))
        return 0
    if args.cmd == "compare":
        probes = [0, args.length // 4, args.length // 2, args.length - args.window, args.length - 64, args.length - 1]
        rows = []
        for pos in sorted(set(p for p in probes if 0 <= p < args.length)):
            n_exp = naive_exposure(args.length, pos)
            u_exp = uniform_sliding_exposure(args.length, pos, args.window)
            t_exp = exp_decay_exposure(args.length, pos, args.window, args.tau)
            rows.append(
                {
                    "pos": pos,
                    "naive_L_minus_j": round(n_exp, 4),
                    "uniform_minW": round(u_exp, 4),
                    "exp_decay_tau": round(t_exp, 4),
                    "naive_bias_factor": round(n_exp / u_exp, 4),
                }
            )
        print(json.dumps({"certifies_zero_unknowns": False, "length": args.length, "window": args.window, "tau": args.tau, "probes": rows}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
