"""Offline unit tests for sliding-window-kv-radon-nikodym."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import pathlib
import unittest

from swkv_radon_nikodym import (
    exp_decay_exposure,
    naive_exposure,
    score_kv_positions,
    select_top_k_indices,
    uniform_sliding_exposure,
    verify_bundled_evidence,
)
from swkv_radon_nikodym.cli import main as cli_main

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestSlidingWindowKvRadonNikodym(unittest.TestCase):
    """Verify exact min(W,L-j), closed-form exponential decay, full-layer parity, and evidence pins."""

    def test_exact_uniform_and_exp_decay_limits(self) -> None:
        """Confirm exp_decay matches direct geometric sum and converges to min(W,L-j) as tau->inf."""
        length, window, pos, tau = 1536, 512, 100, 32.0
        self.assertEqual(naive_exposure(length, pos), 1436.0)
        self.assertEqual(uniform_sliding_exposure(length, pos, window), 512.0)
        direct_sum = sum(math.exp(-d / tau) for d in range(window))
        self.assertAlmostEqual(exp_decay_exposure(length, pos, window, tau), direct_sum, places=9)
        self.assertAlmostEqual(exp_decay_exposure(length, pos, window, 1e9), 512.0, places=3)
        self.assertEqual(exp_decay_exposure(length, pos, window, None), 512.0)

    def test_full_attention_layer_zero_perturbation(self) -> None:
        """Confirm full-attention layers (window=None, tau=None) keep exact 0.0 difference."""
        masses = [float(i + 1) for i in range(64)]
        scores = score_kv_positions(masses, window=None, tau=None)
        expected = [m / (64 - i) for i, m in enumerate(masses)]
        self.assertEqual(scores, expected)
        kept = select_top_k_indices(masses, keep_k=20, window=16, tau=32.0, protect_sinks=4, protect_recent=8)
        self.assertEqual(len(kept), 20)
        self.assertEqual(kept[:4], [0, 1, 2, 3])
        self.assertEqual(kept[-8:], list(range(56, 64)))

    def test_score_kv_positions_zero_ulp_parity(self) -> None:
        """Confirm hoisted score_kv_positions matches elementwise exp_decay_exposure at 0-ULP."""
        masses = [float((i * 17 + 3) % 97 + 1) / 100.0 for i in range(1536)]
        for window in (None, 512, 2048):
            for tau in (None, 32.0, 1e15, float("inf")):
                fast = score_kv_positions(masses, window=window, tau=tau)
                ref = [
                    float(m) / exp_decay_exposure(len(masses), i, window=window, tau=tau)
                    for i, m in enumerate(masses)
                ]
                self.assertEqual(fast, ref)

    def test_cli_and_bundled_evidence(self) -> None:
        """Confirm CLI runs cleanly and 2/2 bundled live-silicon PREREG SHA pins match."""
        report = verify_bundled_evidence(ROOT / "evidence")
        self.assertEqual(report["n_studies"], 2)
        self.assertFalse(report["certifies_zero_unknowns"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["compare", "--length", "1536", "--window", "512", "--tau", "32"]), 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["probes"][0]["naive_bias_factor"], 3.0)
        for p in sorted(ROOT.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/home/" + "orwel", txt)
            tree = ast.parse(txt, filename=str(p))
            self.assertIsNotNone(ast.get_docstring(tree), msg=str(p))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                    self.assertIsNotNone(ast.get_docstring(node), msg=f"{p}:{node.name}")


if __name__ == "__main__":
    unittest.main()
