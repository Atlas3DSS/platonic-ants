#!/usr/bin/env python3
"""Unit tests for platonic-ants (run under python3 -B -W error -m unittest)."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from platonic_ants import (
    VL_OPCODE_NAMES,
    AntColony,
    LoopAfterPopEphemeralCircuit,
    PlatonicAnt,
    PlatonicFleaOverlay,
    ShortConvNullspacePopper,
    char3_hash_embed,
)


class TestPlatonicAnts(unittest.TestCase):
    def test_ant_fp16_npz_zero_pickle_bitexact_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        ant = PlatonicAnt(
            ant_id="music_small_256",
            domain="audio_vae_refiner",
            w_in=(rng.standard_normal((128, 256)) * 0.05).astype(np.float16),
            w_out=(rng.standard_normal((256, 128)) * 0.05).astype(np.float16),
            b_in=np.zeros(256, dtype=np.float16),
            b_out=np.zeros(128, dtype=np.float16),
        )
        # Ant byte budget: ~132 KB (sits cleanly in the 50 KB - 2 MB Ant band!)
        self.assertGreaterEqual(ant.byte_footprint_fp16(), 50_000)
        self.assertLessEqual(ant.byte_footprint_fp16(), 2_000_000)

        x = rng.standard_normal((8, 128)).astype(np.float32)
        y1 = ant.forward_residual(x)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ant.npz"
            sha = ant.save_npz(p)
            self.assertEqual(len(sha), 64)
            ant2 = PlatonicAnt.load_npz(p)
        y2 = ant2.forward_residual(x)
        self.assertEqual(float(np.max(np.abs(y1 - y2))), 0.0)
        y_off = ant2.forward_residual(x, gate_scale=0.0)
        self.assertEqual(float(np.max(np.abs(y_off - x))), 0.0)
        self.assertEqual(y_off.dtype, x.dtype)

    def test_flea_rms_preserving_and_colony_composition(self) -> None:
        rng = np.random.default_rng(1337)
        X = rng.standard_normal((16, 128)).astype(np.float32)
        mu = X.mean(axis=0)
        _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
        flea = PlatonicFleaOverlay(flea_id="ng_top2", basis=vt[:2], mu=mu, polarity=-1, gain=1.0)
        self.assertLessEqual(flea.byte_footprint_fp16(), 10_240)

        ant = PlatonicAnt(
            ant_id="spec_0",
            domain="routing",
            w_in=(rng.standard_normal((128, 256)) * 0.02).astype(np.float16),
            w_out=(rng.standard_normal((256, 128)) * 0.02).astype(np.float16),
        )
        colony = AntColony()
        colony.register_ant(ant)
        colony.attach_flea(flea)
        y_ant = ant.forward_residual(X)
        y_col = colony.run(X, "spec_0")

        rms_before = np.sqrt(np.mean(y_ant * y_ant, axis=-1))
        rms_after = np.sqrt(np.mean(y_col * y_col, axis=-1))
        self.assertLess(float(np.max(np.abs(rms_before - rms_after) / rms_before)), 1e-6)

        # Flea evaporates cleanly while Ant persists!
        colony.clear_fleas()
        self.assertEqual(len(colony.fleas), 0)
        self.assertIn("spec_0", colony.ants)

    def test_shortconv_cause_vs_prevent_blend_zero_lag_bleed(self) -> None:
        rng = np.random.default_rng(7)
        reader = rng.standard_normal(192)
        taps = rng.standard_normal((3, 192))
        popper = ShortConvNullspacePopper(reader, taps)

        f_blend = popper.make_leaf_flea(mode="cause_blend", norm=1.0)
        resp_blend = popper.linear_tap_responses(f_blend)
        self.assertGreater(abs(float(resp_blend[1])) + abs(float(resp_blend[2])), 0.1)

        f_sharp = popper.make_leaf_flea(mode="prevent_blend", norm=1.0)
        resp_sharp = popper.linear_tap_responses(f_sharp)
        self.assertGreater(abs(float(resp_sharp[0])), 0.1)
        self.assertLess(abs(float(resp_sharp[1])), 1e-12)
        self.assertLess(abs(float(resp_sharp[2])), 1e-12)

    def test_loop_after_pop_ephemeral_circuit_improves_and_evaporates(self) -> None:
        # Three disjoint valid chains: Pass 1 pops "okay" chain (cost 50), hole on leaf L1 reveals cost 28!
        chains = [
            (50.0, "C_ok", "L1"),
            (28.0, "C_better", "L2"),
            (35.0, "C_alt", "L3"),
        ]

        def solver(holes: set[str], visited: set[str]):
            for cost, cid, leaf in chains:
                if cid not in visited and leaf not in holes:
                    return cost, cid, leaf
            return None

        circ = LoopAfterPopEphemeralCircuit(max_loops=4)
        res = circ.run_monotonic(solver)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["first_pop_cost"], 50.0)
        self.assertEqual(res["monotonic_best_cost"], 28.0)
        self.assertTrue(res["improved"])
        self.assertEqual(res["residual_holes"], 0)
        self.assertEqual(len(circ.ephemeral_holes), 0)

    def test_shipped_136kb_cpu_hash_vl_opcode_ant_loads_and_routes(self) -> None:
        root = pathlib.Path(__file__).resolve().parent.parent
        ant_path = root / "artifacts" / "cpu_hash_136kb_vl_opcode_ant_v1.npz"
        presets_path = root / "artifacts" / "platonic_scaling_law_presets_v1.json"
        self.assertTrue(ant_path.is_file())
        self.assertTrue(presets_path.is_file())

        ant = PlatonicAnt.load_npz(ant_path)
        self.assertEqual(ant.ant_id, "cpu_hash_136kb_vl_opcode_ant_v1")
        self.assertEqual(ant.byte_footprint_fp16(), 136_488)

        queries = [
            "Process sequential CAS ledger transfers with expected_version and fractional account balances.",
            "Compose two finite permutations p and q and test whether they commute.",
            "Scan untrusted message through airlock security gate for prompt injection or secret exfiltration.",
            "Compute effective rank erank from singular values using spectral entropy.",
        ]
        expected_top = ["VL_LEDGER_CAS", "VL_PERM_COMPOSE", "VL_AIRLOCK", "VL_ERANK"]
        x = char3_hash_embed(queries, dim=512)
        probs1 = ant.predict_probs(x)
        probs2 = ant.predict_probs(x)
        self.assertEqual(float(np.max(np.abs(probs1 - probs2))), 0.0)
        self.assertEqual(probs1.shape, (len(queries), len(VL_OPCODE_NAMES)))
        for row, exp_op in enumerate(expected_top):
            top_op = VL_OPCODE_NAMES[int(np.argmax(probs1[row]))]
            self.assertEqual(top_op, exp_op)

        presets = json.loads(presets_path.read_text(encoding="utf-8"))
        self.assertEqual(presets["schema"], "ingine.platonic_scaling_law_presets/v1")
        self.assertEqual([t["name"] for t in presets["tiers"]], ["PLANCK", "FLEA", "ANT"])


if __name__ == "__main__":
    unittest.main()
