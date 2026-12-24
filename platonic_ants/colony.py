"""Core Colony primitives for Platonic Ants (pure NumPy, zero pickle, deterministic).

Pre-1999 lineage:
  - Land & Doig (1960), Benders (1962): Branch-and-Bound incumbent / optimality cuts
  - Lucky (1965): Zero-forcing FIR channel equalization
  - Brooks (1986): Subsumption Architecture (fixed specialist layers gated from above)
  - Glover (1986, 1989): Tabu Search short-term ephemeral nogood tenure
  - Hinton & Plaut (1987): Fast weights vs slow weights
  - Jacobs, Jordan, Nowlan & Hinton (1991): Adaptive Mixtures of Local Experts
  - Ginsberg (1993): Dynamic Backtracking
  - DeHon (1996), Trimberger et al. (1997): Time-multiplexed ephemeral FPGA circuits
"""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

VL_OPCODE_NAMES: tuple[str, ...] = (
    "VL_LEDGER_CAS",
    "VL_PVS_ROUTE",
    "VL_CORR_NEFF",
    "VL_AIRLOCK",
    "VL_POSNORM",
    "VL_PERM_COMPOSE",
    "VL_MESH_EULER",
    "VL_CLINICAL_RECON",
    "VL_MCNEMAR",
    "VL_SEAM_MISS",
    "VL_KINSHIP_PARTITION",
    "VL_ASR_PARETO",
    "VL_FLEA_COMPRESS",
    "VL_BELNAP",
    "VL_MANSKI",
    "VL_ERANK",
    "VL_DIAG_WINS",
    "VL_WILSON_CI",
    "VL_RANS_BOUND",
    "VL_CALC_FRAC",
)


def char3_hash_embed(texts: Sequence[str], dim: int = 512) -> np.ndarray:
    """Zero-weight deterministic CPU char-3-gram + word-1-gram signed feature hash (length-invariant)."""
    x = np.zeros((len(texts), dim), dtype=np.float32)
    for row, txt in enumerate(texts):
        s = txt.lower()
        for i in range(len(s) - 2):
            g = s[i : i + 3].encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(g, digest_size=4).digest(), "little")
            x[row, h % dim] += 1.0 if ((h >> 31) & 1) == 0 else -1.0
        for w in s.split():
            if len(w) >= 3:
                h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little")
                x[row, h % dim] += 2.0 if ((h >> 31) & 1) == 0 else -2.0
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(nrm, 1e-8)


def _rms(x: np.ndarray, axis: int = -1, keepdims: bool = True) -> np.ndarray:
    return np.sqrt(np.maximum(np.mean(x * x, axis=axis, keepdims=keepdims), 1e-12))


@dataclass
class PlatonicAnt:
    """Heavy-lifting persistent specialist worker (50 KB – 2 MB; rank 16..64 or hidden 64..512).
    More capability, less flexibility: sits on a dedicated domain (routing, audio/music codec,
    ShortConv equalizer, prosody), never swapped per-token, serialized zero-pickle in float16."""

    ant_id: str
    domain: str
    w_in: np.ndarray   # (d_in, d_hidden) float32/float16
    w_out: np.ndarray  # (d_hidden, d_out) float32/float16
    b_in: np.ndarray | None = None
    b_out: np.ndarray | None = None
    softcap_gate: float = 4.0
    softcap_up: float = 25.0

    def byte_footprint_fp16(self) -> int:
        tot = int(self.w_in.size + self.w_out.size) * 2
        if self.b_in is not None:
            tot += int(self.b_in.size) * 2
        if self.b_out is not None:
            tot += int(self.b_out.size) * 2
        return tot

    def forward_logits(self, x: np.ndarray) -> np.ndarray:
        """Applies soft-capped specialist MLP without residual skip (for non-square routing/classifier Ants)."""
        xf = np.asarray(x, dtype=np.float64)
        h = xf @ np.asarray(self.w_in, dtype=np.float64)
        if self.b_in is not None:
            h = h + np.asarray(self.b_in, dtype=np.float64)
        sig = 1.0 / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        act = (self.softcap_gate * np.tanh(h / self.softcap_gate) * sig) * (
            self.softcap_up * np.tanh(h / self.softcap_up)
        )
        out = act @ np.asarray(self.w_out, dtype=np.float64)
        if self.b_out is not None:
            out = out + np.asarray(self.b_out, dtype=np.float64)
        return out

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        """Multi-label sigmoid probabilities from forward_logits (pure NumPy, deterministic)."""
        logits = self.forward_logits(x)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    def forward_residual(self, x: np.ndarray, gate_scale: float = 1.0) -> np.ndarray:
        """Applies soft-capped specialist residual update (bounded activation prevents outlier blowup).
        Toggle-OFF (`gate_scale == 0.0`) short-circuits with 0 FLOPs and bit-exact 0.0 delta."""
        if gate_scale == 0.0:
            return np.array(x, copy=True)
        xf = np.asarray(x, dtype=np.float64)
        delta = self.forward_logits(xf)
        return (xf + gate_scale * delta).astype(x.dtype, copy=False)

    def save_npz(self, path: str | pathlib.Path) -> str:
        """Zero-pickle deterministic FP16 .npz persistence; returns exact SHA-256."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "schema": "platonic_ant/v1",
                "ant_id": self.ant_id,
                "domain": self.domain,
                "softcap_gate": self.softcap_gate,
                "softcap_up": self.softcap_up,
            },
            sort_keys=True,
        ).encode("utf-8")
        arrs: dict[str, np.ndarray] = {
            "meta_utf8": np.frombuffer(meta, dtype=np.uint8),
            "w_in": np.asarray(self.w_in, dtype=np.float16),
            "w_out": np.asarray(self.w_out, dtype=np.float16),
        }
        if self.b_in is not None:
            arrs["b_in"] = np.asarray(self.b_in, dtype=np.float16)
        if self.b_out is not None:
            arrs["b_out"] = np.asarray(self.b_out, dtype=np.float16)
        buf = io.BytesIO()
        np.savez(buf, **arrs)
        raw = buf.getvalue()
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "PlatonicAnt":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_utf8"]).decode("utf-8"))
            return cls(
                ant_id=str(meta["ant_id"]),
                domain=str(meta["domain"]),
                w_in=np.array(z["w_in"], dtype=np.float16),
                w_out=np.array(z["w_out"], dtype=np.float16),
                b_in=np.array(z["b_in"], dtype=np.float16) if "b_in" in z.files else None,
                b_out=np.array(z["b_out"], dtype=np.float16) if "b_out" in z.files else None,
                softcap_gate=float(meta.get("softcap_gate", 4.0)),
                softcap_up=float(meta.get("softcap_up", 25.0)),
            )


@dataclass
class PlatonicFleaOverlay:
    """Jumping micro-overlay (0.8 – 10 KB, rank 1..8) sitting above Ants or frozen backbones.
    Enforces RMS denominator preservation so steering never damps unrelated cosine readers."""

    flea_id: str
    basis: np.ndarray   # (rank, d) orthonormal rows
    mu: np.ndarray      # (d,) calibration mean
    polarity: int = -1  # -1 = Nogood-Flea suppressor, +1 = Greedy-Flea booster, 0 = bypass
    gain: float = 1.0

    def byte_footprint_fp16(self) -> int:
        return int(self.basis.size + self.mu.size) * 2

    def apply_rms_preserving(self, x: np.ndarray) -> np.ndarray:
        """Projects out (polarity=-1) or boosts (polarity=+1) basis while preserving exact RMS(x)."""
        if self.polarity == 0 or self.gain == 0.0:
            return np.array(x, copy=True)
        xf = np.asarray(x, dtype=np.float64)
        rms_orig = _rms(xf, axis=-1, keepdims=True)
        xc = xf - np.asarray(self.mu, dtype=np.float64)
        B = np.asarray(self.basis, dtype=np.float64)
        proj = (xc @ B.T) @ B
        if self.polarity < 0:
            y = xf - self.gain * proj
        else:
            y = xf + self.gain * proj
        rms_new = _rms(y, axis=-1, keepdims=True)
        return (y * (rms_orig / rms_new)).astype(x.dtype, copy=False)


class ShortConvNullspacePopper:
    """Single-leaf subspace popper through fixed K-tap causal ShortConv_moe weights c_0..c_{K-1}.
    Computes exact tap-modulated reader vectors r_{s,tau} = r_s * c_tau:
      - cause_blend: sum_tau r_{s,tau} (constructive K-token echo from 1 single leaf flea)
      - prevent_blend: projection of r_{s,0} onto span(r_{s,1..K-1})^perp (< 1e-12 float64 QR lag bleed)"""

    def __init__(self, reader_vec: np.ndarray, conv_taps: np.ndarray):
        """conv_taps shape (K, d), tap 0 = current token, taps 1..K-1 = causal lags."""
        r = np.asarray(reader_vec, dtype=np.float64).reshape(-1)
        taps = np.asarray(conv_taps, dtype=np.float64)
        if taps.ndim != 2 or taps.shape[1] != r.shape[0]:
            raise ValueError(f"conv_taps shape {taps.shape} incompatible with reader dim {r.shape[0]}")
        self.reader = r
        self.taps = taps
        self.r_taps = taps * r[None, :]  # (K, d): r_{s,tau} = r_s o c_tau

    def make_leaf_flea(self, mode: str = "prevent_blend", norm: float = 1.0) -> np.ndarray:
        if mode == "cause_blend":
            vec = self.r_taps.sum(axis=0)
        elif mode == "prevent_blend":
            r0 = self.r_taps[0]
            if self.r_taps.shape[0] == 1:
                vec = r0.copy()
            else:
                lags = self.r_taps[1:].T  # (d, K-1)
                q, _ = np.linalg.qr(lags, mode="reduced")
                vec = r0 - q @ (q.T @ r0)
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'cause_blend' or 'prevent_blend'")
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-12:
            raise ValueError("Degenerate ShortConv tap subspace (zero nullspace component)")
        return (norm * vec / nrm).astype(np.float64)

    def linear_tap_responses(self, flea_vec: np.ndarray) -> np.ndarray:
        """Exact analytical response r_{s,tau}^T f at lags tau = 0..K-1."""
        return self.r_taps @ np.asarray(flea_vec, dtype=np.float64)


class LoopAfterPopEphemeralCircuit:
    """Ephemeral Tabu / Benders / Branch-and-Bound circuit that loops AFTER a valid-but-suboptimal pop:
    1. Accepts first valid pop S_1 (incumbent).
    2. Plants an ephemeral nogood hole forbidding S_1's culprit leaf (intentional hole).
    3. Re-runs solver for k_loops to pop strictly disjoint basins S_2..S_k.
    4. Keeps monotonic best argmin(cost) (commit-or-keep) and EVAPORATES all ephemeral holes (0 residue)."""

    def __init__(self, max_loops: int = 6):
        self.max_loops = max(1, int(max_loops))
        self.ephemeral_holes: set[Any] = set()
        self.ephemeral_chains: set[Any] = set()

    def evaporate(self) -> None:
        self.ephemeral_holes.clear()
        self.ephemeral_chains.clear()

    def run_monotonic(
        self,
        solve_fn: Callable[[set[Any], set[Any]], tuple[float, Any, Any] | None],
    ) -> dict[str, Any]:
        """solve_fn(holes, visited_chains) -> (cost, chain_id, culprit_leaf) or None.
        Lower cost is better. Evaporates all ephemeral state in a finally block."""
        self.evaporate()
        cuts_planted = 0
        history: list[dict[str, Any]] = []
        try:
            first = solve_fn(self.ephemeral_holes, self.ephemeral_chains)
            if first is None:
                return {"status": "NO_FEASIBLE_POP", "cuts_planted": 0, "residual_holes": 0}
            best_cost, best_chain, cur_culprit = first
            first_cost = best_cost
            self.ephemeral_chains.add(best_chain)
            history.append({"pass": 1, "cost": float(best_cost), "chain": best_chain})

            for step in range(2, self.max_loops + 1):
                self.ephemeral_holes.add(cur_culprit)
                cuts_planted += 1
                nxt = solve_fn(self.ephemeral_holes, self.ephemeral_chains)
                if nxt is None:
                    # Ephemeral backoff: release older holes and hold only the single latest culprit
                    self.ephemeral_holes = {cur_culprit}
                    nxt = solve_fn(self.ephemeral_holes, self.ephemeral_chains)
                if nxt is None:
                    break
                c, ch, culprit = nxt
                self.ephemeral_chains.add(ch)
                cur_culprit = culprit
                history.append({"pass": step, "cost": float(c), "chain": ch})
                if c < best_cost:
                    best_cost, best_chain = c, ch
        finally:
            self.evaporate()

        return {
            "status": "OK",
            "first_pop_cost": float(first_cost),
            "monotonic_best_cost": float(best_cost),
            "best_chain": best_chain,
            "improved": bool(best_cost < first_cost),
            "cuts_planted_and_evaporated": cuts_planted,
            "residual_holes": len(self.ephemeral_holes),
            "passes": len(history),
        }


@dataclass
class AntColony:
    """Composes persistent specialist PlatonicAnt workers with jumping PlatonicFleaOverlay gates."""

    ants: dict[str, PlatonicAnt] = field(default_factory=dict)
    fleas: list[PlatonicFleaOverlay] = field(default_factory=list)

    def register_ant(self, ant: PlatonicAnt) -> None:
        self.ants[ant.ant_id] = ant

    def attach_flea(self, flea: PlatonicFleaOverlay) -> None:
        self.fleas.append(flea)

    def clear_fleas(self) -> None:
        self.fleas.clear()

    def run(self, x: np.ndarray, ant_id: str, ant_gain: float = 1.0) -> np.ndarray:
        y = self.ants[ant_id].forward_residual(x, gate_scale=ant_gain)
        for fl in self.fleas:
            y = fl.apply_rms_preserving(y)
        return y
