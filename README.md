# Platonic Ants

Specialist persistent micro-modules (`50 KB – 2 MB`) composed with jumping `PlatonicFlea` overlays (`0.8 – 10 KB`).

## Architecture: Ants Carry, Fleas Jump

| Primitive | Footprint | Role | Tradeoff |
|---|---|---|---|
| **Platonic Ant** (`PlatonicAnt`) | `50 KB – 2 MB` | Persistent specialist worker (Q/K routing, audio/music codec refiner, prosody, `ShortConv` equalizer) | Higher capability, lower swap flexibility; not intended for Hutter `S1+S2` static weight budgets |
| **Platonic Flea** (`PlatonicFleaOverlay`) | `0.8 – 10 KB` | Jumping RMS-preserving Greedy/Nogood steering overlay | Lower standalone capacity, instant polarity flip and zero-cost evaporation |
| **ShortConv Nullspace Popper** (`ShortConvNullspacePopper`) | `< 2 KB` | Single-leaf pop through fixed $K$-tap `ShortConv` weights: `cause_blend` ($\sum_\tau \mathbf{r}_{s,\tau}$) or `prevent_blend` ($\Pi_{\text{span}(\mathbf{r}_{s,1..K-1})^\perp}(\mathbf{r}_{s,0})$, `< 1e-12` lag bleed) | Exact linear FIR decomposition |
| **Loop-After-Pop Circuit** (`LoopAfterPopEphemeralCircuit`) | Ephemeral (`0 B` post-commit) | Plants temporary nogood holes after a valid-but-suboptimal pop $S_1$, pops disjoint basins $S_2 \dots S_k$, keeps monotonic best, then evaporates | Zero permanent state drift |

## Empirically Derived CPU-Capable Scaling-Law Knees (`W7-1` + `W7-2B`)

Stored in `artifacts/platonic_scaling_law_presets_v1.json` (derived on RTX 3090 / CPU):

| Tier | Byte Range | Empirical Knee | Peak Verified Result | CPU Latency |
|---|---|---|---|---|
| **PLANCK** | `32 B – 1 KB` | `128 B` (`384 B` peak) | `ShortConv` nullspace leaf pop `91.1% -> 100.0%`, `0.0` linear lag bleed | `1.12 us` |
| **FLEA** | `1 KB – 16 KB` | `1.92 KB` | Real-PNG RMS-ortho subspace steering `0.797` (`81.8%` sup × `97.5%` keep) | `14.5 us` |
| **ANT** | `16 KB – 2 MB` | `8.48 KB` (`263 KB` music peak) / `17.1 KB` (`136.5 KB` router peak) | `artifacts/cpu_hash_136kb_vl_opcode_ant_v1.npz` (`136,488 B` FP16): `0.9988` F1, `100%` Recall@4, `10/10` unseen track #1; raised frozen stock `Qwen2.5-7B-Instruct` on `atlas-brute-gym` to **`19.44%`** (`56–60` valid VL op-code calls vs `16.67%` flat-10 / `0.0%` stock; `38.3 ms` CPU total for all 36 items; `FULLSTACK_COMPOSED` remains `0/6`) | `0.355 – 1.84 us/q` |

## Verification

```sh
python3 -B -W error -m unittest discover -s tests -p 'test_*.py'
```

Pure NumPy runtime (`allow_pickle=False` everywhere, zero PyTorch/API dependencies).

## Pre-1999 Lineage & Acknowledgements

- Land, A. H., & Doig, A. G. (1960). *An Automatic Method of Solving Discrete Programming Problems* (Branch-and-Bound incumbent cuts).
- Benders, J. F. (1962). *Partitioning Procedures for Solving Mixed-Variables Programming Problems* (dynamic optimality cuts).
- Lucky, R. W. (1965). *Automatic Equalization for Digital Communication* (zero-forcing FIR equalization).
- Brooks, R. A. (1986). *A Robust Layered Control System for a Mobile Robot* (Subsumption Architecture).
- Glover, F. (1986, 1989). *Future Paths for Integer Programming and Links to Artificial Intelligence* / *Tabu Search* (ephemeral short-term nogood tenure).
- Hinton, G. E., & Plaut, D. C. (1987). *Using Fast Weights to Deblur Old Memories* (fast vs slow weights).
- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). *Adaptive Mixtures of Local Experts*.
- Ginsberg, M. L. (1993). *Dynamic Backtracking*.
- DeHon, A. (1996); Trimberger, S. et al. (1997). *Time-Multiplexed / Dynamically Programmable FPGA Circuits*.

## License

Apache-2.0.
