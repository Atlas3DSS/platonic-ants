# Platonic Ants

Specialist persistent micro-modules (`50 KB – 2 MB`) composed with jumping `PlatonicFlea` overlays (`0.8 – 10 KB`).

## Architecture: Ants Carry, Fleas Jump

| Primitive | Footprint | Role | Tradeoff |
|---|---|---|---|
| **Platonic Ant** (`PlatonicAnt`) | `50 KB – 2 MB` | Persistent specialist worker (Q/K routing, audio/music codec refiner, prosody, `ShortConv` equalizer) | Higher capability, lower swap flexibility; not intended for Hutter `S1+S2` static weight budgets |
| **Platonic Flea** (`PlatonicFleaOverlay`) | `0.8 – 10 KB` | Jumping RMS-preserving Greedy/Nogood steering overlay | Lower standalone capacity, instant polarity flip and zero-cost evaporation |
| **ShortConv Nullspace Popper** (`ShortConvNullspacePopper`) | `< 2 KB` | Single-leaf pop through fixed $K$-tap `ShortConv` weights: `cause_blend` ($\sum_\tau \mathbf{r}_{s,\tau}$) or `prevent_blend` ($\Pi_{\text{span}(\mathbf{r}_{s,1..K-1})^\perp}(\mathbf{r}_{s,0})$, `< 1e-12` lag bleed) | Exact linear FIR decomposition |
| **Loop-After-Pop Circuit** (`LoopAfterPopEphemeralCircuit`) | Ephemeral (`0 B` post-commit) | Plants temporary nogood holes after a valid-but-suboptimal pop $S_1$, pops disjoint basins $S_2 \dots S_k$, keeps monotonic best, then evaporates | Zero permanent state drift |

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
