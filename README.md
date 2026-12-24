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

Stored in `artifacts/platonic_scaling_law_presets_v1.json` (prereg SHA-256 `61951166bfb9d8cdcc809581ed162670f117456747a9370e9ab61738abcd1c19`; `certifies_zero_unknowns: false`):

- **Hardware & Runtime Settings:**
  - `W7-1` scaling sweep (`4.81 s` wall time): `NVIDIA GeForce RTX 3090` (`24 GiB` VRAM) + `AMD Ryzen 9 5900XT` (`16` cores / `32` threads, `62 GiB` host RAM, Linux `6.8.0` x86_64, default NumPy/OpenBLAS thread pool). Reported `0.355 – 1.84 us/q` is batched CPU matrix-only MLP inference; live single-process measurement on the same CPU adds `95.91 us/q` for `char3_hash_embed` (dim `512`) and `8.03 us/q` for batched `predict_probs` (`N=100`).
  - `W7-2B` frozen-LLM routing eval (`158.24 s` wall time across `36` items): `Tesla V100-PCIE-32GB` (`32 GiB` VRAM), frozen stock `Qwen/Qwen2.5-7B-Instruct` with prefix-forced VL op-code routing (`38.264 ms` CPU total for all `36` items).

| Tier | Byte Range | Empirical Knee | Peak Verified Result | CPU Latency |
|---|---|---|---|---|
| **PLANCK** | `32 B – 1 KB` | `128 B` (`384 B` peak) | `ShortConv` nullspace leaf pop `91.1% -> 100.0%`, `< 1e-12` float64 QR linear lag bleed (unit check max abs `6.66e-16`) | `1.12 us` |
| **FLEA** | `1 KB – 16 KB` | `1.92 KB` | Real-PNG RMS-ortho subspace steering `0.797` (`81.8%` sup × `97.5%` keep; collapses at `2,688 B`) | `14.46 us` |
| **ANT** | `16 KB – 2 MB` | `8.48 KB` (`263 KB` music peak) / `17.1 KB` (`136.5 KB` router peak) | `artifacts/cpu_hash_136kb_vl_opcode_ant_v1.npz` (`136,488 B` FP16, `137,886 B` `.npz`): **synthetic validation** `0.9988` F1 (`synthetic_val_f1`), **synthetic** `100%` Recall@4 (`synthetic_recall_at_4`), `10/10` unseen track #1; raised frozen stock `Qwen2.5-7B-Instruct` on `atlas-brute-gym` (`36` items) to **`19.44%`** (`7/36`, `56–60` valid VL op-code calls vs `16.67%` flat-10 / `11.11%` flat-20 / `2.78%` blank Python / `0.0%` stock; `38.264 ms` CPU total for all 36 items; `FULLSTACK_COMPOSED` remains `0/6`, `W7_2B_G3 = FLOP`) | `0.355 – 1.84 us/q` (batched MLP; `+95.9 us/q` hash embed) |

## Local Chart, Workload Boundaries, Baselines & PVF Kill Predicates

- **Workload Boundaries:**
  - `ShortConvNullspacePopper` applies strictly to linear $K$-tap FIR convolutions (`float64` QR); nonlinear channel mixers break the zero-lag-bleed property.
  - `W7-1` router F1 (`0.9988`) and Recall@4 (`100%`) are measured on a **synthetic** 20-opcode prompt generator, not open-world user traffic.
  - `W7-2B` evaluates `36` `atlas-brute-gym` items (`3` items per track `T1..T10` + `6` `FULLSTACK_COMPOSED`) on frozen stock `Qwen2.5-7B-Instruct` only (`0` weights modified).
- **Baselines:** Internal `W7-2B` progression (`stock` `0.0%`, `blank_python` `2.78%`, `flat_20_opcodes` `11.11%`, `flat_10_opcodes` `16.67%`, `cpu_ant_forced` `19.44%`, `arm_b_speculative_m83` `19.44%` with `0/6` strict ARBY upgrades). External text-router baselines (TF-IDF + logistic regression / linear SVM, FastText, distilled DeBERTa/MiniLM classifiers) are **not yet benchmarked** in this repository.
- **PVF Falsification / Kill Predicates:**
  - **K1 (Tier Ordering):** Falsified if empirical knees across the 4 `W7-1` tasks violate `PLANCK < FLEA < ANT` (`128 B < 1,920 B < 17,096 B`) on held-out seeds.
  - **K2 (Nullspace Tolerance):** Falsified if `ShortConvNullspacePopper(mode="prevent_blend")` exhibits `max(|r_{s,tau}^T f|) >= 1e-12` for any non-degenerate `K`-tap `float64` kernel.
  - **K3 (Router Utility):** Falsified if a matched-byte classical TF-IDF + linear classifier equals or beats `cpu_hash_136kb_vl_opcode_ant_v1.npz` on unseen out-of-distribution `atlas-brute-gym` prompts or if `FULLSTACK_COMPOSED` remains `0/6` even after removing prompt-format constraints.

## Epistemic Contract (`certifies_zero_unknowns: false`) & Limitations

- **`certifies_zero_unknowns: false`.** Unit tests (`tests/test_platonic_ants.py`) verify FP16 `.npz` bit-exact roundtrip (`0.0` reload diff), RMS preservation (`< 1e-6`), `ShortConv` lag bleed (`< 1e-12`), ephemeral hole evaporation, and 4 deterministic routing smoke queries.
- **Known Limitations & Negative Results:**
  - `char3_hash_embed` is an order-insensitive bag of char-3-grams and words (`dim=512`), so it is blind to argument order and syntactic role swaps.
  - `W7-2B` achieved `0/6` on `FULLSTACK_COMPOSED` (`W7_2B_G3 = FLOP`) and `0/6` strict ARBY upgrades in Arm B; `T3`, `T5`, `T6`, `T8`, `T9`, and `T10` scored `0/3`.
  - Vision Flea steering collapses above `rank=4` (`2,688 B` collateral keep drops to `0.473`), and the music refiner overfits at `hidden=1024` (`526,592 B`).

## Verification

```sh
python3 -B -W error -m unittest discover -s tests -p 'test_*.py'
sha256sum --strict -c SHA256SUMS.txt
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
