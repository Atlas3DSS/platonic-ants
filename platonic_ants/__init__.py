"""Platonic Ants — Heavy-lifting specialist micro-modules (50 KB – 2 MB) composed with jumping Fleas (0.8 – 10 KB).

Colony principle: Ants carry (more capability, less flexibility); Fleas jump, gate, pop, and evaporate.
Zero pickle, pure NumPy runtime (0 torch/API dependencies).
"""
from __future__ import annotations

from .colony import (
    VL_OPCODE_NAMES,
    AntColony,
    LoopAfterPopEphemeralCircuit,
    PlatonicAnt,
    PlatonicFleaOverlay,
    ShortConvNullspacePopper,
    char3_hash_embed,
)

__all__ = [
    "VL_OPCODE_NAMES",
    "AntColony",
    "LoopAfterPopEphemeralCircuit",
    "PlatonicAnt",
    "PlatonicFleaOverlay",
    "ShortConvNullspacePopper",
    "char3_hash_embed",
]
