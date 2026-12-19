"""Core GF(2) linear algebra and foundational primitives for quantum error correction."""

from __future__ import annotations

from . import code, dem, gf2, graph, io, symplectic
from .code import CSSCode, Sector, StabilizerCode
from .dem import DEMProblem, DEMReduction
from .graph import (
    CyclicLift,
    CyclicParityCheck,
    FiniteGroup,
    GroupAlgebraParityCheck,
    SparseParityCheck,
)

__version__ = "0.4.0"
__all__ = [
    "CSSCode",
    "CyclicLift",
    "CyclicParityCheck",
    "DEMProblem",
    "DEMReduction",
    "FiniteGroup",
    "GroupAlgebraParityCheck",
    "Sector",
    "SparseParityCheck",
    "StabilizerCode",
    "code",
    "dem",
    "gf2",
    "graph",
    "io",
    "symplectic",
    "__version__",
]
