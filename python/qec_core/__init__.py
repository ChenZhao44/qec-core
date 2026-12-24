"""Core GF(2) linear algebra and foundational primitives for quantum error correction."""

from __future__ import annotations

from . import algebra, code, dem, gf2, graph, io, symplectic
from .algebra import (
    ActionBlock,
    ActionParityCheck,
    AffineAction,
    FiniteGroupAction,
    GroupAction,
    PermutationAction,
    check_action,
)
from .code import CSSCode, Sector, StabilizerCode
from .dem import DEMProblem, DEMReduction
from .graph import (
    CyclicLift,
    CyclicParityCheck,
    FiniteGroup,
    GroupAlgebraParityCheck,
    SparseParityCheck,
)

__version__ = "0.5.0"
__all__ = [
    "ActionBlock",
    "ActionParityCheck",
    "AffineAction",
    "CSSCode",
    "CyclicLift",
    "CyclicParityCheck",
    "DEMProblem",
    "DEMReduction",
    "FiniteGroup",
    "FiniteGroupAction",
    "GroupAction",
    "GroupAlgebraParityCheck",
    "PermutationAction",
    "Sector",
    "SparseParityCheck",
    "StabilizerCode",
    "algebra",
    "check_action",
    "code",
    "dem",
    "gf2",
    "graph",
    "io",
    "symplectic",
    "__version__",
]
