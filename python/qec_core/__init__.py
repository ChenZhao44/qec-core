"""Core GF(2) linear algebra and foundational primitives for quantum error correction."""

from __future__ import annotations

from . import algebra, code, dem, gf2, graph, io, symplectic
from .algebra import (
    ActionBlock,
    ActionParityCheck,
    AffineAction,
    CSSAlgebra,
    FiniteGroupAction,
    GroupAction,
    PermutationAction,
    Quotient,
    check_action,
    is_block_system,
    materialize_finite_group,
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

__version__ = "0.6.0"
__all__ = [
    "ActionBlock",
    "ActionParityCheck",
    "AffineAction",
    "CSSAlgebra",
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
    "Quotient",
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
    "is_block_system",
    "materialize_finite_group",
    "symplectic",
    "__version__",
]
