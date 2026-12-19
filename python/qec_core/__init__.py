"""Core GF(2) linear algebra and foundational primitives for quantum error correction."""

from __future__ import annotations

from . import code, gf2, io, symplectic
from .code import CSSCode, Sector, StabilizerCode

__version__ = "0.2.0"
__all__ = [
    "CSSCode",
    "Sector",
    "StabilizerCode",
    "code",
    "gf2",
    "io",
    "symplectic",
    "__version__",
]
