use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Gf2Error {
    /// Inconsistent dimensions or index pointer arrays.
    Shape(String),
    /// An index out of range or repeated.
    Index(String),
    /// An entry other than zero or one, or violated algebraic precondition.
    Value(String),
    /// A matrix expected to be invertible over GF(2) is singular.
    Singular(String),
}

impl fmt::Display for Gf2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message)
            | Self::Index(message)
            | Self::Value(message)
            | Self::Singular(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Gf2Error {}
