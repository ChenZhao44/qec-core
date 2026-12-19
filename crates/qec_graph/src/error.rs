use std::fmt;

use qec_gf2::Gf2Error;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphError {
    /// Invalid or overflowing graph dimensions or index pointer arrays.
    Shape(String),
    /// A check or variable index is out of range or repeated.
    Index(String),
    /// Invalid matrix entry or topology parameter.
    Value(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message) | Self::Index(message) | Self::Value(message) => {
                write!(f, "{message}")
            }
        }
    }
}

impl std::error::Error for GraphError {}

impl From<Gf2Error> for GraphError {
    fn from(err: Gf2Error) -> Self {
        match err {
            Gf2Error::Shape(msg) => Self::Shape(msg),
            Gf2Error::Index(msg) => Self::Index(msg),
            Gf2Error::Value(msg) | Gf2Error::Singular(msg) => Self::Value(msg),
            other => Self::Value(other.to_string()),
        }
    }
}
