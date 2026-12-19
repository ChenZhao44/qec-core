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
    /// Memory allocation failed for the requested graph dimensions.
    Memory(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message)
            | Self::Index(message)
            | Self::Value(message)
            | Self::Memory(message) => {
                write!(f, "{message}")
            }
        }
    }
}

pub(crate) fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>, GraphError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(cap).map_err(|_| {
        GraphError::Memory(format!(
            "failed to allocate buffer of {cap} elements ({} bytes each)",
            std::mem::size_of::<T>()
        ))
    })?;
    Ok(vec)
}

pub(crate) fn try_vec_elem<T: Clone>(val: T, len: usize) -> Result<Vec<T>, GraphError> {
    let mut vec = try_vec_with_capacity(len)?;
    vec.resize(len, val);
    Ok(vec)
}

pub(crate) fn try_clone_slice<T: Clone>(slice: &[T]) -> Result<Vec<T>, GraphError> {
    let mut vec = try_vec_with_capacity(slice.len())?;
    vec.extend_from_slice(slice);
    Ok(vec)
}

impl std::error::Error for GraphError {}

impl From<Gf2Error> for GraphError {
    fn from(err: Gf2Error) -> Self {
        match err {
            Gf2Error::Shape(msg) => Self::Shape(msg),
            Gf2Error::Index(msg) => Self::Index(msg),
            Gf2Error::Memory(msg) => Self::Memory(msg),
            Gf2Error::Value(msg) | Gf2Error::Singular(msg) => Self::Value(msg),
            other => Self::Value(other.to_string()),
        }
    }
}
