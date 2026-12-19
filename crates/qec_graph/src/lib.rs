//! Tanner graphs, bidirectional CSR+CSC parity-check topologies, compact
//! quasi-cyclic parity-check matrices, and structural graph queries for QEC.

#![forbid(unsafe_code)]

mod cyclic;
mod error;
pub mod group;
pub mod group_algebra;
pub mod queries;
mod sparse;
mod tanner;

pub use cyclic::CyclicParityCheck;
pub use error::GraphError;
pub use group::{FiniteGroup, MAX_TABLE_ORDER};
pub use group_algebra::{CyclicLift, GroupAlgebraParityCheck, GroupBlock, Side};
pub use queries::{
    check_degrees, connected_components, count_four_cycles, degree_distribution, girth,
    girth_bounded, girth_bounded_cancellable, induced_subgraph, variable_degrees,
};
pub use sparse::SparseParityCheck;
pub use tanner::TannerGraph;
