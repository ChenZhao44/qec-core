use crate::error::try_vec_with_capacity;
use crate::{GraphError, TannerGraph};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Block {
    row: usize,
    column: usize,
    shifts: Vec<usize>,
    row_start: usize,
}

/// Compact binary block-circulant (quasi-cyclic) parity-check topology without
/// expanded edge adjacency arrays.
///
/// Only node offsets are expanded; topology storage is O(base edges + nodes).
///
/// A shift `s` in block `(br, bc)` connects lifted check `br * lift + r` to
/// variable `bc * lift + (r + s) % lift`. Each block may contain multiple
/// shifts; negative shifts reduce modulo `lift` and repeated shifts cancel
/// over GF(2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CyclicParityCheck {
    lift: usize,
    blocks: Vec<Block>,
    row_slots: Vec<Vec<(usize, usize)>>,
    column_slots: Vec<Vec<(usize, usize)>>,
    check_offsets: Vec<usize>,
    variable_offsets: Vec<usize>,
    max_check_degree: usize,
    max_variable_degree: usize,
    monomial_rows: Option<Vec<Vec<(usize, usize)>>>,
}

impl CyclicParityCheck {
    pub fn new(base: Vec<Vec<Vec<i64>>>, lift: usize) -> Result<Self, GraphError> {
        let invalid = |message: &str| GraphError::Value(message.to_owned());
        if lift == 0 || lift > i64::MAX as usize {
            return Err(invalid("cyclic lift must be positive and fit in i64"));
        }
        let columns = base.first().map_or(0, Vec::len);
        if columns == 0 || base.iter().any(|row| row.len() != columns) {
            return Err(GraphError::Shape(
                "cyclic blocks must form a nonempty rectangular matrix".to_owned(),
            ));
        }
        for dimension in [base.len(), columns] {
            if dimension
                .checked_mul(lift)
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_mul(std::mem::size_of::<usize>()))
                .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(GraphError::Shape("cyclic dimensions overflow".to_owned()));
            }
        }
        let mut blocks = Vec::new();
        let mut row_slots = vec![Vec::new(); base.len()];
        let mut column_slots = vec![Vec::new(); columns];
        for (row, entries) in base.into_iter().enumerate() {
            for (column, exponents) in entries.into_iter().enumerate() {
                let mut normalized: Vec<_> = exponents
                    .into_iter()
                    .map(|s| s.rem_euclid(lift as i64) as usize)
                    .collect();
                normalized.sort_unstable();
                let mut shifts = Vec::new();
                for shift in normalized {
                    if shifts.last() == Some(&shift) {
                        shifts.pop();
                    } else {
                        shifts.push(shift);
                    }
                }
                if shifts.is_empty() {
                    continue;
                }
                let block = blocks.len();
                let row_start = row_slots[row].len();
                row_slots[row].extend((0..shifts.len()).map(|slot| (block, slot)));
                column_slots[column].extend((0..shifts.len()).map(|slot| (block, slot)));
                blocks.push(Block {
                    row,
                    column,
                    shifts,
                    row_start,
                });
            }
        }
        let max_check_degree = row_slots.iter().map(Vec::len).max().unwrap_or(0);
        let max_variable_degree = column_slots.iter().map(Vec::len).max().unwrap_or(0);
        let offsets = |slots: &[Vec<(usize, usize)>]| -> Result<Vec<usize>, GraphError> {
            let mut offsets = try_vec_with_capacity(slots.len() * lift + 1)?;
            let mut cursor: usize = 0;
            offsets.push(cursor);
            for row in slots {
                for _ in 0..lift {
                    cursor = cursor.checked_add(row.len()).ok_or_else(|| {
                        GraphError::Shape("cyclic edge count overflow".to_owned())
                    })?;
                    offsets.push(cursor);
                }
            }
            Ok(offsets)
        };
        let monomial_rows = blocks.iter().all(|block| block.shifts.len() == 1).then(|| {
            row_slots
                .iter()
                .map(|slots| {
                    slots
                        .iter()
                        .map(|&(id, _)| (blocks[id].column, blocks[id].shifts[0]))
                        .collect()
                })
                .collect()
        });
        Ok(Self {
            lift,
            blocks,
            check_offsets: offsets(&row_slots)?,
            variable_offsets: offsets(&column_slots)?,
            row_slots,
            column_slots,
            max_check_degree,
            max_variable_degree,
            monomial_rows,
        })
    }

    /// Normalized shift lists (values in `0..lift`, strictly ascending) for serialization.
    pub fn base_blocks(&self) -> Vec<Vec<Vec<i64>>> {
        let mut result = vec![vec![vec![]; self.column_slots.len()]; self.row_slots.len()];
        for block in &self.blocks {
            result[block.row][block.column] = block.shifts.iter().map(|&s| s as i64).collect();
        }
        result
    }

    pub fn lift(&self) -> usize {
        self.lift
    }

    /// Base rows of `(block column, shift)` in column order.
    /// Returns `None` if any surviving block contains multiple shifts.
    pub fn monomial_rows(&self) -> Option<&[Vec<(usize, usize)>]> {
        self.monomial_rows.as_deref()
    }

    pub fn num_base_edges(&self) -> usize {
        self.blocks.iter().map(|block| block.shifts.len()).sum()
    }

    pub fn num_base_rows(&self) -> usize {
        self.row_slots.len()
    }

    pub fn num_base_columns(&self) -> usize {
        self.column_slots.len()
    }

    #[inline]
    pub(crate) fn base_row_degree(&self, row: usize) -> usize {
        self.row_slots[row].len()
    }

    #[inline]
    pub(crate) fn base_col_degree(&self, column: usize) -> usize {
        self.column_slots[column].len()
    }

    /// `(block column, shift)` of a base row's terms: block columns
    /// ascending, each block's normalized shifts ascending.
    pub fn base_row(&self, row: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.row_slots[row]
            .iter()
            .map(|&(id, slot)| (self.blocks[id].column, self.blocks[id].shifts[slot]))
    }

    #[inline]
    fn row_variable(&self, coordinate: usize, block: &Block, ordinal: usize) -> usize {
        let shift = if block.shifts.len() == 1 {
            block.shifts[0]
        } else {
            let pivot = block
                .shifts
                .partition_point(|&s| s < self.lift - coordinate);
            let index = pivot + ordinal;
            let index = if index >= block.shifts.len() {
                index - block.shifts.len()
            } else {
                index
            };
            block.shifts[index]
        };
        let column = if shift >= self.lift - coordinate {
            shift - (self.lift - coordinate)
        } else {
            coordinate + shift
        };
        block.column * self.lift + column
    }

    #[inline]
    fn column_check(&self, coordinate: usize, block: &Block, ordinal: usize) -> usize {
        let shift = if block.shifts.len() == 1 {
            block.shifts[0]
        } else {
            let pivot = block.shifts.partition_point(|&s| s <= coordinate);
            let index = if ordinal < pivot {
                pivot - 1 - ordinal
            } else {
                block.shifts.len() - 1 - (ordinal - pivot)
            };
            block.shifts[index]
        };
        let row = if coordinate >= shift {
            coordinate - shift
        } else {
            self.lift - (shift - coordinate)
        };
        block.row * self.lift + row
    }

    #[inline]
    fn column_address(&self, coordinate: usize, block: &Block, ordinal: usize) -> (usize, usize) {
        if block.shifts.len() == 1 {
            let shift = block.shifts[0];
            let row = if coordinate >= shift {
                coordinate - shift
            } else {
                self.lift - (shift - coordinate)
            };
            let check = block.row * self.lift + row;
            return (check, self.check_offsets[check] + block.row_start);
        }
        let pivot = block.shifts.partition_point(|&s| s <= coordinate);
        let index = if ordinal < pivot {
            pivot - 1 - ordinal
        } else {
            block.shifts.len() - 1 - (ordinal - pivot)
        };
        let shift = block.shifts[index];
        let row = if coordinate >= shift {
            coordinate - shift
        } else {
            self.lift - (shift - coordinate)
        };
        let check = block.row * self.lift + row;
        let row_pivot = block.shifts.partition_point(|&s| s < self.lift - row);
        let row_ordinal = if index >= row_pivot {
            index - row_pivot
        } else {
            index + block.shifts.len() - row_pivot
        };
        (
            check,
            self.check_offsets[check] + block.row_start + row_ordinal,
        )
    }
}

impl TannerGraph for CyclicParityCheck {
    fn as_cyclic(&self) -> Option<&Self> {
        Some(self)
    }

    fn num_checks(&self) -> usize {
        self.check_offsets.len() - 1
    }

    fn num_variables(&self) -> usize {
        self.variable_offsets.len() - 1
    }

    fn num_edges(&self) -> usize {
        *self.check_offsets.last().unwrap()
    }

    fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    fn max_variable_degree(&self) -> usize {
        self.max_variable_degree
    }

    fn check_offsets(&self) -> &[usize] {
        &self.check_offsets
    }

    fn variable_offsets(&self) -> &[usize] {
        &self.variable_offsets
    }

    #[inline]
    fn check_variable(&self, check: usize, edge: usize) -> usize {
        let base_row = check / self.lift;
        let coordinate = check % self.lift;
        let (id, ordinal) = self.row_slots[base_row][edge - self.check_offsets[check]];
        self.row_variable(coordinate, &self.blocks[id], ordinal)
    }

    #[inline]
    fn check_variables(&self, check: usize) -> impl Iterator<Item = usize> + '_ {
        let base_row = check / self.lift;
        let coordinate = check % self.lift;
        self.row_slots[base_row]
            .iter()
            .map(move |&(id, ordinal)| self.row_variable(coordinate, &self.blocks[id], ordinal))
    }

    #[inline]
    fn variable_check(&self, variable: usize, edge: usize) -> usize {
        let (id, ordinal) =
            self.column_slots[variable / self.lift][edge - self.variable_offsets[variable]];
        self.column_check(variable % self.lift, &self.blocks[id], ordinal)
    }

    #[inline]
    fn variable_checks_iter(&self, variable: usize) -> impl Iterator<Item = usize> + '_ {
        let base_col = variable / self.lift;
        let coordinate = variable % self.lift;
        self.column_slots[base_col]
            .iter()
            .map(move |&(id, ordinal)| self.column_check(coordinate, &self.blocks[id], ordinal))
    }

    #[inline]
    fn variable_check_edge(&self, variable: usize, edge: usize) -> usize {
        let (id, ordinal) =
            self.column_slots[variable / self.lift][edge - self.variable_offsets[variable]];
        self.column_address(variable % self.lift, &self.blocks[id], ordinal)
            .1
    }

    fn variable_edges<'a>(&'a self, variable: usize, scratch: &'a mut Vec<usize>) -> &'a [usize] {
        scratch.clear();
        let coordinate = variable % self.lift;
        scratch.extend(
            self.column_slots[variable / self.lift]
                .iter()
                .map(|&(id, ordinal)| self.column_address(coordinate, &self.blocks[id], ordinal).1),
        );
        scratch
    }

    fn visit_variable_edges(&self, mut visit: impl FnMut(usize, &[usize])) {
        let mut scratch = Vec::new();
        let mut steps = Vec::new();
        for (column, slots) in self.column_slots.iter().enumerate() {
            if slots
                .iter()
                .any(|&(id, _)| self.blocks[id].shifts.len() != 1)
            {
                for coordinate in 0..self.lift {
                    let variable = column * self.lift + coordinate;
                    visit(variable, self.variable_edges(variable, &mut scratch));
                }
                continue;
            }
            scratch.clear();
            steps.clear();
            for &(id, ordinal) in slots {
                let block = &self.blocks[id];
                scratch.push(self.column_address(0, block, ordinal).1);
                let degree = self.row_slots[block.row].len();
                let end = self.check_offsets[(block.row + 1) * self.lift];
                steps.push((degree, end, degree * self.lift));
            }
            for coordinate in 0..self.lift {
                visit(column * self.lift + coordinate, &scratch);
                for (edge, &(degree, end, span)) in scratch.iter_mut().zip(&steps) {
                    *edge += degree;
                    if *edge >= end {
                        *edge -= span;
                    }
                }
            }
        }
    }
}
