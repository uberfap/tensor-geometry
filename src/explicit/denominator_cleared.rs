//! Optional row-denominator clearing followed by bounded integer elimination.
//!
//! Every positive row scale is the LCM of the canonical input denominators.
//! The scale is invertible over the rationals, so rank is unchanged.

use std::{error, fmt};

use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
    rational_scale::{RationalScaleError, clear_rational, rational_lcm},
};

use super::{
    Error, Limits,
    fraction_free::{
        FractionFreeError, FractionFreePivot, FractionFreeUsage, fraction_free_integer_elimination,
        replay_fraction_free_integer_elimination,
    },
    storage::Budget,
};

/// Exact rational result derived from the original entries.
#[derive(Debug, Eq, PartialEq)]
pub struct DenominatorClearedOutcome {
    /// Rank over the rationals.
    pub rank: usize,
    /// Canonical determinant for a square matrix, otherwise `None`.
    pub determinant: Option<BigRational>,
}

/// Complete output with the integer elimination pivot certificate.
#[derive(Debug, Eq, PartialEq)]
pub struct DenominatorClearedElimination {
    /// Rank and determinant of the original rational matrix.
    pub outcome: DenominatorClearedOutcome,
    /// Positive row denominator LCMs in original row order.
    pub row_scales: Vec<BigInt>,
    /// Pivot tape on the cleared integer matrix.
    pub pivots: Vec<FractionFreePivot>,
    /// Combined logical coordinate and scalar work/allocation charges.
    pub usage: FractionFreeUsage,
}

/// Result independently derived by checking the supplied pivots.
#[derive(Debug, Eq, PartialEq)]
pub struct DenominatorClearedReplay {
    /// Rank and determinant of the original rational matrix.
    pub outcome: DenominatorClearedOutcome,
    /// Positive row LCMs recomputed from the trusted rational entries.
    pub row_scales: Vec<BigInt>,
    /// Combined logical coordinate and scalar work/allocation charges.
    pub usage: FractionFreeUsage,
}

/// A failed or inadmissible rational bridge operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DenominatorClearedError {
    /// Preprocessing or reconstruction shape and coordinate/storage admission.
    Storage(Error),
    /// Scalar arithmetic or shared integer admission.
    Arithmetic(BigIntError),
    /// Checked elimination or replay of the integral matrix.
    Elimination(FractionFreeError),
    /// An exact quotient in clearing or cancellation had a remainder.
    NonExactDivision,
}

impl From<Error> for DenominatorClearedError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}
impl From<BigIntError> for DenominatorClearedError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}
impl From<RationalScaleError> for DenominatorClearedError {
    fn from(error: RationalScaleError) -> Self {
        match error {
            RationalScaleError::Arithmetic(e) => Self::Arithmetic(e),
            RationalScaleError::NonpositiveScale | RationalScaleError::NonExactDivision => {
                Self::NonExactDivision
            }
        }
    }
}
impl From<FractionFreeError> for DenominatorClearedError {
    fn from(error: FractionFreeError) -> Self {
        Self::Elimination(error)
    }
}
impl fmt::Display for DenominatorClearedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "denominator clearing storage: {error}"),
            Self::Arithmetic(error) => write!(f, "denominator clearing arithmetic: {error}"),
            Self::Elimination(error) => write!(f, "cleared integer elimination: {error}"),
            Self::NonExactDivision => write!(f, "nonexact denominator clearing or cancellation"),
        }
    }
}
impl error::Error for DenominatorClearedError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Arithmetic(error) => Some(error),
            Self::Elimination(error) => Some(error),
            Self::NonExactDivision => None,
        }
    }
}

type Result<T> = std::result::Result<T, DenominatorClearedError>;

fn quotient(a: &BigInt, b: &BigInt, budget: &mut BigIntBudget) -> Result<BigInt> {
    let (q, r) = a.checked_div_rem(b, budget)?;
    if !r.is_zero() {
        return Err(DenominatorClearedError::NonExactDivision);
    }
    Ok(q)
}

fn restore_determinant(
    determinant: BigInt,
    scales: &[BigInt],
    budget: &mut BigIntBudget,
) -> Result<BigRational> {
    if determinant.is_zero() {
        return Ok(BigRational::zero(budget)?);
    }
    let mut numerator = determinant;
    let mut denominator = BigInt::from_u64(1, budget)?;
    // Cancel each positive scale before accumulating its remaining part.
    // The numerator always divides its previous value, so earlier denominator
    // factors remain coprime to it. Do not construct the full product of LCMs.
    for scale in scales {
        if scale.try_to_u64() == Some(1) {
            continue;
        }
        let g = numerator.checked_gcd(scale, budget)?;
        numerator = quotient(&numerator, &g, budget)?;
        let remaining = quotient(scale, &g, budget)?;
        if remaining.try_to_u64() != Some(1) {
            denominator = denominator.checked_mul(&remaining, budget)?;
        }
    }
    Ok(BigRational::from_ratio(&numerator, &denominator, budget)?)
}

fn run(
    rows: usize,
    columns: usize,
    entries: &[BigRational],
    supplied: Option<&[FractionFreePivot]>,
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<DenominatorClearedElimination> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    execution.order(2)?;
    if rows == 0 {
        return Err(Error::ZeroExtent(0).into());
    }
    if columns == 0 {
        return Err(Error::ZeroExtent(1).into());
    }
    let count = rows.checked_mul(columns).ok_or(Error::ShapeOverflow)?;
    if entries.len() != count {
        return Err(Error::EntryCountMismatch {
            expected: count,
            actual: entries.len(),
        }
        .into());
    }
    execution.entries(count)?;
    execution.entries(rows)?;
    // Two full row scans, one row-scale output per row, and a conservative
    // reconstruction credit per row for squares (even if singular).
    execution.work(count)?;
    execution.work(count)?;
    execution.work(rows)?;
    if rows == columns {
        execution.work(rows)?;
    }
    let mut integers = execution.reserve(count)?;
    let mut row_scales = execution.reserve(rows)?;
    for row in entries.chunks_exact(columns) {
        let scale = rational_lcm(row.iter(), arithmetic)?;
        for value in row {
            integers.push(clear_rational(value, &scale, arithmetic)?);
        }
        row_scales.push(scale);
    }
    let (pre_bytes, pre_work) = execution.usage();
    let remaining_limits = Limits {
        max_bytes: limits.max_bytes - pre_bytes,
        max_work: limits.max_work - pre_work,
        ..limits
    };
    let (outcome, pivots, eliminated) = match supplied {
        Some(tape) => {
            let checked = replay_fraction_free_integer_elimination(
                rows,
                columns,
                &integers,
                tape,
                remaining_limits,
                arithmetic,
            )?;
            (checked.outcome, Vec::new(), checked.usage)
        }
        None => {
            let result = fraction_free_integer_elimination(
                rows,
                columns,
                &integers,
                remaining_limits,
                arithmetic,
            )?;
            (result.outcome, result.pivots, result.usage)
        }
    };
    let determinant = outcome
        .determinant
        .map(|det| restore_determinant(det, &row_scales, arithmetic))
        .transpose()?;
    Ok(DenominatorClearedElimination {
        outcome: DenominatorClearedOutcome {
            rank: outcome.rank,
            determinant,
        },
        row_scales,
        pivots,
        usage: FractionFreeUsage {
            // The child call was admitted with exactly the remaining limits.
            execution_work: pre_work + eliminated.execution_work,
            requested_bytes: pre_bytes + eliminated.requested_bytes,
            arithmetic_work: arithmetic.work_used() - before.0,
            arithmetic_requested_bytes: arithmetic.bytes_used() - before.1,
        },
    })
}

/// Clear each row's denominators by its positive LCM, then compute exact rank
/// and (for square input) the canonical rational determinant.
///
/// Input is a positive-dimensional rectangular row-major matrix. All phases
/// share the supplied arithmetic budget; coordinate work and buffer requests
/// are cumulative across preprocessing and integer elimination. This opt-in
/// route can fail on large intermediate LCMs or minors even if another
/// rational elimination path would succeed. No inverse or solve is produced.
pub fn denominator_cleared_elimination(
    rows: usize,
    columns: usize,
    entries: &[BigRational],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<DenominatorClearedElimination> {
    run(rows, columns, entries, None, limits, arithmetic)
}

/// Recompute all row scales from trusted rational entries, replay the supplied
/// integral pivots and restore the original rational determinant.
pub fn replay_denominator_cleared_elimination(
    rows: usize,
    columns: usize,
    entries: &[BigRational],
    pivots: &[FractionFreePivot],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<DenominatorClearedReplay> {
    let checked = run(rows, columns, entries, Some(pivots), limits, arithmetic)?;
    Ok(DenominatorClearedReplay {
        outcome: checked.outcome,
        row_scales: checked.row_scales,
        usage: checked.usage,
    })
}
