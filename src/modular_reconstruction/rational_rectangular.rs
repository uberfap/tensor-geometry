//! Exact rational affine systems through primitive joint row clearing.
use super::{
    ModularAffineSolutions, ModularRectangularSolve, ModularRectangularSolveError,
    ModularRectangularSolveLimits, ModularRectangularSystem,
    rectangular_solve::{
        materialize_with_budget, solve_rectangular_numeric, validate_rectangular_fields,
        verify_with_budget,
    },
};
use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget, Limits, PrimeField},
    rational_scale::{
        RationalScaleError, admit_rational, integer_content, primitive_rational_coefficient,
        rational_lcm,
    },
};
use std::{cmp::Ordering, error, fmt};

/// Borrowed dense arbitrary-precision rational coefficient matrix and
/// optional block of right-hand sides, in row-major order. Positive
/// numbers of rows and columns are required; rhs_columns=0 asks for
/// rank/kernel without RHS coordinates.
#[derive(Clone, Copy, Debug)]
pub struct ModularRationalRectangularSystem<'a> {
    pub rows: usize,
    pub columns: usize,
    pub coefficient: &'a [BigRational],
    pub rhs_columns: usize,
    pub rhs: &'a [BigRational],
}

/// Complete compact rational affine certificate. Each original equation row
/// (coefficient and RHS together) equals its primitive integer row times
/// the corresponding positive row_scales fraction. Multiplication by
/// these invertible scales preserves rank, kernel, solution sets and first
/// failed row labels. The integer witness contains rational coordinates
/// for the original system, not a row-scaled unknown vector.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalRectangularSolve {
    pub integer: ModularRectangularSolve,
    pub row_scales: Vec<BigRational>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Independent trusted-input rank/affine certificate verification costs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularRationalRectangularVerification {
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Verified full kernel/particular vectors in the original variable order.
/// Coordinates retain the positive common denominator of the compact
/// witness; row scales never need to be multiplied into these coordinates.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalAffineMaterialization {
    pub affine: ModularAffineSolutions,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Failure to complete a rational rectangular CRT operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularRationalRectangularError {
    Storage(TensorError),
    Scale(RationalScaleError),
    Integer(ModularRectangularSolveError),
    RowScaleCountMismatch { expected: usize, actual: usize },
    RowScaleMismatch { row: usize },
}
impl From<TensorError> for ModularRationalRectangularError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<BigIntError> for ModularRationalRectangularError {
    fn from(e: BigIntError) -> Self {
        Self::Scale(e.into())
    }
}
impl From<RationalScaleError> for ModularRationalRectangularError {
    fn from(e: RationalScaleError) -> Self {
        Self::Scale(e)
    }
}
impl From<ModularRectangularSolveError> for ModularRationalRectangularError {
    fn from(e: ModularRectangularSolveError) -> Self {
        Self::Integer(e)
    }
}
impl fmt::Display for ModularRationalRectangularError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(out),
            Self::Scale(e) => e.fmt(out),
            Self::Integer(e) => e.fmt(out),
            Self::RowScaleCountMismatch { expected, actual } => write!(
                out,
                "expected {expected} rational row scales, received {actual}"
            ),
            Self::RowScaleMismatch { row } => {
                write!(out, "rational row scale mismatch at row {row}")
            }
        }
    }
}
impl error::Error for ModularRationalRectangularError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Scale(e) => Some(e),
            Self::Integer(e) => Some(e),
            Self::RowScaleMismatch { .. } | Self::RowScaleCountMismatch { .. } => None,
        }
    }
}
type Result<T> = std::result::Result<T, ModularRationalRectangularError>;

pub(super) fn admit_system(
    system: ModularRationalRectangularSystem<'_>,
    execution: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<()> {
    execution.order(2)?;
    if system.rows == 0 {
        return Err(TensorError::ZeroExtent(0).into());
    }
    if system.columns == 0 {
        return Err(TensorError::ZeroExtent(1).into());
    }
    let ac = system
        .rows
        .checked_mul(system.columns)
        .ok_or(TensorError::ShapeOverflow)?;
    let bc = system
        .rows
        .checked_mul(system.rhs_columns)
        .ok_or(TensorError::ShapeOverflow)?;
    for (count, actual) in [(ac, system.coefficient.len()), (bc, system.rhs.len())] {
        execution.entries(count)?;
        if count != actual {
            return Err(TensorError::EntryCountMismatch {
                expected: count,
                actual,
            }
            .into());
        }
    }
    execution.work(ac.checked_add(bc).ok_or(TensorError::ShapeOverflow)?)?;
    for v in system.coefficient.iter().chain(system.rhs) {
        admit_rational(v, integer)?;
    }
    Ok(())
}

pub(super) struct ClearedRows {
    pub(super) a: Vec<BigInt>,
    b: Vec<BigInt>,
    pub(super) scales: Vec<BigRational>,
}
impl ClearedRows {
    fn system(&self, source: ModularRationalRectangularSystem<'_>) -> ModularRectangularSystem<'_> {
        ModularRectangularSystem {
            rows: source.rows,
            columns: source.columns,
            coefficient: &self.a,
            rhs_columns: source.rhs_columns,
            rhs: &self.b,
        }
    }
}

pub(super) fn clear_rows(
    system: ModularRationalRectangularSystem<'_>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ClearedRows> {
    let mut a = execution.reserve(system.coefficient.len())?;
    let mut b = execution.reserve(system.rhs.len())?;
    let mut scales = execution.reserve(system.rows)?;
    execution.work(system.rows)?;
    for i in 0..system.rows {
        let ar = &system.coefficient[i * system.columns..(i + 1) * system.columns];
        let br = &system.rhs[i * system.rhs_columns..(i + 1) * system.rhs_columns];
        let row = ar.iter().chain(br);
        execution.work(
            ar.len()
                .checked_add(br.len())
                .ok_or(TensorError::ShapeOverflow)?,
        )?;
        // Canonical raw numerator gcd equals the cleared content, so
        // remove it before multiplying the denominators' LCM.
        let content = integer_content(row.clone().map(BigRational::numerator), integer)?;
        if content.is_zero() {
            let one = BigInt::from_u64(1, integer)?;
            scales.push(BigRational::from_integer(&one, integer)?);
            a.extend(std::iter::repeat_with(BigInt::zero).take(ar.len()));
            b.extend(std::iter::repeat_with(BigInt::zero).take(br.len()));
            continue;
        }
        let lcm = rational_lcm(row, integer)?;
        for v in ar {
            a.push(primitive_rational_coefficient(v, &lcm, &content, integer)?);
        }
        for v in br {
            b.push(primitive_rational_coefficient(v, &lcm, &content, integer)?);
        }
        scales.push(BigRational::from_ratio(&content, &lcm, integer)?);
    }
    Ok(ClearedRows { a, b, scales })
}

/// Certify exact rank, full kernel and mixed-consistency affine solutions
/// of a positive-shape rational system using the checked integer modular
/// solver. For each entire augmented row, clear canonical denominators and
/// remove positive numerator content before multiplying. Zero rows use
/// positive unit scale. Every input and field is admitted first, and one
/// cumulative execution/integer budget covers scaling and numeric solve.
/// No partial result is returned on insufficient precision.
pub fn solve_modular_rational_rectangular_system(
    system: ModularRationalRectangularSystem<'_>,
    fields: &[PrimeField],
    limits: ModularRectangularSolveLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalRectangularSolve> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits.execution);
    admit_system(system, &mut execution, integer)?;
    validate_rectangular_fields(fields, limits.max_primes, &mut execution)?;
    let cleared = clear_rows(system, &mut execution, integer)?;
    let inner = solve_rectangular_numeric(
        cleared.system(system),
        fields,
        limits,
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalRectangularSolve {
        integer: inner,
        row_scales: cleared.scales,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

fn trusted_rows(
    system: ModularRationalRectangularSystem<'_>,
    candidate: &ModularRationalRectangularSolve,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ClearedRows> {
    admit_system(system, execution, integer)?;
    if candidate.row_scales.len() != system.rows {
        return Err(ModularRationalRectangularError::RowScaleCountMismatch {
            expected: system.rows,
            actual: candidate.row_scales.len(),
        });
    }
    let cleared = clear_rows(system, execution, integer)?;
    execution.work(system.rows)?;
    for (row, (actual, expected)) in candidate.row_scales.iter().zip(&cleared.scales).enumerate() {
        admit_rational(actual, integer)?;
        if actual
            .numerator()
            .checked_cmp(expected.numerator(), integer)?
            != Ordering::Equal
            || actual
                .denominator()
                .checked_cmp(expected.denominator(), integer)?
                != Ordering::Equal
        {
            return Err(ModularRationalRectangularError::RowScaleMismatch { row });
        }
    }
    Ok(cleared)
}

/// Independently clear the original rational augmented rows, compare the
/// canonical row scale evidence, and verify exact rank, kernel, selected
/// row coordinates and every RHS classification using the integer witness.
/// No rank search or CRT reconstruction is repeated. The checked row
/// scaling is invertible over Q, so replay certifies the original system.
pub fn verify_modular_rational_rectangular_solution(
    system: ModularRationalRectangularSystem<'_>,
    candidate: &ModularRationalRectangularSolve,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalRectangularVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits);
    let cleared = trusted_rows(system, candidate, &mut execution, integer)?;
    verify_with_budget(
        cleared.system(system),
        &candidate.integer.solution,
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalRectangularVerification {
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Verify the compact rational witness against its original trusted
/// inputs, then explicitly materialize the full common-denominator
/// kernel and each consistent particular vector. No row scale product
/// or repeated clearing is needed; all stages share one budget.
pub fn materialize_modular_rational_rectangular_solution(
    system: ModularRationalRectangularSystem<'_>,
    candidate: &ModularRationalRectangularSolve,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalAffineMaterialization> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits);
    let cleared = trusted_rows(system, candidate, &mut execution, integer)?;
    let affine = materialize_with_budget(
        cleared.system(system),
        &candidate.integer.solution,
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalAffineMaterialization {
        affine,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
