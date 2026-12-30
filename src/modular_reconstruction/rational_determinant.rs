//! Exact rational determinants through primitive row scales and integer CRT.
use super::{
    ModularIntegerDeterminant, ModularIntegerDeterminantError, ModularIntegerDeterminantLimits,
    ModularRationalRectangularError, ModularRationalRectangularSystem,
    big_determinant::{determinant_with_budget, validate_determinant_fields},
    rational_rectangular::{admit_system, clear_rows},
};
use crate::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget, PrimeField},
    rational_scale::RationalScaleError,
};
use std::{error, fmt};

/// Compact exact signed rational determinant:
/// determinant(A) = integer.determinant * product(row_scales).
/// Each positive canonical scale converts a primitive integer row
/// back to the original rational row. Zero rows use unit scale.
/// No potentially enormous product of scale denominators is formed.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalDeterminant {
    pub order: usize,
    pub integer: ModularIntegerDeterminant,
    pub row_scales: Vec<BigRational>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Failure to complete a rational determinant operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularRationalDeterminantError {
    RowScaling(ModularRationalRectangularError),
    Integer(ModularIntegerDeterminantError),
    Storage(TensorError),
    Scale(RationalScaleError),
    OrderMismatch { expected: usize, actual: usize },
    ScaleCountMismatch { expected: usize, actual: usize },
    ScaleMismatch { row: usize },
}
impl From<ModularRationalRectangularError> for ModularRationalDeterminantError {
    fn from(e: ModularRationalRectangularError) -> Self {
        Self::RowScaling(e)
    }
}
impl From<ModularIntegerDeterminantError> for ModularRationalDeterminantError {
    fn from(e: ModularIntegerDeterminantError) -> Self {
        Self::Integer(e)
    }
}
impl From<TensorError> for ModularRationalDeterminantError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<RationalScaleError> for ModularRationalDeterminantError {
    fn from(e: RationalScaleError) -> Self {
        Self::Scale(e)
    }
}
impl From<BigIntError> for ModularRationalDeterminantError {
    fn from(e: BigIntError) -> Self {
        Self::Scale(e.into())
    }
}
impl fmt::Display for ModularRationalDeterminantError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(out),
            Self::Scale(e) => e.fmt(out),
            Self::RowScaling(e) => e.fmt(out),
            Self::Integer(e) => e.fmt(out),
            other => write!(out, "modular rational determinant: {other:?}"),
        }
    }
}
impl error::Error for ModularRationalDeterminantError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Scale(e) => Some(e),
            Self::RowScaling(e) => Some(e),
            Self::Integer(e) => Some(e),
            _ => None,
        }
    }
}
type Result<T> = std::result::Result<T, ModularRationalDeterminantError>;

fn square_system(order: usize, entries: &[BigRational]) -> ModularRationalRectangularSystem<'_> {
    ModularRationalRectangularSystem {
        rows: order,
        columns: order,
        coefficient: entries,
        rhs_columns: 0,
        rhs: &[],
    }
}

/// Compute a compact exact rational determinant by canonical primitive
/// row clearing and the signed integer determinant CRT. Positive orders
/// and exact row-major shape are required. The supplied fields are all
/// validated before denominator clearing; all stages share cumulative
/// execution and integer budgets.
pub fn determinant_modular_rational_matrix(
    order: usize,
    entries: &[BigRational],
    fields: &[PrimeField],
    limits: ModularIntegerDeterminantLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalDeterminant> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits.execution);
    let system = square_system(order, entries);
    admit_system(system, &mut execution, integer)?;
    validate_determinant_fields(fields, limits.max_primes, &mut execution)?;
    let cleared = clear_rows(system, &mut execution, integer)?;
    let inner = determinant_with_budget(
        order,
        &cleared.a,
        fields,
        limits.max_primes,
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalDeterminant {
        order,
        integer: inner,
        row_scales: cleared.scales,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
