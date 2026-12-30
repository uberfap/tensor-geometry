//! Exact rational determinants through primitive row scales and integer CRT.
use super::{
    ModularIntegerDeterminant, ModularIntegerDeterminantError, ModularIntegerDeterminantLimits,
    ModularRationalRectangularError, ModularRationalRectangularSystem,
    big_determinant::{
        SupportPlan, determinant_prepared, determinant_support_plan, validate_determinant_fields,
        verify_determinant_prepared,
    },
    rational_rectangular::admit_system,
};
use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget, Limits, PrimeField},
    rational_scale::{
        FactoredScale, RationalScaleError, ScaleProductError, admit_rational, admit_scales,
        integer_content, primitive_rational_coefficient, rational_lcm,
    },
};
use std::{cmp::Ordering, error, fmt};

/// Compact exact signed rational determinant:
/// determinant(A) = integer.determinant * product(row_scales).
/// First omit entries outside matched-support diagonal blocks (these
/// cannot affect the determinant); each canonical positive scale
/// converts a primitive integer row back to its retained rational row.
/// A support graph without perfect matching uses all-zero primitive
/// entries and unit scales, since the original determinant is zero.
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

/// Independent rational determinant certificate replay costs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularRationalDeterminantVerification {
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Canonically reduced rational determinant and materialization costs.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalDeterminantMaterialization {
    pub determinant: BigRational,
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
        match e {
            ModularRationalRectangularError::RowScaleCountMismatch { expected, actual } => {
                Self::ScaleCountMismatch { expected, actual }
            }
            ModularRationalRectangularError::RowScaleMismatch { row } => {
                Self::ScaleMismatch { row }
            }
            other => Self::RowScaling(other),
        }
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
impl From<ScaleProductError> for ModularRationalDeterminantError {
    fn from(e: ScaleProductError) -> Self {
        match e {
            ScaleProductError::Storage(e) => Self::Storage(e),
            ScaleProductError::Scale(e) => Self::Scale(e),
        }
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

// Ignore off-block coefficients only after full input admission and an
// exact support proof. This also avoids enormous denominator LCMs on
// entries which are in no nonzero determinant term. For structural zero,
// no denominator clearing is needed at all.
fn clear_supported_rows(
    order: usize,
    entries: &[BigRational],
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(Vec<BigInt>, Vec<BigRational>, Option<SupportPlan>)> {
    let support =
        determinant_support_plan(order, |i, j| !entries[i * order + j].is_zero(), execution)?;
    let mut primitive = Vec::new();
    let mut scales = execution.reserve(order)?;
    if let Some(ref plan) = support {
        primitive = execution.reserve(entries.len())?;
        let (rows, columns) = plan.block_map(order, execution)?;
        for (i, row) in entries.chunks_exact(order).enumerate() {
            execution.loop_work(order, 3)?;
            let retained = row
                .iter()
                .enumerate()
                .filter(|(j, _)| rows[i] == columns[*j])
                .map(|(_, x)| x);
            let content = integer_content(retained.clone().map(BigRational::numerator), integer)?;
            let lcm = rational_lcm(retained, integer)?;
            for (j, value) in row.iter().enumerate() {
                primitive.push(if rows[i] == columns[j] {
                    primitive_rational_coefficient(value, &lcm, &content, integer)?
                } else {
                    BigInt::zero()
                });
            }
            scales.push(BigRational::from_ratio(&content, &lcm, integer)?);
        }
    } else {
        // The numeric core with no support plan has bound and every
        // field residue identically zero. Do not materialize N² zeros.
        execution.work(order)?;
        let one = BigInt::from_u64(1, integer)?;
        for _ in 0..order {
            scales.push(BigRational::from_integer(&one, integer)?);
        }
    }
    Ok((primitive, scales, support))
}

/// Compute a compact exact rational determinant by canonical primitive
/// row clearing of determinant-relevant blocks and signed integer CRT. Positive orders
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
    let (primitive, scales, support) =
        clear_supported_rows(order, entries, &mut execution, integer)?;
    let inner = determinant_prepared(
        order,
        &primitive,
        fields,
        support.as_ref(),
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalDeterminant {
        order,
        integer: inner,
        row_scales: scales,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Recompute the primitive integer rows and the exact positive canonical
/// row scales from trusted inputs, then independently verify the signed
/// determinant by field replay and strict CRT uniqueness. Neither the
/// supplied row scales nor construction counters are trusted. A product
/// of denominators is not needed to verify the factored rational value.
pub fn verify_modular_rational_determinant(
    order: usize,
    entries: &[BigRational],
    candidate: &ModularRationalDeterminant,
    limits: ModularIntegerDeterminantLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalDeterminantVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits.execution);
    if candidate.order != order {
        return Err(ModularRationalDeterminantError::OrderMismatch {
            expected: order,
            actual: candidate.order,
        });
    }
    validate_determinant_fields(
        &candidate.integer.accepted_fields,
        limits.max_primes,
        &mut execution,
    )?;
    admit_system(square_system(order, entries), &mut execution, integer)?;
    if candidate.row_scales.len() != order {
        return Err(ModularRationalDeterminantError::ScaleCountMismatch {
            expected: order,
            actual: candidate.row_scales.len(),
        });
    }
    let (primitive, scales, support) =
        clear_supported_rows(order, entries, &mut execution, integer)?;
    execution.work(order)?;
    for (row, (actual, expected)) in candidate.row_scales.iter().zip(&scales).enumerate() {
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
            return Err(ModularRationalDeterminantError::ScaleMismatch { row });
        }
    }
    verify_determinant_prepared(
        order,
        &primitive,
        &candidate.integer,
        support.as_ref(),
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalDeterminantVerification {
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Materialize a canonical exact rational determinant from its factored
/// primitive witness. All row scales are admitted and checked positive.
/// Cross-cancel every scale factor globally, then cancel the signed
/// determinant against remaining denominator factors before multiplying.
/// A zero determinant needs no scale product. This checks compact shape
/// and scale admission; use [verify_modular_rational_determinant] to
/// independently certify the witness against original inputs.
pub fn materialize_modular_rational_determinant(
    candidate: &ModularRationalDeterminant,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalDeterminantMaterialization> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits);
    execution.order(2)?;
    if candidate.order == 0 {
        return Err(TensorError::ZeroExtent(0).into());
    }
    if candidate.row_scales.len() != candidate.order {
        return Err(ModularRationalDeterminantError::ScaleCountMismatch {
            expected: candidate.order,
            actual: candidate.row_scales.len(),
        });
    }
    let counts = admit_scales(&candidate.row_scales, &mut execution, integer)?;
    let value = &candidate.integer.determinant;
    if value.limb_len() > integer.limits().max_limbs {
        return Err(BigIntError::LimbLimit.into());
    }
    let determinant = if value.is_zero() {
        BigRational::zero(integer)?
    } else {
        FactoredScale::new(&candidate.row_scales, counts, &mut execution, integer)?.apply(
            value,
            &mut execution,
            integer,
        )?
    };
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRationalDeterminantMaterialization {
        determinant,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
