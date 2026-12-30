//! Exact mixed-storage rational networks through primitive integer CRT.
use super::{
    LabeledSparseIntegerTensor, ModularIntegerNetworkError, ModularSparseIntegerNetworkExecution,
    ModularSparseIntegerNetworkLimits, SparseNetworkOrder,
    modular_integer::{
        Prepared, execute_sparse_numeric, prepare_sparse_geometry, validate_fields,
        verify_sparse_numeric,
    },
};
use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget, Limits, PrimeField},
    network_plan::{NetworkIndex, NetworkPlanError},
    rational_scale::{
        RationalScaleError, admit_rational, exact_quotient, integer_content,
        primitive_rational_coefficient, rational_lcm,
    },
};
use std::{cmp::Ordering, error, fmt};

/// Borrowed exact coefficients of one mixed-storage tensor. Sparse
/// offsets are flat, sorted, distinct and nonzero; dense storage has one
/// coefficient per physical row-major position.
#[derive(Clone, Copy, Debug)]
pub enum ExactNetworkEntries<'a> {
    DenseInteger(&'a [BigInt]),
    SparseInteger(&'a [(usize, BigInt)]),
    DenseRational(&'a [BigRational]),
    SparseRational(&'a [(usize, BigRational)]),
}

/// Borrowed dense or sparse integer/rational tensor with explicit labels
/// and physical extents. All four storage kinds can coexist in one network.
#[derive(Clone, Copy, Debug)]
pub struct LabeledExactTensor<'a> {
    pub labels: &'a [usize],
    pub extents: &'a [usize],
    pub entries: ExactNetworkEntries<'a>,
}

/// Exact mixed-storage rational network, represented without constructing
/// a potentially enormous common denominator. For each nonzero original
/// factor let L be its denominator LCM, N its cleared integer coefficients
/// and c the positive gcd of those coefficients. Its primitive coefficients
/// are N/c and its scale is c/L. The compact result represents
///
/// `output = numerator.entries * product(scales)`.
///
/// The numerator is a certified sparse integer output: omitted coordinates
/// are zero. No output ratio need be formed until requested. A zero input
/// factor, after complete admission, uses all-zero primitive factors and
/// unit scales; the original contraction is known to be zero.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalNetworkExecution {
    pub numerator: ModularSparseIntegerNetworkExecution,
    pub scales: Vec<BigRational>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Resource accounting from independent trusted-input replay of a mixed
/// rational certificate. Constructor counters are never trusted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularRationalNetworkVerification {
    pub multiplied_pairs: u128,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Canonically reduced sparse rational coordinates materialized from a
/// compact network result. Shape and labels remain in the original result.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRationalNetworkMaterialization {
    pub entries: Vec<(usize, BigRational)>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Failure of a checked rational network pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularRationalNetworkError {
    Storage(TensorError),
    Scale(RationalScaleError),
    Network(ModularIntegerNetworkError),
    ScaleCountMismatch { expected: usize, actual: usize },
    ScaleMismatch { factor: usize },
}
impl From<TensorError> for ModularRationalNetworkError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<BigIntError> for ModularRationalNetworkError {
    fn from(e: BigIntError) -> Self {
        Self::Scale(e.into())
    }
}
impl From<RationalScaleError> for ModularRationalNetworkError {
    fn from(e: RationalScaleError) -> Self {
        Self::Scale(e)
    }
}
impl From<ModularIntegerNetworkError> for ModularRationalNetworkError {
    fn from(e: ModularIntegerNetworkError) -> Self {
        Self::Network(e)
    }
}
impl From<NetworkPlanError> for ModularRationalNetworkError {
    fn from(e: NetworkPlanError) -> Self {
        Self::Network(e.into())
    }
}
impl fmt::Display for ModularRationalNetworkError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(out),
            Self::Scale(e) => e.fmt(out),
            Self::Network(e) => e.fmt(out),
            Self::ScaleCountMismatch { expected, actual } => write!(
                out,
                "expected {expected} rational factor scales, received {actual}"
            ),
            Self::ScaleMismatch { factor } => {
                write!(out, "rational factor scale mismatch at input {factor}")
            }
        }
    }
}
impl error::Error for ModularRationalNetworkError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Scale(e) => Some(e),
            Self::Network(e) => Some(e),
            Self::ScaleCountMismatch { .. } | Self::ScaleMismatch { .. } => None,
        }
    }
}
type Result<T> = std::result::Result<T, ModularRationalNetworkError>;

trait ExactCoefficient {
    fn zero(&self) -> bool;
    fn admit(&self, integer: &BigIntBudget) -> Result<()>;
}
impl ExactCoefficient for BigInt {
    fn zero(&self) -> bool {
        self.is_zero()
    }
    fn admit(&self, integer: &BigIntBudget) -> Result<()> {
        if self.limb_len() > integer.limits().max_limbs {
            Err(BigIntError::LimbLimit.into())
        } else {
            Ok(())
        }
    }
}
impl ExactCoefficient for BigRational {
    fn zero(&self) -> bool {
        self.is_zero()
    }
    fn admit(&self, integer: &BigIntBudget) -> Result<()> {
        Ok(admit_rational(self, integer)?)
    }
}

fn admit_dense<T: ExactCoefficient>(
    values: &[T],
    volume: usize,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<usize> {
    budget.entries(volume)?;
    if values.len() != volume {
        return Err(TensorError::EntryCountMismatch {
            expected: volume,
            actual: values.len(),
        }
        .into());
    }
    budget.work(volume)?;
    let mut n = 0usize;
    for v in values {
        v.admit(integer)?;
        n += usize::from(!v.zero());
    }
    Ok(n)
}
fn admit_sparse<T: ExactCoefficient>(
    values: &[(usize, T)],
    volume: usize,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<usize> {
    budget.entries(values.len())?;
    budget.loop_work(values.len(), 3)?;
    let mut previous = None;
    for (offset, v) in values {
        let offset = *offset;
        if offset >= volume {
            return Err(TensorError::LinearOffsetOutOfRange { offset, volume }.into());
        }
        if v.zero() {
            return Err(TensorError::ExplicitZero(offset).into());
        }
        v.admit(integer)?;
        if let Some(old) = previous {
            if old == offset {
                return Err(TensorError::DuplicateCoordinate(offset).into());
            }
            if old > offset {
                return Err(TensorError::UnsortedCoordinate {
                    previous: old,
                    current: offset,
                }
                .into());
            }
        }
        previous = Some(offset);
    }
    Ok(values.len())
}

fn admit_inputs(
    inputs: &[LabeledExactTensor<'_>],
    limits: ModularSparseIntegerNetworkLimits,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<Vec<usize>> {
    if inputs.is_empty() {
        return Err(NetworkPlanError::EmptyNetwork.into());
    }
    if inputs.len() > limits.network.planning.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count: inputs.len(),
            limit: limits.network.planning.max_tensors,
        }
        .into());
    }
    budget.work(inputs.len())?;
    let mut nonzeros = budget.reserve(inputs.len())?;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.extents.len();
        if input.labels.len() != rank {
            return Err(ModularIntegerNetworkError::Prime(
                super::PrimeNetworkError::AxisCountMismatch {
                    tensor,
                    labels: input.labels.len(),
                    axes: rank,
                },
            )
            .into());
        }
        budget.order(rank)?;
        budget.work(rank)?;
        let mut volume = 1usize;
        for (axis, &extent) in input.extents.iter().enumerate() {
            if extent == 0 {
                return Err(TensorError::ZeroExtent(axis).into());
            }
            volume = volume
                .checked_mul(extent)
                .ok_or(TensorError::ShapeOverflow)?;
        }
        let n = match input.entries {
            ExactNetworkEntries::DenseInteger(values) => {
                admit_dense(values, volume, budget, integer)?
            }
            ExactNetworkEntries::SparseInteger(values) => {
                admit_sparse(values, volume, budget, integer)?
            }
            ExactNetworkEntries::DenseRational(values) => {
                admit_dense(values, volume, budget, integer)?
            }
            ExactNetworkEntries::SparseRational(values) => {
                admit_sparse(values, volume, budget, integer)?
            }
        };
        nonzeros.push(n);
    }
    Ok(nonzeros)
}

enum ClearedStorage<'a> {
    Borrowed(&'a [(usize, BigInt)]),
    Owned(Vec<(usize, BigInt)>),
}
impl ClearedStorage<'_> {
    fn entries(&self) -> &[(usize, BigInt)] {
        match self {
            Self::Borrowed(v) => v,
            Self::Owned(v) => v,
        }
    }
}

fn primitive_integer<'a>(
    entries: impl Iterator<Item = (usize, &'a BigInt)> + Clone,
    borrowed: Option<&'a [(usize, BigInt)]>,
    count: usize,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(ClearedStorage<'a>, BigRational)> {
    let content = integer_content(entries.clone().map(|(_, x)| x), integer)?;
    let scale = BigRational::from_integer(&content, integer)?;
    if let Some(values) = borrowed.filter(|_| content.try_to_u64() == Some(1)) {
        return Ok((ClearedStorage::Borrowed(values), scale));
    }
    budget.work(count)?;
    let mut values = budget.reserve(count)?;
    for (i, x) in entries {
        values.push((i, exact_quotient(x, &content, integer)?));
    }
    Ok((ClearedStorage::Owned(values), scale))
}
fn primitive_rational<'a>(
    all: impl Iterator<Item = &'a BigRational>,
    nonzero: impl Iterator<Item = (usize, &'a BigRational)> + Clone,
    count: usize,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(ClearedStorage<'a>, BigRational)> {
    // For reduced fractions n_j/d_j with L=lcm(d_j), the gcd of
    // n_j*(L/d_j) equals gcd(n_j). For p|L, a denominator with
    // maximal p-valuation has a p-unit numerator, proving both gcd
    // valuations zero; for p not dividing L, multiplying by L/d_j
    // leaves every numerator valuation unchanged. Thus divide content
    // first rather than allocating oversized cleared integers.
    let content = integer_content(nonzero.clone().map(|(_, x)| x.numerator()), integer)?;
    let lcm = rational_lcm(all, integer)?;
    budget.work(count)?;
    let mut cleared = budget.reserve(count)?;
    for (i, x) in nonzero {
        cleared.push((
            i,
            primitive_rational_coefficient(x, &lcm, &content, integer)?,
        ));
    }
    let scale = BigRational::from_ratio(&content, &lcm, integer)?;
    Ok((ClearedStorage::Owned(cleared), scale))
}

struct Cleared<'a> {
    factors: Vec<ClearedStorage<'a>>,
    scales: Vec<BigRational>,
}
fn clear_inputs<'a>(
    inputs: &[LabeledExactTensor<'a>],
    counts: Vec<usize>,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<Cleared<'a>> {
    let mut factors = budget.reserve(inputs.len())?;
    let mut scales = budget.reserve(inputs.len())?;
    budget.work(inputs.len())?;
    if counts.contains(&0) {
        // A literal zero factor annihilates the contraction. Every input
        // was admitted above; the sparse integer core still verifies the
        // trusted shape topology and schedule using all-empty surrogates.
        let one = BigInt::from_u64(1, integer)?;
        for _ in inputs {
            factors.push(ClearedStorage::Borrowed(&[]));
            scales.push(BigRational::from_integer(&one, integer)?);
        }
    } else {
        for (input, count) in inputs.iter().zip(counts) {
            let (factor, scale) = match input.entries {
                ExactNetworkEntries::DenseInteger(values) => {
                    // Both filtered passes scan the full borrowed dense buffer,
                    // including entries that are zero and never materialized.
                    budget.loop_work(values.len(), 2)?;
                    primitive_integer(
                        values.iter().enumerate().filter(|(_, v)| !v.is_zero()),
                        None,
                        count,
                        budget,
                        integer,
                    )?
                }
                ExactNetworkEntries::SparseInteger(values) => primitive_integer(
                    values.iter().map(|(i, v)| (*i, v)),
                    Some(values),
                    count,
                    budget,
                    integer,
                )?,
                ExactNetworkEntries::DenseRational(values) => {
                    budget.loop_work(values.len(), 2)?;
                    primitive_rational(
                        values.iter(),
                        values.iter().enumerate().filter(|(_, v)| !v.is_zero()),
                        count,
                        budget,
                        integer,
                    )?
                }
                ExactNetworkEntries::SparseRational(values) => primitive_rational(
                    values.iter().map(|(_, v)| v),
                    values.iter().map(|(i, v)| (*i, v)),
                    count,
                    budget,
                    integer,
                )?,
            };
            factors.push(factor);
            scales.push(scale);
        }
    }
    Ok(Cleared { factors, scales })
}

fn labeled_cleared<'a>(
    inputs: &'a [LabeledExactTensor<'a>],
    cleared: &'a Cleared<'a>,
    budget: &mut ExecutionBudget,
) -> Result<Vec<LabeledSparseIntegerTensor<'a>>> {
    budget.work(inputs.len())?;
    let mut labeled = budget.reserve(inputs.len())?;
    labeled.extend(inputs.iter().zip(&cleared.factors).map(|(input, factor)| {
        LabeledSparseIntegerTensor {
            labels: input.labels,
            extents: input.extents,
            entries: factor.entries(),
        }
    }));
    Ok(labeled)
}
fn prepare_mixed(
    indices: &[NetworkIndex],
    inputs: &[LabeledExactTensor<'_>],
    order: SparseNetworkOrder<'_>,
    fields: &[PrimeField],
    limits: ModularSparseIntegerNetworkLimits,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<(Vec<usize>, Prepared)> {
    let counts = admit_inputs(inputs, limits, budget, integer)?;
    budget.work(inputs.len())?;
    let mut labels = budget.reserve(inputs.len())?;
    labels.extend(inputs.iter().map(|x| x.labels));
    let prepared = prepare_sparse_geometry(
        indices,
        &labels,
        inputs.iter().map(|x| (x.labels, x.extents)),
        order,
        limits,
        budget,
        counts.contains(&0),
    )?;
    validate_fields(fields, limits.max_primes, budget)?;
    Ok((counts, prepared))
}

/// Reconstruct an exact mixed-storage rational network without multiplying
/// the factor scale product. Each factor is denominator-cleared and its
/// common integer content removed once; the primitive sparse network is
/// evaluated via the exact integer CRT constructor. The result is compact
/// and its scales are positive exact rationals. A dense input is scanned
/// and converted to sparse nonzeros, never causing sparse inputs or outputs
/// to densify. Clearing and numeric computation share cumulative explicit
/// and integer limits. Geometry and fields are checked before clearing;
/// the compiled topology and same mutable budget feed the numeric core.
pub fn execute_modular_rational_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledExactTensor<'_>],
    order: SparseNetworkOrder<'_>,
    fields: &[PrimeField],
    limits: ModularSparseIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalNetworkExecution> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    let (counts, prepared) =
        prepare_mixed(indices, inputs, order, fields, limits, &mut budget, integer)?;
    let cleared = clear_inputs(inputs, counts, &mut budget, integer)?;
    let labeled = labeled_cleared(inputs, &cleared, &mut budget)?;
    let numerator = execute_sparse_numeric(&labeled, prepared, fields, &mut budget, integer)?;
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularRationalNetworkExecution {
        numerator,
        scales: cleared.scales,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Independently replay a compact rational network certificate against its
/// original trusted mixed operands. Re-derive each canonical positive
/// factor scale and the primitive integer coefficients, then verify the
/// complete sparse CRT numerator certificate (including omitted zeros).
/// No caller-supplied scale or representative is substituted for trusted
/// input arithmetic. No denominator product or per-output fraction need
/// be constructed by this verifier.
pub fn verify_modular_rational_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledExactTensor<'_>],
    candidate: &ModularRationalNetworkExecution,
    limits: ModularSparseIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalNetworkVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    if candidate.scales.len() != inputs.len() {
        return Err(ModularRationalNetworkError::ScaleCountMismatch {
            expected: inputs.len(),
            actual: candidate.scales.len(),
        });
    }
    let (counts, prepared) = prepare_mixed(
        indices,
        inputs,
        SparseNetworkOrder::Plan(&candidate.numerator.plan),
        &candidate.numerator.accepted_fields,
        limits,
        &mut budget,
        integer,
    )?;
    let cleared = clear_inputs(inputs, counts, &mut budget, integer)?;
    budget.work(inputs.len())?;
    for (factor, (actual, expected)) in candidate.scales.iter().zip(&cleared.scales).enumerate() {
        // BigRational is canonical; two bounded integer component
        // comparisons establish exact equality without cross-products.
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
            return Err(ModularRationalNetworkError::ScaleMismatch { factor });
        }
    }
    let labeled = labeled_cleared(inputs, &cleared, &mut budget)?;
    let replay = verify_sparse_numeric(
        &labeled,
        &prepared,
        &candidate.numerator,
        &mut budget,
        integer,
    )?;
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularRationalNetworkVerification {
        multiplied_pairs: replay.multiplied_pairs,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

// Keep the globally cross-cancelled scale factors separate: the product of
// the remaining denominators may exceed the limb cap even when an output
// numerator cancels much of it. Never form that product before cancellation.
fn admit_scales(
    scales: &[BigRational],
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<(usize, usize)> {
    budget.entries(scales.len())?;
    budget.work(scales.len())?;
    let mut n_count = 0usize;
    let mut d_count = 0usize;
    for scale in scales {
        admit_rational(scale, integer)?;
        if scale.is_zero() || scale.is_negative() {
            return Err(RationalScaleError::NonpositiveScale.into());
        }
        n_count += usize::from(scale.numerator().try_to_u64() != Some(1));
        d_count += usize::from(scale.denominator().try_to_u64() != Some(1));
    }
    Ok((n_count, d_count))
}
struct FactoredScale {
    // All numerator scale factors are coprime to every denominator factor
    // after cross-cancellation. Their product must divide every nonzero
    // reduced output numerator, so forming it once cannot cause a false
    // limb failure for an otherwise representable nonzero output.
    numerator_product: BigInt,
    denominators: Vec<BigInt>,
}
impl FactoredScale {
    fn new(
        scales: &[BigRational],
        counts: (usize, usize),
        budget: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<Self> {
        let mut numerators = budget.reserve(counts.0)?;
        let mut denominators = budget.reserve(counts.1)?;
        budget.work(scales.len())?;
        for scale in scales {
            if scale.numerator().try_to_u64() != Some(1) {
                numerators.push(scale.numerator().checked_clone(integer)?);
            }
            if scale.denominator().try_to_u64() != Some(1) {
                denominators.push(scale.denominator().checked_clone(integer)?);
            }
        }
        // Cancel all cross factors before any large product. A later
        // division cannot introduce a previously absent common divisor.
        for n in &mut numerators {
            for d in &mut denominators {
                budget.work(1)?;
                if n.try_to_u64() == Some(1) {
                    break;
                }
                if d.try_to_u64() == Some(1) {
                    continue;
                }
                let g = n.checked_gcd(d, integer)?;
                if g.try_to_u64() != Some(1) {
                    *n = exact_quotient(n, &g, integer)?;
                    *d = exact_quotient(d, &g, integer)?;
                }
            }
        }
        budget.work(numerators.len())?;
        let mut numerator_product = BigInt::from_u64(1, integer)?;
        for n in numerators {
            if n.try_to_u64() != Some(1) {
                numerator_product = numerator_product.checked_mul(&n, integer)?;
            }
        }
        budget.work(denominators.len())?;
        denominators.retain(|d| d.try_to_u64() != Some(1));
        // If a conservative sum-of-limb-counts bound proves the denominator
        // product fits, aggregate once. Otherwise retain factored scales
        // and allow individual coordinate cancellation before multiplication.
        budget.work(denominators.len())?;
        let limb_sum = denominators
            .iter()
            .try_fold(0usize, |s, d| s.checked_add(d.limb_len()));
        if denominators.len() > 1 && limb_sum.is_some_and(|s| s <= integer.limits().max_limbs) {
            budget.work(denominators.len())?;
            let mut product = BigInt::from_u64(1, integer)?;
            for d in &denominators {
                product = product.checked_mul(d, integer)?;
            }
            denominators.clear();
            denominators.push(product);
        }
        Ok(Self {
            numerator_product,
            denominators,
        })
    }
    fn apply(
        &self,
        value: &BigInt,
        budget: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<BigRational> {
        if value.is_zero() {
            return Ok(BigRational::zero(integer)?);
        }
        let negative = value.is_negative();
        let mut numerator = value.checked_clone(integer)?.into_abs();
        let mut denominator = BigInt::from_u64(1, integer)?;
        for d in &self.denominators {
            budget.work(1)?;
            if numerator.try_to_u64() == Some(1) {
                denominator = denominator.checked_mul(d, integer)?;
                continue;
            }
            let g = numerator.checked_gcd(d, integer)?;
            if g.try_to_u64() == Some(1) {
                denominator = denominator.checked_mul(d, integer)?;
            } else {
                numerator = exact_quotient(&numerator, &g, integer)?;
                let remaining = exact_quotient(d, &g, integer)?;
                if remaining.try_to_u64() != Some(1) {
                    denominator = denominator.checked_mul(&remaining, integer)?;
                }
            }
        }
        if self.numerator_product.try_to_u64() != Some(1) {
            numerator = numerator.checked_mul(&self.numerator_product, integer)?;
        }
        if negative {
            numerator = numerator.into_negated();
        }
        Ok(BigRational::from_ratio(&numerator, &denominator, integer)?)
    }
}

/// Materialize canonical rational coordinates on request. First cancel
/// common factors between all positive scale numerators/denominators;
/// then cancel each signed primitive output numerator against remaining
/// denominator factors *before* multiplying those factors. Thus
/// canceling products need never exceed the checked limb cap merely
/// because an intermediate unreduced common denominator is huge.
/// This checks compact shape/scale/offset admission, but is not a
/// mathematical certificate verifier against original operands: call
/// [verify_modular_rational_network] separately for untrusted evidence.
pub fn materialize_modular_rational_network(
    candidate: &ModularRationalNetworkExecution,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<ModularRationalNetworkMaterialization> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits);
    let expected = candidate
        .numerator
        .plan
        .steps
        .len()
        .checked_add(1)
        .ok_or(TensorError::ShapeOverflow)?;
    if candidate.scales.len() != expected {
        return Err(ModularRationalNetworkError::ScaleCountMismatch {
            expected,
            actual: candidate.scales.len(),
        });
    }
    let extents = &candidate.numerator.output_extents;
    budget.order(extents.len())?;
    budget.work(extents.len())?;
    if extents.len() != candidate.numerator.plan.output_labels.len() {
        return Err(ModularIntegerNetworkError::OutputShapeMismatch.into());
    }
    let mut volume = 1usize;
    for (axis, &extent) in extents.iter().enumerate() {
        if extent == 0 {
            return Err(TensorError::ZeroExtent(axis).into());
        }
        volume = volume
            .checked_mul(extent)
            .ok_or(TensorError::ShapeOverflow)?;
    }
    if volume as u128 != candidate.numerator.plan.output_entries {
        return Err(ModularIntegerNetworkError::OutputShapeMismatch.into());
    }
    admit_sparse(&candidate.numerator.entries, volume, &mut budget, integer)?;
    let scale_counts = admit_scales(&candidate.scales, &mut budget, integer)?;
    let mut entries = budget.reserve(candidate.numerator.entries.len())?;
    budget.work(candidate.numerator.entries.len())?;
    // Empty support needs no scale arithmetic after complete admission.
    // In particular, do not multiply scales whose product cannot fit
    // when the exact rational output is zero.
    if !candidate.numerator.entries.is_empty() {
        let scale = FactoredScale::new(&candidate.scales, scale_counts, &mut budget, integer)?;
        for (offset, value) in &candidate.numerator.entries {
            entries.push((*offset, scale.apply(value, &mut budget, integer)?));
        }
    }
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularRationalNetworkMaterialization {
        entries,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
