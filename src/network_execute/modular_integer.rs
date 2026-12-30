//! Exact wide integer network outputs from internally evaluated prime fields.

mod sparse;
pub use sparse::{
    LabeledSparseIntegerTensor, ModularSparseIntegerNetworkExecution,
    ModularSparseIntegerNetworkLimits, ModularSparseIntegerNetworkVerification,
    execute_modular_integer_sparse_network, verify_modular_integer_sparse_network,
};
pub(super) use sparse::{execute_sparse_numeric, prepare_sparse_geometry, verify_sparse_numeric};

use std::{borrow::Cow, cmp::Ordering, error, fmt};

use super::{
    DenseNetworkLimits, DenseNetworkOrder, PrimeNetworkError, bind_extents, canonical_permutation,
    checked_plan, paired_axes, prime::Tensor,
};
use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{
        Error as TensorError, ExecutionBudget, PrimeField, Resource,
        prime_tensor::{PrimeDenseTensor, PrimeTensorError},
    },
    modular_reconstruction::{
        BatchMagnitudeBounds, BatchReconstructionError, ModularBatchReconstruction,
    },
    network_plan::{NetworkIndex, NetworkPlan, NetworkPlanError},
};

/// A borrowed signed integer operand, with one label and positive extent per
/// axis and exactly one arbitrary-precision integer per row-major position.
/// The empty extent list denotes a scalar with one entry.
#[derive(Clone, Copy, Debug)]
pub struct LabeledIntegerTensor<'a> {
    pub labels: &'a [usize],
    pub extents: &'a [usize],
    pub entries: &'a [BigInt],
}

/// Limits for one entire multi-prime dense integer calculation.
/// The ordinary scalar-operation cap and execution budget are cumulative
/// across all internally executed fields. Shape planning occurs once.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularIntegerNetworkLimits {
    pub max_primes: usize,
    pub network: DenseNetworkLimits,
}

impl Default for ModularIntegerNetworkLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            network: DenseNetworkLimits::default(),
        }
    }
}

/// A complete signed integer tensor with axes in `plan.output_labels` order.
/// The magnitude bound is derived from the exact trusted inputs; it is not
/// inferred from sampled residues. Diagnostics do not certify elapsed time
/// or resident memory.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularIntegerNetworkExecution {
    pub plan: NetworkPlan,
    pub output_extents: Vec<usize>,
    pub entries: Vec<BigInt>,
    pub magnitude_bound: BigInt,
    pub modulus_product: BigInt,
    pub accepted_fields: Vec<PrimeField>,
    pub scalar_operations: u128,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Resource accounting from independent verification against trusted inputs.
/// Constructor diagnostics are not trusted by the verifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularIntegerNetworkVerification {
    pub scalar_operations: u128,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Failure to complete a strict bounded integer network reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularIntegerNetworkError {
    Prime(PrimeNetworkError),
    Storage(TensorError),
    InputTensor {
        tensor: usize,
        error: PrimeTensorError,
    },
    Arithmetic(BigIntError),
    Reconstruction(BatchReconstructionError),
    DuplicatePrime(u64),
    TooManyPrimes {
        count: usize,
        limit: usize,
    },
    InsufficientModulus,
    ScalarOperationLimit {
        limit: u128,
        required: Option<u128>,
    },
    PlanMismatch,
    /// The proposed output extents or count differ from the trusted plan.
    OutputShapeMismatch,
    /// The proposed evidence differs from the independently derived bound.
    MagnitudeBoundMismatch,
    /// The proposed modulus is not the product of the accepted fields.
    ModulusProductMismatch,
    /// The proposed coordinate lies outside the recomputed bound.
    CoordinateOutOfBound {
        coordinate: usize,
    },
    /// A prime evaluation disagrees with a proposed integer coordinate.
    ResidueMismatch {
        coordinate: usize,
        modulus: u64,
    },
}

impl From<NetworkPlanError> for ModularIntegerNetworkError {
    fn from(value: NetworkPlanError) -> Self {
        Self::Prime(PrimeNetworkError::Planning(value))
    }
}
impl From<PrimeNetworkError> for ModularIntegerNetworkError {
    fn from(value: PrimeNetworkError) -> Self {
        Self::Prime(value)
    }
}
impl From<TensorError> for ModularIntegerNetworkError {
    fn from(value: TensorError) -> Self {
        Self::Storage(value)
    }
}
impl From<BigIntError> for ModularIntegerNetworkError {
    fn from(value: BigIntError) -> Self {
        Self::Arithmetic(value)
    }
}
impl From<BatchReconstructionError> for ModularIntegerNetworkError {
    fn from(value: BatchReconstructionError) -> Self {
        Self::Reconstruction(value)
    }
}
impl fmt::Display for ModularIntegerNetworkError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prime(e) => e.fmt(out),
            Self::Storage(e) => e.fmt(out),
            Self::InputTensor { tensor, error } => {
                write!(out, "prime admission of tensor {tensor}: {error}")
            }
            Self::Arithmetic(e) => e.fmt(out),
            Self::Reconstruction(e) => e.fmt(out),
            other => write!(out, "modular integer network: {other:?}"),
        }
    }
}
impl error::Error for ModularIntegerNetworkError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Prime(e) => Some(e),
            Self::Storage(e) => Some(e),
            Self::InputTensor { error, .. } => Some(error),
            Self::Arithmetic(e) => Some(e),
            Self::Reconstruction(e) => Some(e),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, ModularIntegerNetworkError>;

pub(super) struct Prepared {
    plan: NetworkPlan,
    extents: Vec<usize>,
    volume: usize,
    zero_factor: bool,
    compiled: CompiledSchedule,
}

fn prepare(
    indices: &[NetworkIndex],
    inputs: &[LabeledIntegerTensor<'_>],
    order: DenseNetworkOrder<'_>,
    limits: ModularIntegerNetworkLimits,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<Prepared> {
    let count = inputs.len();
    if count == 0 {
        return Err(NetworkPlanError::EmptyNetwork.into());
    }
    if count > limits.network.planning.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count,
            limit: limits.network.planning.max_tensors,
        }
        .into());
    }
    budget.work(count)?;
    let mut labels = budget.reserve(count)?;
    let mut zero_factor = false;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.extents.len();
        if input.labels.len() != rank {
            return Err(PrimeNetworkError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            }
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
        budget.entries(volume)?;
        if volume != input.entries.len() {
            return Err(TensorError::EntryCountMismatch {
                expected: volume,
                actual: input.entries.len(),
            }
            .into());
        }
        budget.work(volume)?;
        let mut is_zero = true;
        for value in input.entries {
            // Validate even coefficients unused by a later zero shortcut.
            if value.limb_len() > integer.limits().max_limbs {
                return Err(BigIntError::LimbLimit.into());
            }
            is_zero &= value.is_zero();
        }
        zero_factor |= is_zero;
        labels.push(input.labels);
    }
    let plan = checked_plan(
        indices,
        &labels,
        order,
        limits.network.planning,
        budget,
        ModularIntegerNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        inputs.iter().map(|x| (x.labels, x.extents)),
        budget,
        ModularIntegerNetworkError::PlanMismatch,
        |tensor, axis, label, expected, actual| {
            PrimeNetworkError::AxisExtentMismatch {
                tensor,
                axis,
                label,
                expected,
                actual,
            }
            .into()
        },
    )?;
    let compiled = compile_schedule(&labels, &plan, budget)?;
    let peak = usize::try_from(plan.cost.peak_tensor_entries)
        .map_err(|_| TensorError::LimitExceeded(Resource::Entries))?;
    budget.entries(peak)?;
    let volume = usize::try_from(plan.output_entries)
        .map_err(|_| TensorError::LimitExceeded(Resource::Entries))?;
    budget.entries(volume)?;
    budget.order(plan.output_labels.len())?;
    budget.loop_work(plan.output_labels.len(), indices.len())?;
    let mut extents = budget.reserve(plan.output_labels.len())?;
    for label in &plan.output_labels {
        let extent = indices
            .iter()
            .find(|i| i.label == *label)
            .ok_or(ModularIntegerNetworkError::PlanMismatch)?
            .cardinality;
        extents.push(usize::try_from(extent).map_err(|_| TensorError::ShapeOverflow)?);
    }
    Ok(Prepared {
        plan,
        extents,
        volume,
        zero_factor,
        compiled,
    })
}

struct CompiledSchedule {
    contraction_axes: Vec<Vec<(usize, usize)>>,
    final_permutation: Option<Vec<usize>>,
    slots: usize,
}

// Compile the physical axes once after replaying the abstract network plan.
// This also admits intermediate orders before the zero-factor shortcut.
fn compile_schedule(
    labels: &[&[usize]],
    plan: &NetworkPlan,
    budget: &mut ExecutionBudget,
) -> Result<CompiledSchedule> {
    let count = labels
        .len()
        .checked_add(plan.steps.len())
        .ok_or(TensorError::ShapeOverflow)?;
    budget.work(count)?;
    let mut live = budget.reserve(count)?;
    let mut contraction_axes = budget.reserve(plan.steps.len())?;
    live.extend(labels.iter().map(|&l| Some(Cow::Borrowed(l))));
    for step in &plan.steps {
        let left = live[step.pair.left]
            .take()
            .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
        let right = live[step.pair.right]
            .take()
            .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
        let (pairs, output) = paired_axes(&left, &right, budget)?;
        budget.order(output.len())?;
        live.push(Some(Cow::Owned(output)));
        contraction_axes.push(pairs);
    }
    let final_labels = live
        .pop()
        .flatten()
        .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
    let final_permutation = if final_labels.as_ref() == plan.output_labels.as_slice() {
        None
    } else {
        Some(canonical_permutation(
            &final_labels,
            &plan.output_labels,
            budget,
            ModularIntegerNetworkError::PlanMismatch,
        )?)
    };
    Ok(CompiledSchedule {
        contraction_axes,
        final_permutation,
        slots: count,
    })
}

// All operands here are owned prime reductions computed internally; no
// untrusted precompiled axes are accepted. Retain the checked contraction
// kernel and both resource budgets; omit repeated label and pair discovery.
fn execute_compiled<T: Tensor>(
    mut live: Vec<Option<T>>,
    plan: &NetworkPlan,
    compiled: &CompiledSchedule,
    budget: &mut ExecutionBudget,
    mut multiplied_pairs: u128,
) -> Result<(T, u128)> {
    budget.work(plan.steps.len())?;
    for (i, (step, axes)) in plan
        .steps
        .iter()
        .zip(&compiled.contraction_axes)
        .enumerate()
    {
        let left = live[step.pair.left]
            .take()
            .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
        let right = live[step.pair.right]
            .take()
            .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
        let (tensor, joined) = left
            .contract(&right, axes, budget)
            .map_err(|error| PrimeNetworkError::Contraction { step: i, error })?;
        if tensor.shape().volume() as u128 != step.output_entries {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        multiplied_pairs = multiplied_pairs
            .checked_add(joined as u128)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        live.push(Some(tensor));
    }
    let tensor = live
        .pop()
        .flatten()
        .ok_or(ModularIntegerNetworkError::PlanMismatch)?;
    let tensor = match &compiled.final_permutation {
        Some(order) => tensor.permute(order, budget)?,
        None => tensor,
    };
    Ok((tensor, multiplied_pairs))
}

// Assign each summed label to exactly one of its two incident factors.
// For each assignment u of a factor's owned labels, let E_i(u) be the
// maximum absolute entry over all other labels (including open labels).
// For fixed open coordinates, |term| <= product_i E_i(u_i). These u_i
// partition the full set of summed-label assignments, so summing the
// product factors exactly: |output| <= product_i sum_{u_i} E_i(u_i).
// Each factor bound <= its full L1 norm and <= owned_volume * max_entry.
// Taking the minimum of the two opposite orientations is still valid.
fn compute_bound(
    prepared: &Prepared,
    inputs: &[LabeledIntegerTensor<'_>],
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    if prepared.zero_factor {
        return Ok(BigInt::zero());
    }
    let count = inputs.iter().try_fold(0usize, |s, input| {
        s.checked_add(input.labels.len())
            .ok_or(TensorError::ShapeOverflow)
    })?;
    budget.work(count)?;
    let mut occurrences = budget.reserve(count)?;
    for (i, input) in inputs.iter().enumerate() {
        occurrences.extend(input.labels.iter().map(|&label| (label, i)));
    }
    budget.sort_work(count)?;
    occurrences.sort_unstable();
    let first = oriented_bound(inputs, &occurrences, false, budget, integer);
    // A nonnegative product that exceeds the limb cap cannot be smaller
    // than another successfully represented product. Only this specific
    // mathematical size failure can be superseded, not a byte/work failure.
    let first = match first {
        Ok(v) => Some(v),
        Err(ModularIntegerNetworkError::Arithmetic(BigIntError::LimbLimit)) => None,
        Err(e) => return Err(e),
    };
    let second = oriented_bound(inputs, &occurrences, true, budget, integer);
    match (first, second) {
        (Some(a), Ok(b)) => {
            if a.checked_cmp(&b, integer)? == Ordering::Greater {
                Ok(b)
            } else {
                Ok(a)
            }
        }
        (Some(a), Err(ModularIntegerNetworkError::Arithmetic(BigIntError::LimbLimit))) => Ok(a),
        (None, Ok(b)) => Ok(b),
        (_, Err(e)) => Err(e),
    }
}

fn oriented_bound(
    inputs: &[LabeledIntegerTensor<'_>],
    occurrences: &[(usize, usize)],
    reverse: bool,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    let mut bound = BigInt::from_u64(1, integer)?;
    let lookup = ((usize::BITS - occurrences.len().leading_zeros()) as usize).saturating_add(1);
    for (i, input) in inputs.iter().enumerate() {
        budget.loop_work(input.labels.len(), lookup.saturating_mul(2))?;
        let mut owned = budget.reserve(input.labels.len())?;
        let mut groups = 1usize;
        for (&label, &extent) in input.labels.iter().zip(input.extents) {
            let begin = occurrences.partition_point(|&(l, _)| l < label);
            let end = occurrences.partition_point(|&(l, _)| l <= label);
            // Topology has already been checked; each label occurs once or
            // exactly twice, in different input factors.
            let assigned =
                end - begin == 2 && occurrences[if reverse { end - 1 } else { begin }].1 == i;
            owned.push(assigned);
            if assigned {
                groups = groups
                    .checked_mul(extent)
                    .ok_or(TensorError::ShapeOverflow)?;
            }
        }
        budget.entries(groups)?;
        let mut sum = BigInt::zero();
        if groups == input.entries.len() {
            // Every group has one entry, so the exact bound is its L1 norm.
            budget.work(input.entries.len())?;
            for value in input.entries {
                sum = sum.checked_add(&value.checked_clone(integer)?.into_abs(), integer)?;
            }
        } else {
            // Store only references to trusted input maxima, not cloned
            // integers. Each row-major position maps to one dense group.
            let mut maxima: Vec<Option<&BigInt>> = budget.reserve(groups)?;
            budget.work(groups)?;
            maxima.resize(groups, None);
            budget.loop_work(input.entries.len(), input.extents.len().saturating_add(1))?;
            for (offset, value) in input.entries.iter().enumerate() {
                let mut remaining = offset;
                let mut stride = 1usize;
                let mut group = 0usize;
                for (&extent, &is_owned) in input.extents.iter().zip(&owned).rev() {
                    let digit = remaining % extent;
                    remaining /= extent;
                    if is_owned {
                        // Each partial product and coordinate is bounded by
                        // the checked group count <= checked input volume.
                        group += digit * stride;
                        stride *= extent;
                    }
                }
                let slot = &mut maxima[group];
                if match slot {
                    Some(old) => value.checked_cmp_abs(old, integer)? == Ordering::Greater,
                    None => true,
                } {
                    *slot = Some(value);
                }
            }
            budget.work(groups)?;
            for value in maxima {
                let value = value.ok_or(ModularIntegerNetworkError::PlanMismatch)?;
                sum = sum.checked_add(&value.checked_clone(integer)?.into_abs(), integer)?;
            }
        }
        bound = bound.checked_mul(&sum, integer)?;
    }
    Ok(bound)
}

pub(super) fn validate_fields(
    fields: &[PrimeField],
    limit: usize,
    budget: &mut ExecutionBudget,
) -> Result<()> {
    if fields.len() > limit {
        return Err(ModularIntegerNetworkError::TooManyPrimes {
            count: fields.len(),
            limit,
        });
    }
    budget.entries(fields.len())?;
    for (i, &field) in fields.iter().enumerate() {
        budget.work(i + 1)?;
        if fields[..i].contains(&field) {
            return Err(ModularIntegerNetworkError::DuplicatePrime(field.modulus()));
        }
    }
    Ok(())
}

// Choose the shortest sufficient prefix before evaluating any tensor.
fn sufficient_prefix(
    fields: &[PrimeField],
    threshold: &BigInt,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(usize, BigInt)> {
    let mut product = BigInt::from_u64(1, integer)?;
    if product.checked_cmp(threshold, integer)? == Ordering::Greater {
        return Ok((0, product));
    }
    for (i, &field) in fields.iter().enumerate() {
        budget.work(1)?;
        product = product.checked_mul_u64(field.modulus(), integer)?;
        if product.checked_cmp(threshold, integer)? == Ordering::Greater {
            return Ok((i + 1, product));
        }
    }
    Err(ModularIntegerNetworkError::InsufficientModulus)
}

fn scalar_operations(plan: &NetworkPlan, passes: usize, cap: u128) -> Result<u128> {
    let required = if passes == 0 {
        Some(0)
    } else {
        plan.cost
            .multiplications
            .checked_add(plan.cost.additions)
            .and_then(|n| n.checked_mul(passes as u128))
    };
    match required {
        Some(n) if n <= cap => Ok(n),
        other => Err(ModularIntegerNetworkError::ScalarOperationLimit {
            limit: cap,
            required: other,
        }),
    }
}

fn evaluate(
    inputs: &[LabeledIntegerTensor<'_>],
    prepared: &Prepared,
    field: PrimeField,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<PrimeDenseTensor> {
    budget.work(prepared.compiled.slots)?;
    let mut live = budget.reserve(prepared.compiled.slots)?;
    for (tensor, input) in inputs.iter().enumerate() {
        budget.work(input.entries.len())?;
        let mut reduced = budget.reserve(input.entries.len())?;
        for value in input.entries {
            reduced.push(value.mod_u64(field.modulus(), integer)?);
        }
        let tensor = PrimeDenseTensor::from_reduced_owned(field, input.extents, reduced, budget)
            .map_err(|error| ModularIntegerNetworkError::InputTensor { tensor, error })?;
        live.push(Some(tensor));
    }
    let (result, _) = execute_compiled(
        live,
        &prepared.plan,
        &prepared.compiled,
        budget,
        prepared.plan.cost.multiplications,
    )?;
    Ok(result)
}

/// Reconstruct the exact dense signed integer network. The topology,
/// physical extents, schedule, input limbs, and all supplied fields are
/// checked before prime evaluation. A computable product of oriented sums
/// of absolute-entry slice maxima gives a certified common magnitude
/// bound no larger than the product of entry L1 norms; the shortest supplied
/// prime prefix whose product exceeds twice this bound is used.
/// A proved zero factor needs no fields, but all inputs remain validated.
///
/// Both integer and explicit execution budgets include input reductions,
/// all prime contractions, bound and CRT construction, and direct residue
/// replay. The ordinary network planner's separate resource limits apply
/// once, not once per prime. No partial signed result is returned on failure.
pub fn execute_modular_integer_dense_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledIntegerTensor<'_>],
    order: DenseNetworkOrder<'_>,
    fields: &[PrimeField],
    limits: ModularIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerNetworkExecution> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    let prepared = prepare(indices, inputs, order, limits, &mut budget, integer)?;
    validate_fields(fields, limits.max_primes, &mut budget)?;
    let bound = compute_bound(&prepared, inputs, &mut budget, integer)?;
    let threshold = bound.checked_mul_u64(2, integer)?;
    let (passes, modulus_product) = sufficient_prefix(fields, &threshold, &mut budget, integer)?;
    let scalar_operations =
        scalar_operations(&prepared.plan, passes, limits.network.max_scalar_operations)?;
    let mut batch = ModularBatchReconstruction::new(prepared.volume, passes, integer)?;
    for &field in &fields[..passes] {
        let result = evaluate(inputs, &prepared, field, &mut budget, integer)?;
        if result.shape().extents() != prepared.extents || result.entries().len() != prepared.volume
        {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        batch.add_prime(field, result.entries(), integer)?;
    }
    if *batch.modulus_product() != modulus_product {
        return Err(ModularIntegerNetworkError::PlanMismatch);
    }
    let entries = batch.reconstruct_signed(BatchMagnitudeBounds::Uniform(&bound), integer)?;
    let accepted_fields = budget.copy(&fields[..passes])?;
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularIntegerNetworkExecution {
        plan: prepared.plan,
        output_extents: prepared.extents,
        entries,
        magnitude_bound: bound,
        modulus_product,
        accepted_fields,
        scalar_operations,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Independently verify a proposed integer network output against the exact
/// trusted operands. Replays topology, shape, and schedule; recomputes the
/// magnitude bound and product of distinct validated fields; checks every
/// coordinate is bounded; evaluates the original network over each field;
/// then directly compares each proposed coordinate modulo that prime.
///
/// No CRT representatives, retained observations, or constructor counters
/// are trusted by this verifier, and no reconstruction algorithm is rerun.
/// The field contraction implementation is shared with the constructor.
/// A successful verification proves the complete exact integer output by
/// the strict common bound and CRT uniqueness. It does not certify the
/// original scalar operation or allocation diagnostics.
pub fn verify_modular_integer_dense_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledIntegerTensor<'_>],
    candidate: &ModularIntegerNetworkExecution,
    limits: ModularIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerNetworkVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    let prepared = prepare(
        indices,
        inputs,
        DenseNetworkOrder::Plan(&candidate.plan),
        limits,
        &mut budget,
        integer,
    )?;
    validate_fields(&candidate.accepted_fields, limits.max_primes, &mut budget)?;
    if candidate.output_extents != prepared.extents || candidate.entries.len() != prepared.volume {
        return Err(ModularIntegerNetworkError::OutputShapeMismatch);
    }
    let bound = compute_bound(&prepared, inputs, &mut budget, integer)?;
    if bound.checked_cmp(&candidate.magnitude_bound, integer)? != Ordering::Equal {
        return Err(ModularIntegerNetworkError::MagnitudeBoundMismatch);
    }
    let mut product = BigInt::from_u64(1, integer)?;
    for &field in &candidate.accepted_fields {
        budget.work(1)?;
        product = product.checked_mul_u64(field.modulus(), integer)?;
    }
    if product.checked_cmp(&candidate.modulus_product, integer)? != Ordering::Equal {
        return Err(ModularIntegerNetworkError::ModulusProductMismatch);
    }
    if product.checked_cmp(&bound.checked_mul_u64(2, integer)?, integer)? != Ordering::Greater {
        return Err(ModularIntegerNetworkError::InsufficientModulus);
    }
    budget.work(candidate.entries.len())?;
    for (coordinate, value) in candidate.entries.iter().enumerate() {
        let abs = value.checked_clone(integer)?.into_abs();
        if abs.checked_cmp(&bound, integer)? == Ordering::Greater {
            return Err(ModularIntegerNetworkError::CoordinateOutOfBound { coordinate });
        }
    }
    let scalar_operations = scalar_operations(
        &prepared.plan,
        candidate.accepted_fields.len(),
        limits.network.max_scalar_operations,
    )?;
    for &field in &candidate.accepted_fields {
        let result = evaluate(inputs, &prepared, field, &mut budget, integer)?;
        if result.shape().extents() != prepared.extents || result.entries().len() != prepared.volume
        {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        let p = field.modulus();
        budget.work(prepared.volume)?;
        for (coordinate, (value, &residue)) in
            candidate.entries.iter().zip(result.entries()).enumerate()
        {
            if value.mod_u64(p, integer)? != residue {
                return Err(ModularIntegerNetworkError::ResidueMismatch {
                    coordinate,
                    modulus: p,
                });
            }
        }
    }
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularIntegerNetworkVerification {
        scalar_operations,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
