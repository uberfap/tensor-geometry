//! Exact wide integer network outputs from internally evaluated prime fields.

use std::{cmp::Ordering, error, fmt};

use super::{
    DenseNetworkLimits, DenseNetworkOrder, LabeledPrimeTensor, PrimeNetworkError, bind_extents,
    checked_plan, prime::execute_planned,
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

struct Prepared {
    plan: NetworkPlan,
    extents: Vec<usize>,
    volume: usize,
    zero_factor: bool,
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
    })
}

// For fixed open coordinates, each summand is a product of one entry
// from each input. Distinct assignments of the summed labels give distinct
// tuples of input entries because every declared label occurs in an input.
// Thus the absolute sum over those tuples is bounded by the product of L1
// norms over *all* entry tuples. This bound is valid for any pairwise plan.
fn compute_bound(
    prepared: &Prepared,
    inputs: &[LabeledIntegerTensor<'_>],
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    if prepared.zero_factor {
        return Ok(BigInt::zero());
    }
    let mut bound = BigInt::from_u64(1, integer)?;
    for input in inputs {
        budget.work(input.entries.len())?;
        let mut sum = BigInt::zero();
        for value in input.entries {
            sum = sum.checked_add(&value.checked_clone(integer)?.into_abs(), integer)?;
        }
        bound = bound.checked_mul(&sum, integer)?;
    }
    Ok(bound)
}

fn validate_fields(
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
    plan: &NetworkPlan,
    field: PrimeField,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<PrimeDenseTensor> {
    budget.work(inputs.len())?;
    let mut tensors = budget.reserve(inputs.len())?;
    for (tensor, input) in inputs.iter().enumerate() {
        budget.work(input.entries.len())?;
        let mut reduced = budget.reserve(input.entries.len())?;
        for value in input.entries {
            reduced.push(value.mod_u64(field.modulus(), integer)?);
        }
        let tensor = PrimeDenseTensor::new_budgeted(field, input.extents, &reduced, budget)
            .map_err(|error| ModularIntegerNetworkError::InputTensor { tensor, error })?;
        tensors.push(tensor);
    }
    budget.work(inputs.len())?;
    let mut labeled = budget.reserve(inputs.len())?;
    labeled.extend(
        inputs
            .iter()
            .zip(&tensors)
            .map(|(input, tensor)| LabeledPrimeTensor {
                labels: input.labels,
                tensor,
            }),
    );
    let (result, _) = execute_planned(&labeled, plan, budget, plan.cost.multiplications)?;
    Ok(result)
}

/// Reconstruct the exact dense signed integer network. The topology,
// physical extents, schedule, input limbs, and all supplied fields are
/// checked before prime evaluation. A computable product of entry L1
/// norms gives a certified common magnitude bound; the shortest supplied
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
        let result = evaluate(inputs, &prepared.plan, field, &mut budget, integer)?;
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
