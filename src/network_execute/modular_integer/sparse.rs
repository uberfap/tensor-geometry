//! Sparse exact integer reconstruction using the union of prime supports.
use super::{
    ModularIntegerNetworkError, Prepared, Result, compile_schedule, execute_compiled,
    sufficient_prefix, validate_fields,
};
use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{
        Error as TensorError, ExecutionBudget, PrimeField, Resource,
        prime_tensor::PrimeSparseTensor,
    },
    modular_reconstruction::{BatchMagnitudeBounds, ModularBatchReconstruction},
    network_execute::{
        PrimeNetworkError, SparseNetworkLimits, SparseNetworkOrder, bind_extents, checked_plan,
    },
    network_plan::{NetworkIndex, NetworkPlan, NetworkPlanError},
};
use std::cmp::Ordering;

/// A borrowed sparse signed integer operand. Store strictly increasing flat
/// row-major offsets only, with nonzero exact values. Implicit zeros do not
/// allocate an ambient dense buffer. All ambient offsets must fit usize.
#[derive(Clone, Copy, Debug)]
pub struct LabeledSparseIntegerTensor<'a> {
    pub labels: &'a [usize],
    pub extents: &'a [usize],
    pub entries: &'a [(usize, BigInt)],
}

/// Cumulative sparse execution/work/byte caps across all accepted fields.
/// The ordinary planner's abstract costs describe dense shapes; numeric
/// execution and CRT support union never densify those shapes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularSparseIntegerNetworkLimits {
    pub max_primes: usize,
    pub network: SparseNetworkLimits,
}
impl Default for ModularSparseIntegerNetworkLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            network: SparseNetworkLimits::default(),
        }
    }
}

/// A complete canonical sparse exact integer output. Omitted coordinates
/// are proved zero, not merely absent from one prime reduction.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularSparseIntegerNetworkExecution {
    pub plan: NetworkPlan,
    pub output_extents: Vec<usize>,
    pub entries: Vec<(usize, BigInt)>,
    pub magnitude_bound: BigInt,
    pub modulus_product: BigInt,
    pub accepted_fields: Vec<PrimeField>,
    /// Actual matched stored-coefficient products across all prime joins,
    /// including those subsequently canceled in the field.
    pub multiplied_pairs: u128,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Resource accounting from independent sparse verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularSparseIntegerNetworkVerification {
    pub multiplied_pairs: u128,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

fn sparse_admission(
    entries: &[(usize, BigInt)],
    volume: usize,
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<()> {
    budget.entries(entries.len())?;
    budget.loop_work(entries.len(), 3)?;
    let mut previous = None;
    for (offset, value) in entries {
        let offset = *offset;
        if offset >= volume {
            return Err(TensorError::LinearOffsetOutOfRange { offset, volume }.into());
        }
        if value.is_zero() {
            return Err(TensorError::ExplicitZero(offset).into());
        }
        if value.limb_len() > integer.limits().max_limbs {
            return Err(BigIntError::LimbLimit.into());
        }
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
    Ok(())
}

fn prepare_sparse(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseIntegerTensor<'_>],
    order: SparseNetworkOrder<'_>,
    limits: ModularSparseIntegerNetworkLimits,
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
        sparse_admission(input.entries, volume, budget, integer)?;
        zero_factor |= input.entries.is_empty();
        labels.push(input.labels);
    }
    prepare_sparse_geometry(
        indices,
        &labels,
        inputs.iter().map(|x| (x.labels, x.extents)),
        order,
        limits,
        budget,
        zero_factor,
    )
}

/// Internal topology and shape compilation after all borrowed operand
/// shapes and coefficient representations have been admitted.
pub(in crate::network_execute) fn prepare_sparse_geometry<'a>(
    indices: &[NetworkIndex],
    labels: &[&[usize]],
    geometry: impl Iterator<Item = (&'a [usize], &'a [usize])>,
    order: SparseNetworkOrder<'_>,
    limits: ModularSparseIntegerNetworkLimits,
    budget: &mut ExecutionBudget,
    zero_factor: bool,
) -> Result<Prepared> {
    let plan = checked_plan(
        indices,
        labels,
        order,
        limits.network.planning,
        budget,
        ModularIntegerNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        geometry,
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
    let compiled = compile_schedule(labels, &plan, budget)?;
    budget.work(plan.steps.len())?;
    for (step, report) in plan.steps.iter().enumerate() {
        if usize::try_from(report.output_entries).is_err() {
            return Err(PrimeNetworkError::ShapeOverflow {
                step,
                ambient_entries: report.output_entries,
            }
            .into());
        }
    }
    let volume = usize::try_from(plan.output_entries).map_err(|_| TensorError::ShapeOverflow)?;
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

// Same oriented-envelope proof as the dense path. Only groups that
// contain a stored entry can contribute: sort the stored offsets by their
// owned-coordinate key and reduce each group to its absolute maximum.
// This never allocates one item per ambient group.
fn sparse_bound(
    prepared: &Prepared,
    inputs: &[LabeledSparseIntegerTensor<'_>],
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
    let first = match sparse_oriented_bound(inputs, &occurrences, false, budget, integer) {
        Ok(v) => Some(v),
        Err(ModularIntegerNetworkError::Arithmetic(BigIntError::LimbLimit)) => None,
        Err(e) => return Err(e),
    };
    let second = sparse_oriented_bound(inputs, &occurrences, true, budget, integer);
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
fn sparse_oriented_bound(
    inputs: &[LabeledSparseIntegerTensor<'_>],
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
        let mut group_count = 1usize;
        for (&label, &extent) in input.labels.iter().zip(input.extents) {
            let begin = occurrences.partition_point(|&(l, _)| l < label);
            let end = occurrences.partition_point(|&(l, _)| l <= label);
            let assigned =
                end - begin == 2 && occurrences[if reverse { end - 1 } else { begin }].1 == i;
            owned.push(assigned);
            if assigned {
                group_count = group_count
                    .checked_mul(extent)
                    .ok_or(TensorError::ShapeOverflow)?;
            }
        }
        let sum = if group_count == 1 {
            // One group; select its absolute maximum without sorting.
            budget.work(input.entries.len())?;
            let mut max = &input.entries[0].1;
            for (_, v) in &input.entries[1..] {
                if v.checked_cmp_abs(max, integer)? == Ordering::Greater {
                    max = v;
                }
            }
            max.checked_clone(integer)?.into_abs()
        } else {
            // Only stored entries are recorded, even if the group count is
            // much larger than the sparse limits.
            budget.loop_work(input.entries.len(), input.extents.len().saturating_add(1))?;
            let mut groups = budget.reserve(input.entries.len())?;
            for (offset, value) in input.entries {
                let mut remaining = *offset;
                let mut stride = 1usize;
                let mut group = 0usize;
                for (&extent, &is_owned) in input.extents.iter().zip(&owned).rev() {
                    let digit = remaining % extent;
                    remaining /= extent;
                    if is_owned {
                        group += digit * stride;
                        stride *= extent;
                    }
                }
                groups.push((group, value));
            }
            budget.sort_work(groups.len())?;
            groups.sort_unstable_by_key(|&(g, _)| g);
            budget.work(groups.len())?;
            let mut sum = BigInt::zero();
            let (mut current, mut max) = groups[0];
            for &(group, value) in &groups[1..] {
                if current == group {
                    if value.checked_cmp_abs(max, integer)? == Ordering::Greater {
                        max = value;
                    }
                } else {
                    sum = sum.checked_add(&max.checked_clone(integer)?.into_abs(), integer)?;
                    current = group;
                    max = value;
                }
            }
            sum.checked_add(&max.checked_clone(integer)?.into_abs(), integer)?
        };
        bound = bound.checked_mul(&sum, integer)?;
    }
    Ok(bound)
}

fn evaluate(
    inputs: &[LabeledSparseIntegerTensor<'_>],
    prepared: &Prepared,
    field: PrimeField,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(PrimeSparseTensor, u128)> {
    budget.work(prepared.compiled.slots)?;
    let mut live = budget.reserve(prepared.compiled.slots)?;
    for (tensor, input) in inputs.iter().enumerate() {
        budget.work(input.entries.len())?;
        let mut reduced = budget.reserve(input.entries.len())?;
        for (offset, value) in input.entries {
            let residue = value.mod_u64(field.modulus(), integer)?;
            if residue != 0 {
                reduced.push((*offset, residue));
            }
        }
        let tensor = PrimeSparseTensor::from_reduced_owned(field, input.extents, reduced, budget)
            .map_err(|error| ModularIntegerNetworkError::InputTensor { tensor, error })?;
        live.push(Some(tensor));
    }
    execute_compiled(live, &prepared.plan, &prepared.compiled, budget, 0)
}

// Both streams have sorted distinct offsets. Visit each element of their
// union exactly once, without an ambient bitmap or unbounded map.
fn visit_union(left: &[usize], right: &[(usize, u64)], mut emit: impl FnMut(usize)) {
    let mut i = 0;
    let mut j = 0;
    while i < left.len() || j < right.len() {
        match (left.get(i), right.get(j)) {
            (Some(&a), Some(&(b, _))) if a == b => {
                emit(a);
                i += 1;
                j += 1;
            }
            (Some(&a), Some(&(b, _))) if a < b => {
                emit(a);
                i += 1;
            }
            (_, Some(&(b, _))) => {
                emit(b);
                j += 1;
            }
            (Some(&a), None) => {
                emit(a);
                i += 1;
            }
            (None, None) => break,
        }
    }
}
fn merge_support(
    left: Vec<usize>,
    right: &[(usize, u64)],
    budget: &mut ExecutionBudget,
) -> Result<Vec<usize>> {
    budget.work(1)?;
    if right.is_empty() {
        return Ok(left);
    }
    let work = left
        .len()
        .checked_add(right.len())
        .ok_or(TensorError::LimitExceeded(Resource::Work))?;
    budget.work(work)?;
    let mut count = 0usize;
    visit_union(&left, right, |_| count += 1);
    budget.entries(count)?;
    // The existing support is already a subset of the union. Equal size
    // means no new offsets, so keep its owned buffer instead of copying.
    if count == left.len() {
        return Ok(left);
    }
    budget.work(work)?;
    let mut out = budget.reserve(count)?;
    visit_union(&left, right, |v| out.push(v));
    Ok(out)
}

fn align_into(
    support: &[usize],
    observed: &[(usize, u64)],
    residues: &mut Vec<u64>,
    budget: &mut ExecutionBudget,
) -> Result<()> {
    budget.work(
        support
            .len()
            .checked_add(observed.len())
            .ok_or(TensorError::LimitExceeded(Resource::Work))?,
    )?;
    // The caller allocated exactly this support width once. Each complete
    // observation is copied and retained by the atomic batch insertion.
    residues.clear();
    let mut j = 0;
    for &offset in support {
        if let Some(&(at, value)) = observed.get(j) {
            if at == offset {
                residues.push(value);
                j += 1;
                continue;
            }
            if at < offset {
                return Err(ModularIntegerNetworkError::PlanMismatch);
            }
        }
        residues.push(0);
    }
    if j != observed.len() {
        return Err(ModularIntegerNetworkError::PlanMismatch);
    }
    Ok(())
}

/// Reconstruct a sparse integer tensor network without densifying any input,
/// intermediate, or output. The same oriented envelope bound as dense
/// execution is computed from stored groups only and bounds every coordinate. Preflight finds a strict sufficient product of distinct
/// supplied primes. A nonzero bounded integer must be nonzero in at least
/// one of those reductions, so the exact output support equals the union
/// of the complete prime output supports. CRT is applied only to that
/// union, aligning absent residues with zero. All cumulative allocations
/// and logical work use the caller's bounded integer / execution budgets.
pub fn execute_modular_integer_sparse_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseIntegerTensor<'_>],
    order: SparseNetworkOrder<'_>,
    fields: &[PrimeField],
    limits: ModularSparseIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularSparseIntegerNetworkExecution> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    let prepared = prepare_sparse(indices, inputs, order, limits, &mut budget, integer)?;
    validate_fields(fields, limits.max_primes, &mut budget)?;
    let mut result = execute_sparse_numeric(inputs, prepared, fields, &mut budget, integer)?;
    let (requested_bytes, execution_work) = budget.usage();
    result.execution_work = execution_work;
    result.requested_bytes = requested_bytes;
    result.arithmetic_work = integer.work_used() - start_work;
    result.arithmetic_requested_bytes = integer.bytes_used() - start_bytes;
    Ok(result)
}

/// Internal numeric phase: the caller supplies the compiled geometry and
/// a distinct admitted field list, all from trusted checked inputs. Reports
/// only the additional numeric work, preserving the caller's full budget.
pub(in crate::network_execute) fn execute_sparse_numeric(
    inputs: &[LabeledSparseIntegerTensor<'_>],
    prepared: Prepared,
    fields: &[PrimeField],
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularSparseIntegerNetworkExecution> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (start_execution_bytes, start_execution_work) = budget.usage();
    let bound = sparse_bound(&prepared, inputs, budget, integer)?;
    let threshold = bound.checked_mul_u64(2, integer)?;
    let (passes, modulus_product) = sufficient_prefix(fields, &threshold, budget, integer)?;
    let mut support = Vec::new();
    let mut observed = budget.reserve(passes)?;
    let mut multiplied_pairs = 0u128;
    for &field in &fields[..passes] {
        let (output, products) = evaluate(inputs, &prepared, field, budget, integer)?;
        multiplied_pairs = multiplied_pairs
            .checked_add(products)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        if output.shape().extents() != prepared.extents {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        support = merge_support(support, output.entries(), budget)?;
        observed.push(output);
    }
    // Empty support means every output integer is zero: either a proved
    // zero factor needed no fields, or every coordinate residue vanished
    // in the sufficient prime prefix.
    let mut entries = budget.reserve(support.len())?;
    if !support.is_empty() {
        let mut batch = ModularBatchReconstruction::new(support.len(), passes, integer)?;
        let mut residues = budget.reserve(support.len())?;
        for output in observed {
            align_into(&support, output.entries(), &mut residues, budget)?;
            batch.add_prime(output.field(), &residues, integer)?;
        }
        if *batch.modulus_product() != modulus_product {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        let values = batch.reconstruct_signed(BatchMagnitudeBounds::Uniform(&bound), integer)?;
        budget.work(support.len())?;
        for (offset, value) in support.into_iter().zip(values) {
            if value.is_zero() {
                return Err(ModularIntegerNetworkError::PlanMismatch);
            }
            entries.push((offset, value));
        }
    }
    let accepted_fields = budget.copy(&fields[..passes])?;
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularSparseIntegerNetworkExecution {
        plan: prepared.plan,
        output_extents: prepared.extents,
        entries,
        magnitude_bound: bound,
        modulus_product,
        accepted_fields,
        multiplied_pairs,
        execution_work: execution_work - start_execution_work,
        requested_bytes: requested_bytes - start_execution_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

// Compare the full sparse reduction of the proposed integer output with
// the exact field result. A missing candidate coordinate can never be
// masked by an unrelated explicit zero or a residue at a different offset.
fn verify_reduction(
    candidate: &[(usize, BigInt)],
    observed: &[(usize, u64)],
    p: u64,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<()> {
    budget.work(
        candidate
            .len()
            .checked_add(observed.len())
            .ok_or(TensorError::LimitExceeded(Resource::Work))?,
    )?;
    let mut j = 0usize;
    for (offset, value) in candidate {
        let offset = *offset;
        let residue = value.mod_u64(p, integer)?;
        if let Some(at) = observed.get(j).map(|&(at, _)| at).filter(|&at| at < offset) {
            return Err(ModularIntegerNetworkError::ResidueMismatch {
                coordinate: at,
                modulus: p,
            });
        }
        if residue == 0 {
            if observed.get(j).is_some_and(|&(at, _)| at == offset) {
                return Err(ModularIntegerNetworkError::ResidueMismatch {
                    coordinate: offset,
                    modulus: p,
                });
            }
        } else {
            if observed.get(j) != Some(&(offset, residue)) {
                return Err(ModularIntegerNetworkError::ResidueMismatch {
                    coordinate: offset,
                    modulus: p,
                });
            }
            j += 1;
        }
    }
    if let Some(&(at, _)) = observed.get(j) {
        return Err(ModularIntegerNetworkError::ResidueMismatch {
            coordinate: at,
            modulus: p,
        });
    }
    Ok(())
}

/// Verify a complete canonical sparse output against the trusted exact
/// integer operands. Recompute the checked plan, magnitude bound and
/// modulus product; require every stored entry to be nonzero and within
/// bounds, with distinct sorted valid offsets. Independently contract
/// the original network over every supplied certificate prime and compare
/// *complete* sparse reductions, including absent entries. The strict
/// modulus threshold proves omitted coordinates are truly zero. No CRT
/// representatives, constructor observations or diagnostics are trusted.
pub fn verify_modular_integer_sparse_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseIntegerTensor<'_>],
    candidate: &ModularSparseIntegerNetworkExecution,
    limits: ModularSparseIntegerNetworkLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularSparseIntegerNetworkVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut budget = ExecutionBudget::new(limits.network.execution);
    let prepared = prepare_sparse(
        indices,
        inputs,
        SparseNetworkOrder::Plan(&candidate.plan),
        limits,
        &mut budget,
        integer,
    )?;
    validate_fields(&candidate.accepted_fields, limits.max_primes, &mut budget)?;
    let mut result = verify_sparse_numeric(inputs, &prepared, candidate, &mut budget, integer)?;
    let (requested_bytes, execution_work) = budget.usage();
    result.execution_work = execution_work;
    result.requested_bytes = requested_bytes;
    result.arithmetic_work = integer.work_used() - start_work;
    result.arithmetic_requested_bytes = integer.bytes_used() - start_bytes;
    Ok(result)
}

/// Internal independent numeric replay after geometry and fields have been
/// admitted from the exact trusted operands and candidate plan.
pub(in crate::network_execute) fn verify_sparse_numeric(
    inputs: &[LabeledSparseIntegerTensor<'_>],
    prepared: &Prepared,
    candidate: &ModularSparseIntegerNetworkExecution,
    budget: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularSparseIntegerNetworkVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (start_execution_bytes, start_execution_work) = budget.usage();
    if prepared.extents != candidate.output_extents {
        return Err(ModularIntegerNetworkError::OutputShapeMismatch);
    }
    sparse_admission(&candidate.entries, prepared.volume, budget, integer)?;
    let bound = sparse_bound(prepared, inputs, budget, integer)?;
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
    for (offset, value) in &candidate.entries {
        if value.checked_cmp_abs(&bound, integer)? == Ordering::Greater {
            return Err(ModularIntegerNetworkError::CoordinateOutOfBound {
                coordinate: *offset,
            });
        }
    }
    let mut multiplied_pairs = 0u128;
    for &field in &candidate.accepted_fields {
        let (output, products) = evaluate(inputs, prepared, field, budget, integer)?;
        multiplied_pairs = multiplied_pairs
            .checked_add(products)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        if output.shape().extents() != prepared.extents {
            return Err(ModularIntegerNetworkError::PlanMismatch);
        }
        verify_reduction(
            &candidate.entries,
            output.entries(),
            field.modulus(),
            budget,
            integer,
        )?;
    }
    let (requested_bytes, execution_work) = budget.usage();
    Ok(ModularSparseIntegerNetworkVerification {
        multiplied_pairs,
        execution_work: execution_work - start_execution_work,
        requested_bytes: requested_bytes - start_execution_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
