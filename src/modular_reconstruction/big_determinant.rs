//! Exact arbitrary-precision integer determinants via bounded modular CRT.
use super::{ModularReconstruction, ReconstructionError};
use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget, Limits, PrimeField},
};
use std::{cmp::Ordering, error, fmt};

/// Cumulative limits for signed BigInt determinant reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularIntegerDeterminantLimits {
    pub max_primes: usize,
    pub execution: Limits,
}
impl Default for ModularIntegerDeterminantLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            execution: Limits::default(),
        }
    }
}

/// Exact signed determinant and reproducible bound/field witness. Unlike
/// nonsingular square solving, prime reductions of determinant zero are
/// valid observations and are never skipped.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularIntegerDeterminant {
    pub determinant: BigInt,
    pub magnitude_bound: BigInt,
    pub modulus_product: BigInt,
    pub accepted_fields: Vec<PrimeField>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Independent determinant certificate verification costs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularIntegerDeterminantVerification {
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// Failure to construct or independently verify a BigInt determinant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularIntegerDeterminantError {
    Storage(TensorError),
    Arithmetic(BigIntError),
    Reconstruction(ReconstructionError),
    DuplicatePrime(u64),
    TooManyPrimes { count: usize, limit: usize },
    InsufficientModulus,
    MagnitudeBoundMismatch,
    ModulusProductMismatch,
    DeterminantOutOfBound,
    ResidueMismatch { modulus: u64 },
}
impl From<TensorError> for ModularIntegerDeterminantError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<BigIntError> for ModularIntegerDeterminantError {
    fn from(e: BigIntError) -> Self {
        Self::Arithmetic(e)
    }
}
impl From<ReconstructionError> for ModularIntegerDeterminantError {
    fn from(e: ReconstructionError) -> Self {
        Self::Reconstruction(e)
    }
}
impl fmt::Display for ModularIntegerDeterminantError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(out),
            Self::Arithmetic(e) => e.fmt(out),
            Self::Reconstruction(e) => e.fmt(out),
            other => write!(out, "modular integer determinant: {other:?}"),
        }
    }
}
impl error::Error for ModularIntegerDeterminantError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Arithmetic(e) => Some(e),
            Self::Reconstruction(e) => Some(e),
            _ => None,
        }
    }
}
type Result<T> = std::result::Result<T, ModularIntegerDeterminantError>;

/// Verify square positive shape, all input limbs, and detect a literal zero
/// row/column without risking oversized norm sums elsewhere in the matrix.
fn admit(
    order: usize,
    entries: &[BigInt],
    execution: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> Result<bool> {
    execution.order(2)?;
    if order == 0 {
        return Err(TensorError::ZeroExtent(0).into());
    }
    let count = order.checked_mul(order).ok_or(TensorError::ShapeOverflow)?;
    execution.entries(count)?;
    if count != entries.len() {
        return Err(TensorError::EntryCountMismatch {
            expected: count,
            actual: entries.len(),
        }
        .into());
    }
    let mut row_seen = execution.reserve(order)?;
    row_seen.resize(order, false);
    let mut col_seen = execution.reserve(order)?;
    col_seen.resize(order, false);
    execution.work(order.checked_mul(2).ok_or(TensorError::ShapeOverflow)?)?;
    execution.loop_work(count, 2)?;
    for (i, v) in entries.iter().enumerate() {
        if v.limb_len() > integer.limits().max_limbs {
            return Err(BigIntError::LimbLimit.into());
        }
        if !v.is_zero() {
            row_seen[i / order] = true;
            col_seen[i % order] = true;
        }
    }
    execution.loop_work(order, 2)?;
    Ok(row_seen.contains(&false) || col_seen.contains(&false))
}

pub(super) fn validate_determinant_fields(
    fields: &[PrimeField],
    limit: usize,
    execution: &mut ExecutionBudget,
) -> Result<()> {
    if fields.len() > limit {
        return Err(ModularIntegerDeterminantError::TooManyPrimes {
            count: fields.len(),
            limit,
        });
    }
    execution.entries(fields.len())?;
    for (i, &f) in fields.iter().enumerate() {
        execution.work(i + 1)?;
        if fields[..i].contains(&f) {
            return Err(ModularIntegerDeterminantError::DuplicatePrime(f.modulus()));
        }
    }
    Ok(())
}

// A determinant term needs a perfect matching of nonzero entries.
// Iterative augmenting paths keep stack use independent of matrix order.
// A failed search is an exact structural-singularity proof, not a
// numerical rank heuristic. The successful result maps row to column.
fn support_matching(
    order: usize,
    nonzero: impl Fn(usize, usize) -> bool,
    execution: &mut ExecutionBudget,
) -> Result<Option<Vec<usize>>> {
    const UNMATCHED: usize = usize::MAX;
    let mut row_match = execution.reserve(order)?;
    let mut col_match = execution.reserve(order)?;
    let mut parent = execution.reserve(order)?;
    let mut queue = execution.reserve(order)?;
    execution.loop_work(order, 2)?;
    row_match.resize(order, UNMATCHED);
    col_match.resize(order, UNMATCHED);
    for seed in 0..order {
        execution.work(order)?;
        parent.clear();
        parent.resize(order, UNMATCHED);
        queue.clear();
        queue.push(seed);
        let mut tail = 0;
        let mut finish = None;
        while tail < queue.len() {
            let row = queue[tail];
            tail += 1;
            execution.work(order)?;
            for col in 0..order {
                if parent[col] != UNMATCHED || !nonzero(row, col) {
                    continue;
                }
                parent[col] = row;
                if col_match[col] == UNMATCHED {
                    finish = Some(col);
                    break;
                }
                queue.push(col_match[col]);
            }
            if finish.is_some() {
                break;
            }
        }
        let Some(mut col) = finish else {
            return Ok(None);
        };
        // Each earlier matched column leads to its search predecessor.
        loop {
            execution.work(1)?;
            let row = parent[col];
            let old = row_match[row];
            row_match[row] = col;
            col_match[col] = row;
            if old == UNMATCHED {
                break;
            }
            col = old;
        }
    }
    Ok(Some(row_match))
}

// Kosaraju on the directed matched-support graph: edge i->j exists
// when A[i, matching[j]] != 0. Simultaneously ordering rows and matched
// columns by the SCCs makes the transformed matrix block triangular.
// The determinant magnitude is the product of diagonal-block magnitudes.
// Store the partition as contiguous members and exclusive block ends;
// never allocate a dense additional adjacency matrix or recurse.
fn support_components(
    order: usize,
    nonzero: impl Fn(usize, usize) -> bool,
    matching: &[usize],
    execution: &mut ExecutionBudget,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut seen = execution.reserve(order)?;
    let mut stack = execution.reserve(order)?;
    let mut finish = execution.reserve(order)?;
    execution.work(order)?;
    seen.resize(order, false);
    for seed in 0..order {
        execution.work(1)?;
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        stack.push((seed, 0));
        while let Some((row, next)) = stack.last_mut() {
            execution.work(1)?;
            if *next == order {
                finish.push(*row);
                stack.pop();
                continue;
            }
            let col = *next;
            *next += 1;
            if !seen[col] && nonzero(*row, matching[col]) {
                seen[col] = true;
                stack.push((col, 0));
            }
        }
    }
    let mut members = execution.reserve(order)?;
    let mut ends = execution.reserve(order)?;
    execution.work(order)?;
    seen.fill(false);
    for &seed in finish.iter().rev() {
        execution.work(1)?;
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        stack.push((seed, 0));
        while let Some((row, _)) = stack.pop() {
            members.push(row);
            execution.work(order)?;
            for (pred, visited) in seen.iter_mut().enumerate() {
                if !*visited && nonzero(pred, matching[row]) {
                    *visited = true;
                    stack.push((pred, 0));
                }
            }
        }
        ends.push(members.len());
    }
    Ok((members, ends))
}

fn block_norm_product(
    order: usize,
    entries: &[BigInt],
    matching: &[usize],
    members: &[usize],
    columns: bool,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    let mut bound = BigInt::from_u64(1, integer)?;
    for &i in members {
        execution.work(members.len())?;
        let mut sum = BigInt::zero();
        for &j in members {
            let v = &entries[if columns {
                j * order + matching[i]
            } else {
                i * order + matching[j]
            }];
            sum = sum.checked_add(&v.checked_clone(integer)?.into_abs(), integer)?;
        }
        bound = bound.checked_mul(&sum, integer)?;
    }
    Ok(bound)
}
fn block_bound(
    order: usize,
    entries: &[BigInt],
    matching: &[usize],
    members: &[usize],
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    if members.len() == 1 {
        let i = members[0];
        return Ok(entries[i * order + matching[i]]
            .checked_clone(integer)?
            .into_abs());
    }
    let rows =
        match block_norm_product(order, entries, matching, members, false, execution, integer) {
            Ok(x) => Some(x),
            Err(ModularIntegerDeterminantError::Arithmetic(BigIntError::LimbLimit)) => None,
            Err(e) => return Err(e),
        };
    let cols = block_norm_product(order, entries, matching, members, true, execution, integer);
    match (rows, cols) {
        (Some(a), Ok(b)) => Ok(if a.checked_cmp(&b, integer)? == Ordering::Greater {
            b
        } else {
            a
        }),
        (Some(a), Err(ModularIntegerDeterminantError::Arithmetic(BigIntError::LimbLimit))) => Ok(a),
        (None, Ok(b)) => Ok(b),
        (_, Err(e)) => Err(e),
    }
}
// The same support proof controls both the certified magnitude bound and
// modular elimination. Only the diagonal blocks contribute. Matched
// columns introduce one global permutation sign; simultaneous ordering
// of rows and matched columns introduces no further sign.
pub(super) struct SupportPlan {
    matching: Vec<usize>,
    members: Vec<usize>,
    ends: Vec<usize>,
    odd: bool,
}
impl SupportPlan {
    // All entries outside these shared row/column block identities can
    // be omitted without altering the determinant. Primitive rational
    // row clearing preserves support inside every block.
    pub(super) fn block_map(
        &self,
        order: usize,
        execution: &mut ExecutionBudget,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        let mut row_block = execution.reserve(order)?;
        let mut col_block = execution.reserve(order)?;
        execution.loop_work(order, 2)?;
        row_block.resize(order, 0);
        col_block.resize(order, 0);
        let mut start = 0;
        for (block, &end) in self.ends.iter().enumerate() {
            execution.work(end - start)?;
            for &i in &self.members[start..end] {
                row_block[i] = block;
                col_block[self.matching[i]] = block;
            }
            start = end;
        }
        Ok((row_block, col_block))
    }
}
pub(super) fn determinant_support_plan(
    order: usize,
    nonzero: impl Fn(usize, usize) -> bool,
    execution: &mut ExecutionBudget,
) -> Result<Option<SupportPlan>> {
    let Some(matching) = support_matching(order, &nonzero, execution)? else {
        return Ok(None);
    };
    let (members, ends) = support_components(order, &nonzero, &matching, execution)?;
    // A cycle of length d has parity d-1; no quadratic inversion scan.
    let mut visited = execution.reserve(order)?;
    execution.work(order)?;
    visited.resize(order, false);
    let mut odd = false;
    for seed in 0..order {
        execution.work(1)?;
        if visited[seed] {
            continue;
        }
        let mut i = seed;
        odd = !odd;
        while !visited[i] {
            execution.work(1)?;
            visited[i] = true;
            odd = !odd;
            i = matching[i];
        }
    }
    Ok(Some(SupportPlan {
        matching,
        members,
        ends,
        odd,
    }))
}
fn plan_bound(
    order: usize,
    entries: &[BigInt],
    plan: Option<&SupportPlan>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    let Some(plan) = plan else {
        return Ok(BigInt::zero());
    };
    let mut bound = BigInt::from_u64(1, integer)?;
    let mut start = 0;
    for &end in &plan.ends {
        execution.work(1)?;
        let local = block_bound(
            order,
            entries,
            &plan.matching,
            &plan.members[start..end],
            execution,
            integer,
        )?;
        bound = bound.checked_mul(&local, integer)?;
        start = end;
    }
    Ok(bound)
}

// One exact forward elimination with swap parity and unnormalized pivots.
// A field with no pivot proves determinant residue zero, even when the
// integer matrix is nonsingular.
fn block_residue(
    order: usize,
    entries: &[BigInt],
    matching: &[usize],
    members: &[usize],
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<u64> {
    if members.len() == 1 {
        execution.work(1)?;
        let i = members[0];
        return Ok(entries[i * order + matching[i]].mod_u64(field.modulus(), integer)?);
    }
    let size = members.len();
    let count = size.checked_mul(size).ok_or(TensorError::ShapeOverflow)?;
    execution.work(count)?;
    let mut cells = execution.reserve(count)?;
    for &i in members {
        for &j in members {
            cells.push(entries[i * order + matching[j]].mod_u64(field.modulus(), integer)?);
        }
    }
    let mut det = 1u64;
    for col in 0..size {
        let mut pivot = col;
        while pivot < size {
            execution.work(1)?;
            if cells[pivot * size + col] != 0 {
                break;
            }
            pivot += 1;
        }
        if pivot == size {
            return Ok(0);
        }
        if pivot != col {
            execution.work(size - col + 1)?;
            for j in col..size {
                cells.swap(pivot * size + j, col * size + j);
            }
            det = field.subtract(0, det);
        }
        let d = cells[col * size + col];
        execution.work(129)?;
        det = field.multiply(det, d);
        let inv = field.inverse(d).map_err(ReconstructionError::Field)?;
        for row in col + 1..size {
            execution.work(1)?;
            let raw = cells[row * size + col];
            if raw == 0 {
                continue;
            }
            execution.work(1)?;
            let factor = field.multiply(raw, inv);
            cells[row * size + col] = 0;
            execution.loop_work(size - col - 1, 2)?;
            for j in col + 1..size {
                cells[row * size + j] = field.subtract(
                    cells[row * size + j],
                    field.multiply(factor, cells[col * size + j]),
                );
            }
        }
    }
    Ok(det)
}

fn residue(
    order: usize,
    entries: &[BigInt],
    plan: Option<&SupportPlan>,
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<u64> {
    let Some(plan) = plan else {
        return Ok(0);
    };
    let mut result = if plan.odd { field.subtract(0, 1) } else { 1 };
    let mut start = 0;
    for &end in &plan.ends {
        execution.work(1)?;
        let block = block_residue(
            order,
            entries,
            &plan.matching,
            &plan.members[start..end],
            field,
            execution,
            integer,
        )?;
        result = field.multiply(result, block);
        if result == 0 {
            break;
        }
        start = end;
    }
    Ok(result)
}

fn sufficient_prefix(
    fields: &[PrimeField],
    bound: &BigInt,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(usize, BigInt)> {
    let threshold = bound.checked_mul_u64(2, integer)?;
    let mut product = BigInt::from_u64(1, integer)?;
    if product.checked_cmp(&threshold, integer)? == Ordering::Greater {
        return Ok((0, product));
    }
    for (i, field) in fields.iter().enumerate() {
        execution.work(1)?;
        product = product.checked_mul_u64(field.modulus(), integer)?;
        if product.checked_cmp(&threshold, integer)? == Ordering::Greater {
            return Ok((i + 1, product));
        }
    }
    Err(ModularIntegerDeterminantError::InsufficientModulus)
}

/// Compute the exact signed determinant of a positive-order square BigInt
/// matrix. Use the product of diagonal support-SCC block bounds, taking
/// the smaller row/column L1 Hadamard product within each block. Then
/// evaluate a strict sufficient supplied prime prefix. Every field
/// residue, including zero, is valid. A zero row/column proves determinant
/// zero without primes; so does a support graph with no perfect matching.
/// All supplied fields and coefficients are admitted
/// and all work uses cumulative bounded execution and integer budgets.
pub fn determinant_modular_integer_matrix(
    order: usize,
    entries: &[BigInt],
    fields: &[PrimeField],
    limits: ModularIntegerDeterminantLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerDeterminant> {
    let mut execution = ExecutionBudget::new(limits.execution);
    determinant_with_budget(
        order,
        entries,
        fields,
        limits.max_primes,
        &mut execution,
        integer,
    )
}
pub(super) fn determinant_with_budget(
    order: usize,
    entries: &[BigInt],
    fields: &[PrimeField],
    max_primes: usize,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerDeterminant> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (eb, ew) = execution.usage();
    let zero = admit(order, entries, execution, integer)?;
    validate_determinant_fields(fields, max_primes, execution)?;
    let plan = if zero {
        None
    } else {
        determinant_support_plan(order, |i, j| !entries[i * order + j].is_zero(), execution)?
    };
    let mut result =
        determinant_prepared(order, entries, fields, plan.as_ref(), execution, integer)?;
    let (requested_bytes, execution_work) = execution.usage();
    result.requested_bytes = requested_bytes - eb;
    result.execution_work = execution_work - ew;
    result.arithmetic_work = integer.work_used() - start_work;
    result.arithmetic_requested_bytes = integer.bytes_used() - start_bytes;
    Ok(result)
}

// Only internal callers with fully admitted entries, fields and a support
// plan derived from trusted inputs may enter this numeric core.
pub(super) fn determinant_prepared(
    order: usize,
    entries: &[BigInt],
    fields: &[PrimeField],
    plan: Option<&SupportPlan>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerDeterminant> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (eb, ew) = execution.usage();
    let bound = plan_bound(order, entries, plan, execution, integer)?;
    let (passes, product) = sufficient_prefix(fields, &bound, execution, integer)?;
    let mut crt = ModularReconstruction::new(passes, integer)?;
    for &f in &fields[..passes] {
        let value = residue(order, entries, plan, f, execution, integer)?;
        crt.add_prime(f, value, integer)?;
    }
    if *crt.modulus_product() != product {
        return Err(ModularIntegerDeterminantError::ModulusProductMismatch);
    }
    let det = crt.reconstruct_signed(&bound, integer)?;
    let accepted_fields = execution.copy(&fields[..passes])?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularIntegerDeterminant {
        determinant: det,
        magnitude_bound: bound,
        modulus_product: product,
        accepted_fields,
        requested_bytes: requested_bytes - eb,
        execution_work: execution_work - ew,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

/// Recompute a trusted matrix magnitude bound and every supplied field
/// determinant, check strict signed uniqueness, and verify the candidate
/// directly through its signed residues. No CRT reconstruction, saved
/// counters, original prime order or minimal-prefix claim is trusted.
/// A larger valid supplied bound is accepted when it is at least the
/// trusted bound and its modulus product still proves strict uniqueness.
pub fn verify_modular_integer_determinant(
    order: usize,
    entries: &[BigInt],
    candidate: &ModularIntegerDeterminant,
    limits: ModularIntegerDeterminantLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularIntegerDeterminantVerification> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits.execution);
    verify_determinant_with_budget(
        order,
        entries,
        candidate,
        limits.max_primes,
        &mut execution,
        integer,
    )?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularIntegerDeterminantVerification {
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}

pub(super) fn verify_determinant_with_budget(
    order: usize,
    entries: &[BigInt],
    candidate: &ModularIntegerDeterminant,
    max_primes: usize,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<()> {
    let zero = admit(order, entries, execution, integer)?;
    validate_determinant_fields(&candidate.accepted_fields, max_primes, execution)?;
    let plan = if zero {
        None
    } else {
        determinant_support_plan(order, |i, j| !entries[i * order + j].is_zero(), execution)?
    };
    verify_determinant_prepared(order, entries, candidate, plan.as_ref(), execution, integer)
}

pub(super) fn verify_determinant_prepared(
    order: usize,
    entries: &[BigInt],
    candidate: &ModularIntegerDeterminant,
    plan: Option<&SupportPlan>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<()> {
    let bound = plan_bound(order, entries, plan, execution, integer)?;
    if candidate.magnitude_bound.checked_cmp(&bound, integer)? == Ordering::Less {
        return Err(ModularIntegerDeterminantError::MagnitudeBoundMismatch);
    }
    if candidate
        .determinant
        .checked_cmp_abs(&candidate.magnitude_bound, integer)?
        == Ordering::Greater
    {
        return Err(ModularIntegerDeterminantError::DeterminantOutOfBound);
    }
    let mut product = BigInt::from_u64(1, integer)?;
    execution.work(candidate.accepted_fields.len())?;
    for &f in &candidate.accepted_fields {
        product = product.checked_mul_u64(f.modulus(), integer)?;
    }
    if product.checked_cmp(&candidate.modulus_product, integer)? != Ordering::Equal {
        return Err(ModularIntegerDeterminantError::ModulusProductMismatch);
    }
    if product.checked_cmp(
        &candidate.magnitude_bound.checked_mul_u64(2, integer)?,
        integer,
    )? != Ordering::Greater
    {
        return Err(ModularIntegerDeterminantError::InsufficientModulus);
    }
    for &f in &candidate.accepted_fields {
        if residue(order, entries, plan, f, execution, integer)?
            != candidate.determinant.mod_u64(f.modulus(), integer)?
        {
            return Err(ModularIntegerDeterminantError::ResidueMismatch {
                modulus: f.modulus(),
            });
        }
    }
    Ok(())
}
