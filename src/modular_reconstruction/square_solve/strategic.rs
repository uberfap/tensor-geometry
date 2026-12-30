//! Opt-in tight and determinant-certified proof-driven square CRT solves.
//! The existing strict square/rectangular default deliberately stays unchanged.

use std::cmp::Ordering;

use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error, ExecutionBudget, PrimeField},
};

use super::{
    BatchMagnitudeBounds, ModularBatchReconstruction, ModularSquareSolution,
    ModularSquareSolveError, ModularSquareSolveLimits, Problem, ReconstructionError, Result,
};

/// An explicit alternative to the established conservative square solver.
///
/// Neither strategy changes the required exact solution denominator ∣det A∣.
/// Singular reductions are skipped as before.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModularSquareStrategy {
    /// Combine the inexpensive column-L1 bound and existing row bound.
    /// Require strict CRT uniqueness for the determinant and every Cramer
    /// numerator before performing the final exact replay.
    TightBounds,
    /// Once the signed determinant is uniquely reconstructed under its own
    /// bound, attempt centered Cramer residues and exact multiply-back.
    /// A failed product identity is inconclusive; collect more primes.
    /// Each attempt consumes the same cumulative work/byte budgets.
    ProofDriven,
}

/// A completed exact square certificate with independent bounds and diagnostics.
///
/// `cramer_bound == None` means neither conservative bound was representable
/// within the caller's integer limb limit; proof-driven replay can still
/// certify a solution. A resource error other than a normalized limb-cap
/// excess is never ignored. The determinant-only bound is always present.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularSquareStrategicSolve {
    pub solution: ModularSquareSolution,
    /// Proven magnitude cap for the signed determinant.
    pub determinant_bound: BigInt,
    /// Proven common cap on all Cramer numerators, if representable.
    pub cramer_bound: Option<BigInt>,
    pub accepted_fields: Vec<PrimeField>,
    pub skipped_fields: Vec<PrimeField>,
    /// Number of exact multiply-back verification attempts, including success.
    pub verification_attempts: usize,
    /// Number of early candidates rejected by an actual product mismatch.
    pub rejected_replays: usize,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

fn ignore_limb<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(ModularSquareSolveError::Arithmetic(BigIntError::LimbLimit)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn min_bound(
    a: Option<BigInt>,
    b: Option<BigInt>,
    integer: &mut BigIntBudget,
) -> Result<Option<BigInt>> {
    match (a, b) {
        (Some(a), Some(b)) => {
            if a.checked_cmp(&b, integer)? == Ordering::Greater {
                Ok(Some(b))
            } else {
                Ok(Some(a))
            }
        }
        (Some(a), None) => Ok(Some(a)),
        (None, b) => Ok(b),
    }
}

fn mul_if_fits(
    a: Option<BigInt>,
    b: &BigInt,
    integer: &mut BigIntBudget,
) -> Result<Option<BigInt>> {
    match a {
        Some(a) => ignore_limb(a.checked_mul(b, integer).map_err(Into::into)),
        None => Ok(None),
    }
}

/// A row L1 determinant bound, and the previous common Cramer bound.
/// Overflowing positive products are optional, not silently truncated.
///
/// The zero-row case is detected from the trusted entries before these
/// products; every row sum is positive on the remaining branch.
fn row_bounds(
    p: Problem<'_>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(Option<BigInt>, Option<BigInt>)> {
    let mut det = Some(BigInt::from_u64(1, integer)?);
    let mut cramer = Some(BigInt::from_u64(1, integer)?);
    for row in 0..p.n {
        let abs_sum = (|| -> Result<BigInt> {
            let mut s = BigInt::zero();
            for entry in &p.a[row * p.n..(row + 1) * p.n] {
                execution.work(1)?;
                s = s.checked_add(&entry.checked_clone(integer)?.into_abs(), integer)?;
            }
            Ok(s)
        })();
        let Some(s) = ignore_limb(abs_sum)? else {
            // Sum and all nonzero-row products exceed the limb cap.
            return Ok((None, None));
        };
        if s.is_zero() {
            return Err(ModularSquareSolveError::NoNonsingularPrime);
        }
        det = mul_if_fits(det, &s, integer)?;
        if let Some(old) = cramer {
            cramer = ignore_limb((|| -> Result<BigInt> {
                let mut max = BigInt::zero();
                for entry in &p.b[row * p.k..(row + 1) * p.k] {
                    execution.work(1)?;
                    if entry.checked_cmp_abs(&max, integer)? == Ordering::Greater {
                        max = entry.checked_clone(integer)?.into_abs();
                    }
                }
                Ok(old.checked_mul(&s.checked_add(&max, integer)?, integer)?)
            })())?;
        }
    }
    Ok((det, cramer))
}

/// If c_j is the column L1 norm of A, and b is the largest RHS-column
/// L1 norm, Hadamard gives every replacement-column determinant the bound
/// b * product(c_j except the smallest c_j). No large division or square
/// root is required. The determinant bound is product(c_j).
fn column_bounds(
    p: Problem<'_>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(Option<BigInt>, Option<BigInt>)> {
    let mut sums = execution.reserve(p.n)?;
    let mut min_index = 0usize;
    for col in 0..p.n {
        let sum = ignore_limb((|| -> Result<BigInt> {
            let mut s = BigInt::zero();
            for row in 0..p.n {
                execution.work(1)?;
                let a = &p.a[row * p.n + col];
                s = s.checked_add(&a.checked_clone(integer)?.into_abs(), integer)?;
            }
            Ok(s)
        })())?;
        let Some(sum) = sum else {
            // All nonzero-column products that contain this oversized norm
            // exceed the limb cap. Another independent row bound may fit.
            return Ok((None, None));
        };
        if sum.is_zero() {
            return Err(ModularSquareSolveError::NoNonsingularPrime);
        }
        if col != 0 && sum.checked_cmp(&sums[min_index], integer)? == Ordering::Less {
            min_index = col;
        }
        sums.push(sum);
    }
    let mut without_min = Some(BigInt::from_u64(1, integer)?);
    execution.work(p.n)?;
    for (j, c) in sums.iter().enumerate() {
        if j != min_index {
            without_min = mul_if_fits(without_min, c, integer)?;
        }
    }

    // The determinant-only bound can fit independently of a large RHS.
    let det = match without_min.as_ref() {
        Some(product) => ignore_limb(
            product
                .checked_mul(&sums[min_index], integer)
                .map_err(Into::into),
        )?,
        None => None,
    };
    let cramer = ignore_limb((|| -> Result<BigInt> {
        let mut bmax = BigInt::zero();
        for col in 0..p.k {
            let mut s = BigInt::zero();
            for row in 0..p.n {
                execution.work(1)?;
                let b = &p.b[row * p.k + col];
                s = s.checked_add(&b.checked_clone(integer)?.into_abs(), integer)?;
            }
            if s.checked_cmp(&bmax, integer)? == Ordering::Greater {
                bmax = s;
            }
        }
        // If B is literally zero, every Cramer numerator is exactly zero,
        // even if the product of A column norms exceeded the limb cap.
        if bmax.is_zero() {
            return Ok(BigInt::zero());
        }
        Ok(without_min
            .ok_or(BigIntError::LimbLimit)?
            .checked_mul(&bmax, integer)?)
    })())?;
    Ok((det, cramer))
}

fn strict(modulus: &BigInt, magnitude: &BigInt, integer: &mut BigIntBudget) -> Result<bool> {
    // M > 2B without allocating an oversized 2B before enough fields exist.
    if modulus.checked_cmp(magnitude, integer)? != Ordering::Greater {
        return Ok(false);
    }
    Ok(modulus
        .checked_sub(magnitude, integer)?
        .checked_cmp(magnitude, integer)?
        == Ordering::Greater)
}

fn centered(
    block: &ModularBatchReconstruction,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<Vec<BigInt>> {
    execution.entries(block.width())?;
    execution.work(block.width())?;
    let mut out = execution.reserve(block.width())?;
    for r in block.representatives() {
        let negative = block.modulus_product().checked_sub(r, integer)?;
        if r.checked_cmp(&negative, integer)? == Ordering::Greater {
            out.push(negative.into_negated());
        } else {
            out.push(r.checked_clone(integer)?);
        }
    }
    block.replay_integers(&out, integer)?;
    Ok(out)
}

fn to_solution(
    mut block: Vec<BigInt>,
    determinant_bound: &BigInt,
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularSquareSolution> {
    let determinant = block.pop().ok_or(ReconstructionError::ReplayMismatch)?;
    if determinant.checked_cmp_abs(determinant_bound, integer)? == Ordering::Greater {
        return Err(ReconstructionError::NoBoundedCandidate.into());
    }
    let negative = determinant.is_negative();
    let denominator = determinant.into_abs();
    execution.work(block.len())?;
    if negative {
        for v in &mut block {
            *v = std::mem::replace(v, BigInt::zero()).into_negated();
        }
    }
    Ok(ModularSquareSolution {
        denominator,
        numerators: block,
        nonsingular_field: field,
    })
}

/// Opt-in tighter/proof-driven reconstruction of a nonsingular integer square
/// system. The determinant is uniquely reconstructed once M > 2 B_det.
/// In proof-driven mode, centered Cramer residue candidates are accepted
/// only after independent exact multiplication A*N = |det A|*B and a
/// nonsingular field witness. The unique solution over Q forces N to be
/// exactly the determinant-scaled Cramer numerators, even if M has not
/// exceeded the conservative Cramer bound.
///
/// All supplied primes (including an unused tail) must be distinct; resource
/// and exact replay failures are transactional. A product mismatch on an
/// early candidate is the *only* retried failure. Exhaustion is inconclusive.
/// Earlier failed attempts consume the original cumulative budgets, so this
/// strategy is not a universal performance improvement. The ordinary square
/// and rectangular solvers retain their established strict behavior.
#[allow(clippy::too_many_arguments)]
pub fn solve_modular_square_integer_system_strategic(
    order: usize,
    coefficient: &[BigInt],
    rhs_columns: usize,
    rhs: &[BigInt],
    fields: &[PrimeField],
    strategy: ModularSquareStrategy,
    limits: ModularSquareSolveLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularSquareStrategicSolve> {
    let mut execution = ExecutionBudget::new(limits.execution);
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let p = Problem::new(
        order,
        coefficient,
        rhs_columns,
        rhs,
        &mut execution,
        integer,
    )?;
    if fields.len() > limits.max_primes {
        return Err(ModularSquareSolveError::TooManyPrimes);
    }
    execution.entries(fields.len())?;
    for (i, &f) in fields.iter().enumerate() {
        execution.work(i + 1)?;
        if fields[..i].contains(&f) {
            return Err(ModularSquareSolveError::DuplicatePrime(f.modulus()));
        }
    }
    if fields.is_empty() {
        return Err(ModularSquareSolveError::NoNonsingularPrime);
    }
    let (row_det, row_cramer) = row_bounds(p, &mut execution, integer)?;
    let (col_det, col_cramer) = column_bounds(p, &mut execution, integer)?;
    let determinant_bound = min_bound(row_det, col_det, integer)?.ok_or(BigIntError::LimbLimit)?;
    let cramer_bound = min_bound(row_cramer, col_cramer, integer)?;
    if strategy == ModularSquareStrategy::TightBounds && cramer_bound.is_none() {
        return Err(BigIntError::LimbLimit.into());
    }
    let width = rhs.len().checked_add(1).ok_or(Error::ShapeOverflow)?;
    execution.entries(width)?;
    let mut batch = ModularBatchReconstruction::new(width, fields.len(), integer)?;
    let mut accepted = execution.reserve(fields.len())?;
    let mut skipped = execution.reserve(fields.len())?;
    let mut verification_attempts = 0usize;
    let mut rejected_replays = 0usize;
    for &field in fields {
        execution.work(1)?;
        let Some(residues) = p.evaluate(field, &mut execution, integer)? else {
            skipped.push(field);
            continue;
        };
        batch.add_prime(field, &residues, integer)?;
        accepted.push(field);
        if !strict(batch.modulus_product(), &determinant_bound, integer)? {
            continue;
        }
        let full = match &cramer_bound {
            Some(bound) => strict(batch.modulus_product(), bound, integer)?,
            None => false,
        };
        let block = if full {
            // M > 2 * max(B_det, B_Cramer), ordinary strict signed CRT.
            let common = cramer_bound
                .as_ref()
                .ok_or(ReconstructionError::ReplayMismatch)?;
            let bound = if common.checked_cmp(&determinant_bound, integer)? == Ordering::Less {
                &determinant_bound
            } else {
                common
            };
            batch.reconstruct_signed(BatchMagnitudeBounds::Uniform(bound), integer)?
        } else if strategy == ModularSquareStrategy::ProofDriven {
            centered(&batch, &mut execution, integer)?
        } else {
            continue;
        };
        let solution = to_solution(
            block,
            &determinant_bound,
            accepted[0],
            &mut execution,
            integer,
        )?;
        verification_attempts += 1;
        match p.verify(&solution, &mut execution, integer) {
            Ok(()) => {
                let (requested_bytes, execution_work) = execution.usage();
                return Ok(ModularSquareStrategicSolve {
                    solution,
                    determinant_bound,
                    cramer_bound,
                    accepted_fields: accepted,
                    skipped_fields: skipped,
                    verification_attempts,
                    rejected_replays,
                    execution_work,
                    requested_bytes,
                    arithmetic_work: integer.work_used() - start_work,
                    arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
                });
            }
            Err(ModularSquareSolveError::ProductMismatch { .. }) if !full => {
                rejected_replays += 1;
            }
            Err(e) => return Err(e),
        }
    }
    if accepted.is_empty() {
        Err(ModularSquareSolveError::NoNonsingularPrime)
    } else {
        Err(ModularSquareSolveError::InsufficientModulus)
    }
}

/// Independently verified exact determinant and rational-solution evidence.
/// Constructor diagnostics and caller-supplied bounds are not trusted.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularSquareStrategicVerification {
    pub determinant_bound: BigInt,
    pub modulus_product: BigInt,
    pub determinant_negative: bool,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

fn trusted_det_bound(
    p: Problem<'_>,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<BigInt> {
    // Recompute the determinant-only L1 Hadamard bound in either direction,
    // with no RHS magnitude work and no reliance on a constructor cap.
    let mut bounds = [None, None];
    for (orientation, out) in bounds.iter_mut().enumerate() {
        *out = ignore_limb((|| -> Result<BigInt> {
            let mut product = BigInt::from_u64(1, integer)?;
            for i in 0..p.n {
                let mut sum = BigInt::zero();
                for j in 0..p.n {
                    execution.work(1)?;
                    let ix = if orientation == 0 {
                        i * p.n + j
                    } else {
                        j * p.n + i
                    };
                    sum = sum.checked_add(&p.a[ix].checked_clone(integer)?.into_abs(), integer)?;
                }
                if sum.is_zero() {
                    return Err(ModularSquareSolveError::NoNonsingularPrime);
                }
                product = product.checked_mul(&sum, integer)?;
            }
            Ok(product)
        })())?;
    }
    let [row, col] = bounds;
    min_bound(row, col, integer)?.ok_or(BigIntError::LimbLimit.into())
}

// Independently compute the determinant of A alone by forward elimination.
// The constructor uses block Gauss-Jordan, with different row normalization
// and RHS operations; the verifier never calls that code or the batch CRT
// accumulator.
fn determinant_modulo(
    p: Problem<'_>,
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<u64> {
    execution.entries(p.a.len())?;
    execution.work(p.a.len())?;
    let mut a = execution.reserve(p.a.len())?;
    for v in p.a {
        a.push(v.mod_u64(field.modulus(), integer)?);
    }
    let mut determinant = 1u64;
    let n = p.n;
    for col in 0..n {
        let mut pivot = col;
        while pivot < n {
            execution.work(1)?;
            if a[pivot * n + col] != 0 {
                break;
            }
            pivot += 1;
        }
        if pivot == n {
            return Ok(0);
        }
        if pivot != col {
            execution.work(n - col + 1)?;
            for j in col..n {
                a.swap(pivot * n + j, col * n + j);
            }
            determinant = field.subtract(0, determinant);
        }
        let d = a[col * n + col];
        execution.work(129)?;
        determinant = field.multiply(determinant, d);
        let inverse = field.inverse(d).map_err(ReconstructionError::Field)?;
        for row in col + 1..n {
            execution.work(1)?;
            let raw = a[row * n + col];
            if raw == 0 {
                continue;
            }
            execution.work(1)?;
            let factor = field.multiply(raw, inverse);
            execution.loop_work(n - col - 1, 2)?;
            for j in col + 1..n {
                a[row * n + j] =
                    field.subtract(a[row * n + j], field.multiply(factor, a[col * n + j]));
            }
            a[row * n + col] = 0;
        }
    }
    Ok(determinant)
}

/// Independently verify the exact determinant magnitude and Cramer-scaled
/// solution contained in a strategic certificate, against trusted A and B.
///
/// Recompute the determinant-only L1 bound, evaluate det A modulo every
/// distinct accepted prime by forward elimination, and require a single
/// consistent sign of the positive denominator across *all* observations.
/// Strict CRT uniqueness proves that denominator = |det A|. Separately
/// verify nonsingularity and A*N = denominator*B, which establishes the
/// exact determinant-scaled Cramer numerators. No constructor residues,
/// Cramer bound, field-prefix diagnostics or resource counters are trusted.
/// Valid certificates need not use the shortest sufficient prime prefix.
pub fn verify_modular_square_strategic_solution(
    order: usize,
    coefficient: &[BigInt],
    rhs_columns: usize,
    rhs: &[BigInt],
    candidate: &ModularSquareStrategicSolve,
    limits: ModularSquareSolveLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularSquareStrategicVerification> {
    let (start_work, start_bytes) = (integer.work_used(), integer.bytes_used());
    let mut execution = ExecutionBudget::new(limits.execution);
    let p = Problem::new(
        order,
        coefficient,
        rhs_columns,
        rhs,
        &mut execution,
        integer,
    )?;
    let fields = &candidate.accepted_fields;
    if fields.len() > limits.max_primes {
        return Err(ModularSquareSolveError::TooManyPrimes);
    }
    if fields.is_empty() {
        return Err(ModularSquareSolveError::NoNonsingularPrime);
    }
    execution.entries(fields.len())?;
    for (i, &f) in fields.iter().enumerate() {
        execution.work(i + 1)?;
        if fields[..i].contains(&f) {
            return Err(ModularSquareSolveError::DuplicatePrime(f.modulus()));
        }
    }
    let determinant_bound = trusted_det_bound(p, &mut execution, integer)?;
    let denominator = &candidate.solution.denominator;
    if denominator.is_negative() || denominator.is_zero() {
        return Err(ModularSquareSolveError::NonpositiveDenominator);
    }
    if denominator.checked_cmp(&determinant_bound, integer)? == Ordering::Greater {
        return Err(ReconstructionError::NoBoundedCandidate.into());
    }
    let mut modulus = BigInt::from_u64(1, integer)?;
    for &f in fields {
        execution.work(1)?;
        modulus = modulus.checked_mul_u64(f.modulus(), integer)?;
    }
    if !strict(&modulus, &determinant_bound, integer)? {
        return Err(ModularSquareSolveError::InsufficientModulus);
    }
    let mut positive = true;
    let mut negative = true;
    for &f in fields {
        let det = determinant_modulo(p, f, &mut execution, integer)?;
        if det == 0 {
            return Err(ModularSquareSolveError::InvalidNonsingularityWitness);
        }
        let d = denominator.mod_u64(f.modulus(), integer)?;
        execution.work(2)?;
        positive &= det == d;
        negative &= det == f.subtract(0, d);
        if !positive && !negative {
            return Err(ReconstructionError::ReplayMismatch.into());
        }
    }
    // Both signs cannot match under M > 2B and 0 < denominator <= B.
    if positive == negative {
        return Err(ReconstructionError::ReplayMismatch.into());
    }
    p.verify(&candidate.solution, &mut execution, integer)?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularSquareStrategicVerification {
        determinant_bound,
        modulus_product: modulus,
        determinant_negative: negative,
        execution_work,
        requested_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
