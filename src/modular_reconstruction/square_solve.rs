//! Exact nonsingular square integer systems by prime-field block elimination.

use std::{cmp::Ordering, error, fmt};

use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error, ExecutionBudget, Limits, PrimeField},
};

use super::{
    BatchMagnitudeBounds, BatchReconstructionError, ModularBatchReconstruction, ReconstructionError,
};

mod strategic;
pub use strategic::{
    ModularSquareStrategicSolve, ModularSquareStrategicVerification, ModularSquareStrategy,
    solve_modular_square_integer_system_strategic, verify_modular_square_strategic_solution,
};

/// Cumulative admission for one modular solve, including all supplied primes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularSquareSolveLimits {
    /// Maximum number of supplied distinct validated fields.
    pub max_primes: usize,
    /// Matrix buffers and logical modular / verification work (all primes combined).
    pub execution: Limits,
}

impl Default for ModularSquareSolveLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            execution: Limits::default(),
        }
    }
}

/// A completed exact solution certificate for A X = B.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularSquareSolution {
    /// A positive common denominator. The constructor uses |det A|.
    pub denominator: BigInt,
    /// Row-major numerators, with the same shape as B.
    pub numerators: Vec<BigInt>,
    /// A field in which A is nonsingular, certifying uniqueness over Q.
    pub nonsingular_field: PrimeField,
}

/// Certified result and construction evidence; no reduced-fraction claim.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularSquareSolve {
    pub solution: ModularSquareSolution,
    /// Proven magnitude cap for det A and every Cramer numerator.
    pub magnitude_bound: BigInt,
    /// Distinct nonsingular fields actually used for reconstruction.
    pub accepted_fields: Vec<PrimeField>,
    /// Singular reductions encountered before completion.
    pub skipped_fields: Vec<PrimeField>,
    /// Cumulative logical matrix/modular work; not elapsed time.
    pub execution_work: usize,
    /// Cumulative requested buffer bytes, separate from scalar arithmetic.
    pub requested_bytes: usize,
    /// Work charged to the caller's integer budget during this call.
    pub arithmetic_work: u64,
    /// Requested integer capacity during this call.
    pub arithmetic_requested_bytes: usize,
}

/// Failure to complete a bounded solve or verify an untrusted certificate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularSquareSolveError {
    Storage(Error),
    Arithmetic(BigIntError),
    Reconstruction(ReconstructionError),
    /// A field occurred more than once, even if a reduction would be singular.
    DuplicatePrime(u64),
    TooManyPrimes,
    /// No supplied field witnessed nonsingularity. Not a singularity proof.
    NoNonsingularPrime,
    /// Some usable primes existed, but did not exceed the strict bound.
    InsufficientModulus,
    /// Invalid common denominator.
    NonpositiveDenominator,
    /// The proposed nonsingularity witness failed.
    InvalidNonsingularityWitness,
    /// Exact integer product A N differs from d B.
    ProductMismatch {
        row: usize,
        column: usize,
    },
}

impl From<Error> for ModularSquareSolveError {
    fn from(value: Error) -> Self {
        Self::Storage(value)
    }
}
impl From<BigIntError> for ModularSquareSolveError {
    fn from(value: BigIntError) -> Self {
        Self::Arithmetic(value)
    }
}
impl From<ReconstructionError> for ModularSquareSolveError {
    fn from(value: ReconstructionError) -> Self {
        Self::Reconstruction(value)
    }
}
impl From<BatchReconstructionError> for ModularSquareSolveError {
    fn from(value: BatchReconstructionError) -> Self {
        // Preserve the established square solver's error categories.
        use BatchReconstructionError as B;
        match value {
            B::ZeroWidth => Self::Storage(Error::ZeroExtent(0)),
            B::WidthMismatch { expected, actual } => {
                Self::Storage(Error::EntryCountMismatch { expected, actual })
            }
            B::CongruenceLimit(cap) => {
                Self::Reconstruction(ReconstructionError::CongruenceLimit(cap))
            }
            B::DuplicatePrime(p) => Self::DuplicatePrime(p),
            B::NoncanonicalResidue {
                modulus, residue, ..
            } => {
                Self::Reconstruction(ReconstructionError::NoncanonicalResidue { modulus, residue })
            }
            B::InvalidBound { .. } => Self::Reconstruction(ReconstructionError::InvalidBound),
            B::InsufficientModulus { .. } => Self::InsufficientModulus,
            B::NoBoundedCandidate { .. } => {
                Self::Reconstruction(ReconstructionError::NoBoundedCandidate)
            }
            B::ReplayMismatch { .. } => Self::Reconstruction(ReconstructionError::ReplayMismatch),
            B::Arithmetic(e) => Self::Reconstruction(ReconstructionError::Arithmetic(e)),
            B::Field(e) => Self::Reconstruction(ReconstructionError::Field(e)),
        }
    }
}
impl fmt::Display for ModularSquareSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(f),
            Self::Arithmetic(e) => e.fmt(f),
            Self::Reconstruction(e) => e.fmt(f),
            Self::DuplicatePrime(p) => write!(f, "duplicate prime {p}"),
            Self::TooManyPrimes => write!(f, "supplied prime count exceeds limit"),
            Self::NoNonsingularPrime => write!(f, "no supplied field proves nonsingularity"),
            Self::InsufficientModulus => write!(f, "insufficient nonsingular prime product"),
            Self::NonpositiveDenominator => write!(f, "common denominator must be positive"),
            Self::InvalidNonsingularityWitness => {
                write!(f, "supplied field has a singular reduction")
            }
            Self::ProductMismatch { row, column } => {
                write!(f, "solution product mismatch at ({row}, {column})")
            }
        }
    }
}
impl error::Error for ModularSquareSolveError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Arithmetic(e) => Some(e),
            Self::Reconstruction(e) => Some(e),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, ModularSquareSolveError>;

#[derive(Clone, Copy)]
struct Problem<'a> {
    n: usize,
    k: usize,
    a: &'a [BigInt],
    b: &'a [BigInt],
}

impl<'a> Problem<'a> {
    fn new(
        n: usize,
        a: &'a [BigInt],
        k: usize,
        b: &'a [BigInt],
        execution: &mut ExecutionBudget,
        integer: &BigIntBudget,
    ) -> Result<Self> {
        execution.order(2)?;
        if n == 0 {
            return Err(Error::ZeroExtent(0).into());
        }
        if k == 0 {
            return Err(Error::ZeroExtent(1).into());
        }
        let ac = n.checked_mul(n).ok_or(Error::ShapeOverflow)?;
        let bc = n.checked_mul(k).ok_or(Error::ShapeOverflow)?;
        for (count, actual) in [(ac, a.len()), (bc, b.len())] {
            execution.entries(count)?;
            if actual != count {
                return Err(Error::EntryCountMismatch {
                    expected: count,
                    actual,
                }
                .into());
            }
        }
        execution.work(ac.checked_add(bc).ok_or(Error::ShapeOverflow)?)?;
        // Admission also covers entries unused by a later zero shortcut.
        for value in a.iter().chain(b) {
            if value.limb_len() > integer.limits().max_limbs {
                return Err(BigIntError::LimbLimit.into());
            }
        }
        Ok(Self { n, k, a, b })
    }

    fn magnitude_bound(
        self,
        execution: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<BigInt> {
        // Hadamard, with Euclidean row norm <= sum of absolute entries.
        // Each Cramer replacement removes one A entry and adds one B entry,
        // hence one common conservative bound works for the entire RHS block.
        let mut bound = BigInt::from_u64(1, integer)?;
        for row in 0..self.n {
            let mut sum = BigInt::zero();
            for entry in &self.a[row * self.n..(row + 1) * self.n] {
                execution.work(1)?;
                sum = sum.checked_add(&entry.checked_clone(integer)?.into_abs(), integer)?;
            }
            let mut rhs_max = BigInt::zero();
            for entry in &self.b[row * self.k..(row + 1) * self.k] {
                execution.work(1)?;
                let abs = entry.checked_clone(integer)?.into_abs();
                if abs.checked_cmp(&rhs_max, integer)? == Ordering::Greater {
                    rhs_max = abs;
                }
            }
            sum = sum.checked_add(&rhs_max, integer)?;
            bound = bound.checked_mul(&sum, integer)?;
        }
        Ok(bound)
    }

    // One Gauss-Jordan elimination for all RHS columns. det accumulates
    // unnormalized pivots and swap signs, independently of RHS.
    fn evaluate(
        self,
        field: PrimeField,
        execution: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<Option<Vec<u64>>> {
        let n = self.n;
        let width = n.checked_add(self.k).ok_or(Error::ShapeOverflow)?;
        let count = n.checked_mul(width).ok_or(Error::ShapeOverflow)?;
        execution.entries(count)?;
        execution.work(count)?;
        let mut cells = execution.reserve(count)?;
        let p = field.modulus();
        for row in 0..n {
            for entry in self.a[row * n..(row + 1) * n]
                .iter()
                .chain(&self.b[row * self.k..(row + 1) * self.k])
            {
                cells.push(entry.mod_u64(p, integer)?);
            }
        }
        let mut det = 1;
        for col in 0..n {
            let mut pivot = col;
            while pivot < n {
                execution.work(1)?;
                if cells[pivot * width + col] != 0 {
                    break;
                }
                pivot += 1;
            }
            if pivot == n {
                return Ok(None);
            }
            if pivot != col {
                execution.work(width)?;
                for j in 0..width {
                    cells.swap(pivot * width + j, col * width + j);
                }
                execution.work(1)?;
                det = field.subtract(0, det);
            }
            let d = cells[col * width + col];
            execution.work(129)?; // product plus <=128 inversion products
            det = field.multiply(det, d);
            let inv = field.inverse(d).map_err(ReconstructionError::Field)?;
            execution.work(width - col)?;
            for j in col..width {
                cells[col * width + j] = field.multiply(cells[col * width + j], inv);
            }
            for row in 0..n {
                execution.work(1)?;
                if row == col {
                    continue;
                }
                let factor = cells[row * width + col];
                if factor == 0 {
                    continue;
                }
                execution.loop_work(width - col, 2)?;
                for j in col..width {
                    let term = field.multiply(factor, cells[col * width + j]);
                    cells[row * width + j] = field.subtract(cells[row * width + j], term);
                }
            }
        }
        let coordinates = self.b.len().checked_add(1).ok_or(Error::ShapeOverflow)?;
        execution.work(coordinates)?;
        let mut numerators = execution.reserve(coordinates)?;
        for row in 0..n {
            for col in n..width {
                numerators.push(field.multiply(det, cells[row * width + col]));
            }
        }
        numerators.push(det);
        Ok(Some(numerators))
    }

    // Independent forward elimination of coefficient residues only. The
    // verifier does not rerun block Gauss-Jordan or any CRT computation.
    fn nonsingular(
        self,
        field: PrimeField,
        execution: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<bool> {
        let n = self.n;
        execution.work(self.a.len())?;
        let mut m = execution.reserve(self.a.len())?;
        for x in self.a {
            m.push(x.mod_u64(field.modulus(), integer)?);
        }
        for col in 0..n {
            let mut pivot = col;
            while pivot < n {
                execution.work(1)?;
                if m[pivot * n + col] != 0 {
                    break;
                }
                pivot += 1;
            }
            if pivot == n {
                return Ok(false);
            }
            if pivot != col {
                execution.work(n - col)?;
                for j in col..n {
                    m.swap(pivot * n + j, col * n + j);
                }
            }
            execution.work(128)?;
            let inv = field
                .inverse(m[col * n + col])
                .map_err(ReconstructionError::Field)?;
            for i in col + 1..n {
                execution.work(1)?;
                let raw = m[i * n + col];
                if raw == 0 {
                    continue;
                }
                execution.work(1)?;
                let factor = field.multiply(raw, inv);
                execution.loop_work(n - col, 2)?;
                for j in col..n {
                    m[i * n + j] =
                        field.subtract(m[i * n + j], field.multiply(factor, m[col * n + j]));
                }
            }
        }
        Ok(true)
    }

    fn verify(
        self,
        solution: &ModularSquareSolution,
        execution: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> Result<()> {
        if solution.denominator.is_zero() || solution.denominator.is_negative() {
            return Err(ModularSquareSolveError::NonpositiveDenominator);
        }
        if solution.numerators.len() != self.b.len() {
            return Err(Error::EntryCountMismatch {
                expected: self.b.len(),
                actual: solution.numerators.len(),
            }
            .into());
        }
        execution.work(
            solution
                .numerators
                .len()
                .checked_add(1)
                .ok_or(Error::ShapeOverflow)?,
        )?;
        for value in solution
            .numerators
            .iter()
            .chain(std::iter::once(&solution.denominator))
        {
            if value.limb_len() > integer.limits().max_limbs {
                return Err(BigIntError::LimbLimit.into());
            }
        }
        if !self.nonsingular(solution.nonsingular_field, execution, integer)? {
            return Err(ModularSquareSolveError::InvalidNonsingularityWitness);
        }
        for i in 0..self.n {
            for j in 0..self.k {
                let mut sum = BigInt::zero();
                for s in 0..self.n {
                    execution.work(1)?;
                    let a = &self.a[i * self.n + s];
                    let num = &solution.numerators[s * self.k + j];
                    if !a.is_zero() && !num.is_zero() {
                        sum = sum.checked_add(&a.checked_mul(num, integer)?, integer)?;
                    }
                }
                execution.work(1)?;
                let rhs = solution
                    .denominator
                    .checked_mul(&self.b[i * self.k + j], integer)?;
                if sum.checked_cmp(&rhs, integer)? != Ordering::Equal {
                    return Err(ModularSquareSolveError::ProductMismatch { row: i, column: j });
                }
            }
        }
        Ok(())
    }
}

/// Verify a common-denominator square solution against trusted row-major A
/// and B using one nonsingular prime and exact integer multiply-back.
/// The verifier establishes unique rational solution, not that d equals
/// |det A| or that the common fraction is reduced.
pub fn verify_modular_square_solution(
    order: usize,
    coefficient: &[BigInt],
    rhs_columns: usize,
    rhs: &[BigInt],
    solution: &ModularSquareSolution,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<()> {
    let mut execution = ExecutionBudget::new(limits);
    Problem::new(
        order,
        coefficient,
        rhs_columns,
        rhs,
        &mut execution,
        integer,
    )?
    .verify(solution, &mut execution, integer)
}

/// Solve a positive-order square integer system with one or more RHS
/// columns. Returns the unique rational solution, in row-major common-
/// denominator form with d = |det A|. For each nonsingular prime, use
/// one block elimination to recover det A and all Cramer numerators.
/// Singular primes are skipped; failure to collect sufficient usable
/// modulus is inconclusive, never a proof of singularity over Q.
///
/// Both execution and shared integer budgets include construction and
/// independent replay. No partial result is returned on any failure.
pub fn solve_modular_square_integer_system(
    order: usize,
    coefficient: &[BigInt],
    rhs_columns: usize,
    rhs: &[BigInt],
    fields: &[PrimeField],
    limits: ModularSquareSolveLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularSquareSolve> {
    let mut execution = ExecutionBudget::new(limits.execution);
    solve_square_with_budget(
        (order, coefficient, rhs_columns, rhs),
        fields,
        limits.max_primes,
        &mut execution,
        integer,
    )
}

// A rectangular solve reuses this core after selecting an exact pivot minor.
// Both calls share the same execution and integer budget; there is no reset
// between discovery, reconstruction, and all-row verification.
pub(super) fn solve_square_with_budget(
    shape_and_entries: (usize, &[BigInt], usize, &[BigInt]),
    fields: &[PrimeField],
    max_primes: usize,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularSquareSolve> {
    let (order, coefficient, rhs_columns, rhs) = shape_and_entries;
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (start_execution_bytes, start_execution_work) = execution.usage();
    let problem = Problem::new(order, coefficient, rhs_columns, rhs, execution, integer)?;
    if fields.len() > max_primes {
        return Err(ModularSquareSolveError::TooManyPrimes);
    }
    execution.entries(fields.len())?;
    for (i, &f) in fields.iter().enumerate() {
        execution.work(i + 1)?;
        if fields[..i].contains(&f) {
            return Err(ModularSquareSolveError::DuplicatePrime(f.modulus()));
        }
    }
    let bound = problem.magnitude_bound(execution, integer)?;
    let threshold = bound.checked_mul_u64(2, integer)?;
    let mut accepted = execution.reserve(fields.len())?;
    let mut skipped = execution.reserve(fields.len())?;
    let coordinates = rhs.len().checked_add(1).ok_or(Error::ShapeOverflow)?;
    execution.entries(coordinates)?;
    let mut reconstruction = ModularBatchReconstruction::new(coordinates, fields.len(), integer)?;
    for &field in fields {
        execution.work(1)?;
        let Some(residues) = problem.evaluate(field, execution, integer)? else {
            skipped.push(field);
            continue;
        };
        // One complete observation: Cramer block followed by its determinant.
        reconstruction.add_prime(field, &residues, integer)?;
        accepted.push(field);
        if reconstruction
            .modulus_product()
            .checked_cmp(&threshold, integer)?
            == Ordering::Greater
        {
            break;
        }
    }
    let Some(&nonsingular_field) = accepted.first() else {
        return Err(ModularSquareSolveError::NoNonsingularPrime);
    };
    if reconstruction
        .modulus_product()
        .checked_cmp(&threshold, integer)?
        != Ordering::Greater
    {
        return Err(ModularSquareSolveError::InsufficientModulus);
    }
    let mut numerators =
        reconstruction.reconstruct_signed(BatchMagnitudeBounds::Uniform(&bound), integer)?;
    // The width is rhs.len()+1 and reconstruct_signed returns that full block.
    let signed_det = numerators
        .pop()
        .ok_or(ReconstructionError::ReplayMismatch)?;
    let negative = signed_det.is_negative();
    let denominator = signed_det.into_abs();
    execution.work(rhs.len())?;
    if negative {
        for num in &mut numerators {
            *num = std::mem::replace(num, BigInt::zero()).into_negated();
        }
    }
    let solution = ModularSquareSolution {
        denominator,
        numerators,
        nonsingular_field,
    };
    problem.verify(&solution, execution, integer)?;
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularSquareSolve {
        solution,
        magnitude_bound: bound,
        accepted_fields: accepted,
        skipped_fields: skipped,
        execution_work: execution_work - start_execution_work,
        requested_bytes: requested_bytes - start_execution_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
