//! Exact rectangular integer rank and affine systems by modular pivot minors.
//!
//! A nonzero minor modulo a validated prime proves a rational rank lower
//! bound. Exact integer replay of all nonpivot columns in its column span
//! proves the matching upper bound. The same coordinate system classifies
//! every RHS, rather than assuming a modular rank or consistency is exact.

use std::{cmp::Ordering, error, fmt};

use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error, ExecutionBudget, Limits, PrimeField, PrimeFieldError},
};

use super::{ModularSquareSolveError, square_solve::solve_square_with_budget};

/// Borrowed positive-shape integer coefficient matrix and a block of RHS.
/// Both slices are row-major. `rhs_columns == 0` is a rank/kernel query.
/// All consuming operations validate the dimensions and coefficient limits.
#[derive(Clone, Copy, Debug)]
pub struct ModularRectangularSystem<'a> {
    pub rows: usize,
    pub columns: usize,
    pub coefficient: &'a [BigInt],
    pub rhs_columns: usize,
    pub rhs: &'a [BigInt],
}

/// Select the rank-discovery schedule, never the certificate semantics.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ModularRankDiscovery {
    /// Collect the largest observed rank first; avoid reconstructing inferior
    /// pivot profiles. Stops discovery immediately at full possible rank.
    #[default]
    LargestObserved,
    /// Attempt exact certification at each increasing modular rank, or
    /// retry a different minor after insufficient CRT precision.
    /// On successful full replay, stop discovery immediately, even for
    /// rank-deficient systems. Failed attempts consume the same budgets.
    ProofDriven,
}

/// Cumulative limits for discovery, square reconstruction and exact replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularRectangularSolveLimits {
    pub max_primes: usize,
    pub execution: Limits,
    pub discovery: ModularRankDiscovery,
}

impl Default for ModularRectangularSolveLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            execution: Limits::default(),
            discovery: ModularRankDiscovery::default(),
        }
    }
}

/// Compact exact rank, kernel and RHS coordinate certificate.
///
/// Let `r` be the number of pivot columns, `I` the selected rows, `J` the
/// pivot columns and `F` their increasing complement. The selected square
/// minor `A[I,J]` is nonsingular over the witness field when `r > 0`.
/// With `d > 0`, `numerators` has `r` rows and `|F| + rhs_columns` columns:
/// the first block `C` verifies `A[:,J] C = d A[:,F]`; the second `Y`
/// verifies `A[I,J] Y = d B[I,:]`. Column `l` of `Y` is consistent iff
/// `A[:,J] Y[:,l] = d B[:,l]`, otherwise the first failed row is stored.
///
/// In original variable order, a full kernel basis has pivot coordinates
/// `-C/d` and free coordinates the identity on `F`. For each consistent
/// RHS, the particular solution has pivot coordinates `Y[:,l]/d` and all
/// free coordinates zero. All solutions are that particular solution plus
/// the span of the kernel basis. An external witness must be verified
/// before trusting these conclusions; no reduced-fraction claim is made.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRectangularSolution {
    /// Original row indices (not necessarily sorted); distinct.
    pub pivot_rows: Vec<usize>,
    /// Strictly increasing original column indices.
    pub pivot_columns: Vec<usize>,
    /// Positive common denominator.
    pub denominator: BigInt,
    /// Row-major pivot-coordinate numerators, free columns then RHS columns.
    pub numerators: Vec<BigInt>,
    /// A prime minor witness, absent exactly for rank zero.
    pub nonsingular_field: Option<PrimeField>,
    /// One value per RHS column, `None` for consistent, or first failed row.
    pub inconsistent_rows: Vec<Option<usize>>,
}

impl ModularRectangularSolution {
    /// Claimed rank; an independent verification is needed for untrusted data.
    pub fn rank(&self) -> usize {
        self.pivot_columns.len()
    }
}

/// Certified result and cumulative construction evidence.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularRectangularSolve {
    pub solution: ModularRectangularSolution,
    /// Number of field profile evaluations (zero for literal zero A). A
    /// fallback may revisit fields to select a different minor.
    pub discovery_fields_examined: usize,
    /// Number of exact certifications attempted (including rejected profiles).
    pub certification_attempts: usize,
    /// The fields used for CRT on the final selected minor; empty if no solve needed.
    pub reconstruction_fields: Vec<PrimeField>,
    /// Singular reductions of the selected minor skipped during reconstruction.
    pub skipped_fields: Vec<PrimeField>,
    pub execution_work: usize,
    pub requested_bytes: usize,
    pub arithmetic_work: u64,
    pub arithmetic_requested_bytes: usize,
}

/// A bounded solve or independent verification could not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularRectangularSolveError {
    Storage(Error),
    Arithmetic(BigIntError),
    Field(PrimeFieldError),
    Square(ModularSquareSolveError),
    TooManyPrimes,
    DuplicatePrime(u64),
    /// Nonzero A, but no supplied prime discovered a nonzero minor.
    /// Inconclusive, not a proof of rank zero.
    NoRankWitness,
    /// A selected-row/column count, index, or ordering is invalid.
    InvalidPivotSet,
    /// A missing, extraneous or singular prime minor witness.
    InvalidNonsingularityWitness,
    NonpositiveDenominator,
    /// Exact replay showed a nonpivot column outside the proposed span.
    /// In construction this is an inconclusive bad-rank-profile failure.
    UncertifiedColumnSpan {
        row: usize,
        column: usize,
    },
    /// Selected rows do not match the proposed RHS coordinates.
    RhsCoordinateMismatch {
        row: usize,
        column: usize,
    },
    /// Claimed first failed row differs from exact replay.
    RhsClassificationMismatch {
        column: usize,
    },
}

impl From<Error> for ModularRectangularSolveError {
    fn from(value: Error) -> Self {
        Self::Storage(value)
    }
}
impl From<BigIntError> for ModularRectangularSolveError {
    fn from(value: BigIntError) -> Self {
        Self::Arithmetic(value)
    }
}
impl From<PrimeFieldError> for ModularRectangularSolveError {
    fn from(value: PrimeFieldError) -> Self {
        Self::Field(value)
    }
}
impl From<ModularSquareSolveError> for ModularRectangularSolveError {
    fn from(value: ModularSquareSolveError) -> Self {
        Self::Square(value)
    }
}
impl fmt::Display for ModularRectangularSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => e.fmt(f),
            Self::Arithmetic(e) => e.fmt(f),
            Self::Field(e) => e.fmt(f),
            Self::Square(e) => e.fmt(f),
            Self::TooManyPrimes => write!(f, "supplied prime count exceeds limit"),
            Self::DuplicatePrime(p) => write!(f, "duplicate prime {p}"),
            Self::NoRankWitness => write!(f, "no supplied field found a nonzero minor"),
            Self::InvalidPivotSet => write!(f, "invalid pivot rows or columns"),
            Self::InvalidNonsingularityWitness => write!(f, "invalid prime minor witness"),
            Self::NonpositiveDenominator => write!(f, "common denominator must be positive"),
            Self::UncertifiedColumnSpan { row, column } => {
                write!(f, "column span mismatch at ({row}, {column})")
            }
            Self::RhsCoordinateMismatch { row, column } => {
                write!(
                    f,
                    "selected-row RHS coordinate mismatch at ({row}, {column})"
                )
            }
            Self::RhsClassificationMismatch { column } => {
                write!(f, "RHS classification mismatch for column {column}")
            }
        }
    }
}
impl error::Error for ModularRectangularSolveError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(e) => Some(e),
            Self::Arithmetic(e) => Some(e),
            Self::Field(e) => Some(e),
            Self::Square(e) => Some(e),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, ModularRectangularSolveError>;
type SolveError = ModularRectangularSolveError;

fn count(a: usize, b: usize) -> Result<usize> {
    Ok(a.checked_mul(b).ok_or(Error::ShapeOverflow)?)
}

fn check_length(execution: &ExecutionBudget, expected: usize, actual: usize) -> Result<()> {
    execution.entries(expected)?;
    if expected != actual {
        return Err(Error::EntryCountMismatch { expected, actual }.into());
    }
    Ok(())
}

fn check_limbs(value: &BigInt, integer: &BigIntBudget) -> Result<()> {
    if value.limb_len() > integer.limits().max_limbs {
        return Err(BigIntError::LimbLimit.into());
    }
    Ok(())
}

impl ModularRectangularSystem<'_> {
    fn admit(self, execution: &mut ExecutionBudget, integer: &BigIntBudget) -> Result<()> {
        execution.order(2)?;
        if self.rows == 0 {
            return Err(Error::ZeroExtent(0).into());
        }
        if self.columns == 0 {
            return Err(Error::ZeroExtent(1).into());
        }
        check_length(
            execution,
            count(self.rows, self.columns)?,
            self.coefficient.len(),
        )?;
        check_length(
            execution,
            count(self.rows, self.rhs_columns)?,
            self.rhs.len(),
        )?;
        execution.work(
            self.coefficient
                .len()
                .checked_add(self.rhs.len())
                .ok_or(Error::ShapeOverflow)?,
        )?;
        for entry in self.coefficient.iter().chain(self.rhs) {
            check_limbs(entry, integer)?;
        }
        Ok(())
    }

    fn a(&self, i: usize, j: usize) -> &BigInt {
        &self.coefficient[i * self.columns + j]
    }

    fn b(&self, i: usize, j: usize) -> &BigInt {
        &self.rhs[i * self.rhs_columns + j]
    }
}

struct Profile {
    rows: Vec<usize>,
    columns: Vec<usize>,
    field: PrimeField,
}

fn profile(
    system: ModularRectangularSystem<'_>,
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<Profile> {
    let (m, n) = (system.rows, system.columns);
    let cap = m.min(n);
    let mut cells = execution.reserve(system.coefficient.len())?;
    execution.work(system.coefficient.len())?;
    for value in system.coefficient {
        cells.push(value.mod_u64(field.modulus(), integer)?);
    }
    let mut row_ids = execution.reserve(m)?;
    execution.work(m)?;
    row_ids.extend(0..m);
    let mut rows = execution.reserve(cap)?;
    let mut columns = execution.reserve(cap)?;
    // Row ids carry the original rows, even after elimination and swapping.
    // Restricting the triangular elimination to the selected rows gives a
    // nonzero minor in the original matrix, on the selected pivot columns.
    for col in 0..n {
        let rank = rows.len();
        if rank == m {
            break;
        }
        let mut pivot = rank;
        while pivot < m {
            execution.work(1)?;
            if cells[pivot * n + col] != 0 {
                break;
            }
            pivot += 1;
        }
        if pivot == m {
            continue;
        }
        if pivot != rank {
            execution.work(n - col + 1)?;
            for j in col..n {
                cells.swap(pivot * n + j, rank * n + j);
            }
            row_ids.swap(pivot, rank);
        }
        rows.push(row_ids[rank]);
        columns.push(col);
        execution.work(128)?;
        let inv = field.inverse(cells[rank * n + col])?;
        for i in rank + 1..m {
            execution.work(1)?;
            let raw = cells[i * n + col];
            if raw == 0 {
                continue;
            }
            execution.work(1)?;
            let factor = field.multiply(raw, inv);
            cells[i * n + col] = 0;
            execution.loop_work(n - col - 1, 2)?;
            for j in col + 1..n {
                cells[i * n + j] = field.subtract(
                    cells[i * n + j],
                    field.multiply(factor, cells[rank * n + j]),
                );
            }
        }
    }
    Ok(Profile {
        rows,
        columns,
        field,
    })
}

fn free_columns(n: usize, pivots: &[usize], execution: &mut ExecutionBudget) -> Result<Vec<usize>> {
    // Validate ordering and range before subtracting lengths.
    execution.loop_work(pivots.len(), 2)?;
    if pivots.len() > n || pivots.iter().any(|&p| p >= n) || pivots.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(SolveError::InvalidPivotSet);
    }
    let mut free = execution.reserve(n - pivots.len())?;
    execution.work(n)?;
    let mut i = 0;
    for col in 0..n {
        if pivots.get(i) == Some(&col) {
            i += 1;
        } else {
            free.push(col);
        }
    }
    Ok(free)
}

// Independently check just the original selected square minor. The
// constructor's discovery elimination works on the whole rectangular array;
// the verifier neither trusts its rank nor repeats CRT reconstruction.
fn minor_nonsingular(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    field: PrimeField,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<bool> {
    let n = witness.rank();
    let size = count(n, n)?;
    execution.entries(size)?;
    execution.work(size)?;
    let mut cells = execution.reserve(size)?;
    for &i in &witness.pivot_rows {
        for &j in &witness.pivot_columns {
            cells.push(system.a(i, j).mod_u64(field.modulus(), integer)?);
        }
    }
    // Use Gauss-Jordan on the selected square minor. Pivot discovery used
    // forward elimination on the rectangular matrix, with skipped columns.
    for col in 0..n {
        let mut pivot = col;
        while pivot < n {
            execution.work(1)?;
            if cells[pivot * n + col] != 0 {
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
                cells.swap(col * n + j, pivot * n + j);
            }
        }
        execution.work(128)?;
        let inv = field.inverse(cells[col * n + col])?;
        execution.work(n - col)?;
        for j in col..n {
            cells[col * n + j] = field.multiply(cells[col * n + j], inv);
        }
        for i in 0..n {
            execution.work(1)?;
            if i == col {
                continue;
            }
            let factor = cells[i * n + col];
            if factor == 0 {
                continue;
            }
            execution.loop_work(n - col, 2)?;
            for j in col..n {
                cells[i * n + j] =
                    field.subtract(cells[i * n + j], field.multiply(factor, cells[col * n + j]));
            }
        }
    }
    Ok(true)
}

fn replay(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<Vec<Option<usize>>> {
    let r = witness.rank();
    if r > system.rows.min(system.columns) || witness.pivot_rows.len() != r {
        return Err(SolveError::InvalidPivotSet);
    }
    if witness.denominator.is_negative() || witness.denominator.is_zero() {
        return Err(SolveError::NonpositiveDenominator);
    }
    check_limbs(&witness.denominator, integer)?;
    let free = free_columns(system.columns, &witness.pivot_columns, execution)?;
    let width = free
        .len()
        .checked_add(system.rhs_columns)
        .ok_or(Error::ShapeOverflow)?;
    check_length(execution, count(r, width)?, witness.numerators.len())?;
    execution.work(witness.numerators.len())?;
    for value in &witness.numerators {
        check_limbs(value, integer)?;
    }
    let mut selected_rows = execution.reserve(system.rows)?;
    execution.work(system.rows.checked_add(r).ok_or(Error::ShapeOverflow)?)?;
    selected_rows.resize(system.rows, false);
    for &row in &witness.pivot_rows {
        if row >= system.rows || selected_rows[row] {
            return Err(SolveError::InvalidPivotSet);
        }
        selected_rows[row] = true;
    }
    match (r, witness.nonsingular_field) {
        (0, None) => {}
        (1.., Some(field)) if minor_nonsingular(system, witness, field, execution, integer)? => {}
        _ => return Err(SolveError::InvalidNonsingularityWitness),
    }
    execution.entries(system.rhs_columns)?;
    let mut failed = execution.reserve(system.rhs_columns)?;
    execution.work(system.rhs_columns)?;
    failed.resize(system.rhs_columns, None);
    for (i, &selected) in selected_rows.iter().enumerate() {
        execution.work(1)?;
        for j in 0..width {
            execution.work(1)?;
            let mut sum = BigInt::zero();
            for (s, &pivot_col) in witness.pivot_columns.iter().enumerate() {
                execution.work(1)?;
                let a = system.a(i, pivot_col);
                let num = &witness.numerators[s * width + j];
                if !a.is_zero() && !num.is_zero() {
                    sum = sum.checked_add(&a.checked_mul(num, integer)?, integer)?;
                }
            }
            let target = if j < free.len() {
                system.a(i, free[j])
            } else {
                system.b(i, j - free.len())
            };
            let rhs = witness.denominator.checked_mul(target, integer)?;
            if sum.checked_cmp(&rhs, integer)? == Ordering::Equal {
                continue;
            }
            if j < free.len() {
                return Err(SolveError::UncertifiedColumnSpan {
                    row: i,
                    column: free[j],
                });
            }
            let column = j - free.len();
            if selected {
                return Err(SolveError::RhsCoordinateMismatch { row: i, column });
            }
            if failed[column].is_none() {
                failed[column] = Some(i);
            }
        }
    }
    Ok(failed)
}

/// Independently verify rank, full kernel and each RHS classification
/// against the trusted coefficient matrix and RHS. No CRT or rank search
/// is needed. The selected minor, exact span and selected-row identities
/// prove the solution description for every RHS, including inconsistent ones.
pub fn verify_modular_rectangular_solution(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<()> {
    let mut execution = ExecutionBudget::new(limits);
    verify_with_budget(system, witness, &mut execution, integer)
}

pub(super) fn verify_with_budget(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<()> {
    system.admit(execution, integer)?;
    check_length(
        execution,
        system.rhs_columns,
        witness.inconsistent_rows.len(),
    )?;
    let actual = replay(system, witness, execution, integer)?;
    execution.work(actual.len())?;
    for (column, (a, b)) in actual.iter().zip(&witness.inconsistent_rows).enumerate() {
        if a != b {
            return Err(SolveError::RhsClassificationMismatch { column });
        }
    }
    Ok(())
}

/// Explicit common-denominator affine solution data, materialized from a
/// verified compact certificate. The kernel is row-major with `variables`
/// rows and `kernel_columns` columns. Each consistent RHS has one particular
/// numerator vector of length `variables`; inconsistent RHS have `None`.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularAffineSolutions {
    pub variables: usize,
    pub kernel_columns: usize,
    pub denominator: BigInt,
    pub kernel_numerators: Vec<BigInt>,
    pub particular_numerators: Vec<Option<Vec<BigInt>>>,
}

/// Verify an untrusted compact certificate and explicitly materialize its
/// common-denominator kernel basis and particular solutions. This is opt-in:
/// the compact representation may be much smaller than the full kernel.
/// Both independent replay and output buffers use one cumulative budget.
pub fn materialize_modular_rectangular_solution(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    limits: Limits,
    integer: &mut BigIntBudget,
) -> Result<ModularAffineSolutions> {
    let mut execution = ExecutionBudget::new(limits);
    materialize_with_budget(system, witness, &mut execution, integer)
}

pub(super) fn materialize_with_budget(
    system: ModularRectangularSystem<'_>,
    witness: &ModularRectangularSolution,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularAffineSolutions> {
    verify_with_budget(system, witness, execution, integer)?;
    let n = system.columns;
    let r = witness.rank();
    let f = n - r;
    let width = f
        .checked_add(system.rhs_columns)
        .ok_or(Error::ShapeOverflow)?;
    let size = count(n, f)?;
    execution.entries(size)?;
    execution.work(size)?;
    let mut kernel_numerators = execution.reserve(size)?;
    let mut pivot_pos = 0;
    let mut free_pos = 0;
    execution.work(n)?;
    for i in 0..n {
        if witness.pivot_columns.get(pivot_pos) == Some(&i) {
            for j in 0..f {
                kernel_numerators.push(
                    witness.numerators[pivot_pos * width + j]
                        .checked_clone(integer)?
                        .into_negated(),
                );
            }
            pivot_pos += 1;
        } else {
            for j in 0..f {
                let value = if j == free_pos {
                    witness.denominator.checked_clone(integer)?
                } else {
                    BigInt::zero()
                };
                kernel_numerators.push(value);
            }
            free_pos += 1;
        }
    }
    execution.entries(system.rhs_columns)?;
    let mut particular_numerators = execution.reserve(system.rhs_columns)?;
    execution.work(system.rhs_columns)?;
    for (j, failed) in witness.inconsistent_rows.iter().enumerate() {
        if failed.is_some() {
            particular_numerators.push(None);
            continue;
        }
        execution.entries(n)?;
        execution.work(n)?;
        let mut particular = execution.reserve(n)?;
        let mut pivot_pos = 0;
        for i in 0..n {
            if witness.pivot_columns.get(pivot_pos) == Some(&i) {
                particular
                    .push(witness.numerators[pivot_pos * width + f + j].checked_clone(integer)?);
                pivot_pos += 1;
            } else {
                particular.push(BigInt::zero());
            }
        }
        particular_numerators.push(Some(particular));
    }
    Ok(ModularAffineSolutions {
        variables: n,
        kernel_columns: f,
        denominator: witness.denominator.checked_clone(integer)?,
        kernel_numerators,
        particular_numerators,
    })
}

struct CertifiedProfile {
    witness: ModularRectangularSolution,
    reconstruction_fields: Vec<PrimeField>,
    skipped_fields: Vec<PrimeField>,
}

fn certify_profile(
    system: ModularRectangularSystem<'_>,
    best: &Profile,
    fields: &[PrimeField],
    max_primes: usize,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<CertifiedProfile> {
    let r = best.columns.len();
    let free = free_columns(system.columns, &best.columns, execution)?;
    let width = free
        .len()
        .checked_add(system.rhs_columns)
        .ok_or(Error::ShapeOverflow)?;
    let mut reconstruction_fields = Vec::new();
    let mut skipped_fields = Vec::new();
    let (denominator, numerators) = if width == 0 {
        // Full column rank and no RHS: the nonsingular minor suffices.
        (BigInt::from_u64(1, integer)?, Vec::new())
    } else {
        let a_count = count(r, r)?;
        let b_count = count(r, width)?;
        execution.entries(a_count)?;
        execution.entries(b_count)?;
        execution.work(a_count.checked_add(b_count).ok_or(Error::ShapeOverflow)?)?;
        let mut a = execution.reserve(a_count)?;
        let mut b = execution.reserve(b_count)?;
        for &i in &best.rows {
            for &j in &best.columns {
                a.push(system.a(i, j).checked_clone(integer)?);
            }
            for &j in &free {
                b.push(system.a(i, j).checked_clone(integer)?);
            }
            for j in 0..system.rhs_columns {
                b.push(system.b(i, j).checked_clone(integer)?);
            }
        }
        let result =
            solve_square_with_budget((r, &a, width, &b), fields, max_primes, execution, integer)?;
        reconstruction_fields = result.accepted_fields;
        skipped_fields = result.skipped_fields;
        (result.solution.denominator, result.solution.numerators)
    };
    let mut witness = ModularRectangularSolution {
        pivot_rows: execution.copy(&best.rows)?,
        pivot_columns: execution.copy(&best.columns)?,
        denominator,
        numerators,
        nonsingular_field: Some(best.field),
        inconsistent_rows: Vec::new(),
    };
    witness.inconsistent_rows = replay(system, &witness, execution, integer)?;
    Ok(CertifiedProfile {
        witness,
        reconstruction_fields,
        skipped_fields,
    })
}

fn seen_profile(
    seen: &[Profile],
    candidate: &Profile,
    execution: &mut ExecutionBudget,
) -> Result<bool> {
    for old in seen {
        execution.work(1)?;
        execution.loop_work(candidate.rows.len(), 2)?;
        if candidate.rows == old.rows && candidate.columns == old.columns {
            return Ok(true);
        }
    }
    Ok(false)
}

fn retain_profile(
    seen: &mut Vec<Profile>,
    candidate: Profile,
    max: usize,
    execution: &mut ExecutionBudget,
) -> Result<()> {
    // At most one distinct profile per supplied field. Allocate this
    // bookkeeping only if a reconstruction actually failed for precision.
    if seen.capacity() == 0 {
        *seen = execution.reserve(max)?;
    }
    seen.push(candidate);
    Ok(())
}

fn discover_and_certify(
    system: ModularRectangularSystem<'_>,
    fields: &[PrimeField],
    limits: ModularRectangularSolveLimits,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<(CertifiedProfile, usize, usize)> {
    let mut examined = 0;
    let mut attempts = 0;
    let mut best: Option<Profile> = None;
    let mut attempted_rank = 0;
    let mut rejected_rank = 0;
    let mut insufficient = Vec::new();
    let mut last_failure = SolveError::NoRankWitness;
    for &field in fields {
        execution.work(1)?;
        examined += 1;
        let candidate = profile(system, field, execution, integer)?;
        let rank = candidate.columns.len();
        match limits.discovery {
            ModularRankDiscovery::LargestObserved => {
                if rank > best.as_ref().map_or(0, |p| p.columns.len()) {
                    best = Some(candidate);
                }
                if rank == system.rows.min(system.columns) {
                    break;
                }
            }
            ModularRankDiscovery::ProofDriven => {
                if rank <= rejected_rank || rank < attempted_rank {
                    continue;
                }
                if rank > attempted_rank {
                    insufficient.clear();
                    attempted_rank = rank;
                }
                if seen_profile(&insufficient, &candidate, execution)? {
                    continue;
                }
                attempts += 1;
                match certify_profile(
                    system,
                    &candidate,
                    fields,
                    limits.max_primes,
                    execution,
                    integer,
                ) {
                    Ok(certified) => return Ok((certified, examined, attempts)),
                    // Exact reconstruction followed by failed span proves
                    // that *every* minor at this rank is too small.
                    Err(e @ SolveError::UncertifiedColumnSpan { .. }) => {
                        rejected_rank = rank;
                        last_failure = e;
                    }
                    // Insufficient CRT precision is specific to the pivot
                    // minor. Another same-rank minor may admit more primes.
                    Err(e @ SolveError::Square(ModularSquareSolveError::InsufficientModulus)) => {
                        retain_profile(&mut insufficient, candidate, fields.len(), execution)?;
                        last_failure = e;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    if let Some(best) = best {
        attempts += 1;
        match certify_profile(system, &best, fields, limits.max_primes, execution, integer) {
            Ok(certified) => return Ok((certified, examined, attempts)),
            Err(e @ SolveError::Square(ModularSquareSolveError::InsufficientModulus)) => {
                last_failure = e;
            }
            Err(e) => return Err(e),
        }
        let rank = best.columns.len();
        let original_field = best.field;
        retain_profile(&mut insufficient, best, fields.len(), execution)?;
        // The default path stores only the best profile. If it runs out
        // of usable modulus, revisit the supplied fields for alternatives.
        for &field in fields {
            execution.work(1)?;
            if field == original_field {
                continue;
            }
            examined += 1;
            let candidate = profile(system, field, execution, integer)?;
            if candidate.columns.len() != rank
                || seen_profile(&insufficient, &candidate, execution)?
            {
                continue;
            }
            attempts += 1;
            match certify_profile(
                system,
                &candidate,
                fields,
                limits.max_primes,
                execution,
                integer,
            ) {
                Ok(certified) => return Ok((certified, examined, attempts)),
                Err(e @ SolveError::Square(ModularSquareSolveError::InsufficientModulus)) => {
                    retain_profile(&mut insufficient, candidate, fields.len(), execution)?;
                    last_failure = e;
                }
                Err(e) => return Err(e),
            }
        }
    }
    Err(last_failure)
}

/// Certify rank, full kernel and a block of rational affine systems for
/// an arbitrary positive-shape integer coefficient matrix. Choose the
/// rank-discovery schedule, reconstruct a square coordinate problem,
/// then independently replay against **all** original rows.
///
/// A nonzero minor modulo a prime certifies a rank lower bound only.
/// Failure to certify an exact column span or to reconstruct the selected
/// minor is inconclusive, never a partial rank or a mathematical proof of
/// inconsistency. Supply a broader prime set or a larger budget to retry.
pub fn solve_modular_rectangular_integer_system(
    system: ModularRectangularSystem<'_>,
    fields: &[PrimeField],
    limits: ModularRectangularSolveLimits,
    integer: &mut BigIntBudget,
) -> Result<ModularRectangularSolve> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let mut execution = ExecutionBudget::new(limits.execution);
    system.admit(&mut execution, integer)?;
    validate_rectangular_fields(fields, limits.max_primes, &mut execution)?;
    let mut result = solve_rectangular_numeric(system, fields, limits, &mut execution, integer)?;
    let (requested_bytes, execution_work) = execution.usage();
    result.execution_work = execution_work;
    result.requested_bytes = requested_bytes;
    result.arithmetic_work = integer.work_used() - start_work;
    result.arithmetic_requested_bytes = integer.bytes_used() - start_bytes;
    Ok(result)
}

pub(super) fn validate_rectangular_fields(
    fields: &[PrimeField],
    max_primes: usize,
    execution: &mut ExecutionBudget,
) -> Result<()> {
    if fields.len() > max_primes {
        return Err(SolveError::TooManyPrimes);
    }
    execution.entries(fields.len())?;
    for (i, &field) in fields.iter().enumerate() {
        execution.work(i + 1)?;
        if fields[..i].contains(&field) {
            return Err(SolveError::DuplicatePrime(field.modulus()));
        }
    }
    Ok(())
}

// Internal numeric phase for a checked integer matrix and admitted fields.
// Rational row clearing can reuse the same mutable execution budget.
pub(super) fn solve_rectangular_numeric(
    system: ModularRectangularSystem<'_>,
    fields: &[PrimeField],
    limits: ModularRectangularSolveLimits,
    execution: &mut ExecutionBudget,
    integer: &mut BigIntBudget,
) -> Result<ModularRectangularSolve> {
    let start_work = integer.work_used();
    let start_bytes = integer.bytes_used();
    let (start_execution_bytes, start_execution_work) = execution.usage();
    execution.work(system.coefficient.len())?;
    let zero = system.coefficient.iter().all(BigInt::is_zero);
    let (certified, discovery_fields_examined, certification_attempts) = if zero {
        let mut witness = ModularRectangularSolution {
            pivot_rows: Vec::new(),
            pivot_columns: Vec::new(),
            denominator: BigInt::from_u64(1, integer)?,
            numerators: Vec::new(),
            nonsingular_field: None,
            inconsistent_rows: Vec::new(),
        };
        witness.inconsistent_rows = replay(system, &witness, execution, integer)?;
        (
            CertifiedProfile {
                witness,
                reconstruction_fields: Vec::new(),
                skipped_fields: Vec::new(),
            },
            0,
            1,
        )
    } else {
        discover_and_certify(system, fields, limits, execution, integer)?
    };
    let (requested_bytes, execution_work) = execution.usage();
    Ok(ModularRectangularSolve {
        solution: certified.witness,
        discovery_fields_examined,
        certification_attempts,
        reconstruction_fields: certified.reconstruction_fields,
        skipped_fields: certified.skipped_fields,
        execution_work: execution_work - start_execution_work,
        requested_bytes: requested_bytes - start_execution_bytes,
        arithmetic_work: integer.work_used() - start_work,
        arithmetic_requested_bytes: integer.bytes_used() - start_bytes,
    })
}
