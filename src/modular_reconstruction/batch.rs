//! Shared-modulus CRT for exact signed integer blocks.
use std::{cmp::Ordering, error, fmt, mem::size_of};

use crate::{
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{PrimeField, PrimeFieldError},
};

/// A common magnitude bound or one bound per coordinate.
/// These must be trusted mathematical bounds on the values reconstructed,
/// not estimated from the currently observed residues.
#[derive(Clone, Copy, Debug)]
pub enum BatchMagnitudeBounds<'a> {
    Uniform(&'a BigInt),
    PerCoordinate(&'a [BigInt]),
}

/// A bounded batched reconstruction could not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BatchReconstructionError {
    ZeroWidth,
    WidthMismatch {
        expected: usize,
        actual: usize,
    },
    CongruenceLimit(usize),
    DuplicatePrime(u64),
    NoncanonicalResidue {
        coordinate: usize,
        modulus: u64,
        residue: u64,
    },
    InvalidBound {
        coordinate: usize,
    },
    InsufficientModulus {
        coordinate: usize,
    },
    NoBoundedCandidate {
        coordinate: usize,
    },
    ReplayMismatch {
        coordinate: usize,
        modulus: u64,
    },
    Arithmetic(BigIntError),
    Field(PrimeFieldError),
}

impl From<BigIntError> for BatchReconstructionError {
    fn from(value: BigIntError) -> Self {
        Self::Arithmetic(value)
    }
}
impl From<PrimeFieldError> for BatchReconstructionError {
    fn from(value: PrimeFieldError) -> Self {
        Self::Field(value)
    }
}
impl fmt::Display for BatchReconstructionError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arithmetic(e) => e.fmt(out),
            Self::Field(e) => e.fmt(out),
            other => write!(out, "batched CRT: {other:?}"),
        }
    }
}
impl error::Error for BatchReconstructionError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Arithmetic(e) => Some(e),
            Self::Field(e) => Some(e),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, BatchReconstructionError>;

/// One complete, canonical observation vector over a single field.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeBatchCongruence {
    field: PrimeField,
    residues: Vec<u64>,
}

impl PrimeBatchCongruence {
    pub fn field(&self) -> PrimeField {
        self.field
    }
    pub fn residues(&self) -> &[u64] {
        &self.residues
    }
}

/// Incremental exact CRT on a fixed positive number of integer coordinates.
/// One common modulus and at most one modular inverse per field suffice for
/// every coordinate; observations are retained in prime-major order for
/// independent replay. All representatives lie in [0,M).
///
/// A rejected insertion leaves the entire logical state unchanged, although
/// resource charges made to the caller's budget are never refunded. No
/// partial reconstruction is returned if any coordinate lacks a unique
/// bounded candidate.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularBatchReconstruction {
    max_congruences: usize,
    representatives: Vec<BigInt>,
    modulus_product: BigInt,
    congruences: Vec<PrimeBatchCongruence>,
}

fn charge_work(n: usize, budget: &mut BigIntBudget) -> Result<()> {
    budget.charge_work(u64::try_from(n).map_err(|_| BigIntError::WorkLimit)?)?;
    Ok(())
}

fn reserve<T>(n: usize, budget: &mut BigIntBudget) -> Result<Vec<T>> {
    budget.charge_bytes(
        n.checked_mul(size_of::<T>())
            .ok_or(BigIntError::ByteLimit)?,
    )?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(n)
        .map_err(|_| BigIntError::AllocationFailed)?;
    Ok(buffer)
}

fn check_width(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(BatchReconstructionError::WidthMismatch { expected, actual });
    }
    Ok(())
}

impl ModularBatchReconstruction {
    /// Start with the empty residue system (all representatives zero; M=1).
    /// Width must be positive. A zero congruence cap is permitted, e.g.
    /// reconstruction of a provably zero block with no prime observations.
    pub fn new(width: usize, max_congruences: usize, budget: &mut BigIntBudget) -> Result<Self> {
        if width == 0 {
            return Err(BatchReconstructionError::ZeroWidth);
        }
        charge_work(width, budget)?;
        let mut representatives = reserve(width, budget)?;
        representatives.resize_with(width, BigInt::zero);
        Ok(Self {
            max_congruences,
            representatives,
            modulus_product: BigInt::from_u64(1, budget)?,
            congruences: Vec::new(),
        })
    }

    pub fn width(&self) -> usize {
        self.representatives.len()
    }
    pub fn representatives(&self) -> &[BigInt] {
        &self.representatives
    }
    pub fn modulus_product(&self) -> &BigInt {
        &self.modulus_product
    }
    pub fn congruences(&self) -> &[PrimeBatchCongruence] {
        &self.congruences
    }

    fn check_room(&self) -> Result<()> {
        if self.congruences.len() >= self.max_congruences {
            Err(BatchReconstructionError::CongruenceLimit(
                self.max_congruences,
            ))
        } else {
            Ok(())
        }
    }

    /// Validate the modulus, then atomically insert a complete row of residues.
    pub fn add_congruence(
        &mut self,
        modulus: u64,
        residues: &[u64],
        budget: &mut BigIntBudget,
    ) -> Result<()> {
        self.check_room()?;
        check_width(self.width(), residues.len())?;
        // Same conservative validated-prime work charge as scalar CRT.
        budget.charge_work(2_400)?;
        self.add_prime(PrimeField::new(modulus)?, residues, budget)
    }

    /// Atomically insert a vector of canonical residues at a distinct field.
    ///
    /// For old x_i in [0,M), update x_i ← x_i + M((r_i−x_i)/M mod p).
    /// Compute the common inverse (M mod p)^(-1) once, lazily if needed.
    /// The new product and every candidate coordinate are checked before
    /// either the representatives or the observations are committed.
    pub fn add_prime(
        &mut self,
        field: PrimeField,
        residues: &[u64],
        budget: &mut BigIntBudget,
    ) -> Result<()> {
        self.check_room()?;
        check_width(self.width(), residues.len())?;
        let p = field.modulus();
        charge_work(residues.len(), budget)?;
        for (coordinate, &residue) in residues.iter().enumerate() {
            if residue >= p {
                return Err(BatchReconstructionError::NoncanonicalResidue {
                    coordinate,
                    modulus: p,
                    residue,
                });
            }
        }
        let product = self.modulus_product.mod_u64(p, budget)?;
        if product == 0 {
            return Err(BatchReconstructionError::DuplicatePrime(p));
        }
        let mut inverse = if product == 1 { Some(1) } else { None };
        let mut next = reserve(self.width(), budget)?;
        for (old, &residue) in self.representatives.iter().zip(residues) {
            let old_residue = old.mod_u64(p, budget)?;
            budget.charge_work(2)?;
            let difference = field.subtract(residue, old_residue);
            if difference == 0 {
                next.push(old.checked_clone(budget)?);
                continue;
            }
            let unit = match inverse {
                Some(unit) => unit,
                None => {
                    budget.charge_work(127)?;
                    let unit = field.inverse(product)?;
                    inverse = Some(unit);
                    unit
                }
            };
            budget.charge_work(1)?;
            let adjustment = field.multiply(difference, unit);
            let term = self.modulus_product.checked_mul_u64(adjustment, budget)?;
            next.push(old.checked_add(&term, budget)?);
        }
        let new_product = self.modulus_product.checked_mul_u64(p, budget)?;
        charge_work(residues.len(), budget)?;
        let mut retained = reserve(residues.len(), budget)?;
        retained.extend_from_slice(residues);
        // No fallible logical operation after the observation capacity is reserved.
        if self.congruences.len() == self.congruences.capacity() {
            let capacity = self
                .congruences
                .len()
                .saturating_mul(2)
                .max(4)
                .min(self.max_congruences);
            budget.charge_bytes(
                capacity
                    .checked_mul(size_of::<PrimeBatchCongruence>())
                    .ok_or(BigIntError::ByteLimit)?,
            )?;
            self.congruences
                .try_reserve_exact(capacity - self.congruences.len())
                .map_err(|_| BigIntError::AllocationFailed)?;
        }
        self.representatives = next;
        self.modulus_product = new_product;
        self.congruences.push(PrimeBatchCongruence {
            field,
            residues: retained,
        });
        Ok(())
    }

    /// Check bounds and strict CRT uniqueness without reconstructing candidates.
    fn admit_bounds(
        &self,
        bounds: BatchMagnitudeBounds<'_>,
        budget: &mut BigIntBudget,
    ) -> Result<()> {
        match bounds {
            BatchMagnitudeBounds::Uniform(bound) => self.admit_bound(0, bound, budget),
            BatchMagnitudeBounds::PerCoordinate(bounds) => {
                check_width(self.width(), bounds.len())?;
                for (coordinate, bound) in bounds.iter().enumerate() {
                    self.admit_bound(coordinate, bound, budget)?;
                }
                Ok(())
            }
        }
    }

    fn admit_bound(
        &self,
        coordinate: usize,
        bound: &BigInt,
        budget: &mut BigIntBudget,
    ) -> Result<()> {
        budget.charge_work(1)?;
        if bound.is_negative() {
            return Err(BatchReconstructionError::InvalidBound { coordinate });
        }
        if self
            .modulus_product
            .checked_cmp(&bound.checked_mul_u64(2, budget)?, budget)?
            != Ordering::Greater
        {
            return Err(BatchReconstructionError::InsufficientModulus { coordinate });
        }
        Ok(())
    }

    /// Independently replay exact integer candidates against every recorded
    /// residue; does not by itself check magnitudes or prove uniqueness.
    pub fn replay_integers(&self, values: &[BigInt], budget: &mut BigIntBudget) -> Result<()> {
        check_width(self.width(), values.len())?;
        for observed in &self.congruences {
            let p = observed.field.modulus();
            for (coordinate, (value, &residue)) in values.iter().zip(&observed.residues).enumerate()
            {
                budget.charge_work(1)?;
                if value.mod_u64(p, budget)? != residue {
                    return Err(BatchReconstructionError::ReplayMismatch {
                        coordinate,
                        modulus: p,
                    });
                }
            }
        }
        Ok(())
    }

    /// Verify a candidate block using only proven bounds, the shared modulus
    /// product and independent direct residue replay. Does not use any
    /// accumulated representative to check a candidate.
    pub fn verify_signed(
        &self,
        values: &[BigInt],
        bounds: BatchMagnitudeBounds<'_>,
        budget: &mut BigIntBudget,
    ) -> Result<()> {
        check_width(self.width(), values.len())?;
        self.admit_bounds(bounds, budget)?;
        for (coordinate, value) in values.iter().enumerate() {
            let bound = bounds.at(coordinate);
            if value
                .checked_clone(budget)?
                .into_abs()
                .checked_cmp(bound, budget)?
                == Ordering::Greater
            {
                return Err(BatchReconstructionError::NoBoundedCandidate { coordinate });
            }
        }
        self.replay_integers(values, budget)
    }

    /// Reconstruct and independently replay all coordinates, each under a
    /// strict trusted signed magnitude bound. Requires M > 2B_i for every
    /// coordinate. Correctness is relative to the supplied exact residues.
    /// A valid but corrupted residue vector may encode different bounded data.
    pub fn reconstruct_signed(
        &self,
        bounds: BatchMagnitudeBounds<'_>,
        budget: &mut BigIntBudget,
    ) -> Result<Vec<BigInt>> {
        self.admit_bounds(bounds, budget)?;
        charge_work(self.width(), budget)?;
        let mut values = reserve(self.width(), budget)?;
        for (coordinate, representative) in self.representatives.iter().enumerate() {
            let bound = bounds.at(coordinate);
            let value = if representative.checked_cmp(bound, budget)? != Ordering::Greater {
                representative.checked_clone(budget)?
            } else {
                let negative_magnitude =
                    self.modulus_product.checked_sub(representative, budget)?;
                if negative_magnitude.checked_cmp(bound, budget)? == Ordering::Greater {
                    return Err(BatchReconstructionError::NoBoundedCandidate { coordinate });
                }
                negative_magnitude.into_negated()
            };
            values.push(value);
        }
        self.replay_integers(&values, budget)?;
        Ok(values)
    }
}

impl<'a> BatchMagnitudeBounds<'a> {
    fn at(self, coordinate: usize) -> &'a BigInt {
        match self {
            Self::Uniform(bound) => bound,
            Self::PerCoordinate(bounds) => &bounds[coordinate],
        }
    }
}
