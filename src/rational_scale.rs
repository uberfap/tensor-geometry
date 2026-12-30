//! Shared checked positive-denominator clearing for exact rational bridges.
use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
    explicit::{Error as TensorError, ExecutionBudget},
};
use std::{error, fmt};

/// Failure of exact rational scaling; no partial coefficient is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RationalScaleError {
    Arithmetic(BigIntError),
    /// A scale or a scale divisor must be strictly positive.
    NonpositiveScale,
    /// The proposed denominator scale did not clear the rational coefficient.
    NonExactDivision,
}
impl From<BigIntError> for RationalScaleError {
    fn from(e: BigIntError) -> Self {
        Self::Arithmetic(e)
    }
}
impl fmt::Display for RationalScaleError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arithmetic(e) => e.fmt(out),
            Self::NonpositiveScale => {
                write!(out, "rational scaling requires a positive integer scale")
            }
            Self::NonExactDivision => {
                write!(out, "rational scaling encountered a nonexact division")
            }
        }
    }
}
impl error::Error for RationalScaleError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Arithmetic(e) => Some(e),
            _ => None,
        }
    }
}
pub(crate) type Result<T> = std::result::Result<T, RationalScaleError>;

pub(crate) fn exact_quotient(a: &BigInt, b: &BigInt, budget: &mut BigIntBudget) -> Result<BigInt> {
    if b.is_zero() || b.is_negative() {
        return Err(RationalScaleError::NonpositiveScale);
    }
    if b.try_to_u64() == Some(1) {
        return Ok(a.checked_clone(budget)?);
    }
    let (q, r) = a.checked_div_rem(b, budget)?;
    if !r.is_zero() {
        return Err(RationalScaleError::NonExactDivision);
    }
    Ok(q)
}

pub(crate) fn admit_rational(value: &BigRational, budget: &BigIntBudget) -> Result<()> {
    for v in [value.numerator(), value.denominator()] {
        if v.limb_len() > budget.limits().max_limbs {
            return Err(BigIntError::LimbLimit.into());
        }
    }
    Ok(())
}

// The scale is a positive, exact LCM. When the denominator already divides
// it, keep the old owned integer rather than generating two new buffers.
pub(crate) fn lcm_update(
    scale: BigInt,
    denominator: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<BigInt> {
    if scale.is_zero() || scale.is_negative() || denominator.is_zero() || denominator.is_negative()
    {
        return Err(RationalScaleError::NonpositiveScale);
    }
    if scale.limb_len().max(denominator.limb_len()) > budget.limits().max_limbs {
        return Err(BigIntError::LimbLimit.into());
    }
    budget.charge_work(1)?;
    if denominator.try_to_u64() == Some(1) {
        return Ok(scale);
    }
    if scale.try_to_u64() == Some(1) {
        return Ok(denominator.checked_clone(budget)?);
    }
    let g = scale.checked_gcd(denominator, budget)?;
    if g == *denominator {
        return Ok(scale);
    }
    let remaining = exact_quotient(denominator, &g, budget)?;
    Ok(scale.checked_mul(&remaining, budget)?)
}

pub(crate) fn rational_lcm<'a>(
    values: impl Iterator<Item = &'a BigRational>,
    budget: &mut BigIntBudget,
) -> Result<BigInt> {
    let mut scale = BigInt::from_u64(1, budget)?;
    for value in values {
        admit_rational(value, budget)?;
        scale = lcm_update(scale, value.denominator(), budget)?;
    }
    Ok(scale)
}

pub(crate) fn clear_rational(
    value: &BigRational,
    scale: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<BigInt> {
    admit_rational(value, budget)?;
    let factor = exact_quotient(scale, value.denominator(), budget)?;
    if factor.is_zero() || factor.is_negative() {
        return Err(RationalScaleError::NonpositiveScale);
    }
    if factor.try_to_u64() == Some(1) {
        return Ok(value.numerator().checked_clone(budget)?);
    }
    Ok(value.numerator().checked_mul(&factor, budget)?)
}

/// Clear after dividing the raw numerator by its exact common content.
/// This avoids ever constructing the potentially much larger unnormalized
/// cleared coefficient.
pub(crate) fn primitive_rational_coefficient(
    value: &BigRational,
    lcm: &BigInt,
    content: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<BigInt> {
    admit_rational(value, budget)?;
    let numerator = exact_quotient(value.numerator(), content, budget)?;
    let factor = exact_quotient(lcm, value.denominator(), budget)?;
    if factor.is_zero() || factor.is_negative() {
        return Err(RationalScaleError::NonpositiveScale);
    }
    if factor.try_to_u64() == Some(1) {
        return Ok(numerator);
    }
    Ok(numerator.checked_mul(&factor, budget)?)
}

/// Positive content of a nonzero signed integer collection; zero if the
/// collection is entirely zero. Admit every coefficient even after the
/// gcd is one, when no further gcd calculation is needed.
pub(crate) fn integer_content<'a>(
    values: impl Iterator<Item = &'a BigInt>,
    budget: &mut BigIntBudget,
) -> Result<BigInt> {
    let mut gcd = BigInt::zero();
    for value in values {
        budget.charge_work(1)?;
        if value.limb_len() > budget.limits().max_limbs {
            return Err(BigIntError::LimbLimit.into());
        }
        if gcd.try_to_u64() != Some(1) && !value.is_zero() {
            gcd = if gcd.is_zero() {
                value.checked_clone(budget)?.into_abs()
            } else {
                gcd.checked_gcd(value, budget)?
            };
        }
    }
    Ok(gcd)
}

/// Internal shared materialization failure, kept separate from the
/// public coefficient-scaling error to preserve existing API variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ScaleProductError {
    Storage(TensorError),
    Scale(RationalScaleError),
}
impl From<TensorError> for ScaleProductError {
    fn from(e: TensorError) -> Self {
        Self::Storage(e)
    }
}
impl From<RationalScaleError> for ScaleProductError {
    fn from(e: RationalScaleError) -> Self {
        Self::Scale(e)
    }
}
impl From<BigIntError> for ScaleProductError {
    fn from(e: BigIntError) -> Self {
        Self::Scale(e.into())
    }
}
type ProductResult<T> = std::result::Result<T, ScaleProductError>;

// Keep the globally cross-cancelled scale factors separate: the product of
// the remaining denominators may exceed the limb cap even when an output
// numerator cancels much of it. Never form that product before cancellation.
pub(crate) fn admit_scales(
    scales: &[BigRational],
    budget: &mut ExecutionBudget,
    integer: &BigIntBudget,
) -> ProductResult<(usize, usize)> {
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
pub(crate) struct FactoredScale {
    // All numerator scale factors are coprime to every denominator factor
    // after cross-cancellation. Their product must divide every nonzero
    // reduced output numerator, so forming it once cannot cause a false
    // limb failure for an otherwise representable nonzero output.
    numerator_product: BigInt,
    denominators: Vec<BigInt>,
}
impl FactoredScale {
    pub(crate) fn new(
        scales: &[BigRational],
        counts: (usize, usize),
        budget: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> ProductResult<Self> {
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
    pub(crate) fn apply(
        &self,
        value: &BigInt,
        budget: &mut ExecutionBudget,
        integer: &mut BigIntBudget,
    ) -> ProductResult<BigRational> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigIntLimits;
    #[test]
    fn exact_canonical_denominator_lcm_and_signed_scaling() {
        let mut b = BigIntBudget::new(BigIntLimits::default());
        let values = [
            BigRational::from_i128(-2, 3, &mut b).unwrap(),
            BigRational::from_i128(10, 12, &mut b).unwrap(),
            BigRational::from_i128(0, 7, &mut b).unwrap(),
            BigRational::from_i128(7, -15, &mut b).unwrap(),
        ];
        let lcm = rational_lcm(values.iter(), &mut b).unwrap();
        assert_eq!(lcm.try_to_u64(), Some(30));
        let cleared: Vec<_> = values
            .iter()
            .map(|x| clear_rational(x, &lcm, &mut b).unwrap().try_to_i128())
            .collect();
        assert_eq!(cleared, [Some(-20), Some(25), Some(0), Some(-14)]);
        let invalid = BigInt::from_u64(4, &mut b).unwrap();
        assert_eq!(
            clear_rational(&values[0], &invalid, &mut b),
            Err(RationalScaleError::NonExactDivision)
        );
        assert_eq!(
            clear_rational(&values[0], &BigInt::zero(), &mut b),
            Err(RationalScaleError::NonpositiveScale)
        );
    }
    #[test]
    fn wide_coprime_lcm_and_early_divisibility_share_budget() {
        let setup = &mut BigIntBudget::new(BigIntLimits::default());
        let values = [
            BigRational::parse_decimal_parts("1", "18446744073709551557", setup).unwrap(),
            BigRational::parse_decimal_parts("-1", "18446744073709551533", setup).unwrap(),
        ];
        let mut b = BigIntBudget::new(BigIntLimits::default());
        let lcm = rational_lcm(values.iter(), &mut b).unwrap();
        let cleared: Vec<_> = values
            .iter()
            .map(|v| clear_rational(v, &lcm, &mut b).unwrap())
            .collect();
        assert_eq!(cleared[0], *values[1].denominator());
        assert_eq!(
            cleared[1].checked_clone(&mut b).unwrap().into_abs(),
            *values[0].denominator()
        );
        assert!(cleared[1].is_negative());
        let old_bytes = b.bytes_used();
        let lcm = lcm_update(lcm, values[0].denominator(), &mut b).unwrap();
        assert_eq!(lcm.mod_u64(18446744073709551557, &mut b).unwrap(), 0);
        assert!(b.bytes_used() >= old_bytes);
        let mut tiny = BigIntBudget::new(BigIntLimits {
            max_limbs: 2,
            ..BigIntLimits::default()
        });
        assert_eq!(
            rational_lcm(values.iter(), &mut tiny),
            Err(RationalScaleError::Arithmetic(BigIntError::LimbLimit))
        );
    }
}
