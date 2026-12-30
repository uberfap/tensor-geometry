//! Shared checked positive-denominator clearing for exact rational bridges.
use crate::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError},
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
