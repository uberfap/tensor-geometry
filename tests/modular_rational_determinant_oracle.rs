use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularIntegerDeterminantLimits, determinant_modular_rational_matrix,
        materialize_modular_rational_determinant, verify_modular_rational_determinant,
    },
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn parse(x: &str) -> BigRational {
    let (n, d) = x.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, &mut b()).unwrap()
}
fn values(x: &str) -> Vec<BigRational> {
    x.split(',').map(parse).collect()
}
#[test]
fn direct_fraction_leibniz_rational_determinant_oracle() {
    let mut fields: Vec<_> = [
        2,
        3,
        5,
        7,
        11,
        101,
        103,
        65537,
        2147483647,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
        18446744073709551427,
        18446744073709551359,
        18446744073709551337,
        18446744073709551293,
        18446744073709551263,
    ]
    .into_iter()
    .map(|p| PrimeField::new(p).unwrap())
    .collect();
    let mut cases = 0;
    let mut zero = 0;
    let mut wide = 0;
    let mut restricted = 0;
    let mut work = 0usize;
    let mut bytes = 0usize;
    for line in include_str!("fixtures/modular_rational_determinant.txt").lines() {
        let f: Vec<_> = line.split('|').collect();
        let n = f[0].parse().unwrap();
        let a = values(f[1]);
        let scales = values(f[2]);
        let primitive = BigInt::parse_decimal(f[3], &mut b()).unwrap();
        let expected = parse(f[4]);
        let kept = f[5].parse::<usize>().unwrap();
        let l = ModularIntegerDeterminantLimits::default();
        for _ in 0..2 {
            let r = determinant_modular_rational_matrix(n, &a, &fields, l, &mut b()).unwrap();
            work += r.execution_work;
            bytes += r.requested_bytes;
            assert_eq!(
                r.row_scales, scales,
                "canonical contributing support row scales: {line}"
            );
            assert_eq!(
                r.integer.determinant, primitive,
                "primitive determinant: {line}"
            );
            verify_modular_rational_determinant(n, &a, &r, l, &mut b()).unwrap();
            let m =
                materialize_modular_rational_determinant(&r, Limits::default(), &mut b()).unwrap();
            assert_eq!(
                m.determinant, expected,
                "direct Fraction determinant: {line}"
            );
            let threshold = r
                .integer
                .magnitude_bound
                .checked_mul_u64(2, &mut b())
                .unwrap();
            let mut product = BigInt::from_u64(1, &mut b()).unwrap();
            let mut count = 0;
            for &f in &fields {
                if product > threshold {
                    break;
                }
                product = product.checked_mul_u64(f.modulus(), &mut b()).unwrap();
                count += 1;
            }
            assert!(product > threshold);
            assert_eq!(r.integer.accepted_fields, fields[..count]);
            assert_eq!(r.integer.modulus_product, product);
            let mut forged = r;
            forged.row_scales[0] = forged.row_scales[0]
                .checked_mul(&parse("2/1"), &mut b())
                .unwrap();
            assert!(verify_modular_rational_determinant(n, &a, &forged, l, &mut b()).is_err());
            cases += 1;
            zero += usize::from(expected.is_zero());
            wide += usize::from(
                expected.numerator().try_to_i128().is_none()
                    || expected.denominator().try_to_i128().is_none(),
            );
            restricted += usize::from(kept < a.iter().filter(|x| !x.is_zero()).count());
            fields.reverse();
        }
    }
    assert_eq!(cases, 240);
    assert_eq!((zero, wide, restricted), (102, 22, 122));
    eprintln!(
        "{cases} exact Fraction determinant runs, {zero} singular, {wide} wide, {restricted} noncontributing-support cases; all forged scales rejected; execution work {work}, requested bytes {bytes}"
    );
}
