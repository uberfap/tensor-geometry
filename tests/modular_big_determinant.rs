use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{
        ModularIntegerDeterminantError as E, ModularIntegerDeterminantLimits,
        determinant_modular_integer_matrix,
    },
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn ints(v: &[i128]) -> Vec<BigInt> {
    v.iter()
        .map(|&x| BigInt::from_i128(x, &mut budget()).unwrap())
        .collect()
}
fn fields(v: &[u64]) -> Vec<PrimeField> {
    v.iter().map(|&p| PrimeField::new(p).unwrap()).collect()
}
#[test]
fn signed_wide_bigint_determinant_and_zero_field_residues() {
    let m = (1i128 << 120) - 1;
    let a = ints(&[0, m, -m, 0]);
    let p = fields(&[
        3,
        5,
        7,
        17,
        101,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
    ]);
    let r = determinant_modular_integer_matrix(
        2,
        &a,
        &p,
        ModularIntegerDeterminantLimits::default(),
        &mut budget(),
    )
    .unwrap();
    let square = BigInt::from_i128(m, &mut budget())
        .unwrap()
        .checked_mul(&BigInt::from_i128(m, &mut budget()).unwrap(), &mut budget())
        .unwrap();
    assert_eq!(r.determinant, square);
    assert!(r.determinant.try_to_i128().is_none());
    assert_eq!(r.accepted_fields[0], p[0]); // 3 divides 2^120-1, still useful
    assert_eq!(r.determinant.mod_u64(3, &mut budget()).unwrap(), 0);
    let a = ints(&[0, m, m, 0]);
    let r = determinant_modular_integer_matrix(
        2,
        &a,
        &p,
        ModularIntegerDeterminantLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.determinant, square.into_negated());
}
#[test]
fn general_singular_determinant_requires_strict_modulus_but_literal_zero_does_not() {
    let l = ModularIntegerDeterminantLimits::default();
    let singular = ints(&[1, 2, 2, 4]); // no zero row/col; all residues zero.
    assert_eq!(
        determinant_modular_integer_matrix(2, &singular, &fields(&[7]), l, &mut budget())
            .unwrap_err(),
        E::InsufficientModulus
    );
    let r = determinant_modular_integer_matrix(2, &singular, &fields(&[7, 11]), l, &mut budget())
        .unwrap();
    assert!(r.determinant.is_zero());
    assert_eq!(r.accepted_fields.len(), 2);
    let zero_col = ints(&[1, 0, 2, 0]);
    let r = determinant_modular_integer_matrix(2, &zero_col, &[], l, &mut budget()).unwrap();
    assert!(r.determinant.is_zero());
    assert!(r.magnitude_bound.is_zero());
    assert!(r.accepted_fields.is_empty());
    assert_eq!(
        determinant_modular_integer_matrix(2, &zero_col, &fields(&[5, 5]), l, &mut budget())
            .unwrap_err(),
        E::DuplicatePrime(5)
    );
}
#[test]
fn determinant_verifier_replays_signed_residues_and_rejects_forged_evidence() {
    use tensor_geometry::modular_reconstruction::verify_modular_integer_determinant;
    let a = ints(&[0, 3, 5, 0]);
    let fields = fields(&[3, 5, 7, 11]);
    let l = ModularIntegerDeterminantLimits::default();
    let run = || determinant_modular_integer_matrix(2, &a, &fields, l, &mut budget()).unwrap();
    let verify = |r: &_| verify_modular_integer_determinant(2, &a, r, l, &mut budget());
    let mut r = run();
    verify(&r).unwrap();
    r.accepted_fields.reverse();
    r.execution_work = 0;
    verify(&r).unwrap();
    r.magnitude_bound = ints(&[16]).pop().unwrap(); // strict larger valid bound
    verify(&r).unwrap();
    r.determinant = r.determinant.into_negated();
    assert!(matches!(verify(&r), Err(E::ResidueMismatch { .. })));
    let mut r = run();
    r.magnitude_bound = ints(&[14]).pop().unwrap();
    assert_eq!(verify(&r), Err(E::MagnitudeBoundMismatch));
    let mut r = run();
    r.determinant = ints(&[16]).pop().unwrap();
    assert_eq!(verify(&r), Err(E::DeterminantOutOfBound));
    let mut r = run();
    r.modulus_product = ints(&[106]).pop().unwrap();
    assert_eq!(verify(&r), Err(E::ModulusProductMismatch));
    let mut r = run();
    r.accepted_fields = fields[..2].to_vec();
    r.modulus_product = ints(&[15]).pop().unwrap();
    assert_eq!(verify(&r), Err(E::InsufficientModulus));
    r.accepted_fields.push(fields[0]);
    assert_eq!(verify(&r), Err(E::DuplicatePrime(3)));
    let a = ints(&[1, 0, 2, 0]);
    let r = determinant_modular_integer_matrix(2, &a, &[], l, &mut budget()).unwrap();
    verify_modular_integer_determinant(2, &a, &r, l, &mut budget()).unwrap();
    assert!(
        verify_modular_integer_determinant(2, &ints(&[1, 1, 2, 1]), &r, l, &mut budget()).is_err()
    );
}

#[test]
fn structural_matching_proves_zero_without_prime_evaluations() {
    use tensor_geometry::modular_reconstruction::verify_modular_integer_determinant;
    let l = ModularIntegerDeterminantLimits::default();
    let a = ints(&[1, 0, 0, 2, 0, 0, 3, 4, 5]);
    // Every row/column contains nonzeros, but the first two rows compete
    // for the same column, hence every determinant term is zero.
    let r = determinant_modular_integer_matrix(3, &a, &[], l, &mut budget()).unwrap();
    assert!(r.determinant.is_zero() && r.magnitude_bound.is_zero());
    assert!(r.accepted_fields.is_empty());
    verify_modular_integer_determinant(3, &a, &r, l, &mut budget()).unwrap();
    // Greedy assignment row0->col0 fails, but augmentation succeeds:
    // row1->col0, row0->col1, row2->col2; permutation is odd.
    let a = ints(&[1, 2, 0, 3, 0, 0, 4, 5, 6]);
    assert_eq!(
        determinant_modular_integer_matrix(3, &a, &[], l, &mut budget()).unwrap_err(),
        E::InsufficientModulus
    );
    let r =
        determinant_modular_integer_matrix(3, &a, &fields(&[101, 103]), l, &mut budget()).unwrap();
    assert_eq!(r.determinant.try_to_i128(), Some(-36));
    verify_modular_integer_determinant(3, &a, &r, l, &mut budget()).unwrap();
}

#[test]
fn matched_support_blocks_ignore_off_diagonal_magnitudes() {
    use tensor_geometry::modular_reconstruction::verify_modular_integer_determinant;
    let h = (1i128 << 120) - 1;
    let a = ints(&[2, 1, h, h, 1, 1, h, h, 0, 0, 3, 2, 0, 0, 1, 1]);
    let l = ModularIntegerDeterminantLimits::default();
    let r = determinant_modular_integer_matrix(4, &a, &fields(&[131]), l, &mut budget()).unwrap();
    // Two SCCs: rows 0,1 bound 6 and rows 2,3 bound 10; the huge
    // off-diagonal entries enter no contributing determinant term.
    assert_eq!(r.magnitude_bound.try_to_i128(), Some(60));
    assert_eq!(r.determinant.try_to_i128(), Some(1));
    verify_modular_integer_determinant(4, &a, &r, l, &mut budget()).unwrap();
    // Arbitrary row/column ordering preserves the block bound.
    let a = ints(&[h, 1, 2, h, 2, 0, 0, 3, h, 1, 1, h, 1, 0, 0, 1]);
    let r = determinant_modular_integer_matrix(4, &a, &fields(&[131]), l, &mut budget()).unwrap();
    assert_eq!(r.magnitude_bound.try_to_i128(), Some(60));
    assert_eq!(r.determinant.try_to_i128(), Some(-1));
}

#[test]
fn triangular_support_block_work() {
    let n = 64;
    let a: Vec<_> = (0..n * n)
        .map(|k| {
            let i = k / n;
            let j = k % n;
            BigInt::from_i128(
                if i == j {
                    1
                } else if i < j {
                    (1i128 << 120) - 1
                } else {
                    0
                },
                &mut budget(),
            )
            .unwrap()
        })
        .collect();
    let r = determinant_modular_integer_matrix(
        n,
        &a,
        &fields(&[3]),
        ModularIntegerDeterminantLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.determinant.try_to_i128(), Some(1));
    eprintln!(
        "triangular n={n}: execution={} bytes={} arithmetic={} arith_bytes={}",
        r.execution_work, r.requested_bytes, r.arithmetic_work, r.arithmetic_requested_bytes
    );
}
