use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{
        ModularIntegerDeterminantLimits, determinant_modular_rational_matrix,
    },
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn rats(v: &[(i128, i128)]) -> Vec<BigRational> {
    v.iter()
        .map(|&(n, d)| BigRational::from_i128(n, d, &mut budget()).unwrap())
        .collect()
}
fn fields(v: &[u64]) -> Vec<PrimeField> {
    v.iter().map(|&p| PrimeField::new(p).unwrap()).collect()
}
#[test]
fn rational_determinants_use_primitive_rows_and_preserve_signed_scale() {
    let a = rats(&[(2, 3), (4, 3), (10, 7), (5, 7)]);
    let limits = ModularIntegerDeterminantLimits::default();
    let r =
        determinant_modular_rational_matrix(2, &a, &fields(&[19]), limits, &mut budget()).unwrap();
    // Primitive [1,2;2,1] has determinant -3, original -10/7.
    assert_eq!(r.integer.determinant.try_to_i128(), Some(-3));
    assert_eq!(r.row_scales, rats(&[(2, 3), (5, 7)]));
    let a = rats(&[(0, 1), (1, 3), (5, 7), (0, 1)]);
    let r =
        determinant_modular_rational_matrix(2, &a, &fields(&[3]), limits, &mut budget()).unwrap();
    assert_eq!(r.integer.determinant.try_to_i128(), Some(-1));
    assert_eq!(r.row_scales, rats(&[(1, 3), (5, 7)]));
}
#[test]
fn rational_content_removed_before_clearing_and_singular_fields_admitted() {
    let a = rats(&[(1i128 << 31, 3), (1i128 << 31, 5), (0, 1), (1, 7)]);
    let l = ModularIntegerDeterminantLimits::default();
    let mut b = BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    // Off-block coefficient is ignored before clearing; primitive identity, scales [2^31/3,1/7].
    let r = determinant_modular_rational_matrix(2, &a, &fields(&[11]), l, &mut b).unwrap();
    assert_eq!(r.integer.determinant.try_to_i128(), Some(1));
    assert_eq!(r.row_scales, rats(&[(1i128 << 31, 3), (1, 7)]));
    let a = rats(&[(0, 1), (0, 1), (1, 7), (2, 7)]);
    let r = determinant_modular_rational_matrix(2, &a, &[], l, &mut budget()).unwrap();
    assert!(r.integer.determinant.is_zero());
    assert_eq!(r.row_scales, rats(&[(1, 1), (1, 1)]));
    assert!(
        determinant_modular_rational_matrix(2, &a, &fields(&[3, 3]), l, &mut budget()).is_err()
    );
}

#[test]
fn rational_determinant_replays_original_row_scales_and_integer_sign() {
    use tensor_geometry::modular_reconstruction::verify_modular_rational_determinant;
    let a = rats(&[(2, 3), (4, 3), (10, 7), (5, 7)]);
    let limits = ModularIntegerDeterminantLimits::default();
    let run = || {
        determinant_modular_rational_matrix(2, &a, &fields(&[3, 5, 7]), limits, &mut budget())
            .unwrap()
    };
    let verify = |r: &_| verify_modular_rational_determinant(2, &a, r, limits, &mut budget());
    let mut r = run();
    verify(&r).unwrap();
    r.integer.accepted_fields.reverse();
    r.execution_work = 0;
    verify(&r).unwrap();
    r.row_scales[0] = rats(&[(1, 3)]).pop().unwrap();
    // Even an algebraically compensated representation is noncanonical.
    r.integer.determinant = r
        .integer
        .determinant
        .checked_mul_u64(2, &mut budget())
        .unwrap();
    assert!(verify(&r).is_err());
    let mut r = run();
    r.order = 3;
    assert!(verify(&r).is_err());
    let mut r = run();
    r.row_scales.pop();
    assert!(verify(&r).is_err());
    let mut r = run();
    r.integer.determinant = r.integer.determinant.into_negated();
    assert!(verify(&r).is_err());
    let r = run();
    let other = rats(&[(2, 3), (4, 3), (5, 7), (10, 7)]);
    assert!(verify_modular_rational_determinant(2, &other, &r, limits, &mut budget()).is_err());
}

#[test]
fn materialize_signed_rational_determinants_without_uncancelled_intermediate_products() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::materialize_modular_rational_determinant;
    let a = rats(&[(2, 3), (4, 3), (10, 7), (5, 7)]);
    let limits = ModularIntegerDeterminantLimits::default();
    let r =
        determinant_modular_rational_matrix(2, &a, &fields(&[19]), limits, &mut budget()).unwrap();
    let m = materialize_modular_rational_determinant(&r, Limits::default(), &mut budget()).unwrap();
    assert_eq!(m.determinant, rats(&[(-10, 7)]).pop().unwrap());

    // 10 huge positive scales then 10 reciprocal scales, and one negative
    // diagonal entry. The 1,200-bit naive numerator product cannot fit
    // the four-limb limit; the exact rational determinant is -1.
    let n = 20;
    let h = (1i128 << 120) - 1;
    let a: Vec<_> = (0..n * n)
        .map(|k| {
            let i = k / n;
            let j = k % n;
            let (num, den) = if i != j {
                (0, 1)
            } else if i == 0 {
                (-h, 1)
            } else if i < 10 {
                (h, 1)
            } else {
                (1, h)
            };
            BigRational::from_i128(num, den, &mut budget()).unwrap()
        })
        .collect();
    let mut b = BigIntBudget::new(BigIntLimits {
        max_limbs: 4,
        ..BigIntLimits::default()
    });
    let r = determinant_modular_rational_matrix(n, &a, &fields(&[3]), limits, &mut b).unwrap();
    assert_eq!(r.integer.determinant.try_to_i128(), Some(-1));
    let m = materialize_modular_rational_determinant(&r, Limits::default(), &mut b).unwrap();
    assert_eq!(m.determinant, rats(&[(-1, 1)]).pop().unwrap());
    // Literal zero can skip products even if every nonzero scale is huge.
    let mut r = r;
    r.integer.determinant = tensor_geometry::bigint::BigInt::zero();
    r.row_scales = rats(&[(h, 1); 20]);
    assert!(
        materialize_modular_rational_determinant(&r, Limits::default(), &mut b)
            .unwrap()
            .determinant
            .is_zero()
    );
    r.row_scales[0] = rats(&[(-1, 1)]).pop().unwrap();
    assert!(materialize_modular_rational_determinant(&r, Limits::default(), &mut b).is_err());
}

#[test]
fn determinant_support_restriction_removes_irrelevant_denominator_lcms() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::{
        materialize_modular_rational_determinant, verify_modular_rational_determinant,
    };
    let p = 2147483647;
    let q = 2147483629;
    let l = ModularIntegerDeterminantLimits::default();
    let mut b = BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    // Two huge coprime denominators in irrelevant off-block positions.
    // The full first row LCM exceeds one limb, but determinant exactly1.
    let a = rats(&[
        (1, 1),
        (1, p),
        (1, q),
        (0, 1),
        (1, 1),
        (1, q),
        (0, 1),
        (0, 1),
        (1, 1),
    ]);
    let r = determinant_modular_rational_matrix(3, &a, &fields(&[3]), l, &mut b).unwrap();
    assert_eq!(r.row_scales, rats(&[(1, 1); 3]));
    verify_modular_rational_determinant(3, &a, &r, l, &mut b).unwrap();
    assert_eq!(
        materialize_modular_rational_determinant(&r, Limits::default(), &mut b)
            .unwrap()
            .determinant,
        rats(&[(1, 1)]).pop().unwrap()
    );
    // No zero row or column, but Hall failure, including impossible full
    // denominator LCM: no field precision or scale arithmetic is needed.
    let a = rats(&[
        (1, 1),
        (0, 1),
        (0, 1),
        (1, p),
        (0, 1),
        (0, 1),
        (1, 1),
        (1, p),
        (1, q),
    ]);
    let r = determinant_modular_rational_matrix(3, &a, &[], l, &mut b).unwrap();
    assert!(r.integer.determinant.is_zero());
    assert_eq!(r.row_scales, rats(&[(1, 1); 3]));
    verify_modular_rational_determinant(3, &a, &r, l, &mut b).unwrap();
    // Dense SCC still removes content before clearing.
    let a = rats(&[(1i128 << 31, 3), (1i128 << 31, 5), (1, 1), (1, 1)]);
    let r = determinant_modular_rational_matrix(2, &a, &fields(&[37]), l, &mut b).unwrap();
    assert_eq!(r.integer.determinant.try_to_i128(), Some(2));
    assert_eq!(r.row_scales, rats(&[(1i128 << 31, 15), (1, 1)]));
}

#[test]
fn determinant_pipeline_cumulative_resource_caps() {
    use std::fmt::Debug;
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::{
        materialize_modular_rational_determinant, verify_modular_rational_determinant,
    };
    // Each stage must account independently for its cumulative explicit
    // limits and for an already charged caller-owned BigInt budget.
    fn stage<T: Debug + Eq, E: Debug>(
        expected: &T,
        stats: (usize, usize, u64, usize),
        run: impl Fn(Limits, &mut BigIntBudget) -> Result<T, E>,
    ) {
        let (ew, eb, iw, ib) = stats;
        let mut el = Limits {
            max_work: ew,
            max_bytes: eb,
            ..Limits::default()
        };
        let mut il = BigIntLimits {
            max_work: iw + 13,
            max_bytes: ib + 17,
            ..BigIntLimits::default()
        };
        let invoke = |el: Limits, il: BigIntLimits| {
            let mut b = BigIntBudget::new(il);
            b.charge_work(13).unwrap();
            b.charge_bytes(17).unwrap();
            let result = run(el, &mut b);
            if result.is_ok() {
                assert_eq!(b.work_used(), 13 + iw);
                assert_eq!(b.bytes_used(), 17 + ib);
            }
            result
        };
        assert_eq!(&invoke(el, il).unwrap(), expected);
        if ew > 0 {
            el.max_work -= 1;
            assert!(invoke(el, il).is_err());
            el.max_work += 1;
        }
        if eb > 0 {
            el.max_bytes -= 1;
            assert!(invoke(el, il).is_err());
            el.max_bytes += 1;
        }
        if iw > 0 {
            il.max_work -= 1;
            assert!(invoke(el, il).is_err());
            il.max_work += 1;
        }
        if ib > 0 {
            il.max_bytes -= 1;
            assert!(invoke(el, il).is_err());
        }
    }
    let l = ModularIntegerDeterminantLimits::default();
    let p = fields(&[3, 5, 7, 11, 101, 103]);
    for a in [
        rats(&[(2, 3), (4, 3), (10, 7), (5, 7)]),
        rats(&[(1, 17), (1, 3), (0, 1), (-17, 5)]),
        rats(&[(0, 1), (1, 3), (0, 1), (1, 7)]),
        rats(&[(1, 3), (1, 5), (2, 3), (2, 5)]),
    ] {
        let run = |execution, b: &mut BigIntBudget| {
            determinant_modular_rational_matrix(
                2,
                &a,
                &p,
                ModularIntegerDeterminantLimits { execution, ..l },
                b,
            )
        };
        let r = run(Limits::default(), &mut budget()).unwrap();
        stage(
            &r,
            (
                r.execution_work,
                r.requested_bytes,
                r.arithmetic_work,
                r.arithmetic_requested_bytes,
            ),
            run,
        );
        let verify = |execution, b: &mut BigIntBudget| {
            verify_modular_rational_determinant(
                2,
                &a,
                &r,
                ModularIntegerDeterminantLimits { execution, ..l },
                b,
            )
        };
        let v = verify(Limits::default(), &mut budget()).unwrap();
        stage(
            &v,
            (
                v.execution_work,
                v.requested_bytes,
                v.arithmetic_work,
                v.arithmetic_requested_bytes,
            ),
            verify,
        );
        let materialize = |execution, b: &mut BigIntBudget| {
            materialize_modular_rational_determinant(&r, execution, b)
        };
        let m = materialize(Limits::default(), &mut budget()).unwrap();
        stage(
            &m,
            (
                m.execution_work,
                m.requested_bytes,
                m.arithmetic_work,
                m.arithmetic_requested_bytes,
            ),
            materialize,
        );
        assert!(
            run(
                Limits {
                    max_entries: 3,
                    ..Limits::default()
                },
                &mut budget()
            )
            .is_err()
        );
        assert!(
            run(
                Limits {
                    max_order: 1,
                    ..Limits::default()
                },
                &mut budget()
            )
            .is_err()
        );
        assert!(
            determinant_modular_rational_matrix(
                2,
                &a,
                &p,
                ModularIntegerDeterminantLimits { max_primes: 5, ..l },
                &mut budget()
            )
            .is_err()
        );
    }
}

#[test]
fn structural_zero_certificate_does_not_allocate_another_dense_matrix() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::{
        materialize_modular_rational_determinant, verify_modular_rational_determinant,
    };
    let n = 128;
    let a: Vec<_> = (0..n * n)
        .map(|k| {
            let i = k / n;
            let j = k % n;
            // First two rows share their only column. All columns are present.
            let (num, den) = if (i < 2 && j == 0) || (i >= 2 && (j == i || j == 1)) {
                (1, 7)
            } else {
                (0, 1)
            };
            BigRational::from_i128(num, den, &mut budget()).unwrap()
        })
        .collect();
    let l = ModularIntegerDeterminantLimits {
        max_primes: 0,
        execution: Limits {
            max_entries: n * n,
            max_bytes: 16 * 1024,
            ..Limits::default()
        },
    };
    let r = determinant_modular_rational_matrix(n, &a, &[], l, &mut budget()).unwrap();
    assert!(r.integer.determinant.is_zero());
    assert_eq!(r.row_scales.len(), n);
    assert!(r.integer.accepted_fields.is_empty());
    verify_modular_rational_determinant(n, &a, &r, l, &mut budget()).unwrap();
    assert!(
        materialize_modular_rational_determinant(&r, l.execution, &mut budget())
            .unwrap()
            .determinant
            .is_zero()
    );
    assert!(r.requested_bytes < 16 * 1024);
    eprintln!(
        "128-square structural zero requests {} explicit bytes; no dense integer surrogate",
        r.requested_bytes
    );
}
