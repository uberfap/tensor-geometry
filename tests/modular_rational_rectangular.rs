use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{
        ModularRationalRectangularSystem, ModularRectangularSolveLimits,
        solve_modular_rational_rectangular_system,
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
fn field(p: u64) -> PrimeField {
    PrimeField::new(p).unwrap()
}
#[test]
fn joint_rational_rows_certify_rank_and_mixed_rhs() {
    let a = rats(&[(2, 3), (4, 3), (5, 7), (10, 7)]);
    let b = rats(&[(2, 1), (2, 1), (15, 7), (1, 1)]);
    let input = ModularRationalRectangularSystem {
        rows: 2,
        columns: 2,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &b,
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[field(101), field(103)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(2, 3), (1, 7)]));
    assert_eq!(r.integer.solution.rank(), 1);
    assert_eq!(r.integer.solution.inconsistent_rows, [None, Some(1)]);
    let n = &r.integer.solution.numerators;
    assert_eq!(
        BigRational::from_ratio(&n[0], &r.integer.solution.denominator, &mut budget()).unwrap(),
        rats(&[(2, 1)]).pop().unwrap()
    );
    assert_eq!(
        BigRational::from_ratio(&n[1], &r.integer.solution.denominator, &mut budget()).unwrap(),
        rats(&[(3, 1)]).pop().unwrap()
    );
}
#[test]
fn rhs_only_denominators_are_cleared_with_coefficients() {
    let a = rats(&[(2, 1), (4, 1)]);
    let b = rats(&[(1, 5)]);
    let input = ModularRationalRectangularSystem {
        rows: 1,
        columns: 2,
        coefficient: &a,
        rhs_columns: 1,
        rhs: &b,
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[field(101)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(1, 5)]));
    assert_eq!(r.integer.solution.rank(), 1);
    assert_eq!(r.integer.solution.inconsistent_rows, [None]);
    assert_eq!(
        BigRational::from_ratio(
            &r.integer.solution.numerators[1],
            &r.integer.solution.denominator,
            &mut budget()
        )
        .unwrap(),
        rats(&[(1, 10)]).pop().unwrap()
    );
}
#[test]
fn rank_zero_and_rank_only_use_original_equations() {
    let a = rats(&[(0, 1); 4]);
    let b = rats(&[(0, 1), (1, 7), (0, 1), (-2, 3)]);
    let r = solve_modular_rational_rectangular_system(
        ModularRationalRectangularSystem {
            rows: 2,
            columns: 2,
            coefficient: &a,
            rhs_columns: 2,
            rhs: &b,
        },
        &[],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(1, 7), (2, 3)]));
    assert_eq!(r.integer.solution.rank(), 0);
    assert_eq!(r.integer.solution.inconsistent_rows, [None, Some(0)]);
    let a = rats(&[(1, 2), (0, 1), (0, 1), (1, 3)]);
    let r = solve_modular_rational_rectangular_system(
        ModularRationalRectangularSystem {
            rows: 2,
            columns: 2,
            coefficient: &a,
            rhs_columns: 0,
            rhs: &[],
        },
        &[field(2)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.integer.solution.rank(), 2);
    assert!(r.integer.solution.numerators.is_empty());
}

#[test]
fn original_rational_replay_and_full_affine_materialization() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::{
        ModularRationalRectangularError as E, materialize_modular_rational_rectangular_solution,
        verify_modular_rational_rectangular_solution,
    };
    let a = rats(&[(2, 3), (4, 3), (5, 7), (10, 7)]);
    let b = rats(&[(2, 1), (2, 1), (15, 7), (1, 1)]);
    let input = ModularRationalRectangularSystem {
        rows: 2,
        columns: 2,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &b,
    };
    let run = || {
        solve_modular_rational_rectangular_system(
            input,
            &[field(101), field(103)],
            ModularRectangularSolveLimits::default(),
            &mut budget(),
        )
        .unwrap()
    };
    let verify = |candidate: &_| {
        verify_modular_rational_rectangular_solution(
            input,
            candidate,
            Limits::default(),
            &mut budget(),
        )
    };
    let mut r = run();
    verify(&r).unwrap();
    let m = materialize_modular_rational_rectangular_solution(
        input,
        &r,
        Limits::default(),
        &mut budget(),
    )
    .unwrap()
    .affine;
    assert_eq!(m.kernel_columns, 1);
    let fraction = |x: &_| BigRational::from_ratio(x, &m.denominator, &mut budget()).unwrap();
    assert_eq!(
        m.kernel_numerators.iter().map(fraction).collect::<Vec<_>>(),
        rats(&[(-2, 1), (1, 1)])
    );
    assert_eq!(
        m.particular_numerators[0]
            .as_ref()
            .unwrap()
            .iter()
            .map(fraction)
            .collect::<Vec<_>>(),
        rats(&[(3, 1), (0, 1)])
    );
    assert!(m.particular_numerators[1].is_none());
    // Direct substitution in the original rational equations, independent
    // of denominator-clearing or modular arithmetic.
    for i in 0..2 {
        let q = a[i * 2]
            .checked_mul(
                &fraction(&m.particular_numerators[0].as_ref().unwrap()[0]),
                &mut budget(),
            )
            .unwrap()
            .checked_add(
                &a[i * 2 + 1]
                    .checked_mul(
                        &fraction(&m.particular_numerators[0].as_ref().unwrap()[1]),
                        &mut budget(),
                    )
                    .unwrap(),
                &mut budget(),
            )
            .unwrap();
        assert_eq!(q, b[i * 2]);
    }
    r.row_scales[0] = rats(&[(1, 3)]).pop().unwrap();
    assert_eq!(verify(&r).unwrap_err(), E::RowScaleMismatch { row: 0 });
    let mut r = run();
    r.row_scales.pop();
    assert_eq!(
        verify(&r).unwrap_err(),
        E::RowScaleCountMismatch {
            expected: 2,
            actual: 1
        }
    );
    let mut r = run();
    r.integer.solution.numerators[0] = tensor_geometry::bigint::BigInt::zero();
    assert!(verify(&r).is_err());
    let mut r = run();
    r.integer.solution.inconsistent_rows[1] = None;
    assert!(verify(&r).is_err());
    let mut r = run();
    r.execution_work = usize::MAX;
    r.integer.execution_work = usize::MAX;
    verify(&r).unwrap();
}

#[test]
fn exact_and_one_short_rational_rectangular_stage_limits() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::modular_reconstruction::{
        materialize_modular_rational_rectangular_solution,
        verify_modular_rational_rectangular_solution,
    };
    let a = rats(&[(2, 3), (4, 3), (5, 7), (10, 7)]);
    let b = rats(&[(2, 1), (2, 1), (15, 7), (1, 1)]);
    let input = ModularRationalRectangularSystem {
        rows: 2,
        columns: 2,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &b,
    };
    let p = [field(101), field(103)];
    let l = ModularRectangularSolveLimits::default();
    let il = BigIntLimits::default();
    let run =
        |l, il| solve_modular_rational_rectangular_system(input, &p, l, &mut BigIntBudget::new(il));
    let r = run(l, il).unwrap();
    let exact = ModularRectangularSolveLimits {
        execution: Limits {
            max_work: r.execution_work,
            max_bytes: r.requested_bytes,
            ..Limits::default()
        },
        ..l
    };
    let ie = BigIntLimits {
        max_work: r.arithmetic_work,
        max_bytes: r.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(run(exact, ie).unwrap(), r);
    let work = ModularRectangularSolveLimits {
        execution: Limits {
            max_work: r.execution_work - 1,
            ..exact.execution
        },
        ..exact
    };
    let bytes = ModularRectangularSolveLimits {
        execution: Limits {
            max_bytes: r.requested_bytes - 1,
            ..exact.execution
        },
        ..exact
    };
    assert!(run(work, ie).is_err());
    assert!(run(bytes, ie).is_err());
    assert!(
        run(
            exact,
            BigIntLimits {
                max_work: r.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        run(
            exact,
            BigIntLimits {
                max_bytes: r.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );

    let verify = |l, il| {
        verify_modular_rational_rectangular_solution(input, &r, l, &mut BigIntBudget::new(il))
    };
    let v = verify(Limits::default(), il).unwrap();
    let exact = Limits {
        max_work: v.execution_work,
        max_bytes: v.requested_bytes,
        ..Limits::default()
    };
    let ie = BigIntLimits {
        max_work: v.arithmetic_work,
        max_bytes: v.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(verify(exact, ie).unwrap(), v);
    assert!(
        verify(
            Limits {
                max_work: v.execution_work - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        verify(
            Limits {
                max_bytes: v.requested_bytes - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_work: v.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_bytes: v.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );

    let materialize = |l, il| {
        materialize_modular_rational_rectangular_solution(input, &r, l, &mut BigIntBudget::new(il))
    };
    let m = materialize(Limits::default(), il).unwrap();
    let exact = Limits {
        max_work: m.execution_work,
        max_bytes: m.requested_bytes,
        ..Limits::default()
    };
    let ie = BigIntLimits {
        max_work: m.arithmetic_work,
        max_bytes: m.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(materialize(exact, ie).unwrap(), m);
    assert!(
        materialize(
            Limits {
                max_work: m.execution_work - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        materialize(
            Limits {
                max_bytes: m.requested_bytes - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        materialize(
            exact,
            BigIntLimits {
                max_work: m.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        materialize(
            exact,
            BigIntLimits {
                max_bytes: m.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );
}

#[test]
fn one_limb_primitive_row_and_compact_rank_zero_do_not_expand_kernel() {
    use tensor_geometry::explicit::{Error, Limits, Resource};
    use tensor_geometry::modular_reconstruction::{
        ModularRationalRectangularError as E, ModularRectangularSolveError as IE,
        materialize_modular_rational_rectangular_solution,
        verify_modular_rational_rectangular_solution,
    };
    let a = rats(&[(1i128 << 31, 3), (1i128 << 31, 5)]);
    let input = ModularRationalRectangularSystem {
        rows: 1,
        columns: 2,
        coefficient: &a,
        rhs_columns: 0,
        rhs: &[],
    };
    let il = BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[field(17)],
        ModularRectangularSolveLimits::default(),
        &mut BigIntBudget::new(il),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(1i128 << 31, 15)]));
    assert_eq!(r.integer.solution.rank(), 1);
    verify_modular_rational_rectangular_solution(
        input,
        &r,
        Limits::default(),
        &mut BigIntBudget::new(il),
    )
    .unwrap();

    let a = rats(&[(0, 1); 2048]);
    let input = ModularRationalRectangularSystem {
        rows: 1,
        columns: 2048,
        coefficient: &a,
        rhs_columns: 0,
        rhs: &[],
    };
    let limits = Limits {
        max_entries: 2048,
        ..Limits::default()
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[],
        ModularRectangularSolveLimits {
            execution: limits,
            ..ModularRectangularSolveLimits::default()
        },
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.integer.solution.rank(), 0);
    assert!(r.integer.solution.numerators.is_empty());
    verify_modular_rational_rectangular_solution(input, &r, limits, &mut budget()).unwrap();
    assert_eq!(
        materialize_modular_rational_rectangular_solution(input, &r, limits, &mut budget())
            .unwrap_err(),
        E::Integer(IE::Storage(Error::LimitExceeded(Resource::Entries)))
    );
}

#[test]
fn rational_rectangular_bad_fields_and_shapes_precede_clearing() {
    use tensor_geometry::explicit::Error;
    use tensor_geometry::modular_reconstruction::{
        ModularRationalRectangularError as E, ModularRectangularSolveError as IE,
    };
    let a = rats(&[(1, 65537), (1, 65539)]);
    let input = ModularRationalRectangularSystem {
        rows: 1,
        columns: 2,
        coefficient: &a,
        rhs_columns: 0,
        rhs: &[],
    };
    let il = BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    };
    let l = ModularRectangularSolveLimits::default();
    assert_eq!(
        solve_modular_rational_rectangular_system(
            input,
            &[field(5), field(5)],
            l,
            &mut BigIntBudget::new(il)
        )
        .unwrap_err(),
        E::Integer(IE::DuplicatePrime(5))
    );
    let bad = ModularRationalRectangularSystem {
        columns: 3,
        ..input
    };
    assert_eq!(
        solve_modular_rational_rectangular_system(bad, &[], l, &mut BigIntBudget::new(il))
            .unwrap_err(),
        E::Storage(Error::EntryCountMismatch {
            expected: 3,
            actual: 2
        })
    );
}
