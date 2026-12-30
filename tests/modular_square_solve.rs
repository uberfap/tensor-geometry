use tensor_geometry::big_rational::BigRational;
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{Error, Limits, PrimeField, Resource};
use tensor_geometry::modular_reconstruction::{
    ModularSquareSolution, ModularSquareSolveError as SolveError, ModularSquareSolveLimits,
    solve_modular_square_integer_system, verify_modular_square_solution,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_work: 100_000_000,
        max_bytes: 64 * 1024 * 1024,
        ..BigIntLimits::default()
    })
}

fn integers(text: &str) -> Vec<BigInt> {
    let b = &mut budget();
    text.split(',')
        .map(|s| BigInt::parse_decimal(s, b).unwrap())
        .collect()
}

fn fields() -> Vec<PrimeField> {
    [
        2,
        3,
        5,
        7,
        17,
        97,
        101,
        103,
        107,
        109,
        113,
        127,
        2305843009213693951,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
    ]
    .into_iter()
    .map(|p| PrimeField::new(p).unwrap())
    .collect()
}

#[test]
fn independent_exact_cramer_fixture_block() {
    let fields = fields();
    let mut skipped = false;
    let mut wide = false;
    let mut count = 0;
    for line in include_str!("fixtures/modular_square_solve.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let v: Vec<_> = line.split('|').collect();
        let n = v[0].parse().unwrap();
        let k = v[1].parse().unwrap();
        let a = integers(v[2]);
        let b = integers(v[3]);
        let d = integers(v[4]).pop().unwrap();
        let num = integers(v[5]);
        let result = solve_modular_square_integer_system(
            n,
            &a,
            k,
            &b,
            &fields,
            ModularSquareSolveLimits::default(),
            &mut budget(),
        )
        .unwrap();
        assert_eq!(result.solution.denominator, d, "case {count}");
        assert_eq!(result.solution.numerators, num, "case {count}");
        assert!(!result.accepted_fields.is_empty());
        skipped |= !result.skipped_fields.is_empty();
        wide |= result.solution.denominator.try_to_i128().is_none();
        verify_modular_square_solution(
            n,
            &a,
            k,
            &b,
            &result.solution,
            Limits::default(),
            &mut budget(),
        )
        .unwrap();
        count += 1;
    }
    assert_eq!(count, 160);
    assert!(skipped);
    assert!(wide);
}

#[test]
fn inverse_with_negative_determinant_and_singular_primes() {
    let a = integers("0,6,5,0");
    let b = integers("1,0,0,1");
    let fields = fields();
    let result = solve_modular_square_integer_system(
        2,
        &a,
        2,
        &b,
        &fields,
        ModularSquareSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(result.solution.denominator, integers("30").pop().unwrap());
    assert_eq!(result.solution.numerators, integers("0,6,5,0"));
    assert_eq!(result.skipped_fields, fields[..3]);
    let ratio = BigRational::from_ratio(
        &result.solution.numerators[1],
        &result.solution.denominator,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(
        ratio.to_decimal_parts(&mut budget()).unwrap(),
        ("1".into(), "5".into())
    );
}

#[test]
fn inconclusive_and_duplicate_field_errors() {
    let a = integers("2");
    let b = integers("5");
    let p2 = PrimeField::new(2).unwrap();
    let p3 = PrimeField::new(3).unwrap();
    let lim = ModularSquareSolveLimits::default();
    let run = |p: &[PrimeField], l| {
        solve_modular_square_integer_system(1, &a, 1, &b, p, l, &mut budget())
    };
    assert_eq!(run(&[p2], lim).unwrap_err(), SolveError::NoNonsingularPrime);
    assert_eq!(
        run(&[p3], lim).unwrap_err(),
        SolveError::InsufficientModulus
    );
    assert_eq!(
        run(&[p2, p2], lim).unwrap_err(),
        SolveError::DuplicatePrime(2)
    );
    assert_eq!(
        run(
            &[p3],
            ModularSquareSolveLimits {
                max_primes: 0,
                ..lim
            }
        )
        .unwrap_err(),
        SolveError::TooManyPrimes
    );
    let singular = integers("1,2,2,4");
    assert_eq!(
        solve_modular_square_integer_system(
            2,
            &singular,
            1,
            &integers("1,2"),
            &fields(),
            lim,
            &mut budget()
        )
        .unwrap_err(),
        SolveError::NoNonsingularPrime
    );
    // Strict bound: 7 > 2*(2+5) is false, despite reconstructing a small residue.
    assert_eq!(
        run(&[PrimeField::new(7).unwrap()], lim).unwrap_err(),
        SolveError::InsufficientModulus
    );
}

#[test]
fn replay_rejects_forged_ratio_and_nonsingularity() {
    let a = integers("2");
    let b = integers("5");
    let p = PrimeField::new(3).unwrap();
    let valid = || ModularSquareSolution {
        denominator: integers("2").pop().unwrap(),
        numerators: integers("5"),
        nonsingular_field: p,
    };
    let verify = |x: &ModularSquareSolution| {
        verify_modular_square_solution(1, &a, 1, &b, x, Limits::default(), &mut budget())
    };
    verify(&valid()).unwrap();
    let mut forged = valid();
    forged.numerators = integers("4");
    assert_eq!(
        verify(&forged),
        Err(SolveError::ProductMismatch { row: 0, column: 0 })
    );
    let mut forged = valid();
    forged.denominator = integers("-2").pop().unwrap();
    assert_eq!(verify(&forged), Err(SolveError::NonpositiveDenominator));
    let mut forged = valid();
    forged.nonsingular_field = PrimeField::new(2).unwrap();
    assert_eq!(
        verify(&forged),
        Err(SolveError::InvalidNonsingularityWitness)
    );
    // The certificate proves the unique rational value, not that d is det A.
    verify(&ModularSquareSolution {
        denominator: integers("4").pop().unwrap(),
        numerators: integers("10"),
        nonsingular_field: p,
    })
    .unwrap();
}

#[test]
fn exact_cumulative_limits_and_shape_admission() {
    let a = integers("1,2,3,7");
    let b = integers("2,1,1,2");
    let p = fields();
    let l = ModularSquareSolveLimits::default();
    let run = |l, limits| {
        solve_modular_square_integer_system(2, &a, 2, &b, &p, l, &mut BigIntBudget::new(limits))
    };
    let il = BigIntLimits::default();
    let report = run(l, il).unwrap();
    let exact = ModularSquareSolveLimits {
        execution: Limits {
            max_work: report.execution_work,
            max_bytes: report.requested_bytes,
            ..l.execution
        },
        ..l
    };
    let ie = BigIntLimits {
        max_work: report.arithmetic_work,
        max_bytes: report.arithmetic_requested_bytes,
        ..il
    };
    run(exact, ie).unwrap();
    let e = ModularSquareSolveLimits {
        execution: Limits {
            max_work: report.execution_work - 1,
            ..exact.execution
        },
        ..exact
    };
    assert_eq!(
        run(e, il).unwrap_err(),
        SolveError::Storage(Error::LimitExceeded(Resource::Work))
    );
    let e = ModularSquareSolveLimits {
        execution: Limits {
            max_bytes: report.requested_bytes - 1,
            ..exact.execution
        },
        ..exact
    };
    assert_eq!(
        run(e, il).unwrap_err(),
        SolveError::Storage(Error::LimitExceeded(Resource::Bytes))
    );
    assert!(
        run(
            l,
            BigIntLimits {
                max_work: report.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        run(
            l,
            BigIntLimits {
                max_bytes: report.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        solve_modular_square_integer_system(usize::MAX, &[], 1, &[], &p, l, &mut budget()).is_err()
    );
    assert!(
        solve_modular_square_integer_system(2, &a, 2, &integers("1"), &p, l, &mut budget())
            .is_err()
    );
    let oversized = integers("18446744073709551616");
    assert!(
        solve_modular_square_integer_system(
            1,
            &oversized,
            1,
            &integers("0"),
            &p,
            l,
            &mut BigIntBudget::new(BigIntLimits { max_limbs: 1, ..il })
        )
        .is_err()
    );
}

#[test]
fn wide_negative_determinant_block_preserves_coordinate_order() {
    // Diagonal determinant independently known; each coordinate numerator
    // is B_ij * (|det|/A_ii). Negative first diagonal tests sign transfer.
    let n = 8;
    let k = 32;
    let mut setup = budget();
    let ds = [-31_i128, 37, 41, 43, 47, 53, 59, 61];
    let det: i128 = ds.iter().product();
    let a: Vec<_> = (0..n * n)
        .map(|i| BigInt::from_i128(if i / n == i % n { ds[i / n] } else { 0 }, &mut setup).unwrap())
        .collect();
    let values: Vec<_> = (0..n * k).map(|i| (i as i128 - 123) * 5).collect();
    let b: Vec<_> = values
        .iter()
        .map(|&v| BigInt::from_i128(v, &mut setup).unwrap())
        .collect();
    let r = solve_modular_square_integer_system(
        n,
        &a,
        k,
        &b,
        &fields(),
        ModularSquareSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.solution.denominator.try_to_i128(), Some(det.abs()));
    for (i, num) in r.solution.numerators.iter().enumerate() {
        assert_eq!(num.try_to_i128(), Some(values[i] * (det.abs() / ds[i / k])));
    }
    verify_modular_square_solution(n, &a, k, &b, &r.solution, Limits::default(), &mut budget())
        .unwrap();
}

#[test]
fn determinant_batch_coordinates_obey_entry_limit_before_prime_loop() {
    // All coefficients and RHS fit the individual shape cap, but the
    // reconstruction block holds the determinant in addition to the RHS.
    let a = integers("2");
    let b = integers("1");
    let e = solve_modular_square_integer_system(
        1,
        &a,
        1,
        &b,
        &[],
        ModularSquareSolveLimits {
            execution: Limits {
                max_entries: 1,
                ..Limits::default()
            },
            ..ModularSquareSolveLimits::default()
        },
        &mut budget(),
    )
    .unwrap_err();
    assert_eq!(
        e,
        SolveError::Storage(Error::LimitExceeded(Resource::Entries))
    );
}
