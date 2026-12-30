use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{Error, Limits, PrimeField, Resource};
use tensor_geometry::modular_reconstruction::{
    ModularRankDiscovery, ModularRectangularSolution, ModularRectangularSolveError as SolveError,
    ModularRectangularSolveLimits, ModularRectangularSystem,
    solve_modular_rectangular_integer_system, verify_modular_rectangular_solution,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_work: 150_000_000,
        max_bytes: 128 * 1024 * 1024,
        ..BigIntLimits::default()
    })
}

fn ints(text: &str) -> Vec<BigInt> {
    let mut budget = budget();
    if text.is_empty() {
        return Vec::new();
    }
    text.split(',')
        .map(|x| BigInt::parse_decimal(x, &mut budget).unwrap())
        .collect()
}

fn system<'a>(
    m: usize,
    n: usize,
    k: usize,
    a: &'a [BigInt],
    b: &'a [BigInt],
) -> ModularRectangularSystem<'a> {
    ModularRectangularSystem {
        rows: m,
        columns: n,
        coefficient: a,
        rhs_columns: k,
        rhs: b,
    }
}

fn fields() -> Vec<PrimeField> {
    let mut fields: Vec<_> = [2, 3, 5, 7, 17, 97, 101, 103]
        .into_iter()
        .map(|p| PrimeField::new(p).unwrap())
        .collect();
    // The test uses validated unsigned fields near u64::MAX. No assumption
    // that a particular integer is prime is made by the production API.
    let mut p = u64::MAX;
    while fields.len() < 24 {
        if let Ok(field) = PrimeField::new(p) {
            fields.push(field);
        }
        p -= 2;
    }
    fields
}

#[test]
fn exact_independent_rectangular_fixtures() {
    let fields = fields();
    let mut count = 0;
    let mut nonzero_wide_denominator = false;
    let mut saw_rank_zero = false;
    let mut saw_inconsistent = false;
    let mut saw_rhs_free = false;
    for line in include_str!("fixtures/modular_rectangular_solve.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let v: Vec<_> = line.split('|').collect();
        let (m, n, k) = (
            v[0].parse().unwrap(),
            v[1].parse().unwrap(),
            v[2].parse().unwrap(),
        );
        let a = ints(v[3]);
        let b = ints(v[4]);
        let r: usize = v[5].parse().unwrap();
        let consistency: Vec<_> = v[6].bytes().map(|c| c == b'1').collect();
        let input = system(m, n, k, &a, &b);
        let result = solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits::default(),
            &mut budget(),
        )
        .unwrap_or_else(|e| panic!("case {count}: {e}"));
        assert_eq!(result.solution.rank(), r, "case {count}");
        assert_eq!(
            result.solution.numerators.len(),
            r * (n - r + k),
            "case {count}"
        );
        assert_eq!(
            result
                .solution
                .inconsistent_rows
                .iter()
                .map(Option::is_none)
                .collect::<Vec<_>>(),
            consistency,
            "case {count}"
        );
        assert_eq!(result.solution.nonsingular_field.is_some(), r > 0);
        nonzero_wide_denominator |= result.solution.denominator.try_to_i128().is_none();
        saw_rank_zero |= r == 0;
        saw_inconsistent |= consistency.contains(&false);
        saw_rhs_free |= k == 0;
        verify_modular_rectangular_solution(
            input,
            &result.solution,
            Limits::default(),
            &mut budget(),
        )
        .unwrap_or_else(|e| panic!("replay case {count}: {e}"));
        count += 1;
    }
    assert_eq!(count, 168);
    assert!(nonzero_wide_denominator && saw_rank_zero && saw_inconsistent && saw_rhs_free);
}

#[test]
fn exact_rank_zero_needs_no_prime_and_classifies_rhs() {
    let a = ints("0,0,0,0,0,0");
    let b = ints("0,0,4,0,3,7");
    let input = system(3, 2, 2, &a, &b);
    let result = solve_modular_rectangular_integer_system(
        input,
        &[],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(result.discovery_fields_examined, 0);
    assert!(result.reconstruction_fields.is_empty());
    assert_eq!(result.solution.rank(), 0);
    assert_eq!(result.solution.inconsistent_rows, [Some(1), Some(2)]);
    verify_modular_rectangular_solution(input, &result.solution, Limits::default(), &mut budget())
        .unwrap();
    let p = PrimeField::new(2).unwrap();
    assert_eq!(
        solve_modular_rectangular_integer_system(
            input,
            &[p, p],
            ModularRectangularSolveLimits::default(),
            &mut budget()
        )
        .unwrap_err(),
        SolveError::DuplicatePrime(2)
    );
}

#[test]
fn all_bad_primes_cannot_certify_false_rational_rank() {
    let a = ints("1,0,0,15");
    let input = system(2, 2, 0, &a, &[]);
    let (p3, p5, p7) = (
        PrimeField::new(3).unwrap(),
        PrimeField::new(5).unwrap(),
        PrimeField::new(7).unwrap(),
    );
    assert_eq!(
        solve_modular_rectangular_integer_system(
            input,
            &[p3, p5],
            ModularRectangularSolveLimits::default(),
            &mut budget()
        )
        .unwrap_err(),
        SolveError::UncertifiedColumnSpan { row: 1, column: 1 }
    );
    let solved = solve_modular_rectangular_integer_system(
        input,
        &[p3, p5, p7],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(solved.solution.rank(), 2);
    assert_eq!(solved.discovery_fields_examined, 3);
    assert!(solved.reconstruction_fields.is_empty());
    assert_eq!(solved.solution.denominator, ints("1").pop().unwrap());
    verify_modular_rectangular_solution(input, &solved.solution, Limits::default(), &mut budget())
        .unwrap();
    let a = ints("15,30,45,60");
    let input = system(2, 2, 0, &a, &[]);
    assert_eq!(
        solve_modular_rectangular_integer_system(
            input,
            &[p3, p5],
            ModularRectangularSolveLimits::default(),
            &mut budget()
        )
        .unwrap_err(),
        SolveError::NoRankWitness
    );
}

#[test]
fn reject_forged_profiles_span_coordinates_and_classification() {
    let a = ints("2,6,0,4,12,0,0,0,5");
    let b = ints("4,4,8,7,10,10");
    let input = system(3, 3, 2, &a, &b);
    let fields = fields();
    let make = || {
        solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits::default(),
            &mut budget(),
        )
        .unwrap()
        .solution
    };
    let check = |w: &ModularRectangularSolution| {
        verify_modular_rectangular_solution(input, w, Limits::default(), &mut budget())
    };
    let witness = make();
    assert_eq!(witness.pivot_columns, [0, 2]);
    assert_eq!(witness.pivot_rows, [0, 2]);
    assert_eq!(witness.inconsistent_rows, [None, Some(1)]);
    check(&witness).unwrap();
    let mut w = make();
    w.pivot_rows[1] = w.pivot_rows[0];
    assert_eq!(check(&w).unwrap_err(), SolveError::InvalidPivotSet);
    let mut w = make();
    w.pivot_columns.reverse();
    assert_eq!(check(&w).unwrap_err(), SolveError::InvalidPivotSet);
    let mut w = make();
    w.pivot_columns[1] = 3;
    assert_eq!(check(&w).unwrap_err(), SolveError::InvalidPivotSet);
    let mut w = make();
    w.nonsingular_field = Some(PrimeField::new(2).unwrap());
    assert_eq!(
        check(&w).unwrap_err(),
        SolveError::InvalidNonsingularityWitness
    );
    let mut w = make();
    w.nonsingular_field = None;
    assert_eq!(
        check(&w).unwrap_err(),
        SolveError::InvalidNonsingularityWitness
    );
    let mut w = make();
    w.denominator = BigInt::zero();
    assert_eq!(check(&w).unwrap_err(), SolveError::NonpositiveDenominator);
    let mut w = make();
    w.numerators[0] = BigInt::zero();
    assert!(matches!(
        check(&w),
        Err(SolveError::UncertifiedColumnSpan { column: 1, .. })
    ));
    let mut w = make();
    w.numerators[1] = BigInt::zero();
    assert!(matches!(
        check(&w),
        Err(SolveError::RhsCoordinateMismatch { column: 0, .. })
    ));
    let mut w = make();
    w.inconsistent_rows[1] = None;
    assert_eq!(
        check(&w).unwrap_err(),
        SolveError::RhsClassificationMismatch { column: 1 }
    );
    let mut w = make();
    w.numerators.pop();
    assert!(matches!(
        check(&w),
        Err(SolveError::Storage(Error::EntryCountMismatch { .. }))
    ));
}

#[test]
fn cumulative_limits_and_malformed_shapes() {
    let a = ints("2,1,1,4,2,2,3,0,3,6,0,6");
    let b = ints("4,2,8,5,9,0,18,0");
    let input = system(4, 3, 2, &a, &b);
    let fields = fields();
    let run = |execution| {
        solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits {
                execution,
                ..ModularRectangularSolveLimits::default()
            },
            &mut budget(),
        )
    };
    let result = run(Limits::default()).unwrap();
    let exact = Limits {
        max_work: result.execution_work,
        max_bytes: result.requested_bytes,
        ..Limits::default()
    };
    assert_eq!(run(exact).unwrap().solution, result.solution);
    assert!(matches!(
        run(Limits {
            max_work: exact.max_work - 1,
            ..exact
        }),
        Err(SolveError::Storage(Error::LimitExceeded(Resource::Work)))
    ));
    // The last allocation can occur in either the shared square core or
    // rectangular replay; both errors leave no partial certificate.
    assert!(matches!(
        run(Limits {
            max_bytes: exact.max_bytes - 1,
            ..exact
        }),
        Err(SolveError::Storage(Error::LimitExceeded(Resource::Bytes)))
            | Err(SolveError::Square(_))
    ));
    let call = |input| {
        solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits::default(),
            &mut budget(),
        )
    };
    assert_eq!(
        call(system(0, 3, 2, &[], &[])).unwrap_err(),
        SolveError::Storage(Error::ZeroExtent(0))
    );
    assert_eq!(
        call(system(1, 0, 2, &[], &[])).unwrap_err(),
        SolveError::Storage(Error::ZeroExtent(1))
    );
    assert_eq!(
        call(system(usize::MAX, 2, 0, &[], &[])).unwrap_err(),
        SolveError::Storage(Error::ShapeOverflow)
    );
    assert!(matches!(
        call(system(4, 3, 2, &a, &[])),
        Err(SolveError::Storage(Error::EntryCountMismatch { .. }))
    ));
}

#[test]
fn materialized_kernel_and_particular_solutions_use_original_variable_order() {
    use tensor_geometry::modular_reconstruction::materialize_modular_rectangular_solution;
    let a = ints("0,2,6,0,4,0,0,5,4,2,6,5");
    let b = ints("10,10,8,8,18,19");
    let input = system(3, 4, 2, &a, &b);
    let result = solve_modular_rectangular_integer_system(
        input,
        &fields(),
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    let w = &result.solution;
    assert_eq!(w.rank(), 2);
    assert_eq!(w.inconsistent_rows, [None, Some(2)]);
    let expanded =
        materialize_modular_rectangular_solution(input, w, Limits::default(), &mut budget())
            .unwrap();
    assert_eq!(expanded.variables, 4);
    assert_eq!(expanded.kernel_columns, 2);
    let d = expanded.denominator.try_to_i128().unwrap();
    let kk: Vec<_> = expanded
        .kernel_numerators
        .iter()
        .map(|x| x.try_to_i128().unwrap())
        .collect();
    let x = expanded.particular_numerators[0].as_ref().unwrap();
    assert!(expanded.particular_numerators[1].is_none());
    for i in 0..3 {
        for j in 0..2 {
            let sum: i128 = (0..4)
                .map(|p| a[i * 4 + p].try_to_i128().unwrap() * kk[p * 2 + j])
                .sum();
            assert_eq!(sum, 0);
        }
        let sum: i128 = (0..4)
            .map(|p| a[i * 4 + p].try_to_i128().unwrap() * x[p].try_to_i128().unwrap())
            .sum();
        assert_eq!(sum, d * b[i * 2].try_to_i128().unwrap());
    }
    let free: Vec<_> = (0..4).filter(|i| !w.pivot_columns.contains(i)).collect();
    for (a, row) in free.iter().enumerate() {
        for j in 0..2 {
            assert_eq!(kk[row * 2 + j], if a == j { d } else { 0 });
        }
    }
    // Untrusted coordinate data cannot be materialized before verification.
    let mut w = result.solution;
    w.inconsistent_rows[1] = None;
    assert!(matches!(
        materialize_modular_rectangular_solution(input, &w, Limits::default(), &mut budget()),
        Err(SolveError::RhsClassificationMismatch { column: 1 })
    ));
}

#[test]
fn materialization_checks_dense_output_limits_even_for_tiny_compact_certificate() {
    use tensor_geometry::modular_reconstruction::materialize_modular_rectangular_solution;
    let a = ints(&vec!["0"; 20].join(","));
    let input = system(1, 20, 0, &a, &[]);
    let limits = Limits {
        max_entries: 30,
        ..Limits::default()
    };
    let solved = solve_modular_rectangular_integer_system(
        input,
        &[],
        ModularRectangularSolveLimits {
            execution: limits,
            ..ModularRectangularSolveLimits::default()
        },
        &mut budget(),
    )
    .unwrap();
    assert_eq!(solved.solution.rank(), 0);
    assert!(matches!(
        materialize_modular_rectangular_solution(input, &solved.solution, limits, &mut budget()),
        Err(SolveError::Storage(Error::LimitExceeded(Resource::Entries)))
    ));
}

#[test]
fn proof_driven_early_exit_and_bad_rank_retry_share_one_budget() {
    let a = ints("1,0,0,15");
    let input = system(2, 2, 0, &a, &[]);
    let bad_fields = [3, 5, 7].map(|p| PrimeField::new(p).unwrap());
    let run = |fields: &[PrimeField], execution: Limits| {
        solve_modular_rectangular_integer_system(
            input,
            fields,
            ModularRectangularSolveLimits {
                discovery: ModularRankDiscovery::ProofDriven,
                execution,
                ..ModularRectangularSolveLimits::default()
            },
            &mut budget(),
        )
    };
    assert_eq!(
        run(&bad_fields[..2], Limits::default()).unwrap_err(),
        SolveError::UncertifiedColumnSpan { row: 1, column: 1 }
    );
    let solved = run(&bad_fields, Limits::default()).unwrap();
    assert_eq!(solved.solution.rank(), 2);
    assert_eq!(solved.certification_attempts, 2);
    assert_eq!(solved.discovery_fields_examined, 3);
    assert!(matches!(
        run(
            &bad_fields,
            Limits {
                max_work: solved.execution_work - 1,
                ..Limits::default()
            }
        ),
        Err(SolveError::Storage(Error::LimitExceeded(Resource::Work)))
    ));
    let a = ints("1,2,3,2,4,6,3,6,9,4,8,12");
    let input = system(4, 3, 0, &a, &[]);
    let fields = fields();
    let run = |discovery| {
        solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits {
                discovery,
                ..ModularRectangularSolveLimits::default()
            },
            &mut budget(),
        )
        .unwrap()
    };
    let largest = run(ModularRankDiscovery::LargestObserved);
    let proof = run(ModularRankDiscovery::ProofDriven);
    assert_eq!(proof.solution, largest.solution);
    assert_eq!(proof.discovery_fields_examined, 1);
    assert_eq!(proof.certification_attempts, 1);
    assert_eq!(largest.discovery_fields_examined, fields.len());
    assert!(proof.execution_work < largest.execution_work);
}

#[test]
fn proof_driven_insufficient_precision_can_still_certify_higher_rank() {
    // At p=2 we see rank 1 with a 131-bit determinant, but only 6
    // CRT modulus. At p=3 a full-column-rank witness needs no CRT.
    let a = ints("1361129467683753853853498429727072845825,0,0,2");
    let input = system(2, 2, 0, &a, &[]);
    let fields = [2, 3].map(|p| PrimeField::new(p).unwrap());
    let limits = ModularRectangularSolveLimits {
        discovery: ModularRankDiscovery::ProofDriven,
        ..ModularRectangularSolveLimits::default()
    };
    assert!(matches!(
        solve_modular_rectangular_integer_system(input, &fields[..1], limits, &mut budget()),
        Err(SolveError::Square(
            tensor_geometry::modular_reconstruction::ModularSquareSolveError::InsufficientModulus
        ))
    ));
    let result =
        solve_modular_rectangular_integer_system(input, &fields, limits, &mut budget()).unwrap();
    assert_eq!(result.solution.rank(), 2);
    assert_eq!(result.certification_attempts, 2);
    assert!(result.reconstruction_fields.is_empty());
    verify_modular_rectangular_solution(input, &result.solution, Limits::default(), &mut budget())
        .unwrap();
}

#[test]
fn same_rank_alternative_minor_can_recover_usable_crt_product() {
    // The first field sees pivot column 0 (minor 11), singular at p=11.
    // The alternative column 1 has minor 1, invertible at BOTH fields.
    let a = ints("11,1");
    let input = system(1, 2, 0, &a, &[]);
    for discovery in [
        ModularRankDiscovery::LargestObserved,
        ModularRankDiscovery::ProofDriven,
    ] {
        let limits = ModularRectangularSolveLimits {
            discovery,
            ..ModularRectangularSolveLimits::default()
        };
        let fields = [5, 11].map(|p| PrimeField::new(p).unwrap());
        let solved =
            solve_modular_rectangular_integer_system(input, &fields, limits, &mut budget())
                .unwrap();
        assert_eq!(solved.certification_attempts, 2);
        assert_eq!(solved.solution.pivot_columns, [1]);
        assert_eq!(solved.solution.denominator, ints("1").pop().unwrap());
        assert_eq!(solved.solution.numerators, ints("11"));
        verify_modular_rectangular_solution(
            input,
            &solved.solution,
            Limits::default(),
            &mut budget(),
        )
        .unwrap();
        let reversed = [fields[1], fields[0]];
        let direct =
            solve_modular_rectangular_integer_system(input, &reversed, limits, &mut budget())
                .unwrap();
        assert_eq!(direct.certification_attempts, 1);
        assert_eq!(direct.solution, solved.solution);
    }
}
