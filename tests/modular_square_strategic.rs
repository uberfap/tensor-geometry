use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularSquareSolveError as E, ModularSquareSolveLimits as L, ModularSquareStrategy as S,
        solve_modular_square_integer_system as legacy,
        solve_modular_square_integer_system_strategic as solve,
        verify_modular_square_solution as verify,
        verify_modular_square_strategic_solution as verify_exact,
    },
};
const BIG: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 1_000_000_000,
    max_bytes: 256 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BIG)
}
fn x(v: &str) -> BigInt {
    BigInt::parse_decimal(v, &mut b()).unwrap()
}
fn xx(v: &str) -> Vec<BigInt> {
    if v.is_empty() {
        vec![]
    } else {
        v.split(',').map(x).collect()
    }
}
fn ps(v: &str) -> Vec<PrimeField> {
    if v.is_empty() {
        vec![]
    } else {
        v.split(',')
            .map(|s| PrimeField::new(s.parse().unwrap()).unwrap())
            .collect()
    }
}
#[test]
fn independent_exact_strategy_bounds_and_proof_prefix() {
    let (mut runs, mut coords, mut old_exhausted, mut rejected, mut accepted) =
        (0, 0, 0, 0, [0usize; 3]);
    let mut costs = [[0u128; 4]; 3];
    for line in concat!(
        include_str!("fixtures/strategic_square_oracle_0.txt"),
        include_str!("fixtures/strategic_square_oracle_1.txt"),
        include_str!("fixtures/strategic_square_oracle_2.txt"),
        include_str!("fixtures/strategic_square_oracle_3.txt"),
        include_str!("fixtures/strategic_square_oracle_4.txt"),
        include_str!("fixtures/strategic_square_oracle_5.txt")
    )
    .lines()
    {
        let f = line.split('|').collect::<Vec<_>>();
        let (n, k): (usize, usize) = (f[0].parse().unwrap(), f[1].parse().unwrap());
        let (a, rhs) = (xx(f[2]), xx(f[3]));
        let fields = ps(f[6]);
        let l = L::default();
        let old = legacy(n, &a, k, &rhs, &fields, l, &mut b());
        if let Ok(r) = old {
            assert_eq!(r.solution.denominator, x(f[4]));
            assert_eq!(r.solution.numerators, xx(f[5]));
            accepted[0] += r.accepted_fields.len();
            costs[0][0] += r.execution_work as u128;
            costs[0][1] += r.requested_bytes as u128;
            costs[0][2] += r.arithmetic_work as u128;
            costs[0][3] += r.arithmetic_requested_bytes as u128;
        } else {
            assert_eq!(old, Err(E::InsufficientModulus));
            old_exhausted += 1;
        }
        for (i, strategy) in [S::TightBounds, S::ProofDriven].into_iter().enumerate() {
            let r = solve(n, &a, k, &rhs, &fields, strategy, l, &mut b()).unwrap();
            assert_eq!(r.solution.denominator, x(f[4]));
            assert_eq!(r.solution.numerators, xx(f[5]));
            assert_eq!(r.determinant_bound, x(f[7]));
            assert_eq!(r.cramer_bound, Some(x(f[8])));
            assert_eq!(r.accepted_fields, ps(f[9 + i * 2]));
            assert_eq!(r.skipped_fields, ps(f[10 + i * 2]));
            if i == 0 {
                assert_eq!(r.verification_attempts, 1);
                assert_eq!(r.rejected_replays, 0);
            } else {
                assert_eq!(r.verification_attempts, f[13].parse().unwrap());
                assert_eq!(r.rejected_replays, f[14].parse().unwrap());
                rejected += r.rejected_replays;
            }
            verify(n, &a, k, &rhs, &r.solution, Limits::default(), &mut b()).unwrap();
            verify_exact(n, &a, k, &rhs, &r, l, &mut b()).unwrap();
            if n <= 6 {
                accepted[1 + i] += r.accepted_fields.len();
                costs[1 + i][0] += r.execution_work as u128;
                costs[1 + i][1] += r.requested_bytes as u128;
                costs[1 + i][2] += r.arithmetic_work as u128;
                costs[1 + i][3] += r.arithmetic_requested_bytes as u128;
            }
            runs += 1;
            coords += n * k;
        }
    }
    assert_eq!(old_exhausted, 4);
    println!(
        "{runs} strategic square solves, {coords} exact Cramer outputs, {rejected} rejected early replay attempts, {old_exhausted} wide-RHS cases unavailable under legacy bound; same 240 legacy/strict/proof accepted counts {accepted:?}, execution work/bytes and integer work/bytes {costs:?}"
    );
}

#[test]
fn determinant_only_certification_when_cramer_bound_exceeds_limb_cap() {
    // All inputs, determinant, true Cramer numerators, supplied modulus and
    // exact multiply-back fit one limb. Neither conservative common Cramer
    // bound fits; the proof-driven path needs only determinant uniqueness.
    let n = 5usize;
    let a = (0..n * n)
        .map(|i| x(if i % n == i / n { "1" } else { "0" }))
        .collect::<Vec<_>>();
    let rhs = xx("1073741824,-1073741824,1073741824,-1073741824,1073741824");
    let field = [PrimeField::new(4_294_967_291).unwrap()];
    let tiny = BigIntLimits {
        max_limbs: 1,
        ..BIG
    };
    assert_eq!(
        solve(
            n,
            &a,
            1,
            &rhs,
            &field,
            S::TightBounds,
            L::default(),
            &mut BigIntBudget::new(tiny)
        ),
        Err(E::Arithmetic(
            tensor_geometry::bigint::BigIntError::LimbLimit
        ))
    );
    let r = solve(
        n,
        &a,
        1,
        &rhs,
        &field,
        S::ProofDriven,
        L::default(),
        &mut BigIntBudget::new(tiny),
    )
    .unwrap();
    assert_eq!(r.determinant_bound, x("1"));
    assert!(r.cramer_bound.is_none());
    assert_eq!(r.solution.denominator, x("1"));
    assert_eq!(r.solution.numerators, rhs);
    assert_eq!(r.accepted_fields, field);
    assert_eq!(r.verification_attempts, 1);
    assert_eq!(r.rejected_replays, 0);
    verify(
        n,
        &a,
        1,
        &rhs,
        &r.solution,
        Limits::default(),
        &mut BigIntBudget::new(tiny),
    )
    .unwrap();
}
#[test]
fn determinant_only_replay_handles_midpoints_and_failed_attempts() {
    let a = xx("1");
    let first = ps("2,3");
    let pos = xx("3");
    let neg = xx("-3");
    // M=6 equals 2*Cramer bound, so strict uniqueness cannot distinguish
    // -3 from +3. Exact multiply-back independently certifies +3.
    let r = solve(
        1,
        &a,
        1,
        &pos,
        &first,
        S::ProofDriven,
        L::default(),
        &mut b(),
    )
    .unwrap();
    assert_eq!(r.solution.numerators, pos);
    assert_eq!(r.accepted_fields, first);
    assert_eq!(r.rejected_replays, 0);
    assert_eq!(
        solve(
            1,
            &a,
            1,
            &pos,
            &first,
            S::TightBounds,
            L::default(),
            &mut b()
        ),
        Err(E::InsufficientModulus)
    );
    // The chosen centered tie representative +3 is wrong for -3. No
    // candidate is returned; the next distinct field enables exact replay.
    assert_eq!(
        solve(
            1,
            &a,
            1,
            &neg,
            &first,
            S::ProofDriven,
            L::default(),
            &mut b()
        ),
        Err(E::InsufficientModulus)
    );
    let fields = ps("2,3,5");
    let r = solve(
        1,
        &a,
        1,
        &neg,
        &fields,
        S::ProofDriven,
        L::default(),
        &mut b(),
    )
    .unwrap();
    assert_eq!(r.solution.numerators, neg);
    assert_eq!(r.verification_attempts, 2);
    assert_eq!(r.rejected_replays, 1);
    // Exact work/byte caps include the failed attempt. Precharged caller
    // integer resources are not reset, and all one-short limits refuse.
    let el = Limits {
        max_work: r.execution_work,
        max_bytes: r.requested_bytes,
        ..Limits::default()
    };
    let exact = L {
        execution: el,
        ..L::default()
    };
    let il = BigIntLimits {
        max_work: r.arithmetic_work + 19,
        max_bytes: r.arithmetic_requested_bytes + 31,
        ..BIG
    };
    let mut budget = BigIntBudget::new(il);
    budget.charge_work(19).unwrap();
    budget.charge_bytes(31).unwrap();
    assert_eq!(
        solve(1, &a, 1, &neg, &fields, S::ProofDriven, exact, &mut budget).unwrap(),
        r
    );
    assert_eq!(budget.work_used(), il.max_work);
    assert_eq!(budget.bytes_used(), il.max_bytes);
    for ec in [
        Limits {
            max_work: el.max_work - 1,
            ..el
        },
        Limits {
            max_bytes: el.max_bytes - 1,
            ..el
        },
    ] {
        assert!(
            solve(
                1,
                &a,
                1,
                &neg,
                &fields,
                S::ProofDriven,
                L {
                    execution: ec,
                    ..exact
                },
                &mut b()
            )
            .is_err()
        );
    }
    for ic in [
        BigIntLimits {
            max_work: r.arithmetic_work - 1,
            max_bytes: r.arithmetic_requested_bytes,
            ..BIG
        },
        BigIntLimits {
            max_work: r.arithmetic_work,
            max_bytes: r.arithmetic_requested_bytes - 1,
            ..BIG
        },
    ] {
        let mut budget = BigIntBudget::new(ic);
        assert!(solve(1, &a, 1, &neg, &fields, S::ProofDriven, exact, &mut budget).is_err());
        assert!(budget.work_used() <= ic.max_work && budget.bytes_used() <= ic.max_bytes);
    }
}
#[test]
fn strategic_duplicate_unused_fields_singular_and_zero_rhs_admission() {
    let a = xx("2,0,0,-3");
    let rhs = xx("0,0");
    let fields = ps("2,3,7,11,101");
    for strategy in [S::TightBounds, S::ProofDriven] {
        let r = solve(2, &a, 1, &rhs, &fields, strategy, L::default(), &mut b()).unwrap();
        assert_eq!(r.solution.denominator, x("6"));
        assert_eq!(r.solution.numerators, rhs);
        assert_eq!(r.skipped_fields, fields[..2]);
        assert_eq!(r.cramer_bound, Some(x("0")));
        let dup = ps("2,3,7,11,101,2");
        assert_eq!(
            solve(2, &a, 1, &rhs, &dup, strategy, L::default(), &mut b()),
            Err(E::DuplicatePrime(2))
        );
        assert_eq!(
            solve(
                2,
                &a,
                1,
                &rhs,
                &fields[..2],
                strategy,
                L::default(),
                &mut b()
            ),
            Err(E::NoNonsingularPrime)
        );
        assert_eq!(
            solve(2, &a, 1, &rhs, &[], strategy, L::default(), &mut b()),
            Err(E::NoNonsingularPrime)
        );
        assert_eq!(
            solve(
                2,
                &a,
                1,
                &rhs,
                &fields,
                strategy,
                L {
                    max_primes: fields.len() - 1,
                    ..L::default()
                },
                &mut b()
            ),
            Err(E::TooManyPrimes)
        );
        let bad = xx("1,2,2,4");
        assert_eq!(
            solve(2, &bad, 1, &rhs, &fields, strategy, L::default(), &mut b()),
            Err(E::NoNonsingularPrime)
        );
        assert!(solve(2, &a, 0, &[], &fields, strategy, L::default(), &mut b()).is_err());
        assert!(
            solve(
                usize::MAX,
                &[],
                1,
                &[],
                &fields,
                strategy,
                L::default(),
                &mut b()
            )
            .is_err()
        );
    }
}

#[test]
fn independent_strategic_verifier_rejects_noncanonical_cramer_denominator() {
    // det A = -1 but its trusted L1 bound is 323. Modulo 3,5,7,11,
    // a forged denominator 34 matches +1/-1 separately at every field,
    // yet has no single consistent sign across all fields. Its scaled
    // numerators give the correct rational solution and pass legacy replay.
    let a = xx("10,9,9,8");
    let rhs = xx("1,0");
    let fields = ps("3,5,7,11");
    let l = L::default();
    let mut r = solve(2, &a, 1, &rhs, &fields, S::TightBounds, l, &mut b()).unwrap();
    assert_eq!(r.solution.denominator, x("1"));
    assert_eq!(r.solution.numerators, xx("-8,9"));
    assert_eq!(r.accepted_fields, fields);
    let vr = verify_exact(2, &a, 1, &rhs, &r, l, &mut b()).unwrap();
    assert!(vr.determinant_negative);
    assert_eq!(vr.determinant_bound, x("323"));
    assert_eq!(vr.modulus_product, x("1155"));
    let oldd = std::mem::replace(&mut r.solution.denominator, x("34"));
    let oldn = std::mem::replace(&mut r.solution.numerators, xx("-272,306"));
    verify(2, &a, 1, &rhs, &r.solution, Limits::default(), &mut b()).unwrap();
    assert!(verify_exact(2, &a, 1, &rhs, &r, l, &mut b()).is_err());
    r.solution.denominator = oldd;
    r.solution.numerators = oldn;
    let last = r.accepted_fields.pop().unwrap();
    let claimed = std::mem::replace(&mut r.determinant_bound, x("1"));
    assert_eq!(
        verify_exact(2, &a, 1, &rhs, &r, l, &mut b()),
        Err(E::InsufficientModulus)
    );
    r.determinant_bound = claimed;
    r.accepted_fields.push(last);
    r.accepted_fields.push(fields[0]);
    assert_eq!(
        verify_exact(2, &a, 1, &rhs, &r, l, &mut b()),
        Err(E::DuplicatePrime(3))
    );
    r.accepted_fields.pop();
    // Valid certificates need not use the shortest prefix or first witness.
    r.accepted_fields.reverse();
    r.accepted_fields.push(PrimeField::new(13).unwrap());
    r.solution.nonsingular_field = PrimeField::new(13).unwrap();
    r.execution_work = usize::MAX;
    r.requested_bytes = usize::MAX;
    r.arithmetic_work = u64::MAX;
    r.arithmetic_requested_bytes = usize::MAX;
    r.verification_attempts = usize::MAX;
    r.rejected_replays = usize::MAX;
    let vr = verify_exact(2, &a, 1, &rhs, &r, l, &mut b()).unwrap();
    assert_eq!(vr.modulus_product, x("15015"));
    assert!(vr.determinant_negative);
    // One-short independent verifier limits with precharged caller budget.
    let el = Limits {
        max_work: vr.execution_work,
        max_bytes: vr.requested_bytes,
        ..Limits::default()
    };
    let exact = L { execution: el, ..l };
    let il = BigIntLimits {
        max_work: vr.arithmetic_work + 19,
        max_bytes: vr.arithmetic_requested_bytes + 31,
        ..BIG
    };
    let mut ib = BigIntBudget::new(il);
    ib.charge_work(19).unwrap();
    ib.charge_bytes(31).unwrap();
    assert_eq!(
        vr,
        verify_exact(2, &a, 1, &rhs, &r, exact, &mut ib).unwrap()
    );
    assert_eq!(ib.work_used(), il.max_work);
    assert_eq!(ib.bytes_used(), il.max_bytes);
    for ec in [
        Limits {
            max_work: el.max_work - 1,
            ..el
        },
        Limits {
            max_bytes: el.max_bytes - 1,
            ..el
        },
    ] {
        assert!(
            verify_exact(
                2,
                &a,
                1,
                &rhs,
                &r,
                L {
                    execution: ec,
                    ..exact
                },
                &mut b()
            )
            .is_err()
        );
    }
    for ic in [
        BigIntLimits {
            max_work: vr.arithmetic_work - 1,
            max_bytes: vr.arithmetic_requested_bytes,
            ..BIG
        },
        BigIntLimits {
            max_work: vr.arithmetic_work,
            max_bytes: vr.arithmetic_requested_bytes - 1,
            ..BIG
        },
    ] {
        assert!(verify_exact(2, &a, 1, &rhs, &r, exact, &mut BigIntBudget::new(ic)).is_err());
    }
}
