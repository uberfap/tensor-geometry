use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularRankDiscovery as D, ModularRationalRectangularSystem as S,
        ModularRectangularSolveLimits as L,
        materialize_modular_rational_rectangular_solution as materialize,
        solve_modular_rational_rectangular_system as solve,
        verify_modular_rational_rectangular_solution as verify,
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
fn rat(v: &str) -> BigRational {
    let (n, d) = v.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, &mut b()).unwrap()
}
fn vals(v: &str) -> Vec<BigRational> {
    if v.is_empty() {
        vec![]
    } else {
        v.split(',').map(rat).collect()
    }
}
fn prime_set() -> Vec<PrimeField> {
    [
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
    .filter_map(|x| PrimeField::new(x).ok())
    .collect()
}
struct F {
    m: usize,
    n: usize,
    k: usize,
    a: Vec<BigRational>,
    rhs: Vec<BigRational>,
    scales: Vec<BigRational>,
    rank: usize,
    con: Vec<bool>,
}
impl F {
    fn read(line: &str) -> Self {
        let f = line.split('|').collect::<Vec<_>>();
        Self {
            m: f[0].parse().unwrap(),
            n: f[1].parse().unwrap(),
            k: f[2].parse().unwrap(),
            a: vals(f[3]),
            rhs: vals(f[4]),
            scales: vals(f[5]),
            rank: f[8].parse().unwrap(),
            con: if f[9].is_empty() {
                vec![]
            } else {
                f[9].split(',').map(|s| s == "1").collect()
            },
        }
    }
    fn sys(&self) -> S<'_> {
        S {
            rows: self.m,
            columns: self.n,
            coefficient: &self.a,
            rhs_columns: self.k,
            rhs: &self.rhs,
        }
    }
}
#[test]
fn exact_rational_rectangular_certificate_original_equations() {
    let p = prime_set();
    let mut q = p.clone();
    q.reverse();
    let (mut runs, mut labels, mut identities, mut failed_rows) = (0, 0, 0, 0);
    for line in include_str!("fixtures/qa30_rational_rect.txt").lines() {
        let f = F::read(line);
        let (m, n, k, rank) = (f.m, f.n, f.k, f.rank);
        for primes in [&p, &q] {
            let primes = if rank == 0 {
                &[][..]
            } else {
                primes.as_slice()
            };
            for discovery in [D::LargestObserved, D::ProofDriven] {
                let result = solve(
                    f.sys(),
                    primes,
                    L {
                        discovery,
                        ..L::default()
                    },
                    &mut b(),
                )
                .unwrap();
                assert_eq!(result.integer.solution.rank(), rank);
                assert_eq!(result.row_scales, f.scales);
                verify(f.sys(), &result, Limits::default(), &mut b()).unwrap();
                let mat = materialize(f.sys(), &result, Limits::default(), &mut b()).unwrap();
                let cert = mat.affine;
                let nf = n - rank;
                let mut ib = b();
                for j in 0..nf {
                    for i in 0..m {
                        let mut sum = BigRational::zero(&mut ib).unwrap();
                        for z in 0..n {
                            let num = BigRational::from_ratio(
                                &cert.kernel_numerators[z * nf + j],
                                &cert.denominator,
                                &mut ib,
                            )
                            .unwrap();
                            sum = sum
                                .checked_add(
                                    &f.a[i * n + z].checked_mul(&num, &mut ib).unwrap(),
                                    &mut ib,
                                )
                                .unwrap();
                        }
                        assert!(sum.is_zero());
                        identities += 1;
                    }
                }
                for j in 0..k {
                    assert_eq!(cert.particular_numerators[j].is_some(), f.con[j]);
                    labels += 1;
                    if let Some(num) = &cert.particular_numerators[j] {
                        for i in 0..m {
                            let mut sum = BigRational::zero(&mut ib).unwrap();
                            for z in 0..n {
                                let value =
                                    BigRational::from_ratio(&num[z], &cert.denominator, &mut ib)
                                        .unwrap();
                                sum = sum
                                    .checked_add(
                                        &f.a[i * n + z].checked_mul(&value, &mut ib).unwrap(),
                                        &mut ib,
                                    )
                                    .unwrap();
                            }
                            assert_eq!(sum, f.rhs[i * k + j]);
                            identities += 1;
                        }
                    }
                    // Independently find first failure of pivot-coordinate candidate using
                    // original unscaled rational A and B, even for inconsistent RHS.
                    let w = &result.integer.solution;
                    let width = nf + k;
                    let mut fail = None;
                    for i in 0..m {
                        let mut sum = BigRational::zero(&mut ib).unwrap();
                        for (p, &z) in w.pivot_columns.iter().enumerate() {
                            let value = BigRational::from_ratio(
                                &w.numerators[p * width + nf + j],
                                &w.denominator,
                                &mut ib,
                            )
                            .unwrap();
                            sum = sum
                                .checked_add(
                                    &f.a[i * n + z].checked_mul(&value, &mut ib).unwrap(),
                                    &mut ib,
                                )
                                .unwrap();
                        }
                        if sum != f.rhs[i * k + j] && fail.is_none() {
                            fail = Some(i);
                        }
                    }
                    assert_eq!(w.inconsistent_rows[j], fail);
                    failed_rows += 1;
                }
                runs += 1;
            }
        }
    }
    println!(
        "{runs} rational CRT rank/affine solves, {labels} independent consistency decisions, {identities} original rational identities, {failed_rows} independently computed first-failure rows"
    );
}

#[test]
fn rational_rectangular_replay_rederives_augmented_row_scales_and_coordinates() {
    let fields = prime_set();
    let (mut rejected, mut accepted) = (0, 0);
    for line in include_str!("fixtures/qa30_rational_rect.txt").lines() {
        let f = F::read(line);
        let l = L::default();
        let p = if f.rank == 0 {
            &[][..]
        } else {
            fields.as_slice()
        };
        let mut r = solve(f.sys(), p, l, &mut b()).unwrap();
        let valid =
            |r: &tensor_geometry::modular_reconstruction::ModularRationalRectangularSolve| {
                verify(f.sys(), r, Limits::default(), &mut b()).is_ok()
            };
        let expand =
            |r: &tensor_geometry::modular_reconstruction::ModularRationalRectangularSolve| {
                materialize(f.sys(), r, Limits::default(), &mut b()).is_ok()
            };
        assert!(valid(&r));
        accepted += 1;
        for i in 0..r.row_scales.len() {
            let bad = r.row_scales[i].checked_add(&rat("1/1"), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.row_scales[i], bad);
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.row_scales[i] = old;
            rejected += 2;
        }
        let last = r.row_scales.pop().unwrap();
        assert!(!valid(&r));
        assert!(!expand(&r));
        r.row_scales.push(last);
        rejected += 2;
        if r.row_scales.len() > 1 && r.row_scales[0] != r.row_scales[1] {
            r.row_scales.swap(0, 1);
            assert!(!valid(&r));
            r.row_scales.swap(0, 1);
            rejected += 1;
        }
        // An independently valid common denominator/numerator scaling is allowed:
        // it does not claim det(A), only the exact affine solution space.
        let d = r
            .integer
            .solution
            .denominator
            .checked_mul_u64(2, &mut b())
            .unwrap();
        let q = r
            .integer
            .solution
            .numerators
            .iter()
            .map(|x| x.checked_mul_u64(2, &mut b()).unwrap())
            .collect();
        let oldd = std::mem::replace(&mut r.integer.solution.denominator, d);
        let oldq = std::mem::replace(&mut r.integer.solution.numerators, q);
        assert!(valid(&r));
        assert!(expand(&r));
        accepted += 2;
        r.integer.solution.denominator = oldd;
        r.integer.solution.numerators = oldq;
        for j in 0..r.integer.solution.inconsistent_rows.len() {
            let old = r.integer.solution.inconsistent_rows[j];
            r.integer.solution.inconsistent_rows[j] = if old.is_some() {
                None
            } else {
                Some(usize::MAX)
            };
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.integer.solution.inconsistent_rows[j] = old;
            rejected += 2;
        }
        if r.integer.solution.rank() > 0 {
            let old = r.integer.solution.nonsingular_field.take();
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.integer.solution.nonsingular_field = old;
            rejected += 2;
            let old = std::mem::replace(&mut r.integer.solution.pivot_rows[0], usize::MAX);
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.integer.solution.pivot_rows[0] = old;
            rejected += 2;
            let old = std::mem::replace(&mut r.integer.solution.pivot_columns[0], usize::MAX);
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.integer.solution.pivot_columns[0] = old;
            rejected += 2;
        }
        if !r.integer.solution.numerators.is_empty() {
            let bad = r.integer.solution.numerators[0]
                .checked_add(
                    &tensor_geometry::bigint::BigInt::from_u64(1, &mut b()).unwrap(),
                    &mut b(),
                )
                .unwrap();
            let old = std::mem::replace(&mut r.integer.solution.numerators[0], bad);
            assert!(!valid(&r));
            assert!(!expand(&r));
            r.integer.solution.numerators[0] = old;
            rejected += 2;
        }
        r.execution_work = usize::MAX;
        r.requested_bytes = usize::MAX;
        r.arithmetic_work = u64::MAX;
        r.arithmetic_requested_bytes = usize::MAX;
        assert!(valid(&r));
        assert!(expand(&r));
        accepted += 2;
    }
    println!(
        "{rejected} falsified row scales/compact coordinate proofs rejected by verification or materialization; {accepted} valid original, common-denominator-rescaled and diagnostic mutations accepted"
    );
}

#[test]
fn rational_rectangular_clearing_replay_and_materialization_share_exact_caps() {
    let fields = prime_set();
    let (mut full, mut rejected, mut zero) = (0, 0, 0);
    for line in include_str!("fixtures/qa30_rational_rect.txt").lines() {
        let f = F::read(line);
        let l = L::default();
        let p = if f.rank == 0 {
            &[][..]
        } else {
            fields.as_slice()
        };
        let r = solve(f.sys(), p, l, &mut b()).unwrap();
        let el = Limits {
            max_work: r.execution_work,
            max_bytes: r.requested_bytes,
            ..l.execution
        };
        let exact = L { execution: el, ..l };
        let il = BigIntLimits {
            max_work: r.arithmetic_work + 19,
            max_bytes: r.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        assert_eq!(r, solve(f.sys(), p, exact, &mut ib).unwrap());
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for execution in [
            Limits {
                max_work: el.max_work - 1,
                ..el
            },
            Limits {
                max_bytes: el.max_bytes - 1,
                ..el
            },
        ] {
            assert!(solve(f.sys(), p, L { execution, ..l }, &mut b()).is_err());
            rejected += 1;
        }
        for il in [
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
            let mut ib = BigIntBudget::new(il);
            assert!(solve(f.sys(), p, exact, &mut ib).is_err());
            assert!(ib.work_used() <= il.max_work && ib.bytes_used() <= il.max_bytes);
            rejected += 1;
        }
        let vr = verify(f.sys(), &r, Limits::default(), &mut b()).unwrap();
        let el = Limits {
            max_work: vr.execution_work,
            max_bytes: vr.requested_bytes,
            ..Limits::default()
        };
        let il = BigIntLimits {
            max_work: vr.arithmetic_work + 19,
            max_bytes: vr.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        assert_eq!(vr, verify(f.sys(), &r, el, &mut ib).unwrap());
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for low in [
            Limits {
                max_work: el.max_work - 1,
                ..el
            },
            Limits {
                max_bytes: el.max_bytes - 1,
                ..el
            },
        ] {
            assert!(verify(f.sys(), &r, low, &mut b()).is_err());
            rejected += 1;
        }
        for il in [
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
            assert!(verify(f.sys(), &r, el, &mut BigIntBudget::new(il)).is_err());
            rejected += 1;
        }
        let out = materialize(f.sys(), &r, Limits::default(), &mut b()).unwrap();
        let el = Limits {
            max_work: out.execution_work,
            max_bytes: out.requested_bytes,
            ..Limits::default()
        };
        let il = BigIntLimits {
            max_work: out.arithmetic_work + 19,
            max_bytes: out.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        assert_eq!(out, materialize(f.sys(), &r, el, &mut ib).unwrap());
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for low in [
            Limits {
                max_work: el.max_work - 1,
                ..el
            },
            Limits {
                max_bytes: el.max_bytes - 1,
                ..el
            },
        ] {
            assert!(materialize(f.sys(), &r, low, &mut b()).is_err());
            rejected += 1;
        }
        if out.arithmetic_work > 0 {
            assert!(
                materialize(
                    f.sys(),
                    &r,
                    el,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_work: out.arithmetic_work - 1,
                        max_bytes: out.arithmetic_requested_bytes,
                        ..BIG
                    })
                )
                .is_err()
            );
            rejected += 1;
        } else {
            zero += 1;
        }
        if out.arithmetic_requested_bytes > 0 {
            assert!(
                materialize(
                    f.sys(),
                    &r,
                    el,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_work: out.arithmetic_work,
                        max_bytes: out.arithmetic_requested_bytes - 1,
                        ..BIG
                    })
                )
                .is_err()
            );
            rejected += 1;
        } else {
            zero += 1;
        }
    }
    println!(
        "{full} exact cumulative rational affine constructor/verifier/materializer replays with caller precharge; {rejected} one-short refusals, {zero} zero counters"
    );
}

#[test]
fn rational_rectangular_joint_row_clearing_one_limb_rank_zero_and_large_kernel() {
    use tensor_geometry::{
        bigint::BigInt,
        explicit::{Error, Resource},
        modular_reconstruction::{
            ModularRationalRectangularError as E, ModularRectangularSolveError as I,
        },
    };
    let tiny = BigIntLimits {
        max_limbs: 1,
        ..BIG
    };
    let l = L::default();
    let p = [PrimeField::new(127).unwrap()];
    // A row content2^31 and augmented denominator LCM105. Clearing before
    // dividing the content would exceed one limb, but primitive row35,21|15.
    let a = vals("2147483648/3,2147483648/5");
    let rhs = vals("2147483648/7");
    let s = S {
        rows: 1,
        columns: 2,
        coefficient: &a,
        rhs_columns: 1,
        rhs: &rhs,
    };
    let r = solve(s, &p, l, &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(r.row_scales, [rat("2147483648/105")]);
    assert_eq!(r.integer.solution.rank(), 1);
    verify(s, &r, Limits::default(), &mut BigIntBudget::new(tiny)).unwrap();
    let w = materialize(s, &r, Limits::default(), &mut BigIntBudget::new(tiny))
        .unwrap()
        .affine;
    assert_eq!(
        BigRational::from_ratio(
            &w.particular_numerators[0].as_ref().unwrap()[0],
            &w.denominator,
            &mut b()
        )
        .unwrap(),
        rat("3/7")
    );
    // RHS-only denominator must participate even for otherwise-integer A.
    let a = vals("2/1");
    let rhs = vals("1/3");
    let s = S {
        rows: 1,
        columns: 1,
        coefficient: &a,
        rhs_columns: 1,
        rhs: &rhs,
    };
    let r = solve(s, &p, l, &mut b()).unwrap();
    assert_eq!(r.row_scales, [rat("1/3")]);
    let w = materialize(s, &r, Limits::default(), &mut b())
        .unwrap()
        .affine;
    assert_eq!(
        BigRational::from_ratio(
            &w.particular_numerators[0].as_ref().unwrap()[0],
            &w.denominator,
            &mut b()
        )
        .unwrap(),
        rat("1/6")
    );
    // Rank zero with nonzero RHS uses no primes; first failed labels remain
    // in the original equation order and augmented row scales are canonical.
    let a = vals("0/1,0/1,0/1,0/1");
    let rhs = vals("0/1,1/3,1/2,0/1");
    let s = S {
        rows: 2,
        columns: 2,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &rhs,
    };
    let r = solve(s, &[], l, &mut b()).unwrap();
    assert_eq!(r.integer.solution.rank(), 0);
    assert_eq!(r.integer.solution.inconsistent_rows, [Some(1), Some(0)]);
    assert_eq!(r.row_scales, [rat("1/3"), rat("1/2")]);
    verify(s, &r, Limits::default(), &mut b()).unwrap();
    assert_eq!(
        solve(s, &[p[0], p[0]], l, &mut b()),
        Err(E::Integer(I::DuplicatePrime(127)))
    );
    let bad = vals("0/1,0/1,0/1,1/18446744073709551615");
    let s_bad = S { rhs: &bad, ..s };
    assert!(solve(s_bad, &[], l, &mut BigIntBudget::new(tiny)).is_err());
    let bad = S {
        rows: usize::MAX,
        columns: 3,
        coefficient: &a,
        rhs_columns: 0,
        rhs: &[],
    };
    assert!(solve(bad, &[], l, &mut b()).is_err());
    // Compact rank-zero rational witness still does not waive the output
    // admission cap for a 2048 × 2048 explicit dense nullspace.
    let n = 2048usize;
    let zs = (0..n)
        .map(|_| BigRational::zero(&mut b()).unwrap())
        .collect::<Vec<_>>();
    let empty = [];
    let s = S {
        rows: 1,
        columns: n,
        coefficient: &zs,
        rhs_columns: 0,
        rhs: &empty,
    };
    let cap = Limits {
        max_entries: n,
        ..Limits::default()
    };
    let r = solve(
        s,
        &[],
        L {
            execution: cap,
            ..l
        },
        &mut b(),
    )
    .unwrap();
    assert_eq!(r.integer.solution.rank(), 0);
    assert!(r.integer.solution.numerators.is_empty());
    verify(s, &r, cap, &mut b()).unwrap();
    assert!(matches!(
        materialize(s, &r, cap, &mut b()),
        Err(E::Integer(I::Storage(Error::LimitExceeded(
            Resource::Entries
        ))))
    ));
    let _ = BigInt::zero();
}
