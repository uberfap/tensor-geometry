use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularRankDiscovery as D, ModularRectangularSolveLimits as L,
        ModularRectangularSystem as S, materialize_modular_rectangular_solution as materialize,
        solve_modular_rectangular_integer_system as solve,
        verify_modular_rectangular_solution as verify,
    },
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 256,
        max_work: 100_000_000,
        max_bytes: 64 << 20,
    })
}
fn x(v: i128) -> BigInt {
    BigInt::from_i128(v, &mut b()).unwrap()
}
fn det(a: &[i128], n: usize) -> i128 {
    if n == 0 {
        return 1;
    }
    (0..n)
        .map(|j| {
            let rhs = (1..n)
                .flat_map(|i| (0..n).filter(move |&k| k != j).map(move |k| a[i * n + k]))
                .collect::<Vec<_>>();
            (if j % 2 == 0 { 1 } else { -1 }) * a[j] * det(&rhs, n - 1)
        })
        .sum()
}
fn rank(a: &[i128], m: usize, n: usize) -> usize {
    for r in (1..=m.min(n)).rev() {
        for rows in 1usize..(1 << m) {
            if rows.count_ones() as usize != r {
                continue;
            }
            for cols in 1usize..(1 << n) {
                if cols.count_ones() as usize != r {
                    continue;
                }
                let sub = (0..m)
                    .filter(|i| rows >> i & 1 == 1)
                    .flat_map(|i| {
                        (0..n)
                            .filter(move |j| cols >> j & 1 == 1)
                            .map(move |j| a[i * n + j])
                    })
                    .collect::<Vec<_>>();
                if det(&sub, r) != 0 {
                    return r;
                }
            }
        }
    }
    0
}
#[test]
fn exhaustive_small_integer_rectangles_against_minor_oracle() {
    let p = [2, 3, 101, 103].map(|x| PrimeField::new(x).unwrap());
    let mut q = p;
    q.reverse();
    let mut cases = 0;
    let mut labels = 0;
    let mut coords = 0;
    for (m, n, base) in [(2usize, 3usize, 3usize), (3, 2, 3), (1, 5, 3), (3, 3, 2)] {
        for mut code in 0..base.pow((m * n) as u32) {
            let a = (0..m * n)
                .map(|_| {
                    let x = code % base;
                    code /= base;
                    x as i128 - 1
                })
                .collect::<Vec<_>>();
            let r = rank(&a, m, n);
            let k = 3;
            // One RHS known consistent (linear combination), one arbitrary alternating, one zero.
            let rhs = (0..m)
                .flat_map(|i| {
                    [
                        (0..n).map(|j| a[i * n + j] * (j as i128 % 3 - 1)).sum(),
                        if i % 2 == 0 { 1 } else { -2 },
                        0,
                    ]
                })
                .collect::<Vec<_>>();
            let consistency = (0..k)
                .map(|j| {
                    let aug = (0..m)
                        .flat_map(|i| {
                            a[i * n..(i + 1) * n]
                                .iter()
                                .copied()
                                .chain([rhs[i * k + j]])
                        })
                        .collect::<Vec<_>>();
                    rank(&aug, m, n + 1) == r
                })
                .collect::<Vec<_>>();
            let aa = a.iter().copied().map(x).collect::<Vec<_>>();
            let bb = rhs.iter().copied().map(x).collect::<Vec<_>>();
            let s = S {
                rows: m,
                columns: n,
                coefficient: &aa,
                rhs_columns: k,
                rhs: &bb,
            };
            for f in [&p, &q] {
                for discovery in [D::LargestObserved, D::ProofDriven] {
                    let result = solve(
                        s,
                        f,
                        L {
                            discovery,
                            ..L::default()
                        },
                        &mut b(),
                    )
                    .unwrap();
                    assert_eq!(result.solution.rank(), r);
                    verify(s, &result.solution, Limits::default(), &mut b()).unwrap();
                    let w = materialize(s, &result.solution, Limits::default(), &mut b()).unwrap();
                    assert_eq!(w.kernel_columns, n - r);
                    assert_eq!(w.kernel_numerators.len(), n * (n - r));
                    let d = w.denominator.try_to_i128().unwrap();
                    for h in 0..n - r {
                        for i in 0..m {
                            let s = (0..n)
                                .map(|j| {
                                    a[i * n + j]
                                        * w.kernel_numerators[j * (n - r) + h]
                                            .try_to_i128()
                                            .unwrap()
                                })
                                .sum::<i128>();
                            assert_eq!(s, 0);
                            coords += 1;
                        }
                    }
                    for j in 0..k {
                        assert_eq!(w.particular_numerators[j].is_some(), consistency[j]);
                        labels += 1;
                        if let Some(num) = &w.particular_numerators[j] {
                            for i in 0..m {
                                let s = (0..n)
                                    .map(|l| a[i * n + l] * num[l].try_to_i128().unwrap())
                                    .sum::<i128>();
                                assert_eq!(s, d * rhs[i * k + j]);
                                coords += 1;
                            }
                        }
                    }
                    cases += 1;
                }
            }
        }
    }
    println!(
        "{cases} exact rank solves; {labels} independent consistency decisions; {coords} independently multiplied kernel/particular identities"
    );
}
