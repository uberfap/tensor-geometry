use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        Error, Limits, Resource,
        fraction_free::{
            FractionFreeError, FractionFreePivot, primitive_fraction_free_integer_elimination,
            replay_primitive_fraction_free_integer_elimination,
        },
    },
};

fn generous() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 500_000_000,
        max_bytes: 256 * 1024 * 1024,
    })
}

fn values(text: &str) -> Vec<BigInt> {
    let b = &mut generous();
    text.split_whitespace()
        .map(|s| BigInt::parse_decimal(s, b).unwrap())
        .collect()
}

#[test]
fn same_independent_minor_oracle_normalized_and_replayed() {
    let mut count = 0;
    for line in include_str!("fixtures/fraction_free_oracle.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        count += 1;
        let f: Vec<_> = line.split(" | ").collect();
        let shape: Vec<usize> = f[0]
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let (r, c) = (shape[0], shape[1]);
        let a = values(f[1]);
        let result = primitive_fraction_free_integer_elimination(
            r,
            c,
            &a,
            Limits::default(),
            &mut generous(),
        )
        .unwrap_or_else(|e| panic!("case {count}: {e:?}"));
        assert_eq!(result.outcome.rank, f[2].parse::<usize>().unwrap());
        assert_eq!(
            result.outcome.determinant,
            if f[3] == "-" {
                None
            } else {
                Some(values(f[3]).remove(0))
            }
        );
        let checked = replay_primitive_fraction_free_integer_elimination(
            r,
            c,
            &a,
            &result.pivots,
            Limits::default(),
            &mut generous(),
        )
        .unwrap();
        assert_eq!(checked.outcome, result.outcome);
        assert_eq!(checked.contents, result.contents);
        // Verify every factor's positivity, exact divisibility and primitive
        // remainder. This checks normalization as well as the final minors.
        let mut primitive = Vec::new();
        let b = &mut generous();
        for i in 0..r {
            assert!(!result.contents.rows[i].is_zero() && !result.contents.rows[i].is_negative());
            for j in 0..c {
                assert!(
                    !result.contents.columns[j].is_zero()
                        && !result.contents.columns[j].is_negative()
                );
                let (q, rem) = a[i * c + j]
                    .checked_div_rem(&result.contents.rows[i], b)
                    .unwrap();
                assert!(rem.is_zero());
                let (q, rem) = q.checked_div_rem(&result.contents.columns[j], b).unwrap();
                assert!(rem.is_zero());
                primitive.push(q);
            }
        }
        let one = BigInt::from_u64(1, b).unwrap();
        for i in 0..r {
            let g = primitive[i * c..(i + 1) * c]
                .iter()
                .fold(BigInt::zero(), |g, x| g.checked_gcd(x, b).unwrap());
            assert!(g.is_zero() || g == one);
            if g.is_zero() {
                assert_eq!(result.contents.rows[i], one);
            }
        }
        for j in 0..c {
            let g = (0..r).fold(BigInt::zero(), |g, i| {
                g.checked_gcd(&primitive[i * c + j], b).unwrap()
            });
            assert!(g.is_zero() || g == one);
            if g.is_zero() {
                assert_eq!(result.contents.columns[j], one);
            }
        }
    }
    assert_eq!(count, 1622);
}

#[test]
fn exact_separable_factors_and_signed_determinant() {
    let b = &mut generous();
    let primitive = values("3 1 1 1 -2 0 0 2 1");
    let rows = values("340282366920938463463374607431768211456 10 3");
    let columns = values("340282366920938463463374607431768211457 7 11");
    let mut a = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            a.push(
                primitive[i * 3 + j]
                    .checked_mul(&rows[i], b)
                    .unwrap()
                    .checked_mul(&columns[j], b)
                    .unwrap(),
            );
        }
    }
    let report =
        primitive_fraction_free_integer_elimination(3, 3, &a, Limits::default(), &mut generous())
            .unwrap();
    assert_eq!(report.contents.rows, rows);
    assert_eq!(report.contents.columns, columns);
    assert_eq!(report.outcome.rank, 3);
    // det of primitive = -5; scaling multiplies by all six factors.
    let expected = rows
        .iter()
        .chain(&columns)
        .fold(BigInt::from_i128(-5, b).unwrap(), |p, x| {
            p.checked_mul(x, b).unwrap()
        });
    assert_eq!(report.outcome.determinant, Some(expected));
    let checked = replay_primitive_fraction_free_integer_elimination(
        3,
        3,
        &a,
        &report.pivots,
        Limits::default(),
        &mut generous(),
    )
    .unwrap();
    assert_eq!(checked.outcome, report.outcome);
    assert_eq!(checked.contents, report.contents);
    let mut bad = report.pivots.clone();
    bad[0] = FractionFreePivot { row: 2, column: 0 };
    assert!(matches!(
        replay_primitive_fraction_free_integer_elimination(
            3,
            3,
            &a,
            &bad,
            Limits::default(),
            &mut generous()
        ),
        Err(FractionFreeError::InvalidPivot { .. })
    ));
    // A very large common factor must not be multiplied into a zero determinant.
    let singular = values("18446744073709551616 0 18446744073709551616 0");
    let tight = BigIntLimits {
        max_limbs: 3,
        ..BigIntLimits::default()
    };
    let result = primitive_fraction_free_integer_elimination(
        2,
        2,
        &singular,
        Limits::default(),
        &mut BigIntBudget::new(tight),
    )
    .unwrap();
    assert_eq!(result.outcome.determinant, Some(BigInt::zero()));
}

#[test]
fn cumulative_boundaries_for_both_normalized_paths() {
    let a = values("0 -6 15 10 20 30 7 28 35");
    let report =
        primitive_fraction_free_integer_elimination(3, 3, &a, Limits::default(), &mut generous())
            .unwrap();
    let checked = replay_primitive_fraction_free_integer_elimination(
        3,
        3,
        &a,
        &report.pivots,
        Limits::default(),
        &mut generous(),
    )
    .unwrap();
    for (verify, u) in [(false, report.usage), (true, checked.usage)] {
        let run = |l, b: &mut BigIntBudget| {
            if verify {
                replay_primitive_fraction_free_integer_elimination(3, 3, &a, &report.pivots, l, b)
                    .map(|r| r.usage)
            } else {
                primitive_fraction_free_integer_elimination(3, 3, &a, l, b).map(|r| r.usage)
            }
        };
        let l = Limits {
            max_order: 2,
            max_entries: 9,
            max_work: u.execution_work,
            max_bytes: u.requested_bytes,
        };
        let b = BigIntLimits {
            max_limbs: 128,
            max_work: u.arithmetic_work,
            max_bytes: u.arithmetic_requested_bytes,
        };
        assert_eq!(run(l, &mut BigIntBudget::new(b)).unwrap(), u);
        for (limit, resource) in [
            (
                Limits {
                    max_work: l.max_work - 1,
                    ..l
                },
                Resource::Work,
            ),
            (
                Limits {
                    max_bytes: l.max_bytes - 1,
                    ..l
                },
                Resource::Bytes,
            ),
        ] {
            assert_eq!(
                run(limit, &mut generous()),
                Err(FractionFreeError::Storage(Error::LimitExceeded(resource)))
            );
        }
        for (limit, error) in [
            (
                BigIntLimits {
                    max_work: b.max_work - 1,
                    ..b
                },
                BigIntError::WorkLimit,
            ),
            (
                BigIntLimits {
                    max_bytes: b.max_bytes - 1,
                    ..b
                },
                BigIntError::ByteLimit,
            ),
        ] {
            assert_eq!(
                run(l, &mut BigIntBudget::new(limit)),
                Err(FractionFreeError::Arithmetic(error))
            );
        }
        let mut shared = BigIntBudget::new(BigIntLimits {
            max_work: b.max_work + 10,
            max_bytes: b.max_bytes + 100,
            ..b
        });
        shared.charge_work(10).unwrap();
        shared.charge_bytes(100).unwrap();
        assert_eq!(run(l, &mut shared).unwrap(), u);
        assert_eq!(
            (shared.work_used(), shared.bytes_used()),
            (b.max_work + 10, b.max_bytes + 100)
        );
    }
}
