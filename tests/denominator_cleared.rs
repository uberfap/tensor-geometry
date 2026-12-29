use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        Error, Limits, Resource,
        denominator_cleared::{
            DenominatorClearedError, denominator_cleared_elimination,
            replay_denominator_cleared_elimination,
        },
        fraction_free::{FractionFreeError, FractionFreePivot},
    },
};

fn generous() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 500_000_000,
        max_bytes: 256 * 1024 * 1024,
    })
}

fn parse(text: &str, budget: &mut BigIntBudget) -> BigRational {
    let (n, d) = text.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, budget).unwrap()
}

fn values(text: &str) -> Vec<BigRational> {
    let budget = &mut generous();
    text.split_whitespace()
        .map(|token| parse(token, budget))
        .collect()
}

#[test]
fn independent_rational_minors_lcms_and_replay() {
    let mut count = 0;
    for line in include_str!("fixtures/denominator_cleared_oracle.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        count += 1;
        let f: Vec<_> = line.split(" | ").collect();
        let shape: Vec<usize> = f[0]
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let entries = values(f[1]);
        let result = denominator_cleared_elimination(
            shape[0],
            shape[1],
            &entries,
            Limits::default(),
            &mut generous(),
        )
        .unwrap_or_else(|e| panic!("case {count}: {e:?}"));
        assert_eq!(
            result.outcome.rank,
            f[2].parse::<usize>().unwrap(),
            "case {count}"
        );
        assert_eq!(
            result.outcome.determinant,
            if f[3] == "-" {
                None
            } else {
                Some(parse(f[3], &mut generous()))
            },
            "case {count}"
        );
        let expected_scales: Vec<_> = f[4]
            .split_whitespace()
            .map(|x| BigInt::parse_decimal(x, &mut generous()).unwrap())
            .collect();
        assert_eq!(result.row_scales, expected_scales, "case {count}");
        let checked = replay_denominator_cleared_elimination(
            shape[0],
            shape[1],
            &entries,
            &result.pivots,
            Limits::default(),
            &mut generous(),
        )
        .unwrap();
        assert_eq!(checked.outcome, result.outcome);
        assert_eq!(checked.row_scales, result.row_scales);
    }
    assert_eq!(count, 1606);
}

#[test]
fn alternate_and_mutated_pivots() {
    let entries = values("1/6 -2/15 3/7 5/11");
    let result =
        denominator_cleared_elimination(2, 2, &entries, Limits::default(), &mut generous())
            .unwrap();
    let replay = |tape: &[FractionFreePivot]| {
        replay_denominator_cleared_elimination(
            2,
            2,
            &entries,
            tape,
            Limits::default(),
            &mut generous(),
        )
    };
    let alternate = [
        FractionFreePivot { row: 1, column: 0 },
        FractionFreePivot { row: 1, column: 1 },
    ];
    assert_eq!(replay(&alternate).unwrap().outcome, result.outcome);
    for end in 0..result.pivots.len() {
        assert!(matches!(
            replay(&result.pivots[..end]),
            Err(DenominatorClearedError::Elimination(
                FractionFreeError::MissingPivot { .. }
            ))
        ));
    }
    let mut bad = result.pivots.clone();
    bad[0].column = 1;
    assert!(matches!(
        replay(&bad),
        Err(DenominatorClearedError::Elimination(
            FractionFreeError::InvalidPivot { .. }
        ))
    ));
    let mut extra = result.pivots;
    extra.push(FractionFreePivot { row: 0, column: 0 });
    assert!(matches!(
        replay(&extra),
        Err(DenominatorClearedError::Elimination(
            FractionFreeError::ExtraPivot { .. }
        ))
    ));
}

#[test]
fn exact_combined_budgets_and_shape() {
    let entries = values("0/1 1/3 -1/7 2/5 3/11 5/13 1/17 7/19 1/23");
    let result =
        denominator_cleared_elimination(3, 3, &entries, Limits::default(), &mut generous())
            .unwrap();
    let checked = replay_denominator_cleared_elimination(
        3,
        3,
        &entries,
        &result.pivots,
        Limits::default(),
        &mut generous(),
    )
    .unwrap();
    for (verify, u) in [(false, result.usage), (true, checked.usage)] {
        let run = |l, b: &mut BigIntBudget| {
            if verify {
                replay_denominator_cleared_elimination(3, 3, &entries, &result.pivots, l, b)
                    .map(|r| r.usage)
            } else {
                denominator_cleared_elimination(3, 3, &entries, l, b).map(|r| r.usage)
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
            let error = run(limit, &mut generous()).unwrap_err();
            assert!(
                error == DenominatorClearedError::Storage(Error::LimitExceeded(resource))
                    || error
                        == DenominatorClearedError::Elimination(FractionFreeError::Storage(
                            Error::LimitExceeded(resource)
                        ))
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
            let actual = run(l, &mut BigIntBudget::new(limit)).unwrap_err();
            assert!(
                actual == DenominatorClearedError::Arithmetic(error)
                    || actual
                        == DenominatorClearedError::Elimination(FractionFreeError::Arithmetic(
                            error
                        ))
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
    let run = |rows, cols, a: &[BigRational]| {
        denominator_cleared_elimination(rows, cols, a, Limits::default(), &mut generous())
    };
    assert_eq!(
        run(0, 3, &[]),
        Err(DenominatorClearedError::Storage(Error::ZeroExtent(0)))
    );
    assert_eq!(
        run(3, 0, &[]),
        Err(DenominatorClearedError::Storage(Error::ZeroExtent(1)))
    );
    assert_eq!(
        run(usize::MAX, 2, &[]),
        Err(DenominatorClearedError::Storage(Error::ShapeOverflow))
    );
    assert_eq!(
        run(3, 3, &entries[..8]),
        Err(DenominatorClearedError::Storage(
            Error::EntryCountMismatch {
                expected: 9,
                actual: 8
            }
        ))
    );
}

#[test]
fn singular_skips_large_total_denominator() {
    let entries = values("1/18446744073709551616 0/1 1/18446744073709551616 0/1");
    let b = BigIntLimits {
        max_limbs: 3,
        ..BigIntLimits::default()
    };
    let result = denominator_cleared_elimination(
        2,
        2,
        &entries,
        Limits::default(),
        &mut BigIntBudget::new(b),
    )
    .unwrap();
    assert_eq!(result.outcome.rank, 1);
    assert!(result.outcome.determinant.unwrap().is_zero());
}
