use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        Error, Limits, Resource,
        fraction_free::{
            FractionFreeError, FractionFreePivot, fraction_free_integer_elimination,
            replay_fraction_free_integer_elimination,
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
    let budget = &mut generous();
    text.split_whitespace()
        .map(|s| BigInt::parse_decimal(s, budget).unwrap())
        .collect()
}

#[test]
fn independent_minor_and_determinant_oracle() {
    let mut count = 0;
    for line in include_str!("fixtures/fraction_free_oracle.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        count += 1;
        let parts: Vec<_> = line.split(" | ").collect();
        let shape: Vec<usize> = parts[0]
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let (rows, columns) = (shape[0], shape[1]);
        let a = values(parts[1]);
        let rank: usize = parts[2].parse().unwrap();
        let determinant = if parts[3] == "-" {
            None
        } else {
            Some(BigInt::parse_decimal(parts[3], &mut generous()).unwrap())
        };
        let report = fraction_free_integer_elimination(
            rows,
            columns,
            &a,
            Limits::default(),
            &mut generous(),
        )
        .unwrap_or_else(|e| panic!("case {count}: {e:?}"));
        assert_eq!(report.outcome.rank, rank, "case {count}");
        assert_eq!(report.outcome.determinant, determinant, "case {count}");
        assert_eq!(
            replay_fraction_free_integer_elimination(
                rows,
                columns,
                &a,
                &report.pivots,
                Limits::default(),
                &mut generous(),
            )
            .unwrap()
            .outcome,
            report.outcome,
            "case {count}"
        );
    }
    assert_eq!(count, 1622);
}

#[test]
fn alternate_pivots_and_mutated_tapes() {
    let a = values("0 2 3 0 4 5 0 1 4");
    let solve =
        fraction_free_integer_elimination(3, 3, &a, Limits::default(), &mut generous()).unwrap();
    assert_eq!(solve.outcome.rank, 2);
    assert_eq!(solve.outcome.determinant, Some(BigInt::zero()));
    let replay = |tape: &[FractionFreePivot]| {
        replay_fraction_free_integer_elimination(3, 3, &a, tape, Limits::default(), &mut generous())
    };
    let other = [
        FractionFreePivot { row: 2, column: 1 },
        FractionFreePivot { row: 1, column: 2 },
    ];
    assert_eq!(replay(&other).unwrap().outcome, solve.outcome);
    for end in 0..solve.pivots.len() {
        assert!(matches!(
            replay(&solve.pivots[..end]),
            Err(FractionFreeError::MissingPivot { .. })
        ));
    }
    let mut extra = solve.pivots.clone();
    extra.push(FractionFreePivot { row: 2, column: 2 });
    assert!(matches!(
        replay(&extra),
        Err(FractionFreeError::ExtraPivot { .. })
    ));
    for bad in [
        FractionFreePivot { row: 0, column: 0 },
        FractionFreePivot { row: 3, column: 1 },
        FractionFreePivot {
            row: usize::MAX,
            column: 1,
        },
    ] {
        let mut tape = solve.pivots.clone();
        tape[0] = bad;
        assert!(matches!(
            replay(&tape),
            Err(FractionFreeError::InvalidPivot { .. })
        ));
    }
    let mut tape = solve.pivots.clone();
    tape[1].row = 0;
    assert!(matches!(
        replay(&tape),
        Err(FractionFreeError::InvalidPivot { .. })
    ));
    let swap = values("2 3 5 7");
    let report =
        fraction_free_integer_elimination(2, 2, &swap, Limits::default(), &mut generous()).unwrap();
    let alternate = [
        FractionFreePivot { row: 1, column: 0 },
        FractionFreePivot { row: 1, column: 1 },
    ];
    assert_eq!(
        replay_fraction_free_integer_elimination(
            2,
            2,
            &swap,
            &alternate,
            Limits::default(),
            &mut generous()
        )
        .unwrap()
        .outcome,
        report.outcome
    );
    assert_eq!(report.outcome.determinant.unwrap().try_to_i128(), Some(-1));
}

#[test]
fn checked_storage_and_arithmetic_limits() {
    let a = values("0 2 3 4 340282366920938463463374607431768211456 6 7 8 9");
    let report =
        fraction_free_integer_elimination(3, 3, &a, Limits::default(), &mut generous()).unwrap();
    let replay = replay_fraction_free_integer_elimination(
        3,
        3,
        &a,
        &report.pivots,
        Limits::default(),
        &mut generous(),
    )
    .unwrap();
    for (verify, usage) in [(false, report.usage), (true, replay.usage)] {
        let run = |limits, budget: &mut BigIntBudget| {
            if verify {
                replay_fraction_free_integer_elimination(3, 3, &a, &report.pivots, limits, budget)
                    .map(|r| r.usage)
            } else {
                fraction_free_integer_elimination(3, 3, &a, limits, budget).map(|r| r.usage)
            }
        };
        let l = Limits {
            max_order: 2,
            max_entries: 9,
            max_bytes: usage.requested_bytes,
            max_work: usage.execution_work,
        };
        let b = BigIntLimits {
            max_limbs: 128,
            max_bytes: usage.arithmetic_requested_bytes,
            max_work: usage.arithmetic_work,
        };
        assert_eq!(run(l, &mut BigIntBudget::new(b)).unwrap(), usage);
        for (limit, resource) in [
            (Limits { max_order: 1, ..l }, Resource::Order),
            (
                Limits {
                    max_entries: 8,
                    ..l
                },
                Resource::Entries,
            ),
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
            (BigIntLimits { max_limbs: 1, ..b }, BigIntError::LimbLimit),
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
        assert_eq!(run(l, &mut shared).unwrap(), usage);
        assert_eq!(
            (shared.work_used(), shared.bytes_used()),
            (b.max_work + 10, b.max_bytes + 100)
        );
    }
    let run = |rows, columns, entries: &[BigInt]| {
        fraction_free_integer_elimination(
            rows,
            columns,
            entries,
            Limits::default(),
            &mut generous(),
        )
    };
    assert_eq!(
        run(0, 3, &[]),
        Err(FractionFreeError::Storage(Error::ZeroExtent(0)))
    );
    assert_eq!(
        run(3, 0, &[]),
        Err(FractionFreeError::Storage(Error::ZeroExtent(1)))
    );
    assert_eq!(
        run(usize::MAX, 2, &[]),
        Err(FractionFreeError::Storage(Error::ShapeOverflow))
    );
    assert_eq!(
        run(3, 3, &a[..8]),
        Err(FractionFreeError::Storage(Error::EntryCountMismatch {
            expected: 9,
            actual: 8
        }))
    );
}
