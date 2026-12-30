//! Certify all rational solutions (and inconsistency) of a rectangular integer system.
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{Limits, PrimeField};
use tensor_geometry::modular_reconstruction::{
    ModularRankDiscovery, ModularRectangularSolveLimits, ModularRectangularSystem,
    materialize_modular_rectangular_solution, solve_modular_rectangular_integer_system,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_work: 150_000_000,
        max_bytes: 128 * 1024 * 1024,
        ..BigIntLimits::default()
    })
}

fn fields() -> Vec<PrimeField> {
    let mut fields: Vec<_> = [2, 3, 5, 7, 17, 97, 101, 103]
        .into_iter()
        .map(|p| PrimeField::new(p).unwrap())
        .collect();
    let mut p = u64::MAX;
    while fields.len() < 24 {
        if let Ok(field) = PrimeField::new(p) {
            fields.push(field);
        }
        p -= 2;
    }
    fields
}

fn ints(text: &str, budget: &mut BigIntBudget) -> Vec<BigInt> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split(',')
        .map(|x| BigInt::parse_decimal(x, budget).unwrap())
        .collect()
}

fn decimal(values: &[BigInt], budget: &mut BigIntBudget) -> String {
    values
        .iter()
        .map(|x| x.to_decimal(budget).unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

fn indices(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn run_oracle(discovery: ModularRankDiscovery) {
    let fields = fields();
    for (case, line) in include_str!("../tests/fixtures/modular_rectangular_solve.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .enumerate()
    {
        let v: Vec<_> = line.split('|').collect();
        let mut budget = budget();
        let a = ints(v[3], &mut budget);
        let b = ints(v[4], &mut budget);
        let input = ModularRectangularSystem {
            rows: v[0].parse().unwrap(),
            columns: v[1].parse().unwrap(),
            coefficient: &a,
            rhs_columns: v[2].parse().unwrap(),
            rhs: &b,
        };
        let result = solve_modular_rectangular_integer_system(
            input,
            &fields,
            ModularRectangularSolveLimits {
                discovery,
                ..ModularRectangularSolveLimits::default()
            },
            &mut budget,
        )
        .unwrap();
        let w = &result.solution;
        let expanded =
            materialize_modular_rectangular_solution(input, w, Limits::default(), &mut budget)
                .unwrap();
        assert_eq!(expanded.denominator, w.denominator);
        println!(
            "{case}|{}|{}|{}|{}|{}|{}|{}|{}",
            indices(&w.pivot_rows),
            indices(&w.pivot_columns),
            w.denominator.to_decimal(&mut budget).unwrap(),
            decimal(&w.numerators, &mut budget),
            w.inconsistent_rows
                .iter()
                .map(|x| x.map_or_else(|| "-".into(), |i| i.to_string()))
                .collect::<Vec<_>>()
                .join(","),
            decimal(&expanded.kernel_numerators, &mut budget),
            expanded
                .particular_numerators
                .iter()
                .map(|x| x
                    .as_ref()
                    .map_or_else(|| "-".into(), |v| decimal(v, &mut budget)))
                .collect::<Vec<_>>()
                .join(";"),
            w.nonsingular_field.map_or(0, |f| f.modulus()),
        );
    }
}

fn compare_discovery() {
    // All entries are constructed by multiplying known small integer
    // factors; the leading 5x5 minor is the identity for every field.
    let (m, n, r, k) = (100, 96, 5, 4);
    let pivot_factor = |i: usize, p: usize| {
        if i < r {
            i128::from(i == p)
        } else {
            ((i * 13 + p * 19 + i * p) % 17) as i128 - 8
        }
    };
    let column_factor = |p: usize, j: usize| {
        if j < r {
            i128::from(j == p)
        } else {
            ((p * 11 + j * 7 + p * j) % 19) as i128 - 9
        }
    };
    let mut budget = budget();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..m {
        for j in 0..n {
            a.push(
                BigInt::from_i128(
                    (0..r)
                        .map(|p| pivot_factor(i, p) * column_factor(p, j))
                        .sum(),
                    &mut budget,
                )
                .unwrap(),
            );
        }
        for j in 0..k {
            let perturb = i128::from(i == m - 1 && j == k - 1);
            b.push(
                BigInt::from_i128(
                    (0..r)
                        .map(|p| pivot_factor(i, p) * (p + j + 1) as i128)
                        .sum::<i128>()
                        + perturb,
                    &mut budget,
                )
                .unwrap(),
            );
        }
    }
    let input = ModularRectangularSystem {
        rows: m,
        columns: n,
        coefficient: &a,
        rhs_columns: k,
        rhs: &b,
    };
    let primes = fields();
    let mut evidence = Vec::new();
    for strategy in [
        ModularRankDiscovery::LargestObserved,
        ModularRankDiscovery::ProofDriven,
    ] {
        let start = std::time::Instant::now();
        let solved = solve_modular_rectangular_integer_system(
            input,
            &primes,
            ModularRectangularSolveLimits {
                discovery: strategy,
                ..ModularRectangularSolveLimits::default()
            },
            &mut tensor_geometry::bigint::BigIntBudget::new(BigIntLimits {
                max_work: 150_000_000,
                max_bytes: 128 * 1024 * 1024,
                ..BigIntLimits::default()
            }),
        )
        .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(solved.solution.rank(), r);
        assert_eq!(
            solved.solution.inconsistent_rows,
            [None, None, None, Some(m - 1)]
        );
        println!(
            "{strategy:?}: {} fields, {} attempts, {} execution units, {} requested bytes, {} bigint work, {:?}",
            solved.discovery_fields_examined,
            solved.certification_attempts,
            solved.execution_work,
            solved.requested_bytes,
            solved.arithmetic_work,
            elapsed
        );
        evidence.push(solved);
    }
    assert_eq!(evidence[0].solution, evidence[1].solution);
    assert_eq!(evidence[1].discovery_fields_examined, 1);
    assert!(evidence[1].execution_work < evidence[0].execution_work);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref() {
        Some("--oracle") => {
            run_oracle(ModularRankDiscovery::LargestObserved);
            return Ok(());
        }
        Some("--oracle-proof-driven") => {
            run_oracle(ModularRankDiscovery::ProofDriven);
            return Ok(());
        }
        Some("--compare-discovery") => {
            compare_discovery();
            return Ok(());
        }
        _ => {}
    }

    // x0 + x2 = 2, x1 + x2 = 3, x0 + x1 + 2*x2 = 5.
    // The second RHS is inconsistent because its last entry is 6 instead.
    let mut budget = budget();
    let a = ints("1,0,1,0,1,1,1,1,2", &mut budget);
    let b = ints("2,2,3,3,5,6", &mut budget);
    let system = ModularRectangularSystem {
        rows: 3,
        columns: 3,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &b,
    };
    let solved = solve_modular_rectangular_integer_system(
        system,
        &fields(),
        ModularRectangularSolveLimits::default(),
        &mut budget,
    )?;
    let explicit = materialize_modular_rectangular_solution(
        system,
        &solved.solution,
        Limits::default(),
        &mut budget,
    )?;
    assert_eq!(solved.solution.rank(), 2);
    assert_eq!(explicit.kernel_columns, 1);
    assert_eq!(solved.solution.inconsistent_rows, [None, Some(2)]);
    let d = explicit.denominator.to_decimal(&mut budget)?;
    println!(
        "Rank 2; kernel numerator over denominator {d}: {}",
        decimal(&explicit.kernel_numerators, &mut budget)
    );
    println!(
        "First RHS particular numerator over {d}: {}",
        decimal(
            explicit.particular_numerators[0].as_ref().unwrap(),
            &mut budget
        )
    );
    println!("Second RHS: inconsistent (row 2)");
    Ok(())
}
