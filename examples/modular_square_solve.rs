//! Reconstruct an exact inverse from a block of integer right-hand sides.
use tensor_geometry::big_rational::BigRational;
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{Limits, PrimeField};
use tensor_geometry::modular_reconstruction::{
    ModularSquareSolveLimits, solve_modular_square_integer_system, verify_modular_square_solution,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("--benchmark") {
        return benchmark();
    }
    let mut budget = BigIntBudget::new(BigIntLimits::default());
    let a: Vec<_> = [0, 6, 5, 0]
        .into_iter()
        .map(|x| BigInt::from_i128(x, &mut budget))
        .collect::<Result<_, _>>()?;
    let identity: Vec<_> = [1, 0, 0, 1]
        .into_iter()
        .map(|x| BigInt::from_i128(x, &mut budget))
        .collect::<Result<_, _>>()?;
    let fields = [2, 3, 5, 7, 11, 101]
        .into_iter()
        .map(PrimeField::new)
        .collect::<Result<Vec<_>, _>>()?;
    let solved = solve_modular_square_integer_system(
        2,
        &a,
        2,
        &identity,
        &fields,
        ModularSquareSolveLimits::default(),
        &mut budget,
    )?;
    verify_modular_square_solution(
        2,
        &a,
        2,
        &identity,
        &solved.solution,
        Limits::default(),
        &mut budget,
    )?;
    println!(
        "Skipped singular fields: {:?}",
        solved
            .skipped_fields
            .iter()
            .map(|f| f.modulus())
            .collect::<Vec<_>>()
    );
    for (i, numerator) in solved.solution.numerators.iter().enumerate() {
        let value = BigRational::from_ratio(numerator, &solved.solution.denominator, &mut budget)?;
        let (n, d) = value.to_decimal_parts(&mut budget)?;
        print!("{n}/{d} ");
        if i & 1 == 1 {
            println!();
        }
    }
    assert_eq!(solved.solution.denominator.try_to_u64(), Some(30));
    Ok(())
}

/// Reproducible identical workload for comparing reconstruction backends.
/// The accounting counters are deterministic; elapsed timing is illustrative.
fn benchmark() -> Result<(), Box<dyn std::error::Error>> {
    let n = 8;
    let k = 32;
    let mut setup = BigIntBudget::new(BigIntLimits::default());
    let a: Vec<_> = (0..n * n)
        .map(|i| {
            let v = if i / n == i % n {
                (1 << 18) + i as i128
            } else {
                (i as i128 * 37 % 97) - 48
            };
            BigInt::from_i128(v, &mut setup)
        })
        .collect::<Result<_, _>>()?;
    let b: Vec<_> = (0..n * k)
        .map(|i| BigInt::from_i128(((i as i128 + 1) * 97_391 % 131_071) - 65_535, &mut setup))
        .collect::<Result<_, _>>()?;
    let fields = [
        2,
        3,
        5,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
    ]
    .into_iter()
    .map(PrimeField::new)
    .collect::<Result<Vec<_>, _>>()?;
    let now = std::time::Instant::now();
    let result = solve_modular_square_integer_system(
        n,
        &a,
        k,
        &b,
        &fields,
        ModularSquareSolveLimits::default(),
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    let elapsed = now.elapsed();
    verify_modular_square_solution(
        n,
        &a,
        k,
        &b,
        &result.solution,
        Limits::default(),
        &mut setup,
    )?;
    println!(
        "dimension={n}x{n}, rhs={k}, used_primes={}, skipped={}, execution_work={}, execution_bytes={}, arithmetic_work={}, arithmetic_bytes={}, elapsed_us={}",
        result.accepted_fields.len(),
        result.skipped_fields.len(),
        result.execution_work,
        result.requested_bytes,
        result.arithmetic_work,
        result.arithmetic_requested_bytes,
        elapsed.as_micros()
    );
    print!("{}:", result.solution.denominator.to_decimal(&mut setup)?);
    for value in &result.solution.numerators {
        print!(" {}", value.to_decimal(&mut setup)?);
    }
    println!();
    Ok(())
}
