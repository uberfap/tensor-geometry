//! Reconstruct an exact inverse from a block of integer right-hand sides.
use tensor_geometry::big_rational::BigRational;
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{Limits, PrimeField};
use tensor_geometry::modular_reconstruction::{
    ModularSquareSolveLimits, solve_modular_square_integer_system, verify_modular_square_solution,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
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
