use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{
        ModularSquareSolveLimits, ModularSquareStrategy,
        solve_modular_square_integer_system_strategic, verify_modular_square_strategic_solution,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // M=2*3=6, Cramer bound=3: signed CRT alone cannot distinguish ±3.
    // det A=1 is uniquely known and exact multiply-back certifies +3.
    let mut budget = BigIntBudget::new(BigIntLimits::default());
    let a = [BigInt::from_u64(1, &mut budget)?];
    let b = [BigInt::from_u64(3, &mut budget)?];
    let fields = [PrimeField::new(2)?, PrimeField::new(3)?];
    let limits = ModularSquareSolveLimits::default();
    let result = solve_modular_square_integer_system_strategic(
        1,
        &a,
        1,
        &b,
        &fields,
        ModularSquareStrategy::ProofDriven,
        limits,
        &mut budget,
    )?;
    assert_eq!(result.solution.denominator.try_to_u64(), Some(1));
    assert_eq!(result.solution.numerators[0].try_to_u64(), Some(3));
    let proof =
        verify_modular_square_strategic_solution(1, &a, 1, &b, &result, limits, &mut budget)?;
    assert!(!proof.determinant_negative);
    println!(
        "Exact solution is 3 with {} prime fields.",
        result.accepted_fields.len()
    );
    Ok(())
}
