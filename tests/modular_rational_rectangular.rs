use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{
        ModularRationalRectangularSystem, ModularRectangularSolveLimits,
        solve_modular_rational_rectangular_system,
    },
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn rats(v: &[(i128, i128)]) -> Vec<BigRational> {
    v.iter()
        .map(|&(n, d)| BigRational::from_i128(n, d, &mut budget()).unwrap())
        .collect()
}
fn field(p: u64) -> PrimeField {
    PrimeField::new(p).unwrap()
}
#[test]
fn joint_rational_rows_certify_rank_and_mixed_rhs() {
    let a = rats(&[(2, 3), (4, 3), (5, 7), (10, 7)]);
    let b = rats(&[(2, 1), (2, 1), (15, 7), (1, 1)]);
    let input = ModularRationalRectangularSystem {
        rows: 2,
        columns: 2,
        coefficient: &a,
        rhs_columns: 2,
        rhs: &b,
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[field(101), field(103)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(2, 3), (1, 7)]));
    assert_eq!(r.integer.solution.rank(), 1);
    assert_eq!(r.integer.solution.inconsistent_rows, [None, Some(1)]);
    let n = &r.integer.solution.numerators;
    assert_eq!(
        BigRational::from_ratio(&n[0], &r.integer.solution.denominator, &mut budget()).unwrap(),
        rats(&[(2, 1)]).pop().unwrap()
    );
    assert_eq!(
        BigRational::from_ratio(&n[1], &r.integer.solution.denominator, &mut budget()).unwrap(),
        rats(&[(3, 1)]).pop().unwrap()
    );
}
#[test]
fn rhs_only_denominators_are_cleared_with_coefficients() {
    let a = rats(&[(2, 1), (4, 1)]);
    let b = rats(&[(1, 5)]);
    let input = ModularRationalRectangularSystem {
        rows: 1,
        columns: 2,
        coefficient: &a,
        rhs_columns: 1,
        rhs: &b,
    };
    let r = solve_modular_rational_rectangular_system(
        input,
        &[field(101)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(1, 5)]));
    assert_eq!(r.integer.solution.rank(), 1);
    assert_eq!(r.integer.solution.inconsistent_rows, [None]);
    assert_eq!(
        BigRational::from_ratio(
            &r.integer.solution.numerators[1],
            &r.integer.solution.denominator,
            &mut budget()
        )
        .unwrap(),
        rats(&[(1, 10)]).pop().unwrap()
    );
}
#[test]
fn rank_zero_and_rank_only_use_original_equations() {
    let a = rats(&[(0, 1); 4]);
    let b = rats(&[(0, 1), (1, 7), (0, 1), (-2, 3)]);
    let r = solve_modular_rational_rectangular_system(
        ModularRationalRectangularSystem {
            rows: 2,
            columns: 2,
            coefficient: &a,
            rhs_columns: 2,
            rhs: &b,
        },
        &[],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.row_scales, rats(&[(1, 7), (2, 3)]));
    assert_eq!(r.integer.solution.rank(), 0);
    assert_eq!(r.integer.solution.inconsistent_rows, [None, Some(0)]);
    let a = rats(&[(1, 2), (0, 1), (0, 1), (1, 3)]);
    let r = solve_modular_rational_rectangular_system(
        ModularRationalRectangularSystem {
            rows: 2,
            columns: 2,
            coefficient: &a,
            rhs_columns: 0,
            rhs: &[],
        },
        &[field(2)],
        ModularRectangularSolveLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.integer.solution.rank(), 2);
    assert!(r.integer.solution.numerators.is_empty());
}
