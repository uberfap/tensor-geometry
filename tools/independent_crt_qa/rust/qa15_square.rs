use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularSquareSolveLimits as L, solve_modular_square_integer_system as solve,
        verify_modular_square_solution as verify,
    },
};
const BIG: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 100_000_000,
    max_bytes: 64 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BIG)
}
fn p(s: &str) -> Vec<PrimeField> {
    if s.is_empty() {
        vec![]
    } else {
        s.split(',')
            .map(|x| PrimeField::new(x.parse().unwrap()).unwrap())
            .collect()
    }
}
fn x(s: &str) -> BigInt {
    BigInt::parse_decimal(s, &mut b()).unwrap()
}
fn xx(s: &str) -> Vec<BigInt> {
    s.split(',').map(x).collect()
}
#[test]
fn independent_square_cramer_and_field_schedule_oracle() {
    let mut totals = [0u128; 4];
    let (mut cases, mut coords, mut accepted, mut skipped) = (0, 0, 0, 0);
    for line in include_str!("fixtures/qa15_square.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let (n, k) = (f[0].parse().unwrap(), f[1].parse().unwrap());
        let (a, rhs) = (xx(f[2]), xx(f[3]));
        let fields = p(f[7]);
        let l = L::default();
        let r = solve(n, &a, k, &rhs, &fields, l, &mut b()).unwrap();
        assert_eq!(r.solution.denominator, x(f[4]));
        assert_eq!(r.solution.numerators, xx(f[5]));
        assert_eq!(r.magnitude_bound, x(f[6]));
        assert_eq!(r.accepted_fields, p(f[8]));
        assert_eq!(r.skipped_fields, p(f[9]));
        assert_eq!(r.solution.nonsingular_field, r.accepted_fields[0]);
        verify(n, &a, k, &rhs, &r.solution, Limits::default(), &mut b()).unwrap();
        totals[0] += r.execution_work as u128;
        totals[1] += r.requested_bytes as u128;
        totals[2] += r.arithmetic_work as u128;
        totals[3] += r.arithmetic_requested_bytes as u128;
        cases += 1;
        coords += n * k;
        accepted += r.accepted_fields.len();
        skipped += r.skipped_fields.len();
    }
    println!(
        "{cases} square systems, {coords} independent Cramer coordinates, {accepted} accepted and {skipped} skipped field matches; total execution work/bytes and arithmetic work/bytes: {totals:?}"
    );
}
