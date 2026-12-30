use tensor_geometry::{
    bigint::{BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::ModularBatchReconstruction as C,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
#[test]
fn independent_prime_field_admission_and_arithmetic_oracle() {
    let (mut good, mut bad, mut ops) = (0, 0, 0);
    for line in include_str!("fixtures/qa15_primes.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let p = f[0].parse::<u64>().unwrap();
        let field = PrimeField::new(p);
        let mut c = C::new(1, 1, &mut b()).unwrap();
        if f[1] == "0" {
            assert!(field.is_err(), "{p}");
            assert!(c.add_congruence(p, &[0], &mut b()).is_err());
            assert!(c.congruences().is_empty());
            bad += 1;
        } else {
            let field = field.unwrap();
            let a = f[2].parse::<u64>().unwrap();
            let z = f[3].parse::<u64>().unwrap();
            assert_eq!(field.add(a, z), f[4].parse().unwrap());
            assert_eq!(field.subtract(a, z), f[5].parse().unwrap());
            assert_eq!(field.multiply(a, z), f[6].parse().unwrap());
            ops += 3;
            if f[7].is_empty() {
                assert!(field.inverse(a).is_err());
            } else {
                assert_eq!(field.inverse(a).unwrap(), f[7].parse().unwrap());
            }
            ops += 1;
            c.add_congruence(p, &[a % p], &mut b()).unwrap();
            assert_eq!(c.representatives()[0].try_to_u64(), Some(a % p));
            assert_eq!(c.modulus_product().try_to_u64(), Some(p));
            ops += 2;
            good += 1;
        }
    }
    println!(
        "{good} prime admissions, {bad} composite refusals incl. strong pseudoprimes, {ops} independent field and CRT arithmetic comparisons"
    );
}
