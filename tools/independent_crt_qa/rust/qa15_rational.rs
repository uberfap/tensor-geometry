use tensor_geometry::{
    bigint::{BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{ModularReconstruction as C, ReconstructionError as E},
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b)
    }
    a.abs()
}
#[test]
fn exhaustive_rational_bound_and_residue_classes() {
    let (mut good, mut empty, mut threshold) = (0, 0, 0);
    for ps in [[2, 3, 5], [2, 5, 7], [3, 5, 7], [2, 7, 11], [3, 7, 11]] {
        let m = ps.iter().product::<u64>() as i128;
        for r in 0..m {
            let mut c = C::new(3, &mut b()).unwrap();
            for p in ps {
                c.add_prime(PrimeField::new(p).unwrap(), r as u64 % p, &mut b())
                    .unwrap();
            }
            for a in 0..=17u64 {
                for d in 1..=17u64 {
                    let got = c.reconstruct_rational(a, d, &mut b());
                    if 2 * i128::from(a) * i128::from(d) >= m {
                        assert_eq!(got, Err(E::InsufficientModulus));
                        threshold += 1;
                        continue;
                    }
                    // Independent exhaustive bounded enumeration, including all coprimality gates.
                    let possible = (1..=i128::from(d))
                        .filter(|&v| gcd(v, m) == 1)
                        .flat_map(|v| {
                            (-i128::from(a)..=i128::from(a))
                                .filter(move |&u| gcd(u, v) == 1 && (r * v - u) % m == 0)
                                .map(move |u| (u, v as u64))
                        })
                        .collect::<Vec<_>>();
                    assert!(possible.len() <= 1);
                    match possible.as_slice() {
                        [] => {
                            assert_eq!(got, Err(E::NoBoundedCandidate), "{m}:{r}:{a}:{d}");
                            empty += 1
                        }
                        [e] => {
                            let v = got.unwrap();
                            assert_eq!((v.numerator(), v.denominator()), *e, "{m}:{r}:{a}:{d}");
                            good += 1
                        }
                        _ => panic!(),
                    }
                }
            }
        }
    }
    println!(
        "{good} unique rational certificates, {empty} no bounded candidate, {threshold} insufficient modulus refusals"
    );
}
