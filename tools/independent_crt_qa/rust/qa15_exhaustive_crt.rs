use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::PrimeField;
use tensor_geometry::modular_reconstruction::{
    BatchMagnitudeBounds as B, BatchReconstructionError as E, ModularBatchReconstruction as C,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 256,
        max_work: 100_000_000,
        max_bytes: 64 << 20,
    })
}
fn x(v: i128) -> BigInt {
    BigInt::from_i128(v, &mut b()).unwrap()
}
#[test]
fn exhaustive_crt_small_prime_permutations_and_bound_lattice() {
    let mut rows = 0;
    let mut outcomes = 0;
    let mut good = 0;
    let mut bad = 0;
    let mut ties = 0;
    for primes in [
        [2, 3, 5],
        [2, 5, 3],
        [3, 2, 5],
        [3, 5, 2],
        [5, 2, 3],
        [5, 3, 2],
        [2, 7, 3],
        [3, 2, 7],
        [7, 2, 3],
        [3, 5, 7],
    ] {
        let m = primes.iter().product::<u64>() as i128;
        for r in 0..m {
            let values = [r, (7 * r + 1) % m, (11 * r + 3) % m];
            let mut c = C::new(3, 3, &mut b()).unwrap();
            let mut pm = 1i128;
            for p in primes {
                pm *= p as i128;
                let res = values.map(|v| (v % p as i128) as u64);
                c.add_prime(PrimeField::new(p).unwrap(), &res, &mut b())
                    .unwrap();
                assert_eq!(c.modulus_product(), &x(pm));
                assert_eq!(c.representatives(), &values.map(|v| x(v % pm)));
                rows += 1;
            }
            let signed = values.map(|v| if 2 * v > m { v - m } else { v });
            for k in 0..=m / 2 {
                // Vary which coordinate is deliberately restrictive.
                for narrow in 0..3 {
                    let mut bound = [m / 2 - (m % 2 == 0) as i128; 3];
                    bound[narrow] = k;
                    let bb = bound.map(x);
                    let expected = signed.map(x);
                    let got = c.reconstruct_signed(B::PerCoordinate(&bb), &mut b());
                    outcomes += 1;
                    if let Some(i) = bound.iter().position(|v| 2 * v >= m) {
                        assert_eq!(got, Err(E::InsufficientModulus { coordinate: i }));
                        ties += 1;
                    } else if let Some(i) = signed.iter().zip(bound).position(|(v, z)| v.abs() > z)
                    {
                        assert_eq!(got, Err(E::NoBoundedCandidate { coordinate: i }));
                        bad += 1;
                    } else {
                        assert_eq!(got.unwrap(), expected);
                        c.verify_signed(&expected, B::PerCoordinate(&bb), &mut b())
                            .unwrap();
                        good += 1;
                    }
                }
            }
        }
    }
    println!(
        "{} exact CRT prefixes, {} outcomes ({} unique, {} impossible, {} nonunique-bound)",
        rows, outcomes, good, bad, ties
    );
}
