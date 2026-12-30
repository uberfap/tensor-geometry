use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    modular_reconstruction::{ModularReconstruction as C, ReconstructionError as E},
};
const LIM: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 100_000_000,
    max_bytes: 64 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(LIM)
}
fn us(s: &str) -> Vec<u64> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}
#[test]
fn wide_rational_crt_and_strict_prefix_threshold() {
    let (mut complete, mut prefixes, mut smaller, mut caps) = (0, 0, 0, 0);
    for line in include_str!("fixtures/qa15_rational_wide.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let (n, d) = (f[0].parse::<i128>().unwrap(), f[1].parse::<u64>().unwrap());
        let a = n.unsigned_abs() as u64;
        let p = us(f[2]);
        let r = us(f[3]);
        let mut c = C::new(p.len(), &mut b()).unwrap();
        let threshold = BigInt::from_u64(a, &mut b())
            .unwrap()
            .checked_mul_u64(d, &mut b())
            .unwrap()
            .checked_mul_u64(2, &mut b())
            .unwrap();
        for (&p, &r) in p.iter().zip(&r) {
            c.add_prime(PrimeField::new(p).unwrap(), r, &mut b())
                .unwrap();
            let got = c.reconstruct_rational(a, d, &mut b());
            if c.modulus_product() <= &threshold {
                assert_eq!(got, Err(E::InsufficientModulus));
            } else {
                let z = got.unwrap();
                assert_eq!((z.numerator(), z.denominator()), (n, d));
                assert!(c.matches_rational(n, d, &mut b()).unwrap());
            }
            prefixes += 1;
        }
        let mut budget = b();
        let val = c.reconstruct_rational(a, d, &mut budget).unwrap();
        assert_eq!((val.numerator(), val.denominator()), (n, d));
        complete += 1;
        let (w, m) = (budget.work_used(), budget.bytes_used());
        assert!(w > 0 && m > 0);
        let cur = c
            .reconstruct_rational(
                a,
                d,
                &mut BigIntBudget::new(BigIntLimits {
                    max_work: w,
                    max_bytes: m,
                    ..LIM
                }),
            )
            .unwrap();
        assert_eq!(cur, val);
        for limits in [
            BigIntLimits {
                max_work: w - 1,
                max_bytes: m,
                ..LIM
            },
            BigIntLimits {
                max_work: w,
                max_bytes: m - 1,
                ..LIM
            },
        ] {
            assert!(
                c.reconstruct_rational(a, d, &mut BigIntBudget::new(limits))
                    .is_err()
            );
            caps += 1;
        }
        if a > 0 {
            assert_eq!(
                c.reconstruct_rational(a - 1, d, &mut b()),
                Err(E::NoBoundedCandidate)
            );
            smaller += 1;
        }
        if d > 1 {
            assert_eq!(
                c.reconstruct_rational(a, d - 1, &mut b()),
                Err(E::NoBoundedCandidate)
            );
            smaller += 1;
        }
    }
    println!(
        "{complete} wide signed fractions, {prefixes} exact prefix threshold decisions, {smaller} too-small-bound refusals, {caps} one-short caps"
    );
}
