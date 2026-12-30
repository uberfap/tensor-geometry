use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::PrimeField;
use tensor_geometry::modular_reconstruction::{
    BatchMagnitudeBounds as B, ModularBatchReconstruction as C,
};
const LIM: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 100_000_000,
    max_bytes: 64 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(LIM)
}
fn x(v: i128) -> BigInt {
    BigInt::from_i128(v, &mut b()).unwrap()
}
fn seed(zero: bool) -> C {
    let mut c = C::new(5, 9, &mut b()).unwrap();
    let values: [i128; 5] = if zero {
        [0, 1, 2, 3, 4]
    } else {
        [0, 1, -1, 24, -24]
    };
    for p in [2, 3, 5, 7] {
        let row = values.map(|v| v.rem_euclid(p) as u64);
        c.add_prime(PrimeField::new(p as u64).unwrap(), &row, &mut b())
            .unwrap();
    }
    c
}
#[test]
fn atomicity_at_every_charge_boundary() {
    let mut failures = 0;
    let mut retried = 0;
    for zero in [false, true] {
        let mut exact = seed(zero);
        let p = PrimeField::new(18_446_744_073_709_551_557).unwrap();
        let vals = if zero {
            [0, 1, 2, 3, 4]
        } else {
            [0, 1, p.modulus() - 1, 24, p.modulus() - 24]
        };
        let mut op = b();
        exact.add_prime(p, &vals, &mut op).unwrap();
        let (w, m) = (op.work_used(), op.bytes_used());
        println!("lazy={zero}: insertion work={w}, bytes={m}");
        let old = seed(zero);
        for (work, bytes) in (0..w).map(|w1| (w1, m)).chain((0..m).map(|m1| (w, m1))) {
            let mut c = seed(zero);
            let mut op = BigIntBudget::new(BigIntLimits {
                max_work: work,
                max_bytes: bytes,
                ..LIM
            });
            assert!(
                c.add_prime(p, &vals, &mut op).is_err(),
                "unexpected success {work} {bytes}"
            );
            assert_eq!(c, old);
            assert!(op.work_used() <= work && op.bytes_used() <= bytes);
            failures += 1;
            // Retry every tenth budget failure using exact successful caps.
            if failures % 10 == 0 {
                c.add_prime(
                    p,
                    &vals,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_work: w,
                        max_bytes: m,
                        ..LIM
                    }),
                )
                .unwrap();
                assert_eq!(c, exact);
                retried += 1;
            }
        }
        for limbs in 0..exact.modulus_product().limb_len() {
            let mut c = seed(zero);
            assert!(
                c.add_prime(
                    p,
                    &vals,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_limbs: limbs,
                        ..LIM
                    })
                )
                .is_err()
            );
            assert_eq!(c, old);
            failures += 1;
        }
        let (known, bound) = if zero {
            ([0, 1, 2, 3, 4], 4)
        } else {
            ([0, 1, -1, 24, -24], 24)
        };
        let known = known.map(x);
        let bound = x(bound);
        let mut op = b();
        let found = exact
            .reconstruct_signed(B::Uniform(&bound), &mut op)
            .unwrap();
        assert_eq!(found, known);
        let (w, m) = (op.work_used(), op.bytes_used());
        for (work, bytes) in (0..w).map(|w1| (w1, m)).chain((0..m).map(|m1| (w, m1))) {
            let mut op = BigIntBudget::new(BigIntLimits {
                max_work: work,
                max_bytes: bytes,
                ..LIM
            });
            assert!(
                exact
                    .reconstruct_signed(B::Uniform(&bound), &mut op)
                    .is_err()
            );
            assert!(op.work_used() <= work && op.bytes_used() <= bytes);
            failures += 1;
        }
        let mut op = b();
        exact
            .verify_signed(&known, B::Uniform(&bound), &mut op)
            .unwrap();
        let (w, m) = (op.work_used(), op.bytes_used());
        for (work, bytes) in (0..w).map(|w1| (w1, m)).chain((0..m).map(|m1| (w, m1))) {
            let mut op = BigIntBudget::new(BigIntLimits {
                max_work: work,
                max_bytes: bytes,
                ..LIM
            });
            assert!(
                exact
                    .verify_signed(&known, B::Uniform(&bound), &mut op)
                    .is_err()
            );
            assert!(op.work_used() <= work && op.bytes_used() <= bytes);
            failures += 1;
        }
    }
    println!(
        "{failures} strict single-unit budget cuts safely refused; {retried} exact retries matched state"
    );
}
