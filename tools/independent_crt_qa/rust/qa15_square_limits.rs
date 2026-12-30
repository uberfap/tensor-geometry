use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularSquareSolveError as E, ModularSquareSolveLimits as L,
        solve_modular_square_integer_system as solve, verify_modular_square_solution as verify,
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
    s.split(',')
        .map(|x| PrimeField::new(x.parse().unwrap()).unwrap())
        .collect()
}
fn x(s: &str) -> BigInt {
    BigInt::parse_decimal(s, &mut b()).unwrap()
}
fn xx(s: &str) -> Vec<BigInt> {
    s.split(',').map(x).collect()
}
#[test]
fn exact_all_cumulative_limits_and_typed_failures() {
    let (mut good, mut refused) = (0, 0);
    for line in include_str!("fixtures/qa15_square.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let (n, k) = (f[0].parse().unwrap(), f[1].parse().unwrap());
        let (a, rhs) = (xx(f[2]), xx(f[3]));
        let fields = p(f[7]);
        let l = L::default();
        let r = solve(n, &a, k, &rhs, &fields, l, &mut b()).unwrap();
        let el = Limits {
            max_work: r.execution_work,
            max_bytes: r.requested_bytes,
            ..l.execution
        };
        let il = BigIntLimits {
            max_work: r.arithmetic_work + 19,
            max_bytes: r.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        let r2 = solve(n, &a, k, &rhs, &fields, L { execution: el, ..l }, &mut ib).unwrap();
        assert_eq!(r, r2);
        assert_eq!(ib.work_used(), il.max_work);
        assert_eq!(ib.bytes_used(), il.max_bytes);
        good += 1;
        for low in [
            Limits {
                max_work: el.max_work - 1,
                ..el
            },
            Limits {
                max_bytes: el.max_bytes - 1,
                ..el
            },
        ] {
            assert!(
                solve(
                    n,
                    &a,
                    k,
                    &rhs,
                    &fields,
                    L {
                        execution: low,
                        ..l
                    },
                    &mut b()
                )
                .is_err()
            );
            refused += 1;
        }
        for low in [
            BigIntLimits {
                max_work: r.arithmetic_work - 1,
                max_bytes: r.arithmetic_requested_bytes,
                ..BIG
            },
            BigIntLimits {
                max_work: r.arithmetic_work,
                max_bytes: r.arithmetic_requested_bytes - 1,
                ..BIG
            },
        ] {
            let mut ib = BigIntBudget::new(low);
            assert!(solve(n, &a, k, &rhs, &fields, L { execution: el, ..l }, &mut ib).is_err());
            assert!(ib.work_used() <= low.max_work && ib.bytes_used() <= low.max_bytes);
            refused += 1;
        }
        let mut replay = b();
        verify(n, &a, k, &rhs, &r.solution, Limits::default(), &mut replay).unwrap();
        let mut fields_bad = fields.clone();
        fields_bad.push(fields[0]);
        assert_eq!(
            solve(
                n,
                &a,
                k,
                &rhs,
                &fields_bad,
                L {
                    max_primes: fields_bad.len(),
                    ..l
                },
                &mut b()
            ),
            Err(E::DuplicatePrime(fields[0].modulus()))
        );
        refused += 1;
        assert_eq!(
            solve(
                n,
                &a,
                k,
                &rhs,
                &fields,
                L {
                    max_primes: fields.len() - 1,
                    ..l
                },
                &mut b()
            ),
            Err(E::TooManyPrimes)
        );
        refused += 1;
        assert_eq!(
            solve(n, &a, k, &rhs, &[], l, &mut b()),
            Err(E::NoNonsingularPrime)
        );
        refused += 1;
    }
    println!(
        "{good} all-cap exact precharged replays, {refused} single-short or malformed-field refusals"
    );
}
