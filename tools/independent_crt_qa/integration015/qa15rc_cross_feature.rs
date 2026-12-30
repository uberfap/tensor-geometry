use tensor_geometry::{
    big_rational::BigRational as Q,
    bigint::{BigInt as Z, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularIntegerDeterminantLimits as DL, ModularRationalRectangularSystem as S,
        ModularRectangularSolveLimits as RL, ModularSquareSolveLimits as SL,
        ModularSquareStrategy as ST, determinant_modular_integer_matrix as idet,
        determinant_modular_rational_matrix as det,
        materialize_modular_rational_determinant as matdet,
        materialize_modular_rational_rectangular_solution as matrect,
        solve_modular_rational_rectangular_system as rect,
        solve_modular_square_integer_system_strategic as square,
        verify_modular_integer_determinant as videt, verify_modular_rational_determinant as vdet,
        verify_modular_rational_rectangular_solution as vrect,
        verify_modular_square_strategic_solution as vsquare,
    },
};
const B: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 100_000_000,
    max_bytes: 128 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(B)
}
fn z(x: &str) -> Z {
    Z::parse_decimal(x, &mut b()).unwrap()
}
fn zs(x: &str) -> Vec<Z> {
    x.split(',').map(z).collect()
}
fn q(x: &str) -> Q {
    let (n, d) = x.split_once('/').unwrap();
    Q::parse_decimal_parts(n, d, &mut b()).unwrap()
}
fn qs(x: &str) -> Vec<Q> {
    x.split(',').map(q).collect()
}
fn fields() -> Vec<PrimeField> {
    [
        2,
        3,
        5,
        7,
        11,
        101,
        103,
        65537,
        2147483647,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
        18446744073709551427,
        18446744073709551359,
        18446744073709551337,
        18446744073709551293,
        18446744073709551263,
    ]
    .into_iter()
    .map(|p| PrimeField::new(p).unwrap())
    .collect()
}
#[test]
fn determinant_support_and_augmented_clear_strategic_square_agree_on_exact_original_problem() {
    let p = fields();
    let mut rev = p.clone();
    rev.reverse();
    let (mut runs, mut sruns, mut forges, mut labels, mut identity) = (0, 0, 0, 0, 0);
    for line in include_str!("fixtures/qa15rc_cross_feature.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let n = f[0].parse::<usize>().unwrap();
        let k = f[1].parse::<usize>().unwrap();
        let a = qs(f[2]);
        let rhs = qs(f[3]);
        let x = qs(f[4]);
        let d = q(f[5]);
        let ds = qs(f[6]);
        let dp = z(f[7]);
        let rs = qs(f[8]);
        let ac = zs(f[9]);
        let bc = zs(f[10]);
        let dc = z(f[11]);
        for primes in [&p, &rev] {
            let mut c = det(n, &a, primes, DL::default(), &mut b()).unwrap();
            assert_eq!(c.row_scales, ds);
            assert_eq!(c.integer.determinant, dp);
            assert_eq!(
                matdet(&c, Limits::default(), &mut b()).unwrap().determinant,
                d
            );
            vdet(n, &a, &c, DL::default(), &mut b()).unwrap();
            let old = std::mem::replace(&mut c.row_scales[0], q("-1/1"));
            assert!(vdet(n, &a, &c, DL::default(), &mut b()).is_err());
            assert!(matdet(&c, Limits::default(), &mut b()).is_err());
            forges += 2;
            c.row_scales[0] = old;
            let previous = c
                .integer
                .determinant
                .checked_add(&z("1"), &mut b())
                .unwrap();
            let old = std::mem::replace(&mut c.integer.determinant, previous);
            assert!(vdet(n, &a, &c, DL::default(), &mut b()).is_err());
            forges += 1;
            c.integer.determinant = old;
            let rp = rect(
                S {
                    rows: n,
                    columns: n,
                    coefficient: &a,
                    rhs_columns: k,
                    rhs: &rhs,
                },
                primes,
                RL::default(),
                &mut b(),
            )
            .unwrap();
            assert_eq!(rp.row_scales, rs);
            assert!(
                rp.integer
                    .solution
                    .inconsistent_rows
                    .iter()
                    .all(Option::is_none)
            );
            labels += k;
            assert_eq!(rp.integer.solution.rank() == n, !d.is_zero());
            vrect(
                S {
                    rows: n,
                    columns: n,
                    coefficient: &a,
                    rhs_columns: k,
                    rhs: &rhs,
                },
                &rp,
                Limits::default(),
                &mut b(),
            )
            .unwrap();
            let materialized = matrect(
                S {
                    rows: n,
                    columns: n,
                    coefficient: &a,
                    rhs_columns: k,
                    rhs: &rhs,
                },
                &rp,
                Limits::default(),
                &mut b(),
            )
            .unwrap()
            .affine;
            // All affine particular vectors must solve the original rational system, including singular matrices.
            for col in 0..k {
                let v = materialized.particular_numerators[col].as_ref().unwrap();
                for i in 0..n {
                    let mut sum = q("0/1");
                    for j in 0..n {
                        let vj = Q::from_ratio(&v[j], &materialized.denominator, &mut b()).unwrap();
                        sum = sum
                            .checked_add(
                                &a[i * n + j].checked_mul(&vj, &mut b()).unwrap(),
                                &mut b(),
                            )
                            .unwrap();
                    }
                    assert_eq!(sum, rhs[i * k + col]);
                    identity += 1;
                }
            }
            let dci = idet(n, &ac, primes, DL::default(), &mut b()).unwrap();
            assert_eq!(dci.determinant, dc);
            videt(n, &ac, &dci, DL::default(), &mut b()).unwrap();
            if !d.is_zero() {
                for s in [ST::TightBounds, ST::ProofDriven] {
                    let sq = square(n, &ac, k, &bc, primes, s, SL::default(), &mut b()).unwrap();
                    assert_eq!(
                        sq.solution.denominator,
                        dc.checked_clone(&mut b()).unwrap().into_abs()
                    );
                    for i in 0..n {
                        for j in 0..k {
                            let w = Q::from_ratio(
                                &sq.solution.numerators[i * k + j],
                                &sq.solution.denominator,
                                &mut b(),
                            )
                            .unwrap();
                            assert_eq!(w, x[i * k + j]);
                            let vr = Q::from_ratio(
                                &materialized.particular_numerators[j].as_ref().unwrap()[i],
                                &materialized.denominator,
                                &mut b(),
                            )
                            .unwrap();
                            assert_eq!(w, vr);
                        }
                    }
                    vsquare(n, &ac, k, &bc, &sq, SL::default(), &mut b()).unwrap();
                    sruns += 1;
                }
            }
            runs += 1;
        }
    }
    println!(
        "{runs} rational/integer determinant + affine systems, {sruns} strategic square solves, {labels} consistent labels, {identity} original rational identities, {forges} forged determinant/scale refusals"
    );
}
