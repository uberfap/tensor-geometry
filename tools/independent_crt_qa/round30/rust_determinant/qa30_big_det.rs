use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        determinant_modular_integer_matrix as det, verify_modular_integer_determinant as verify,
        ModularIntegerDeterminantLimits as L,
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
fn v(x: &str) -> BigInt {
    BigInt::parse_decimal(x, &mut b()).unwrap()
}
fn xx(x: &str) -> Vec<BigInt> {
    if x.is_empty() {
        vec![]
    } else {
        x.split(',').map(v).collect()
    }
}
fn ps(x: &str) -> Vec<PrimeField> {
    if x.is_empty() {
        vec![]
    } else {
        x.split(',')
            .map(|s| PrimeField::new(s.parse().unwrap()).unwrap())
            .collect()
    }
}
#[test]
fn signed_determinant_crt_includes_singular_field_observations() {
    let (
        mut cases,
        mut zero,
        mut literal,
        mut wide,
        mut zero_fields,
        mut tighter,
        mut components,
        mut fields_saved,
    ) = (0, 0, 0, 0, 0, 0, 0, 0);
    for line in include_str!("fixtures/qa30_big_det.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let n = f[0].parse().unwrap();
        let a = xx(f[1]);
        let expected = v(f[2]);
        let bound = v(f[3]);
        let p = ps(f[4]);
        let got = det(n, &a, &p, L::default(), &mut b()).unwrap();
        assert_eq!(got.determinant, expected);
        let structural = v(f[7]);
        assert!(got.magnitude_bound <= structural);
        if option_env!("QA_EXACT_SCC").is_some() {
            assert_eq!(got.magnitude_bound, structural);
        }
        assert!(got.magnitude_bound <= bound);
        tighter += (structural < bound) as usize;
        components += (f[8].parse::<usize>().unwrap() > 1) as usize;
        fields_saved += ps(f[5]).len() - got.accepted_fields.len();
        assert!(got.magnitude_bound >= expected.checked_clone(&mut b()).unwrap().into_abs());
        let target = got.magnitude_bound.checked_mul_u64(2, &mut b()).unwrap();
        let mut product = v("1");
        let mut count = 0;
        for f in &p {
            if product > target {
                break;
            }
            product = product.checked_mul_u64(f.modulus(), &mut b()).unwrap();
            count += 1;
        }
        assert!(product > target);
        assert_eq!(got.accepted_fields, p[..count]);
        assert_eq!(got.modulus_product, product);
        verify(n, &a, &got, L::default(), &mut b()).unwrap();
        zero += expected.is_zero() as usize;
        literal += got.magnitude_bound.is_zero() as usize;
        wide += expected.try_to_i128().is_none() as usize;
        zero_fields += got
            .accepted_fields
            .iter()
            .filter(|p| expected.mod_u64(p.modulus(), &mut b()).unwrap() == 0)
            .count();
        cases += 1;
    }
    println!(
        "{cases} signed exact determinant solves, {zero} singular, {literal} structural zero, {wide} wider than i128, {zero_fields} valid zero field observations included (not skipped); {tighter} tighter structural caps, {components} multiple SCC, {fields_saved} fields saved"
    );
}
#[test]
fn signed_determinant_verifier_accepts_only_strict_trusted_residue_witnesses() {
    let (mut rejected, mut accepted, mut widened) = (0, 0, 0);
    for line in include_str!("fixtures/qa30_big_det.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let n = f[0].parse().unwrap();
        let a = xx(f[1]);
        let p = ps(f[4]);
        let l = L::default();
        let mut r = det(n, &a, &p, l, &mut b()).unwrap();
        let valid = |r: &tensor_geometry::modular_reconstruction::ModularIntegerDeterminant| {
            verify(n, &a, r, l, &mut b()).is_ok()
        };
        assert!(valid(&r));
        accepted += 1;
        // Direct signed residue replay (including zero observations) must reject
        // altered determinants even when the candidate still fits a trusted cap.
        for dj in ["1", "-1"] {
            let bad = r.determinant.checked_add(&v(dj), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.determinant, bad);
            assert!(!valid(&r));
            r.determinant = old;
            rejected += 1;
        }
        if !r.determinant.is_zero() {
            let bad = r
                .determinant
                .checked_clone(&mut b())
                .unwrap()
                .into_negated();
            let old = std::mem::replace(&mut r.determinant, bad);
            assert!(!valid(&r));
            r.determinant = old;
            rejected += 1;
        }
        if !r.magnitude_bound.is_zero() {
            let bad = r.magnitude_bound.checked_sub(&v("1"), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.magnitude_bound, bad);
            assert!(!valid(&r));
            r.magnitude_bound = old;
            rejected += 1;
            let last = r.accepted_fields.pop().unwrap();
            let old = std::mem::replace(
                &mut r.modulus_product,
                r.accepted_fields.iter().fold(v("1"), |a, p| {
                    a.checked_mul_u64(p.modulus(), &mut b()).unwrap()
                }),
            );
            assert!(!valid(&r));
            r.modulus_product = old;
            r.accepted_fields.push(last);
            rejected += 1;
        }
        let bad = r.modulus_product.checked_add(&v("1"), &mut b()).unwrap();
        let old = std::mem::replace(&mut r.modulus_product, bad);
        assert!(!valid(&r));
        r.modulus_product = old;
        rejected += 1;
        if let Some(first) = r.accepted_fields.first().copied() {
            r.accepted_fields.push(first);
            assert!(!valid(&r));
            r.accepted_fields.pop();
            rejected += 1;
        }
        // An independently valid larger bound or nonminimal field witness is OK
        // when the updated modulus still establishes strict uniqueness.
        if let Some(next) = p.iter().find(|f| !r.accepted_fields.contains(f)).copied() {
            let oldp = r
                .modulus_product
                .checked_mul_u64(next.modulus(), &mut b())
                .unwrap();
            let old = std::mem::replace(&mut r.modulus_product, oldp);
            r.accepted_fields.push(next);
            assert!(valid(&r));
            accepted += 1;
            let wider = r.magnitude_bound.checked_add(&v("1"), &mut b()).unwrap();
            if r.modulus_product > wider.checked_mul_u64(2, &mut b()).unwrap() {
                let original = std::mem::replace(&mut r.magnitude_bound, wider);
                assert!(valid(&r));
                r.magnitude_bound = original;
                widened += 1;
            }
            r.accepted_fields.pop();
            r.modulus_product = old;
        }
        r.accepted_fields.reverse();
        r.execution_work = usize::MAX;
        r.requested_bytes = usize::MAX;
        r.arithmetic_work = u64::MAX;
        r.arithmetic_requested_bytes = usize::MAX;
        assert!(valid(&r));
        accepted += 1;
    }
    println!(
        "{rejected} altered determinant/bound/product/field witnesses rejected; {accepted} valid originals/nonminimal/diagnostic variants and {widened} valid widened bounds accepted"
    );
}

#[test]
fn determinant_hall_deficiency_without_empty_rows_or_cols_is_prime_free() {
    // First two rows see only column zero. Third row sees both other columns.
    // Every row/column occupied, but Hall's condition fails on {r0,r1}.
    // The row/column L1 norm product would not fit a one-limb budget.
    let a = xx("2147483648,0,0,-2147483648,0,0,0,2147483648,2147483648");
    let lim = BigIntLimits {
        max_limbs: 1,
        ..BIG
    };
    let exact = det(3, &a, &[], L::default(), &mut BigIntBudget::new(lim)).unwrap();
    assert!(exact.determinant.is_zero() && exact.magnitude_bound.is_zero());
    assert_eq!(exact.modulus_product, v("1"));
    assert!(exact.accepted_fields.is_empty());
    verify(3, &a, &exact, L::default(), &mut BigIntBudget::new(lim)).unwrap();
    assert!(det(3, &a, &ps("3,3"), L::default(), &mut b()).is_err());
    let a2 = xx("2147483648,0,0,-2147483648,0,0,0,2147483648,4294967296");
    assert!(det(3, &a2, &[], L::default(), &mut BigIntBudget::new(lim)).is_err());
    assert!(det(0, &[], &[], L::default(), &mut b()).is_err());
    assert!(det(3, &a[..8], &[], L::default(), &mut b()).is_err());
    assert!(det(
        3,
        &a,
        &[],
        L {
            execution: Limits {
                max_order: 1,
                ..Limits::default()
            },
            ..L::default()
        },
        &mut b()
    )
    .is_err());
}

#[test]
fn determinant_constructor_and_verifier_exact_caps() {
    let (mut full, mut rejected, mut zero) = (0, 0, 0);
    for line in include_str!("fixtures/qa30_big_det.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let n = f[0].parse().unwrap();
        let a = xx(f[1]);
        let p = ps(f[4]);
        let l = L::default();
        let r = det(n, &a, &p, l, &mut b()).unwrap();
        let vr = verify(n, &a, &r, l, &mut b()).unwrap();
        for (is_verifier, ew, eb, aw, ab) in [
            (
                false,
                r.execution_work,
                r.requested_bytes,
                r.arithmetic_work,
                r.arithmetic_requested_bytes,
            ),
            (
                true,
                vr.execution_work,
                vr.requested_bytes,
                vr.arithmetic_work,
                vr.arithmetic_requested_bytes,
            ),
        ] {
            let invoke = |l: L, b: &mut BigIntBudget| {
                if is_verifier {
                    verify(n, &a, &r, l, b).is_ok()
                } else {
                    det(n, &a, &p, l, b).is_ok()
                }
            };
            let el = Limits {
                max_work: ew,
                max_bytes: eb,
                ..l.execution
            };
            let il = BigIntLimits {
                max_work: aw + 13,
                max_bytes: ab + 17,
                ..BIG
            };
            let mut ib = BigIntBudget::new(il);
            ib.charge_work(13).unwrap();
            ib.charge_bytes(17).unwrap();
            assert!(invoke(L { execution: el, ..l }, &mut ib));
            assert_eq!(
                (ib.work_used(), ib.bytes_used()),
                (il.max_work, il.max_bytes)
            );
            full += 1;
            if ew != 0 {
                assert!(!invoke(
                    L {
                        execution: Limits {
                            max_work: ew - 1,
                            ..el
                        },
                        ..l
                    },
                    &mut b()
                ));
                rejected += 1;
            } else {
                zero += 1;
            }
            if eb != 0 {
                assert!(!invoke(
                    L {
                        execution: Limits {
                            max_bytes: eb - 1,
                            ..el
                        },
                        ..l
                    },
                    &mut b()
                ));
                rejected += 1;
            } else {
                zero += 1;
            }
            for (w, bytes) in [(aw.saturating_sub(1), ab), (aw, ab.saturating_sub(1))] {
                if (w, bytes) == (aw, ab) {
                    zero += 1;
                    continue;
                }
                let mut ib = BigIntBudget::new(BigIntLimits {
                    max_work: w,
                    max_bytes: bytes,
                    ..BIG
                });
                assert!(!invoke(l, &mut ib));
                assert!(ib.work_used() <= w && ib.bytes_used() <= bytes);
                rejected += 1;
            }
        }
    }
    println!("{full} exact cumulative determinant constructor/verifier replays; {rejected} one-short refusals, {zero} zero counters");
}
