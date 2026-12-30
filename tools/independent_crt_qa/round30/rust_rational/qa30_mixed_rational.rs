use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        ExactNetworkEntries as E, LabeledExactTensor as T, ModularRationalNetworkExecution as R,
        ModularSparseIntegerNetworkLimits as L, SparseNetworkOrder as O,
        execute_modular_rational_network as execute,
        materialize_modular_rational_network as materialize,
        verify_modular_rational_network as verify,
    },
    network_plan::{NetworkIndex, NetworkPair},
};
const BIG: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 1_000_000_000,
    max_bytes: 256 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BIG)
}
fn rat(v: &str) -> BigRational {
    let (n, d) = v.split_once('/').unwrap_or((v, "1"));
    BigRational::parse_decimal_parts(n, d, &mut b()).unwrap()
}
fn vals(v: &str) -> Vec<BigRational> {
    v.split(',').map(rat).collect()
}
fn x(v: &str) -> BigInt {
    BigInt::parse_decimal(v, &mut b()).unwrap()
}
fn xx(v: &str) -> Vec<BigInt> {
    v.split(',').map(x).collect()
}
fn uu(v: &str) -> Vec<usize> {
    if v.is_empty() {
        vec![]
    } else {
        v.split(',').map(|x| x.parse().unwrap()).collect()
    }
}
fn primes() -> Vec<PrimeField> {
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
    .filter_map(|x| PrimeField::new(x).ok())
    .collect()
}
enum Store {
    DI(Vec<BigInt>),
    SI(Vec<(usize, BigInt)>),
    DR(Vec<BigRational>),
    SR(Vec<(usize, BigRational)>),
}
impl Store {
    fn new(mode: usize, v: &str) -> Self {
        match mode {
            0 => Self::DI(xx(v)),
            1 => Self::SI(
                xx(v)
                    .into_iter()
                    .enumerate()
                    .filter(|x| !x.1.is_zero())
                    .collect(),
            ),
            2 => Self::DR(vals(v)),
            3 => Self::SR(
                vals(v)
                    .into_iter()
                    .enumerate()
                    .filter(|x| !x.1.is_zero())
                    .collect(),
            ),
            _ => panic!(),
        }
    }
    fn entries(&self) -> E<'_> {
        match self {
            Self::DI(a) => E::DenseInteger(a),
            Self::SI(a) => E::SparseInteger(a),
            Self::DR(a) => E::DenseRational(a),
            Self::SR(a) => E::SparseRational(a),
        }
    }
}
struct Fixture {
    idx: Vec<NetworkIndex>,
    labels: Vec<Vec<usize>>,
    extents: Vec<Vec<usize>>,
    data: Vec<Store>,
    output_labels: Vec<usize>,
    output_extents: Vec<usize>,
    expected: Vec<(usize, BigRational)>,
    scales: Vec<BigRational>,
    primitive: Vec<(usize, BigInt)>,
    bound: BigInt,
    pairs: Vec<NetworkPair>,
}
impl Fixture {
    fn read(line: &str) -> Self {
        let f = line.split('|').collect::<Vec<_>>();
        Self {
            idx: uu(f[0])
                .into_iter()
                .zip(uu(f[1]))
                .map(|(label, e)| NetworkIndex {
                    label,
                    cardinality: e as u64,
                })
                .collect(),
            labels: f[2].split(';').map(uu).collect(),
            extents: f[3].split(';').map(uu).collect(),
            data: uu(f[4])
                .into_iter()
                .zip(f[5].split(';'))
                .map(|(mode, v)| Store::new(mode, v))
                .collect(),
            output_labels: uu(f[6]),
            output_extents: uu(f[7]),
            expected: vals(f[8])
                .into_iter()
                .enumerate()
                .filter(|x| !x.1.is_zero())
                .collect(),
            scales: vals(f[9]),
            primitive: xx(f[10])
                .into_iter()
                .enumerate()
                .filter(|x| !x.1.is_zero())
                .collect(),
            bound: x(f[11]),
            pairs: if f[12].is_empty() {
                vec![]
            } else {
                f[12]
                    .split(';')
                    .map(|v| {
                        let v = uu(v);
                        NetworkPair {
                            left: v[0],
                            right: v[1],
                        }
                    })
                    .collect()
            },
        }
    }
    fn inputs(&self) -> Vec<T<'_>> {
        self.labels
            .iter()
            .zip(&self.extents)
            .zip(&self.data)
            .map(|((labels, extents), v)| T {
                labels,
                extents,
                entries: v.entries(),
            })
            .collect()
    }
    fn check(&self, r: &R, fields: &[PrimeField]) {
        assert_eq!(r.scales, self.scales);
        assert_eq!(r.numerator.plan.output_labels, self.output_labels);
        assert_eq!(r.numerator.output_extents, self.output_extents);
        assert_eq!(r.numerator.entries, self.primitive);
        assert_eq!(r.numerator.magnitude_bound, self.bound);
        let mut prod = x("1");
        let threshold = self.bound.checked_mul_u64(2, &mut b()).unwrap();
        let mut count = 0;
        for f in fields {
            if prod > threshold {
                break;
            }
            prod = prod.checked_mul_u64(f.modulus(), &mut b()).unwrap();
            count += 1;
        }
        assert!(prod > threshold);
        assert_eq!(r.numerator.modulus_product, prod);
        assert_eq!(r.numerator.accepted_fields, &fields[..count]);
        if self.bound.is_zero() {
            assert_eq!(count, 0);
        }
    }
}
#[test]
fn independent_mixed_rational_factored_primitive_network_oracle() {
    let p = primes();
    let mut q = p.clone();
    q.reverse();
    let (mut runs, mut outputs, mut wide, mut zero) = (0, 0, 0, 0);
    let (mut ew, mut eb, mut iw, mut ib, mut mw, mut mb) =
        (0u128, 0u128, 0u128, 0u128, 0u128, 0u128);
    for line in include_str!("fixtures/qa30_mixed_rational.txt").lines() {
        let f = Fixture::read(line);
        let inputs = f.inputs();
        for fields in [&p, &q] {
            let fields = if f.bound.is_zero() {
                &[][..]
            } else {
                fields.as_slice()
            };
            for order in [O::Greedy, O::Schedule(&f.pairs)] {
                let r = execute(&f.idx, &inputs, order, fields, L::default(), &mut b()).unwrap();
                f.check(&r, fields);
                verify(&f.idx, &inputs, &r, L::default(), &mut b()).unwrap();
                let out = materialize(&r, Limits::default(), &mut b()).unwrap();
                assert_eq!(out.entries, f.expected);
                runs += 1;
                outputs += f.expected.len();
                wide += f
                    .expected
                    .iter()
                    .filter(|x| {
                        x.1.numerator().try_to_i128().is_none()
                            || x.1.denominator().try_to_i128().is_none()
                    })
                    .count();
                zero += if f.bound.is_zero() { 1 } else { 0 };
                ew += r.execution_work as u128;
                eb += r.requested_bytes as u128;
                iw += r.arithmetic_work as u128;
                ib += r.arithmetic_requested_bytes as u128;
                mw += out.arithmetic_work as u128;
                mb += out.arithmetic_requested_bytes as u128;
            }
        }
    }
    println!(
        "{runs} audited mixed rational network solves, {outputs} exact nonzero Fraction outputs ({wide} wide), {zero} literal-zero runs; constructor execution work/bytes {ew}/{eb}, integer work/bytes {iw}/{ib}, optional materialization {mw}/{mb}"
    );
}

#[test]
fn mixed_rational_certificate_does_not_trust_scale_or_primitive_support() {
    let fields = primes();
    let (mut rejected, mut accepted, mut compensated) = (0, 0, 0);
    for line in include_str!("fixtures/qa30_mixed_rational.txt").lines() {
        let f = Fixture::read(line);
        let inputs = f.inputs();
        let l = L::default();
        let p = if f.bound.is_zero() {
            &[][..]
        } else {
            fields.as_slice()
        };
        let mut r = execute(&f.idx, &inputs, O::Schedule(&f.pairs), p, l, &mut b()).unwrap();
        let valid = |r: &R| verify(&f.idx, &inputs, r, l, &mut b()).is_ok();
        assert!(valid(&r));
        accepted += 1;
        // Every canonical factor scale is rederived from the trusted original.
        for i in 0..r.scales.len() {
            let bad = r.scales[i].checked_add(&rat("1/1"), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.scales[i], bad);
            assert!(!valid(&r));
            r.scales[i] = old;
            rejected += 1;
            let bad = r.scales[i].checked_clone(&mut b()).unwrap().into_negated();
            let old = std::mem::replace(&mut r.scales[i], bad);
            assert!(!valid(&r));
            assert!(materialize(&r, Limits::default(), &mut b()).is_err());
            r.scales[i] = old;
            rejected += 2;
        }
        let last = r.scales.pop().unwrap();
        assert!(!valid(&r));
        assert!(materialize(&r, Limits::default(), &mut b()).is_err());
        r.scales.push(last);
        rejected += 2;
        r.scales.push(rat("1/1"));
        assert!(!valid(&r));
        assert!(materialize(&r, Limits::default(), &mut b()).is_err());
        r.scales.pop();
        rejected += 2;
        if r.scales.len() > 1 && r.scales[0] != r.scales[1] {
            r.scales.swap(0, 1);
            assert!(!valid(&r));
            r.scales.swap(0, 1);
            rejected += 1;
        }
        if !r.numerator.entries.is_empty() {
            // Multiply primitive numerator by 2 and divide first scale by 2:
            // exact output unchanged, but representation is not the trusted canonical
            // primitive factorization; verified certificate must reject.
            let bad = r.scales[0].checked_div(&rat("2/1"), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.scales[0], bad);
            let new = r
                .numerator
                .entries
                .iter()
                .map(|(i, x)| (*i, x.checked_mul_u64(2, &mut b()).unwrap()))
                .collect::<Vec<_>>();
            let oldn = std::mem::replace(&mut r.numerator.entries, new);
            assert_eq!(
                materialize(&r, Limits::default(), &mut b())
                    .unwrap()
                    .entries,
                f.expected
            );
            assert!(!valid(&r));
            compensated += 1;
            r.scales[0] = old;
            r.numerator.entries = oldn;
            let old = r.numerator.entries.pop().unwrap();
            assert!(!valid(&r));
            r.numerator.entries.push(old);
            rejected += 1;
            let old = std::mem::replace(&mut r.numerator.entries[0].1, BigInt::zero());
            assert!(!valid(&r));
            assert!(materialize(&r, Limits::default(), &mut b()).is_err());
            r.numerator.entries[0].1 = old;
            rejected += 2;
        }
        // Diagnostics are not proof facts.
        r.execution_work = usize::MAX;
        r.requested_bytes = usize::MAX;
        r.arithmetic_work = u64::MAX;
        r.arithmetic_requested_bytes = usize::MAX;
        assert!(valid(&r));
        accepted += 1;
    }
    println!(
        "{rejected} malformed scale/primitive certificate mutations rejected; {compensated} mathematically equivalent but noncanonical compensated scale/primitive mutations rejected; {accepted} valid originals or diagnostic-only mutations accepted"
    );
}

#[test]
fn mixed_rational_constructor_verifier_and_materializer_exact_cumulative_caps() {
    use tensor_geometry::network_execute::SparseNetworkLimits;
    let fields = primes();
    let (mut full, mut rejected, mut zero_counters) = (0, 0, 0);
    for line in include_str!("fixtures/qa30_mixed_rational.txt").lines() {
        let f = Fixture::read(line);
        let inputs = f.inputs();
        let l = L::default();
        let p = if f.bound.is_zero() {
            &[][..]
        } else {
            fields.as_slice()
        };
        let r = execute(&f.idx, &inputs, O::Schedule(&f.pairs), p, l, &mut b()).unwrap();
        let el = Limits {
            max_work: r.execution_work,
            max_bytes: r.requested_bytes,
            ..l.network.execution
        };
        let exact = L {
            network: SparseNetworkLimits {
                execution: el,
                ..l.network
            },
            ..l
        };
        let il = BigIntLimits {
            max_work: r.arithmetic_work + 19,
            max_bytes: r.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        let again = execute(&f.idx, &inputs, O::Schedule(&f.pairs), p, exact, &mut ib).unwrap();
        assert_eq!(again, r);
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for execution in [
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
                execute(
                    &f.idx,
                    &inputs,
                    O::Schedule(&f.pairs),
                    p,
                    L {
                        network: SparseNetworkLimits {
                            execution,
                            ..l.network
                        },
                        ..l
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        for il in [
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
            let mut ib = BigIntBudget::new(il);
            assert!(execute(&f.idx, &inputs, O::Schedule(&f.pairs), p, exact, &mut ib).is_err());
            assert!(ib.work_used() <= il.max_work && ib.bytes_used() <= il.max_bytes);
            rejected += 1;
        }
        let vr = verify(&f.idx, &inputs, &r, l, &mut b()).unwrap();
        let el = Limits {
            max_work: vr.execution_work,
            max_bytes: vr.requested_bytes,
            ..l.network.execution
        };
        let exact = L {
            network: SparseNetworkLimits {
                execution: el,
                ..l.network
            },
            ..l
        };
        let il = BigIntLimits {
            max_work: vr.arithmetic_work + 19,
            max_bytes: vr.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        assert_eq!(vr, verify(&f.idx, &inputs, &r, exact, &mut ib).unwrap());
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for execution in [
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
                verify(
                    &f.idx,
                    &inputs,
                    &r,
                    L {
                        network: SparseNetworkLimits {
                            execution,
                            ..l.network
                        },
                        ..l
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        for il in [
            BigIntLimits {
                max_work: vr.arithmetic_work - 1,
                max_bytes: vr.arithmetic_requested_bytes,
                ..BIG
            },
            BigIntLimits {
                max_work: vr.arithmetic_work,
                max_bytes: vr.arithmetic_requested_bytes - 1,
                ..BIG
            },
        ] {
            let mut ib = BigIntBudget::new(il);
            assert!(verify(&f.idx, &inputs, &r, exact, &mut ib).is_err());
            assert!(ib.work_used() <= il.max_work && ib.bytes_used() <= il.max_bytes);
            rejected += 1;
        }
        let out = materialize(&r, Limits::default(), &mut b()).unwrap();
        let el = Limits {
            max_work: out.execution_work,
            max_bytes: out.requested_bytes,
            ..Limits::default()
        };
        let il = BigIntLimits {
            max_work: out.arithmetic_work + 19,
            max_bytes: out.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        assert_eq!(out, materialize(&r, el, &mut ib).unwrap());
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        full += 1;
        for low in [Limits {
            max_work: el.max_work - 1,
            ..el
        }] {
            assert!(materialize(&r, low, &mut b()).is_err());
            rejected += 1;
        }
        if el.max_bytes > 0 {
            assert!(
                materialize(
                    &r,
                    Limits {
                        max_bytes: el.max_bytes - 1,
                        ..el
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        } else {
            zero_counters += 1;
        }
        if out.arithmetic_work > 0 {
            assert!(
                materialize(
                    &r,
                    el,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_work: out.arithmetic_work - 1,
                        max_bytes: out.arithmetic_requested_bytes,
                        ..BIG
                    })
                )
                .is_err()
            );
            rejected += 1;
        } else {
            zero_counters += 1;
        }
        if out.arithmetic_requested_bytes > 0 {
            assert!(
                materialize(
                    &r,
                    el,
                    &mut BigIntBudget::new(BigIntLimits {
                        max_work: out.arithmetic_work,
                        max_bytes: out.arithmetic_requested_bytes - 1,
                        ..BIG
                    })
                )
                .is_err()
            );
            rejected += 1;
        } else {
            zero_counters += 1;
        }
    }
    println!(
        "{full} exact cumulative capped constructor/verifier/materializer replays with caller precharge; {rejected} one-short refusals, {zero_counters} legitimately zero-use counters"
    );
}

#[test]
fn mixed_zero_shortcut_validates_every_operand_prime_and_topology() {
    use tensor_geometry::network_execute::{
        ModularIntegerNetworkError as ErrInt, ModularRationalNetworkError as ErrNet,
    };
    let zero = [BigInt::zero()];
    let one = [x("1")];
    let invalid = [
        vec![(0, x("1")), (0, x("2"))],
        vec![(1, x("1")), (0, x("2"))],
        vec![(2, x("1"))],
        vec![(0, BigInt::zero())],
    ];
    let idx = [NetworkIndex {
        label: 7,
        cardinality: 2,
    }];
    let labels = [7];
    let dims = [2];
    let z = T {
        labels: &[],
        extents: &[],
        entries: E::DenseInteger(&zero),
    };
    let one_scalar = T {
        labels: &[],
        extents: &[],
        entries: E::DenseInteger(&one),
    };
    let l = L::default();
    for data in &invalid {
        let inputs = [
            z,
            T {
                labels: &labels,
                extents: &dims,
                entries: E::SparseInteger(data),
            },
        ];
        assert!(execute(&idx, &inputs, O::Greedy, &[], l, &mut b()).is_err());
    }
    let invalid_rat = [
        vec![(0, rat("1/2")), (0, rat("1/3"))],
        vec![(1, rat("1/2")), (0, rat("1/3"))],
        vec![(2, rat("1/2"))],
        vec![(0, rat("0/1"))],
    ];
    for data in &invalid_rat {
        let inputs = [
            z,
            T {
                labels: &labels,
                extents: &dims,
                entries: E::SparseRational(data),
            },
        ];
        assert!(execute(&idx, &inputs, O::Greedy, &[], l, &mut b()).is_err());
    }
    // All coefficients individually fit one limb, but their LCM does not.
    // A trusted literal zero factor makes the entire network zero without
    // computing the unusable denominator LCM.
    let values = [rat("1/65537"), rat("1/65539")];
    let other = T {
        labels: &labels,
        extents: &dims,
        entries: E::DenseRational(&values),
    };
    let tiny = BigIntLimits {
        max_limbs: 1,
        ..BIG
    };
    let r = execute(
        &idx,
        &[z, other],
        O::Greedy,
        &[],
        l,
        &mut BigIntBudget::new(tiny),
    )
    .unwrap();
    assert!(r.numerator.entries.is_empty() && r.numerator.accepted_fields.is_empty());
    assert_eq!(r.scales, [rat("1/1"), rat("1/1")]);
    verify(&idx, &[z, other], &r, l, &mut BigIntBudget::new(tiny)).unwrap();
    assert!(
        materialize(&r, Limits::default(), &mut BigIntBudget::new(tiny))
            .unwrap()
            .entries
            .is_empty()
    );
    assert!(
        execute(
            &idx,
            &[one_scalar, other],
            O::Greedy,
            &primes(),
            l,
            &mut BigIntBudget::new(tiny)
        )
        .is_err()
    );
    let p = PrimeField::new(101).unwrap();
    assert_eq!(
        execute(
            &idx,
            &[z, other],
            O::Greedy,
            &[p, p],
            l,
            &mut BigIntBudget::new(tiny)
        ),
        Err(ErrNet::Network(ErrInt::DuplicatePrime(101)))
    );
    assert_eq!(
        execute(
            &idx,
            &[one_scalar, other],
            O::Greedy,
            &[p, p],
            l,
            &mut BigIntBudget::new(tiny)
        ),
        Err(ErrNet::Network(ErrInt::DuplicatePrime(101)))
    );
    let too_large = [rat("1/18446744073709551615"), rat("1/2")];
    let bad = T {
        labels: &labels,
        extents: &dims,
        entries: E::DenseRational(&too_large),
    };
    assert!(
        execute(
            &idx,
            &[z, bad],
            O::Greedy,
            &[],
            l,
            &mut BigIntBudget::new(tiny)
        )
        .is_err()
    );
    let idx = (0..5)
        .map(|label| NetworkIndex {
            label,
            cardinality: 1,
        })
        .collect::<Vec<_>>();
    let labs = [[0, 1], [1, 2], [2, 3], [3, 4]];
    let shape = [1, 1];
    let mut inputs = labs
        .iter()
        .map(|labels| T {
            labels,
            extents: &shape,
            entries: E::DenseInteger(&one),
        })
        .collect::<Vec<_>>();
    inputs[0].entries = E::DenseInteger(&zero);
    let schedule = [
        NetworkPair { left: 0, right: 2 },
        NetworkPair { left: 4, right: 1 },
        NetworkPair { left: 5, right: 3 },
    ];
    let low = L {
        network: tensor_geometry::network_execute::SparseNetworkLimits {
            execution: Limits {
                max_order: 2,
                ..Limits::default()
            },
            ..l.network
        },
        ..l
    };
    assert!(execute(&idx, &inputs, O::Schedule(&schedule), &[], low, &mut b()).is_err());
}
#[test]
fn mixed_one_limb_preclear_global_and_per_coordinate_scale_cancellation() {
    let tiny = BigIntLimits {
        max_limbs: 1,
        ..BIG
    };
    let l = L::default();
    let vals = [rat("2147483648/3"), rat("-2147483648/5")];
    let labels = [7];
    let dims = [2];
    let idx = [NetworkIndex {
        label: 7,
        cardinality: 2,
    }];
    let input = [T {
        labels: &labels,
        extents: &dims,
        entries: E::DenseRational(&vals),
    }];
    let p = [PrimeField::new(11).unwrap()];
    let r = execute(&idx, &input, O::Greedy, &p, l, &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(r.scales, [rat("2147483648/15")]);
    assert_eq!(r.numerator.entries, [(0, x("5")), (1, x("-3"))]);
    verify(&idx, &input, &r, l, &mut BigIntBudget::new(tiny)).unwrap();
    let m = materialize(&r, Limits::default(), &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(
        m.entries,
        [(0, rat("2147483648/3")), (1, rat("-2147483648/5"))]
    );
    // Global cross-cancellation before multiplying ten huge scale numerators
    // followed by their ten reciprocals; no intermediate 310-bit product.
    let large = [x("2147483648")];
    let inverse = [rat("1/2147483648")];
    let mut factors = (0..10)
        .map(|_| T {
            labels: &[],
            extents: &[],
            entries: E::DenseInteger(&large),
        })
        .collect::<Vec<_>>();
    factors.extend((0..10).map(|_| T {
        labels: &[],
        extents: &[],
        entries: E::DenseRational(&inverse),
    }));
    let p = [PrimeField::new(3).unwrap()];
    let r = execute(
        &[],
        &factors,
        O::Greedy,
        &p,
        l,
        &mut BigIntBudget::new(tiny),
    )
    .unwrap();
    assert_eq!(r.numerator.entries, [(0, x("1"))]);
    let v = materialize(&r, Limits::default(), &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(v.entries, [(0, rat("1/1"))]);
    // Scale denominator product 100003*100019 cannot fit one limb.
    // Primitive output 100003 cancels first denominator before multiplying.
    let idx = [NetworkIndex {
        label: 3,
        cardinality: 2,
    }];
    let e = [2];
    let labs = [3];
    let av = [x("100003"), x("1")];
    let bv = [(0, x("1"))];
    let s0 = [rat("1/100003")];
    let s1 = [rat("1/100019")];
    let input = [
        T {
            labels: &labs,
            extents: &e,
            entries: E::DenseInteger(&av),
        },
        T {
            labels: &labs,
            extents: &e,
            entries: E::SparseInteger(&bv),
        },
        T {
            labels: &[],
            extents: &[],
            entries: E::DenseRational(&s0),
        },
        T {
            labels: &[],
            extents: &[],
            entries: E::DenseRational(&s1),
        },
    ];
    let p = [PrimeField::new(4_294_967_291).unwrap()];
    let r = execute(&idx, &input, O::Greedy, &p, l, &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(r.numerator.entries, [(0, x("100003"))]);
    verify(&idx, &input, &r, l, &mut BigIntBudget::new(tiny)).unwrap();
    assert_eq!(
        materialize(&r, Limits::default(), &mut BigIntBudget::new(tiny))
            .unwrap()
            .entries,
        [(0, rat("1/100019"))]
    );
}
#[test]
fn mixed_sparse_trillion_trillion_ambient_without_densification() {
    if usize::BITS < 64 {
        return;
    }
    let idx = [
        NetworkIndex {
            label: 3,
            cardinality: 1_000_000_000,
        },
        NetworkIndex {
            label: 7,
            cardinality: 1_000_000_000,
        },
    ];
    let e = [1_000_000_000usize];
    let a = [(
        999_999_999usize,
        x("340282366920938463463374607431768211455"),
    )];
    let z = [(
        999_999_998usize,
        rat("-1/340282366920938463463374607431768211455"),
    )];
    let scalar = [x("1")];
    let inputs = [
        T {
            labels: &[3],
            extents: &e,
            entries: E::SparseInteger(&a),
        },
        T {
            labels: &[7],
            extents: &e,
            entries: E::SparseRational(&z),
        },
        T {
            labels: &[],
            extents: &[],
            entries: E::DenseInteger(&scalar),
        },
    ];
    let l = L {
        network: tensor_geometry::network_execute::SparseNetworkLimits {
            execution: Limits {
                max_entries: 100,
                ..Limits::default()
            },
            ..tensor_geometry::network_execute::SparseNetworkLimits::default()
        },
        ..L::default()
    };
    let p = [PrimeField::new(3).unwrap()];
    let r = execute(&idx, &inputs, O::Greedy, &p, l, &mut b()).unwrap();
    assert_eq!(
        r.numerator.entries,
        [(999_999_999_999_999_998usize, x("-1"))]
    );
    verify(&idx, &inputs, &r, l, &mut b()).unwrap();
    assert_eq!(
        materialize(&r, l.network.execution, &mut b())
            .unwrap()
            .entries,
        [(999_999_999_999_999_998usize, rat("-1/1"))]
    );
}
