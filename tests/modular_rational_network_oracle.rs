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
    for line in include_str!("fixtures/modular_rational_network.txt").lines() {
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
    for line in include_str!("fixtures/modular_rational_network.txt").lines() {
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
