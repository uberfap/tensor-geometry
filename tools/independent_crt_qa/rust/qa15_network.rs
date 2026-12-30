use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        DenseNetworkOrder as O, LabeledIntegerTensor as T, ModularIntegerNetworkExecution as R,
        ModularIntegerNetworkLimits as L, execute_modular_integer_dense_network as execute,
        verify_modular_integer_dense_network as verify,
    },
    network_plan::{NetworkIndex, NetworkPair},
};
const BIG: BigIntLimits = BigIntLimits {
    max_limbs: 256,
    max_work: 100_000_000,
    max_bytes: 64 << 20,
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BIG)
}
fn x(v: &str) -> BigInt {
    BigInt::parse_decimal(v, &mut b()).unwrap()
}
fn xx(v: &str) -> Vec<BigInt> {
    if v.is_empty() {
        vec![]
    } else {
        v.split(',').map(x).collect()
    }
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
struct TestNetwork {
    idx: Vec<NetworkIndex>,
    labels: Vec<Vec<usize>>,
    extents: Vec<Vec<usize>>,
    data: Vec<Vec<BigInt>>,
    output_labels: Vec<usize>,
    output_extents: Vec<usize>,
    expected: Vec<BigInt>,
    bound: BigInt,
    envelope: BigInt,
    pairs: Vec<NetworkPair>,
}
impl TestNetwork {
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
            data: f[4].split(';').map(xx).collect(),
            output_labels: uu(f[5]),
            output_extents: uu(f[6]),
            expected: xx(f[7]),
            bound: x(f[8]),
            envelope: x(f[10]),
            pairs: if f[9].is_empty() {
                vec![]
            } else {
                f[9].split(';')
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
            .map(|((labels, extents), entries)| T {
                labels,
                extents,
                entries,
            })
            .collect()
    }
    fn check(&self, r: &R) {
        assert_eq!(r.plan.output_labels, self.output_labels);
        assert_eq!(r.output_extents, self.output_extents);
        assert_eq!(r.entries, self.expected);
        assert_eq!(r.magnitude_bound, self.envelope);
        assert!(r.magnitude_bound <= self.bound);
        assert!(
            r.entries
                .iter()
                .all(|v| v.checked_clone(&mut b()).unwrap().into_abs() <= r.magnitude_bound)
        );
        let product = r.accepted_fields.iter().fold(x("1"), |a, p| {
            a.checked_mul_u64(p.modulus(), &mut b()).unwrap()
        });
        assert_eq!(r.modulus_product, product);
        assert!(r.modulus_product > r.magnitude_bound.checked_mul_u64(2, &mut b()).unwrap());
        if self.bound.is_zero() {
            assert!(r.magnitude_bound.is_zero());
            assert!(r.accepted_fields.is_empty());
        } else {
            assert!(!r.accepted_fields.is_empty());
        }
    }
}
#[test]
fn full_network_exhaustive_assignment_oracle() {
    let p = primes();
    let mut q = p.clone();
    q.reverse();
    let (
        mut solves,
        mut coords,
        mut beyond_i128,
        mut zero,
        mut observed,
        mut legacy_observed,
        mut tighter,
    ) = (0, 0, 0, 0, 0, 0, 0);
    for line in include_str!("fixtures/qa15_network.txt").lines() {
        let m = TestNetwork::read(line);
        let inputs = m.inputs();
        for fields in [&p, &q] {
            let fields = if m.bound.is_zero() {
                &[][..]
            } else {
                fields.as_slice()
            };
            for order in [O::Greedy, O::Schedule(&m.pairs)] {
                let r = execute(&m.idx, &inputs, order, fields, L::default(), &mut b()).unwrap();
                m.check(&r);
                assert_eq!(r.accepted_fields, fields[..r.accepted_fields.len()]);
                let threshold = m.bound.checked_mul_u64(2, &mut b()).unwrap();
                let mut prod = x("1");
                let mut old = 0;
                for f in fields {
                    if prod > threshold {
                        break;
                    }
                    prod = prod.checked_mul_u64(f.modulus(), &mut b()).unwrap();
                    old += 1;
                }
                assert!(prod > threshold);
                legacy_observed += old * 2;
                if r.magnitude_bound < m.bound {
                    tighter += 2;
                }
                verify(&m.idx, &inputs, &r, L::default(), &mut b()).unwrap();
                let replay = execute(
                    &m.idx,
                    &inputs,
                    O::Plan(&r.plan),
                    fields,
                    L::default(),
                    &mut b(),
                )
                .unwrap();
                m.check(&replay);
                assert_eq!(replay.accepted_fields, r.accepted_fields);
                solves += 2;
                coords += r.entries.len() * 2;
                beyond_i128 += r
                    .entries
                    .iter()
                    .filter(|x| x.try_to_i128().is_none())
                    .count()
                    * 2;
                zero += if r.magnitude_bound.is_zero() { 2 } else { 0 };
                observed += r.accepted_fields.len() * 2;
            }
        }
    }
    println!(
        "{solves} exact graph executions (including checked replay), {coords} independently computed entries ({beyond_i128} beyond i128), {zero} zero-bound executions, {observed} accepted fields versus {legacy_observed} old L1 fields; {tighter} strictly tighter oriented bounds"
    );
}
#[test]
fn verify_rejects_output_and_plan_forgery_without_trusting_diagnostics() {
    let fields = primes();
    let (mut rejected, mut accepted) = (0, 0);
    for line in include_str!("fixtures/qa15_network.txt").lines() {
        let m = TestNetwork::read(line);
        let inputs = m.inputs();
        let l = L::default();
        let f = if m.bound.is_zero() {
            &[][..]
        } else {
            fields.as_slice()
        };
        let mut r = execute(&m.idx, &inputs, O::Schedule(&m.pairs), f, l, &mut b()).unwrap();
        let check = |r: &R| verify(&m.idx, &inputs, r, l, &mut b()).is_ok();
        assert!(check(&r));
        accepted += 1;
        // Every coordinate must be independently bound and replay certified.
        for i in 0..r.entries.len() {
            let mutated = r.entries[i].checked_add(&x("1"), &mut b()).unwrap();
            let old = std::mem::replace(&mut r.entries[i], mutated);
            assert!(!check(&r));
            r.entries[i] = old;
            rejected += 1;
        }
        let old = r.entries.pop().unwrap();
        assert!(!check(&r));
        r.entries.push(old);
        rejected += 1;
        r.entries.push(BigInt::zero());
        assert!(!check(&r));
        r.entries.pop();
        rejected += 1;
        r.output_extents.push(1);
        assert!(!check(&r));
        r.output_extents.pop();
        rejected += 1;
        let bad = r.magnitude_bound.checked_add(&x("1"), &mut b()).unwrap();
        let old = std::mem::replace(&mut r.magnitude_bound, bad);
        assert!(!check(&r));
        r.magnitude_bound = old;
        rejected += 1;
        let bad = r.modulus_product.checked_add(&x("1"), &mut b()).unwrap();
        let old = std::mem::replace(&mut r.modulus_product, bad);
        assert!(!check(&r));
        r.modulus_product = old;
        rejected += 1;
        if !r.accepted_fields.is_empty() {
            // Removing the last sufficient prime (and recomputing the forged product)
            // leaves a product at or below 2B, so reject even if the answer is correct.
            let last = r.accepted_fields.pop().unwrap();
            let old = std::mem::replace(
                &mut r.modulus_product,
                r.accepted_fields.iter().fold(x("1"), |a, p| {
                    a.checked_mul_u64(p.modulus(), &mut b()).unwrap()
                }),
            );
            assert!(!check(&r));
            r.modulus_product = old;
            r.accepted_fields.push(last);
            rejected += 1;
            r.accepted_fields.push(last);
            assert!(!check(&r));
            r.accepted_fields.pop();
            rejected += 1;
            // A prime order is not part of certificate truth.
            r.accepted_fields.reverse();
            assert!(check(&r));
            r.accepted_fields.reverse();
            accepted += 1;
            // Add a new valid prime with the correct product: nonminimal witnesses are OK.
            if let Some(&next) = fields.iter().find(|f| !r.accepted_fields.contains(f)) {
                r.accepted_fields.push(next);
                let bad = r
                    .modulus_product
                    .checked_mul_u64(next.modulus(), &mut b())
                    .unwrap();
                let old = std::mem::replace(&mut r.modulus_product, bad);
                assert!(check(&r));
                r.modulus_product = old;
                r.accepted_fields.pop();
                accepted += 1;
            }
        } else {
            let p = PrimeField::new(101).unwrap();
            r.accepted_fields.push(p);
            assert!(!check(&r));
            r.accepted_fields.pop();
            rejected += 1;
        }
        let old = r.plan.output_entries;
        r.plan.output_entries = old + 1;
        assert!(!check(&r));
        r.plan.output_entries = old;
        rejected += 1;
        r.plan.output_labels.push(usize::MAX);
        assert!(!check(&r));
        r.plan.output_labels.pop();
        rejected += 1;
        let old = r.plan.cost.multiplications;
        r.plan.cost.multiplications = old + 1;
        assert!(!check(&r));
        r.plan.cost.multiplications = old;
        rejected += 1;
        if let Some(step) = r.plan.steps.first_mut() {
            let pair = step.pair;
            step.pair.left = usize::MAX;
            assert!(!check(&r));
            r.plan.steps[0].pair = pair;
            rejected += 1;
        }
        // Diagnostics intentionally do not establish mathematical proof.
        r.scalar_operations = u128::MAX;
        r.execution_work = usize::MAX;
        r.requested_bytes = usize::MAX;
        r.arithmetic_work = u64::MAX;
        r.arithmetic_requested_bytes = usize::MAX;
        r.plan.work_used = usize::MAX;
        assert!(check(&r));
        accepted += 1;
    }
    println!(
        "{rejected} forged certificates rejected; {accepted} valid certificates including nonminimal and diagnostic mutations accepted"
    );
}
#[test]
fn exact_constructor_and_verifier_cumulative_resource_caps() {
    let fields = primes();
    let (mut full, mut rejected, mut diagnostics) = (0, 0, 0);
    for line in include_str!("fixtures/qa15_network.txt").lines() {
        let m = TestNetwork::read(line);
        let inputs = m.inputs();
        let l = L::default();
        let f = if m.bound.is_zero() {
            &[][..]
        } else {
            fields.as_slice()
        };
        let execute_at =
            |l, b: &mut BigIntBudget| execute(&m.idx, &inputs, O::Schedule(&m.pairs), f, l, b);
        let result = execute_at(l, &mut b()).unwrap();
        let el = Limits {
            max_work: result.execution_work,
            max_bytes: result.requested_bytes,
            ..l.network.execution
        };
        let plan = m.pairs.as_slice();
        let exact = L {
            network: tensor_geometry::network_execute::DenseNetworkLimits {
                execution: el,
                planning: tensor_geometry::network_plan::NetworkPlanLimits {
                    max_work: result.plan.work_used,
                    ..l.network.planning
                },
                max_scalar_operations: result.scalar_operations,
                ..l.network
            },
            ..l
        };
        let il = BigIntLimits {
            max_work: result.arithmetic_work + 19,
            max_bytes: result.arithmetic_requested_bytes + 31,
            ..BIG
        };
        let mut ib = BigIntBudget::new(il);
        ib.charge_work(19).unwrap();
        ib.charge_bytes(31).unwrap();
        let result2 = execute(&m.idx, &inputs, O::Schedule(plan), f, exact, &mut ib).unwrap();
        assert_eq!(result, result2);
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
                execute_at(
                    L {
                        network: tensor_geometry::network_execute::DenseNetworkLimits {
                            execution,
                            ..exact.network
                        },
                        ..exact
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        if exact.network.planning.max_work > 0 {
            let planning = tensor_geometry::network_plan::NetworkPlanLimits {
                max_work: exact.network.planning.max_work - 1,
                ..exact.network.planning
            };
            assert!(
                execute_at(
                    L {
                        network: tensor_geometry::network_execute::DenseNetworkLimits {
                            planning,
                            ..exact.network
                        },
                        ..exact
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        if exact.network.max_scalar_operations > 0 {
            assert!(
                execute_at(
                    L {
                        network: tensor_geometry::network_execute::DenseNetworkLimits {
                            max_scalar_operations: exact.network.max_scalar_operations - 1,
                            ..exact.network
                        },
                        ..exact
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        for low in [
            BigIntLimits {
                max_work: result.arithmetic_work - 1,
                max_bytes: result.arithmetic_requested_bytes,
                ..BIG
            },
            BigIntLimits {
                max_work: result.arithmetic_work,
                max_bytes: result.arithmetic_requested_bytes - 1,
                ..BIG
            },
        ] {
            let mut ib = BigIntBudget::new(low);
            assert!(execute_at(exact, &mut ib).is_err());
            assert!(ib.work_used() <= low.max_work && ib.bytes_used() <= low.max_bytes);
            rejected += 1;
        }
        if !f.is_empty() {
            let mut bad = f.to_vec();
            bad.push(f[0]);
            assert!(
                execute(
                    &m.idx,
                    &inputs,
                    O::Schedule(plan),
                    &bad,
                    L {
                        max_primes: bad.len(),
                        ..l
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
            assert!(
                execute(
                    &m.idx,
                    &inputs,
                    O::Schedule(plan),
                    f,
                    L {
                        max_primes: f.len() - 1,
                        ..l
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        } else {
            let p = PrimeField::new(101).unwrap();
            assert!(execute(&m.idx, &inputs, O::Schedule(plan), &[p, p], l, &mut b()).is_err());
            rejected += 1;
        }
        // Independent verifier's reports must be exact under its own co-consumed budgets.
        let vr = verify(&m.idx, &inputs, &result, l, &mut b()).unwrap();
        let el = Limits {
            max_work: vr.execution_work,
            max_bytes: vr.requested_bytes,
            ..l.network.execution
        };
        let exact = L {
            network: tensor_geometry::network_execute::DenseNetworkLimits {
                execution: el,
                max_scalar_operations: vr.scalar_operations,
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
        let vr2 = verify(&m.idx, &inputs, &result, exact, &mut ib).unwrap();
        assert_eq!(vr, vr2);
        assert_eq!(
            (ib.work_used(), ib.bytes_used()),
            (il.max_work, il.max_bytes)
        );
        diagnostics += 1;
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
                    &m.idx,
                    &inputs,
                    &result,
                    L {
                        network: tensor_geometry::network_execute::DenseNetworkLimits {
                            execution,
                            ..exact.network
                        },
                        ..exact
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
        for low in [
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
            let mut ib = BigIntBudget::new(low);
            assert!(verify(&m.idx, &inputs, &result, exact, &mut ib).is_err());
            assert!(ib.work_used() <= low.max_work && ib.bytes_used() <= low.max_bytes);
            rejected += 1;
        }
        if vr.scalar_operations > 0 {
            assert!(
                verify(
                    &m.idx,
                    &inputs,
                    &result,
                    L {
                        network: tensor_geometry::network_execute::DenseNetworkLimits {
                            max_scalar_operations: vr.scalar_operations - 1,
                            ..exact.network
                        },
                        ..exact
                    },
                    &mut b()
                )
                .is_err()
            );
            rejected += 1;
        }
    }
    println!(
        "{full} exactly capped constructors and {diagnostics} verifiers with precharged arithmetic; {rejected} one-short or malformed-field refusals"
    );
}
