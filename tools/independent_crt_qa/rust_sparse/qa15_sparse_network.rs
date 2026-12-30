use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        LabeledSparseIntegerTensor as T, ModularSparseIntegerNetworkLimits as L,
        SparseNetworkLimits, SparseNetworkOrder as O,
        execute_modular_integer_sparse_network as execute,
        verify_modular_integer_sparse_network as verify,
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
#[test]
fn sparse_graph_oracle_and_certificate_replay() {
    let p = primes();
    let mut q = p.clone();
    q.reverse();
    let (mut solves, mut coords, mut beyond, mut zero, mut forged) = (0, 0, 0, 0, 0);
    for line in include_str!("fixtures/qa15_network.txt").lines() {
        let f = line.split('|').collect::<Vec<_>>();
        let idx = uu(f[0])
            .into_iter()
            .zip(uu(f[1]))
            .map(|(label, e)| NetworkIndex {
                label,
                cardinality: e as u64,
            })
            .collect::<Vec<_>>();
        let labels = f[2].split(';').map(uu).collect::<Vec<_>>();
        let extents = f[3].split(';').map(uu).collect::<Vec<_>>();
        let data = f[4]
            .split(';')
            .map(|v| {
                xx(v)
                    .into_iter()
                    .enumerate()
                    .filter(|x| !x.1.is_zero())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let out_labels = uu(f[5]);
        let out_extents = uu(f[6]);
        let expected = xx(f[7])
            .into_iter()
            .enumerate()
            .filter(|x| !x.1.is_zero())
            .collect::<Vec<_>>();
        let pairs = if f[9].is_empty() {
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
                .collect::<Vec<_>>()
        };
        let inputs = labels
            .iter()
            .zip(&extents)
            .zip(&data)
            .map(|((labels, extents), entries)| T {
                labels,
                extents,
                entries,
            })
            .collect::<Vec<_>>();
        for fields in [&p, &q] {
            let fields = if data.iter().any(|a| a.is_empty()) {
                &[][..]
            } else {
                fields.as_slice()
            };
            for order in [O::Greedy, O::Schedule(&pairs)] {
                let mut r = execute(&idx, &inputs, order, fields, L::default(), &mut b()).unwrap();
                assert_eq!(r.plan.output_labels, out_labels);
                assert_eq!(r.output_extents, out_extents);
                assert_eq!(r.entries, expected);
                assert!(
                    r.modulus_product > r.magnitude_bound.checked_mul_u64(2, &mut b()).unwrap()
                );
                assert_eq!(r.accepted_fields, fields[..r.accepted_fields.len()]);
                verify(&idx, &inputs, &r, L::default(), &mut b()).unwrap();
                let replay = execute(
                    &idx,
                    &inputs,
                    O::Plan(&r.plan),
                    fields,
                    L::default(),
                    &mut b(),
                )
                .unwrap();
                assert_eq!(replay.entries, expected);
                solves += 2;
                coords += r.entries.len() * 2;
                beyond += r
                    .entries
                    .iter()
                    .filter(|x| x.1.try_to_i128().is_none())
                    .count()
                    * 2;
                zero += if r.magnitude_bound.is_zero() { 2 } else { 0 };
                if let Some(old) = r.entries.pop() {
                    assert!(verify(&idx, &inputs, &r, L::default(), &mut b()).is_err());
                    r.entries.push(old);
                    forged += 1;
                }
                if !r.entries.is_empty() {
                    let old = std::mem::replace(&mut r.entries[0].1, BigInt::zero());
                    assert!(verify(&idx, &inputs, &r, L::default(), &mut b()).is_err());
                    r.entries[0].1 = old;
                    forged += 1;
                }
            }
        }
    }
    println!(
        "{solves} sparse graph executions, {coords} nonzero output coordinates ({beyond} beyond i128), {zero} zero-bound, {forged} missing/zero-entry forged certificates refused"
    );
}
#[test]
fn support_union_backfill_and_large_ambient_no_densification() {
    // One sparse tensor, three output coordinates vanish under different primes.
    // 6 vanishes at 2,3; 10 vanishes at 2,5; 15 vanishes at 3,5.
    let labels = [27];
    let extents = [1000];
    let data = [(3, x("6")), (503, x("10")), (999, x("15"))];
    let idx = [NetworkIndex {
        label: 27,
        cardinality: 1000,
    }];
    let input = [T {
        labels: &labels,
        extents: &extents,
        entries: &data,
    }];
    let fields = [2, 3, 5, 7, 11].map(|x| PrimeField::new(x).unwrap());
    let l = L {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 100,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..L::default()
    };
    let r = execute(&idx, &input, O::Greedy, &fields, l, &mut b()).unwrap();
    assert_eq!(r.entries, data);
    verify(&idx, &input, &r, l, &mut b()).unwrap();
    if usize::BITS >= 64 {
        let idx = [
            NetworkIndex {
                label: 3,
                cardinality: 1_000_000_000,
            },
            NetworkIndex {
                label: 10,
                cardinality: 1_000_000_000,
            },
        ];
        let e = [1_000_000_000usize];
        let a = [(999_999_999, x("18446744073709551615"))];
        let z = [(999_999_998, x("-18446744073709551615"))];
        let input = [
            T {
                labels: &[3],
                extents: &e,
                entries: &a,
            },
            T {
                labels: &[10],
                extents: &e,
                entries: &z,
            },
        ];
        let r = execute(&idx, &input, O::Greedy, &primes(), l, &mut b()).unwrap();
        assert_eq!(r.output_extents, [1_000_000_000usize, 1_000_000_000]);
        assert_eq!(r.entries.len(), 1);
        assert_eq!(r.entries[0].0, 999_999_999_999_999_998usize);
        assert_eq!(
            r.entries[0].1,
            x("-340282366920938463426481119284349108225")
        );
        verify(&idx, &input, &r, l, &mut b()).unwrap();
    }
    println!(
        "Disjoint modular supports recovered; 10^18 ambient positions with one >i128 exact output and max_entries=100."
    );
}
#[test]
fn sparse_budget_counters_admit_exact_cutoffs_only() {
    let idx = [
        NetworkIndex {
            label: 7,
            cardinality: 10_000,
        },
        NetworkIndex {
            label: 9,
            cardinality: 3,
        },
        NetworkIndex {
            label: 11,
            cardinality: 10_000,
        },
    ];
    let a = [
        (1, x("18446744073709551615")),
        (5, x("-3")),
        (29999, x("18446744073709551615")),
    ];
    let z = [
        (0, x("2")),
        (10000, x("-18446744073709551615")),
        (29999, x("4")),
    ];
    let ae = [10000, 3];
    let be = [3, 10000];
    let al = [7, 9];
    let bl = [9, 11];
    let input = [
        T {
            labels: &al,
            extents: &ae,
            entries: &a,
        },
        T {
            labels: &bl,
            extents: &be,
            entries: &z,
        },
    ];
    let fields = primes();
    let l = L {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 100,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..L::default()
    };
    let r = execute(&idx, &input, O::Greedy, &fields, l, &mut b()).unwrap();
    assert!(r.entries.len() > 1);
    assert!(r.accepted_fields.len() > 1);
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
    let mut ib = BigIntBudget::new(BigIntLimits {
        max_work: r.arithmetic_work + 19,
        max_bytes: r.arithmetic_requested_bytes + 31,
        ..BIG
    });
    ib.charge_work(19).unwrap();
    ib.charge_bytes(31).unwrap();
    let again = execute(&idx, &input, O::Greedy, &fields, exact, &mut ib).unwrap();
    assert_eq!(r, again);
    assert_eq!(
        (ib.work_used(), ib.bytes_used()),
        (r.arithmetic_work + 19, r.arithmetic_requested_bytes + 31)
    );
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
                &idx,
                &input,
                O::Greedy,
                &fields,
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
        assert!(
            execute(
                &idx,
                &input,
                O::Greedy,
                &fields,
                exact,
                &mut BigIntBudget::new(il)
            )
            .is_err()
        );
    }
    let vr = verify(&idx, &input, &r, l, &mut b()).unwrap();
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
    let mut ib = BigIntBudget::new(BigIntLimits {
        max_work: vr.arithmetic_work + 19,
        max_bytes: vr.arithmetic_requested_bytes + 31,
        ..BIG
    });
    ib.charge_work(19).unwrap();
    ib.charge_bytes(31).unwrap();
    assert_eq!(vr, verify(&idx, &input, &r, exact, &mut ib).unwrap());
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
                &idx,
                &input,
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
        assert!(verify(&idx, &input, &r, exact, &mut BigIntBudget::new(il)).is_err());
    }
    println!(
        "Sparse constructor and verifier exact precharged caps, eight one-short refusals, 10^8 ambient positions."
    );
}
