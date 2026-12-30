use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        LabeledSparseIntegerTensor, ModularSparseIntegerNetworkLimits, SparseNetworkLimits,
        SparseNetworkOrder, execute_modular_integer_sparse_network,
    },
    network_plan::NetworkIndex,
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn entries(xs: &[(usize, i128)]) -> Vec<(usize, BigInt)> {
    xs.iter()
        .map(|&(i, x)| (i, BigInt::from_i128(x, &mut budget()).unwrap()))
        .collect()
}
fn fields(xs: &[u64]) -> Vec<PrimeField> {
    xs.iter().map(|&p| PrimeField::new(p).unwrap()).collect()
}
#[test]
fn exact_support_is_union_of_different_prime_supports() {
    // At 5,7,11 exactly one different input survives. The strict modulus
    // 385 exceeds twice 167, so all three are recovered in original order.
    let a = entries(&[(1, 77), (123, -55), (99999, 35)]);
    let inputs = [LabeledSparseIntegerTensor {
        labels: &[7],
        extents: &[100000],
        entries: &a,
    }];
    let indices = [NetworkIndex {
        label: 7,
        cardinality: 100000,
    }];
    let l = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 3,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..ModularSparseIntegerNetworkLimits::default()
    };
    let r = execute_modular_integer_sparse_network(
        &indices,
        &inputs,
        SparseNetworkOrder::Greedy,
        &fields(&[5, 7, 11]),
        l,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.entries, a);
    assert_eq!(r.modulus_product.try_to_u64(), Some(385));
    assert_eq!(r.accepted_fields.len(), 3);
}
#[test]
fn huge_ambient_disconnected_product_never_densifies() {
    let m = (1i128 << 100) - 1;
    let a = entries(&[(3, m), (9999, -m)]);
    let b = entries(&[(7, m), (9987, -m)]);
    let input = [
        LabeledSparseIntegerTensor {
            labels: &[9],
            extents: &[10000],
            entries: &a,
        },
        LabeledSparseIntegerTensor {
            labels: &[5],
            extents: &[10000],
            entries: &b,
        },
    ];
    let indices = [
        NetworkIndex {
            label: 5,
            cardinality: 10000,
        },
        NetworkIndex {
            label: 9,
            cardinality: 10000,
        },
    ];
    let l = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 16,
                max_bytes: 64000,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..ModularSparseIntegerNetworkLimits::default()
    };
    let r = execute_modular_integer_sparse_network(
        &indices,
        &input,
        SparseNetworkOrder::Greedy,
        &fields(&[
            18446744073709551557,
            18446744073709551533,
            18446744073709551521,
            18446744073709551437,
        ]),
        l,
        &mut budget(),
    )
    .unwrap();
    let mut expected = Vec::new();
    for (j, bv) in &b {
        for (i, av) in &a {
            expected.push((j * 10000 + i, av.checked_mul(bv, &mut budget()).unwrap()));
        }
    }
    assert_eq!(r.entries, expected);
    assert!(r.entries.iter().all(|(_, v)| v.try_to_i128().is_none()));
    assert_eq!(r.plan.output_entries, 100000000);
    assert_eq!(r.plan.output_labels, [5, 9]);
}
#[test]
fn zero_support_can_be_proved_by_cancellation_in_all_fields() {
    let a = entries(&[(0, 1), (1, 1)]);
    let b = entries(&[(0, 1), (1, -1)]);
    let input = [
        LabeledSparseIntegerTensor {
            labels: &[0],
            extents: &[2],
            entries: &a,
        },
        LabeledSparseIntegerTensor {
            labels: &[0],
            extents: &[2],
            entries: &b,
        },
    ];
    let r = execute_modular_integer_sparse_network(
        &[NetworkIndex {
            label: 0,
            cardinality: 2,
        }],
        &input,
        SparseNetworkOrder::Greedy,
        &fields(&[11]),
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert!(r.entries.is_empty());
    assert_eq!(r.modulus_product.try_to_u64(), Some(11));
    assert_eq!(r.accepted_fields.len(), 1);
}

#[test]
fn independent_verification_rejects_missing_extra_and_moved_support() {
    use tensor_geometry::explicit::Error;
    use tensor_geometry::network_execute::{
        ModularIntegerNetworkError as E, verify_modular_integer_sparse_network,
    };
    let a = entries(&[(1, 77), (123, -55), (99999, 35)]);
    let inputs = [LabeledSparseIntegerTensor {
        labels: &[7],
        extents: &[100000],
        entries: &a,
    }];
    let indices = [NetworkIndex {
        label: 7,
        cardinality: 100000,
    }];
    let l = ModularSparseIntegerNetworkLimits::default();
    let p = fields(&[5, 7, 11]);
    let run = || {
        execute_modular_integer_sparse_network(
            &indices,
            &inputs,
            SparseNetworkOrder::Greedy,
            &p,
            l,
            &mut budget(),
        )
        .unwrap()
    };
    let verify =
        |r: &_| verify_modular_integer_sparse_network(&indices, &inputs, r, l, &mut budget());
    let mut r = run();
    verify(&r).unwrap();
    r.entries.remove(0);
    assert!(matches!(
        verify(&r),
        Err(E::ResidueMismatch { coordinate: 1, .. })
    ));
    let mut r = run();
    r.entries[1].0 = 124;
    assert!(matches!(
        verify(&r),
        Err(E::ResidueMismatch {
            coordinate: 123,
            ..
        })
    ));
    let mut r = run();
    r.entries
        .insert(1, (2, BigInt::from_u64(1, &mut budget()).unwrap()));
    assert!(matches!(
        verify(&r),
        Err(E::ResidueMismatch { coordinate: 2, .. })
    ));
    let mut r = run();
    r.entries[1].1 = BigInt::zero();
    assert_eq!(
        verify(&r).unwrap_err(),
        E::Storage(Error::ExplicitZero(123))
    );
    let mut r = run();
    r.entries[1].0 = 1;
    assert_eq!(
        verify(&r).unwrap_err(),
        E::Storage(Error::DuplicateCoordinate(1))
    );
    let mut r = run();
    r.entries[1].0 = 0;
    assert!(matches!(
        verify(&r),
        Err(E::Storage(Error::UnsortedCoordinate { .. }))
    ));
    let mut r = run();
    r.magnitude_bound = BigInt::zero();
    assert_eq!(verify(&r).unwrap_err(), E::MagnitudeBoundMismatch);
    let mut r = run();
    r.modulus_product = BigInt::zero();
    assert_eq!(verify(&r).unwrap_err(), E::ModulusProductMismatch);
    let mut r = run();
    r.accepted_fields.clear();
    r.modulus_product = BigInt::from_u64(1, &mut budget()).unwrap();
    assert_eq!(verify(&r).unwrap_err(), E::InsufficientModulus);
    let mut r = run();
    r.plan.output_labels.clear();
    assert_eq!(verify(&r).unwrap_err(), E::PlanMismatch);
    let mut r = run();
    r.accepted_fields.reverse();
    verify(&r).unwrap();
    // Independently computed counters are returned rather than trusting
    // untrusted report diagnostics.
    r.multiplied_pairs = u128::MAX;
    r.execution_work = usize::MAX;
    verify(&r).unwrap();
}

#[test]
fn sparse_envelope_matches_dense_and_does_not_allocate_ambient_groups() {
    use tensor_geometry::network_execute::{
        DenseNetworkOrder, LabeledIntegerTensor, ModularIntegerNetworkLimits,
        execute_modular_integer_dense_network, verify_modular_integer_sparse_network,
    };
    let aa = [1, 0, 3, -4, 0, 0];
    let bb = [7, 0, -1, 5, 0, 2];
    let da: Vec<_> = aa
        .into_iter()
        .map(|v| BigInt::from_i128(v, &mut budget()).unwrap())
        .collect();
    let db: Vec<_> = bb
        .into_iter()
        .map(|v| BigInt::from_i128(v, &mut budget()).unwrap())
        .collect();
    let sa = entries(&[(0, 1), (2, 3), (3, -4)]);
    let sb = entries(&[(0, 7), (2, -1), (3, 5), (5, 2)]);
    let labels = [
        NetworkIndex {
            label: 0,
            cardinality: 2,
        },
        NetworkIndex {
            label: 1,
            cardinality: 3,
        },
        NetworkIndex {
            label: 2,
            cardinality: 2,
        },
    ];
    let dense = [
        LabeledIntegerTensor {
            labels: &[0, 1],
            extents: &[2, 3],
            entries: &da,
        },
        LabeledIntegerTensor {
            labels: &[1, 2],
            extents: &[3, 2],
            entries: &db,
        },
    ];
    let sparse = [
        LabeledSparseIntegerTensor {
            labels: &[0, 1],
            extents: &[2, 3],
            entries: &sa,
        },
        LabeledSparseIntegerTensor {
            labels: &[1, 2],
            extents: &[3, 2],
            entries: &sb,
        },
    ];
    let p = fields(&[3, 5, 7, 11, 101]);
    let d = execute_modular_integer_dense_network(
        &labels,
        &dense,
        DenseNetworkOrder::Greedy,
        &p,
        ModularIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    let s = execute_modular_integer_sparse_network(
        &labels,
        &sparse,
        SparseNetworkOrder::Greedy,
        &p,
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(s.magnitude_bound, d.magnitude_bound);
    assert_eq!(s.modulus_product, d.modulus_product);
    assert_eq!(
        s.entries,
        d.entries
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .collect::<Vec<_>>()
    );

    // Huge ambient owned labels; only two stored grouping keys should ever
    // be allocated under a very small explicit entry limit.
    let a = entries(&[(17 * 10000 + 7, 2), (9999 * 10000 + 9999, -3)]);
    let b = entries(&[(7, 5), (9999, 7)]);
    let input = [
        LabeledSparseIntegerTensor {
            labels: &[0, 1],
            extents: &[10000, 10000],
            entries: &a,
        },
        LabeledSparseIntegerTensor {
            labels: &[1],
            extents: &[10000],
            entries: &b,
        },
    ];
    let labels = [
        NetworkIndex {
            label: 0,
            cardinality: 10000,
        },
        NetworkIndex {
            label: 1,
            cardinality: 10000,
        },
    ];
    let l = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 8,
                max_bytes: 64000,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..ModularSparseIntegerNetworkLimits::default()
    };
    let r = execute_modular_integer_sparse_network(
        &labels,
        &input,
        SparseNetworkOrder::Greedy,
        &fields(&[101]),
        l,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.entries, entries(&[(17, 10), (9999, -21)]));
    assert_eq!(r.magnitude_bound.try_to_u64(), Some(35));
    verify_modular_integer_sparse_network(&labels, &input, &r, l, &mut budget()).unwrap();
}

#[test]
fn sparse_union_entry_cap_and_exact_cumulative_limits() {
    use tensor_geometry::explicit::{Error, Resource};
    use tensor_geometry::network_execute::{
        ModularIntegerNetworkError as E, verify_modular_integer_sparse_network,
    };
    let a = entries(&[(1, 5), (100, 7), (999, 1)]);
    let b = entries(&[(2, 11), (200, 13), (999, 1)]);
    let input = [
        LabeledSparseIntegerTensor {
            labels: &[0],
            extents: &[1000],
            entries: &a,
        },
        LabeledSparseIntegerTensor {
            labels: &[1],
            extents: &[1000],
            entries: &b,
        },
    ];
    let labels = [
        NetworkIndex {
            label: 0,
            cardinality: 1000,
        },
        NetworkIndex {
            label: 1,
            cardinality: 1000,
        },
    ];
    let p = fields(&[5, 7, 11, 13]);
    let l = ModularSparseIntegerNetworkLimits::default();
    let il = BigIntLimits::default();
    let run = |l, il| {
        execute_modular_integer_sparse_network(
            &labels,
            &input,
            SparseNetworkOrder::Greedy,
            &p,
            l,
            &mut BigIntBudget::new(il),
        )
    };
    let r = run(l, il).unwrap();
    assert_eq!(r.entries.len(), 9);
    assert_eq!(r.accepted_fields.len(), 3);
    // Each observed field has only six stored outputs, but the union has
    // nine. Refuse before the union's larger output buffer is allocated.
    let low = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 6,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..l
    };
    assert_eq!(
        run(low, il).unwrap_err(),
        E::Storage(Error::LimitExceeded(Resource::Entries))
    );

    let exact = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: r.execution_work,
                max_bytes: r.requested_bytes,
                ..l.network.execution
            },
            ..l.network
        },
        ..l
    };
    let exact_i = BigIntLimits {
        max_work: r.arithmetic_work,
        max_bytes: r.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(run(exact, exact_i).unwrap(), r);
    let work = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: r.execution_work - 1,
                ..exact.network.execution
            },
            ..exact.network
        },
        ..exact
    };
    let bytes = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_bytes: r.requested_bytes - 1,
                ..exact.network.execution
            },
            ..exact.network
        },
        ..exact
    };
    assert!(run(work, exact_i).is_err());
    assert!(run(bytes, exact_i).is_err());
    assert!(
        run(
            exact,
            BigIntLimits {
                max_work: r.arithmetic_work - 1,
                ..exact_i
            }
        )
        .is_err()
    );
    assert!(
        run(
            exact,
            BigIntLimits {
                max_bytes: r.arithmetic_requested_bytes - 1,
                ..exact_i
            }
        )
        .is_err()
    );

    let verify = |l, il| {
        verify_modular_integer_sparse_network(&labels, &input, &r, l, &mut BigIntBudget::new(il))
    };
    let v = verify(l, il).unwrap();
    let exact = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: v.execution_work,
                max_bytes: v.requested_bytes,
                ..l.network.execution
            },
            ..l.network
        },
        ..l
    };
    let exact_i = BigIntLimits {
        max_work: v.arithmetic_work,
        max_bytes: v.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(verify(exact, exact_i).unwrap(), v);
    assert!(
        verify(
            ModularSparseIntegerNetworkLimits {
                network: SparseNetworkLimits {
                    execution: Limits {
                        max_work: v.execution_work - 1,
                        ..exact.network.execution
                    },
                    ..exact.network
                },
                ..exact
            },
            exact_i
        )
        .is_err()
    );
    assert!(
        verify(
            ModularSparseIntegerNetworkLimits {
                network: SparseNetworkLimits {
                    execution: Limits {
                        max_bytes: v.requested_bytes - 1,
                        ..exact.network.execution
                    },
                    ..exact.network
                },
                ..exact
            },
            exact_i
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_work: v.arithmetic_work - 1,
                ..exact_i
            }
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_bytes: v.arithmetic_requested_bytes - 1,
                ..exact_i
            }
        )
        .is_err()
    );
}
