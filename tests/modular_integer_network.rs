use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Error, Limits, PrimeField},
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, LabeledIntegerTensor,
        ModularIntegerNetworkError as E, ModularIntegerNetworkLimits,
        execute_modular_integer_dense_network,
    },
    network_plan::{NetworkIndex, NetworkPair},
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn ints(v: &[i128]) -> Vec<BigInt> {
    v.iter()
        .map(|&x| BigInt::from_i128(x, &mut budget()).unwrap())
        .collect()
}
fn fields() -> Vec<PrimeField> {
    [
        2,
        3,
        7,
        17,
        101,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
    ]
    .into_iter()
    .map(|p| PrimeField::new(p).unwrap())
    .collect()
}
fn index(label: usize, cardinality: u64) -> NetworkIndex {
    NetworkIndex { label, cardinality }
}
#[test]
fn three_factor_wide_exact_contraction() {
    // All positives/negatives independently evaluated by a direct triple-index sum.
    let m = (1_i128 << 63) - 1;
    let a = ints(&[m, -m, 0, m]);
    let b = ints(&[m, m, -m, m]);
    let c = ints(&[m, 0, m, -m]);
    let input = [
        LabeledIntegerTensor {
            labels: &[8, 19],
            extents: &[2, 2],
            entries: &a,
        },
        LabeledIntegerTensor {
            labels: &[19, 7],
            extents: &[2, 2],
            entries: &b,
        },
        LabeledIntegerTensor {
            labels: &[7, 2],
            extents: &[2, 2],
            entries: &c,
        },
    ];
    let indices = [index(2, 2), index(7, 2), index(19, 2), index(8, 2)];
    let result = execute_modular_integer_dense_network(
        &indices,
        &input,
        DenseNetworkOrder::Greedy,
        &fields(),
        ModularIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    let mut exact = budget();
    let mut expected = Vec::new();
    for l in 0..2 {
        for i in 0..2 {
            let mut sum = BigInt::zero();
            for j in 0..2 {
                for k in 0..2 {
                    let term = a[i * 2 + j]
                        .checked_mul(&b[j * 2 + k], &mut exact)
                        .unwrap()
                        .checked_mul(&c[k * 2 + l], &mut exact)
                        .unwrap();
                    sum = sum.checked_add(&term, &mut exact).unwrap();
                }
            }
            expected.push(sum);
        }
    }
    assert_eq!(result.entries, expected);
    assert_eq!(result.plan.output_labels, [2, 8]);
    assert!(result.entries.iter().any(|v| v.try_to_i128().is_none()));
    let other = [
        NetworkPair { left: 1, right: 2 },
        NetworkPair { left: 0, right: 3 },
    ];
    let replay = execute_modular_integer_dense_network(
        &indices,
        &input,
        DenseNetworkOrder::Schedule(&other),
        &fields(),
        ModularIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(replay.entries, result.entries);
}
#[test]
fn zero_shortcut_and_shape_and_field_checks() {
    let a = ints(&[0, 0]);
    let b = ints(&[9, 8]);
    let indices = [index(1, 2)];
    let input = [
        LabeledIntegerTensor {
            labels: &[1],
            extents: &[2],
            entries: &a,
        },
        LabeledIntegerTensor {
            labels: &[1],
            extents: &[2],
            entries: &b,
        },
    ];
    let run = |inputs: &[LabeledIntegerTensor<'_>], fields: &[PrimeField], limits| {
        execute_modular_integer_dense_network(
            &indices,
            inputs,
            DenseNetworkOrder::Greedy,
            fields,
            limits,
            &mut budget(),
        )
    };
    let l = ModularIntegerNetworkLimits::default();
    let result = run(&input, &[], l).unwrap();
    assert_eq!(result.entries, ints(&[0]));
    assert_eq!(result.accepted_fields.len(), 0);
    assert_eq!(result.scalar_operations, 0);
    assert_eq!(result.modulus_product.try_to_u64(), Some(1));
    let p = PrimeField::new(101).unwrap();
    assert_eq!(run(&input, &[p, p], l).unwrap_err(), E::DuplicatePrime(101));
    let bad = [
        LabeledIntegerTensor {
            extents: &[3],
            ..input[0]
        },
        input[1],
    ];
    assert!(matches!(
        run(&bad, &[], l),
        Err(E::Storage(Error::EntryCountMismatch { .. }))
    ));
    let nonzero = [
        LabeledIntegerTensor {
            entries: &b,
            ..input[0]
        },
        input[1],
    ];
    assert_eq!(run(&nonzero, &[], l).unwrap_err(), E::InsufficientModulus);
    let l = ModularIntegerNetworkLimits {
        network: DenseNetworkLimits {
            execution: Limits {
                max_entries: 1,
                ..Limits::default()
            },
            ..l.network
        },
        ..l
    };
    assert!(run(&input, &[], l).is_err());
}

#[test]
fn independent_input_bound_verification_rejects_forged_evidence() {
    use tensor_geometry::network_execute::verify_modular_integer_dense_network;
    let a = ints(&[3, -4, 8, -2]);
    let b = ints(&[6, -5]);
    let input = [
        LabeledIntegerTensor {
            labels: &[5, 3],
            extents: &[2, 2],
            entries: &a,
        },
        LabeledIntegerTensor {
            labels: &[3],
            extents: &[2],
            entries: &b,
        },
    ];
    let indices = [index(3, 2), index(5, 2)];
    let l = ModularIntegerNetworkLimits::default();
    let run = || {
        execute_modular_integer_dense_network(
            &indices,
            &input,
            DenseNetworkOrder::Greedy,
            &fields(),
            l,
            &mut budget(),
        )
        .unwrap()
    };
    let verify = |candidate: &_| {
        verify_modular_integer_dense_network(&indices, &input, candidate, l, &mut budget())
    };
    let mut r = run();
    verify(&r).unwrap();
    assert_eq!(r.entries, ints(&[38, 58]));
    r.entries[0] = ints(&[39]).pop().unwrap();
    assert!(matches!(
        verify(&r),
        Err(E::ResidueMismatch { coordinate: 0, .. })
    ));
    let mut r = run();
    r.magnitude_bound = BigInt::zero();
    assert_eq!(verify(&r).unwrap_err(), E::MagnitudeBoundMismatch);
    let mut r = run();
    r.modulus_product = BigInt::zero();
    assert_eq!(verify(&r).unwrap_err(), E::ModulusProductMismatch);
    let mut r = run();
    r.output_extents.clear();
    assert_eq!(verify(&r).unwrap_err(), E::OutputShapeMismatch);
    let mut r = run();
    r.plan.cost.additions += 1;
    assert_eq!(verify(&r).unwrap_err(), E::PlanMismatch);
    let mut r = run();
    r.accepted_fields.push(r.accepted_fields[0]);
    assert!(matches!(verify(&r), Err(E::DuplicatePrime(_))));
    let mut r = run();
    r.entries[1] = ints(&[1000000]).pop().unwrap();
    assert_eq!(
        verify(&r).unwrap_err(),
        E::CoordinateOutOfBound { coordinate: 1 }
    );
    let mut r = run();
    r.accepted_fields.clear();
    r.modulus_product = ints(&[1]).pop().unwrap();
    assert_eq!(verify(&r).unwrap_err(), E::InsufficientModulus);
    // Diagnostics are not part of the mathematical witness.
    let mut r = run();
    r.plan.work_used = usize::MAX;
    r.execution_work = usize::MAX;
    r.scalar_operations = u128::MAX;
    verify(&r).unwrap();
}

#[test]
fn zero_shortcut_cannot_bypass_intermediate_order_admission() {
    let zero = ints(&[0]);
    let one = ints(&[1]);
    let input = [
        LabeledIntegerTensor {
            labels: &[0, 1],
            extents: &[1, 1],
            entries: &zero,
        },
        LabeledIntegerTensor {
            labels: &[1, 2],
            extents: &[1, 1],
            entries: &one,
        },
        LabeledIntegerTensor {
            labels: &[2, 3],
            extents: &[1, 1],
            entries: &one,
        },
        LabeledIntegerTensor {
            labels: &[3, 4],
            extents: &[1, 1],
            entries: &one,
        },
    ];
    let indices = [
        index(0, 1),
        index(1, 1),
        index(2, 1),
        index(3, 1),
        index(4, 1),
    ];
    let schedule = [
        NetworkPair { left: 0, right: 2 },
        NetworkPair { left: 1, right: 4 },
        NetworkPair { left: 3, right: 5 },
    ];
    let l = ModularIntegerNetworkLimits {
        network: DenseNetworkLimits {
            execution: Limits {
                max_order: 2,
                ..Limits::default()
            },
            ..DenseNetworkLimits::default()
        },
        ..ModularIntegerNetworkLimits::default()
    };
    assert_eq!(
        execute_modular_integer_dense_network(
            &indices,
            &input,
            DenseNetworkOrder::Schedule(&schedule),
            &[],
            l,
            &mut budget()
        )
        .unwrap_err(),
        E::Storage(Error::LimitExceeded(
            tensor_geometry::explicit::Resource::Order
        ))
    );
    assert!(
        execute_modular_integer_dense_network(
            &indices,
            &input,
            DenseNetworkOrder::Greedy,
            &[],
            l,
            &mut budget()
        )
        .is_ok()
    );
}

#[test]
fn oriented_envelope_bound_avoids_excess_primes_for_dense_outputs() {
    // All four summed coordinates contribute 1. The old factor-L1 bound
    // was 16*16=256, while the oriented envelope is exact at 4.
    let a = ints(&[1; 16]);
    let b = ints(&[-1; 16]);
    let input = [
        LabeledIntegerTensor {
            labels: &[9, 3],
            extents: &[4, 4],
            entries: &a,
        },
        LabeledIntegerTensor {
            labels: &[3, 1],
            extents: &[4, 4],
            entries: &b,
        },
    ];
    let indices = [index(1, 4), index(3, 4), index(9, 4)];
    let field = [PrimeField::new(11).unwrap()];
    let l = ModularIntegerNetworkLimits::default();
    let r = execute_modular_integer_dense_network(
        &indices,
        &input,
        DenseNetworkOrder::Greedy,
        &field,
        l,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.magnitude_bound.try_to_u64(), Some(4));
    assert_eq!(r.accepted_fields, field);
    assert_eq!(r.entries, ints(&[-4; 16]));
    tensor_geometry::network_execute::verify_modular_integer_dense_network(
        &indices,
        &input,
        &r,
        l,
        &mut budget(),
    )
    .unwrap();
    // In a disconnected network no labels are summed: the bound is just
    // the product of factor maxima, not the product of their L1 norms.
    let a = ints(&[-1, 3]);
    let b = ints(&[-2, 5, 4]);
    let input = [
        LabeledIntegerTensor {
            labels: &[9],
            extents: &[2],
            entries: &a,
        },
        LabeledIntegerTensor {
            labels: &[3],
            extents: &[3],
            entries: &b,
        },
    ];
    let indices = [index(3, 3), index(9, 2)];
    let r = execute_modular_integer_dense_network(
        &indices,
        &input,
        DenseNetworkOrder::Greedy,
        &fields(),
        l,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.magnitude_bound.try_to_u64(), Some(15));
    assert_eq!(r.entries, ints(&[2, -6, -5, 15, -4, 12]));
}
