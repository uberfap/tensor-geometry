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
