use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder as O, LabeledIntegerTensor as T,
        ModularIntegerNetworkLimits as L, execute_modular_integer_dense_network as execute,
        verify_modular_integer_dense_network as verify,
    },
    network_plan::{NetworkIndex, NetworkPair},
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
#[test]
fn zero_shortcut_checks_intermediate_order_limit() {
    // Four rank-two tensors on a chain. All indices unit extent but #0 + #2
    // creates a rank-four outer product, violating max_order=2.
    let idx = (0..5)
        .map(|label| NetworkIndex {
            label,
            cardinality: 1,
        })
        .collect::<Vec<_>>();
    let labels = [[0, 1], [1, 2], [2, 3], [3, 4]];
    let shape = [1, 1];
    let zero = [BigInt::zero()];
    let one = [BigInt::from_u64(1, &mut b()).unwrap()];
    let mut inputs = labels
        .iter()
        .map(|labels| T {
            labels,
            extents: &shape,
            entries: &one,
        })
        .collect::<Vec<_>>();
    let pairs = [
        NetworkPair { left: 0, right: 2 },
        NetworkPair { left: 4, right: 1 },
        NetworkPair { left: 5, right: 3 },
    ];
    let p = [PrimeField::new(3).unwrap()];
    let l = L {
        network: DenseNetworkLimits {
            execution: Limits {
                max_order: 2,
                ..Limits::default()
            },
            ..DenseNetworkLimits::default()
        },
        ..L::default()
    };
    let nonzero = execute(&idx, &inputs, O::Schedule(&pairs), &p, l, &mut b());
    inputs[0].entries = &zero;
    let zero = execute(&idx, &inputs, O::Schedule(&pairs), &[], l, &mut b());
    println!("nonzero result={nonzero:?}, zero result={zero:?}");
    assert!(nonzero.is_err());
    // Both paths must reject the same intermediate-rank cap.
    assert!(zero.is_err());
    let full = execute(
        &idx,
        &inputs,
        O::Schedule(&pairs),
        &[],
        L::default(),
        &mut b(),
    )
    .unwrap();
    assert!(verify(&idx, &inputs, &full, l, &mut b()).is_err());
    verify(&idx, &inputs, &full, L::default(), &mut b()).unwrap();
}
