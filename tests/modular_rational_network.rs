use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    network_execute::{
        ExactNetworkEntries, LabeledExactTensor, ModularSparseIntegerNetworkLimits,
        SparseNetworkOrder, execute_modular_rational_network,
    },
    network_plan::NetworkIndex,
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn ints(v: &[i128]) -> Vec<BigInt> {
    v.iter()
        .map(|&x| BigInt::from_i128(x, &mut budget()).unwrap())
        .collect()
}
fn rats(v: &[(i128, i128)]) -> Vec<BigRational> {
    v.iter()
        .map(|&(n, d)| BigRational::from_i128(n, d, &mut budget()).unwrap())
        .collect()
}
fn si(v: &[(usize, i128)]) -> Vec<(usize, BigInt)> {
    v.iter()
        .map(|&(i, x)| (i, BigInt::from_i128(x, &mut budget()).unwrap()))
        .collect()
}
fn sr(v: &[(usize, i128, i128)]) -> Vec<(usize, BigRational)> {
    v.iter()
        .map(|&(i, n, d)| (i, BigRational::from_i128(n, d, &mut budget()).unwrap()))
        .collect()
}
fn field(p: u64) -> PrimeField {
    PrimeField::new(p).unwrap()
}
#[test]
fn all_four_storage_kinds_clear_to_primitive_integer_network() {
    // dot([2/3,-4/3], [6,3]) = 0, plus another independent dot
    // giving the zero scalar. More useful: nonzero first factor dot below.
    let a = rats(&[(2, 3), (-4, 3)]);
    let b = ints(&[6, 9]); // primitive [2,3], content 3
    let c = sr(&[(0, 5, 7), (2, -10, 7)]);
    let d = si(&[(0, 14), (2, -21)]);
    let inputs = [
        LabeledExactTensor {
            labels: &[0],
            extents: &[2],
            entries: ExactNetworkEntries::DenseRational(&a),
        },
        LabeledExactTensor {
            labels: &[0],
            extents: &[2],
            entries: ExactNetworkEntries::DenseInteger(&b),
        },
        LabeledExactTensor {
            labels: &[1],
            extents: &[3],
            entries: ExactNetworkEntries::SparseRational(&c),
        },
        LabeledExactTensor {
            labels: &[1],
            extents: &[3],
            entries: ExactNetworkEntries::SparseInteger(&d),
        },
    ];
    let labels = [
        NetworkIndex {
            label: 0,
            cardinality: 2,
        },
        NetworkIndex {
            label: 1,
            cardinality: 3,
        },
    ];
    let r = execute_modular_rational_network(
        &labels,
        &inputs,
        SparseNetworkOrder::Greedy,
        &[field(101), field(103)],
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    // Primitive first dot: 2-6=-4. Primitive second: 2+6=8.
    assert_eq!(r.numerator.entries, si(&[(0, -32)]));
    assert_eq!(r.scales, rats(&[(2, 3), (3, 1), (5, 7), (7, 1)]));
    assert!(r.execution_work > r.numerator.execution_work);
}
#[test]
fn scalar_content_avoids_large_prime_precision() {
    let big = (1i128 << 120) - 1;
    let a = ints(&[big]);
    let b = rats(&[(1, big)]);
    let inputs = [
        LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseInteger(&a),
        },
        LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&b),
        },
    ];
    let r = execute_modular_rational_network(
        &[],
        &inputs,
        SparseNetworkOrder::Greedy,
        &[field(3)],
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(r.numerator.entries, si(&[(0, 1)]));
    assert_eq!(r.scales, rats(&[(big, 1), (1, big)]));
}
#[test]
fn zero_shortcut_still_checks_every_mixed_input() {
    let zero = rats(&[(0, 1)]);
    let huge = ints(&[1i128 << 100]);
    let input = [
        LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&zero),
        },
        LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseInteger(&huge),
        },
    ];
    let r = execute_modular_rational_network(
        &[],
        &input,
        SparseNetworkOrder::Greedy,
        &[],
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert!(r.numerator.entries.is_empty());
    assert_eq!(r.scales, rats(&[(1, 1), (1, 1)]));
    let mut tiny = BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    assert!(
        execute_modular_rational_network(
            &[],
            &input,
            SparseNetworkOrder::Greedy,
            &[],
            ModularSparseIntegerNetworkLimits::default(),
            &mut tiny
        )
        .is_err()
    );
}
