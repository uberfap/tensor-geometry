//! Independent Python full-assignment goldens for both storage types.
use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    network_execute::{
        DenseNetworkOrder, LabeledIntegerTensor, LabeledSparseIntegerTensor,
        ModularIntegerNetworkLimits, ModularSparseIntegerNetworkLimits,
        execute_modular_integer_dense_network, execute_modular_integer_sparse_network,
        verify_modular_integer_dense_network, verify_modular_integer_sparse_network,
    },
    network_plan::NetworkIndex,
};
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}
fn ints(s: &str) -> Vec<BigInt> {
    s.split(',')
        .map(|x| BigInt::parse_decimal(x, &mut budget()).unwrap())
        .collect()
}
fn sizes(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.is_empty() && *x != "-")
        .map(|x| x.parse().unwrap())
        .collect()
}
#[test]
fn full_assignment_python_oracle_matches_both_storage_types_and_proof_replay() {
    let fields: Vec<_> = [
        2,
        3,
        5,
        7,
        17,
        101,
        2305843009213693951,
        18446744073709551557,
        18446744073709551533,
        18446744073709551521,
        18446744073709551437,
    ]
    .into_iter()
    .map(|p| PrimeField::new(p).unwrap())
    .collect();
    let dl = ModularIntegerNetworkLimits::default();
    let sl = ModularSparseIntegerNetworkLimits::default();
    let mut cases = 0;
    let mut coordinates = 0;
    let mut wide = 0;
    let mut nonzero = 0;
    let mut zero_bounds = 0;
    for line in include_str!("fixtures/modular_integer_network.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let v: Vec<_> = line.split('|').collect();
        let indices: Vec<_> = v[0]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|pair| {
                let (label, cardinality) = pair.split_once(':').unwrap();
                NetworkIndex {
                    label: label.parse().unwrap(),
                    cardinality: cardinality.parse().unwrap(),
                }
            })
            .collect();
        let labels: Vec<_> = v[1].split(';').map(sizes).collect();
        let extents: Vec<Vec<_>> = labels
            .iter()
            .map(|axes| {
                axes.iter()
                    .map(|label| {
                        indices
                            .iter()
                            .find(|i| i.label == *label)
                            .unwrap()
                            .cardinality as usize
                    })
                    .collect()
            })
            .collect();
        let arrays: Vec<_> = v[2].split(';').map(ints).collect();
        let mut sparse_arrays = Vec::new();
        for arr in &arrays {
            let entries: Vec<_> = arr
                .iter()
                .enumerate()
                .filter(|(_, x)| !x.is_zero())
                .map(|(i, x)| (i, x.checked_clone(&mut budget()).unwrap()))
                .collect();
            sparse_arrays.push(entries);
        }
        let dense: Vec<_> = labels
            .iter()
            .zip(&extents)
            .zip(&arrays)
            .map(|((labels, extents), entries)| LabeledIntegerTensor {
                labels,
                extents,
                entries,
            })
            .collect();
        let sparse: Vec<_> = labels
            .iter()
            .zip(&extents)
            .zip(&sparse_arrays)
            .map(|((labels, extents), entries)| LabeledSparseIntegerTensor {
                labels,
                extents,
                entries,
            })
            .collect();
        let output_labels = sizes(v[3]);
        let expected = ints(v[4]);
        let bound = ints(v[5]).pop().unwrap();
        let mod_product = ints(v[6]).pop().unwrap();
        let prefix: usize = v[7].parse().unwrap();
        let d = execute_modular_integer_dense_network(
            &indices,
            &dense,
            DenseNetworkOrder::Greedy,
            &fields,
            dl,
            &mut budget(),
        )
        .unwrap();
        let s = execute_modular_integer_sparse_network(
            &indices,
            &sparse,
            DenseNetworkOrder::Plan(&d.plan),
            &fields,
            sl,
            &mut budget(),
        )
        .unwrap();
        assert_eq!(d.entries, expected, "case {cases}");
        assert_eq!(d.plan.output_labels, output_labels);
        assert_eq!(d.magnitude_bound, bound);
        assert_eq!(s.magnitude_bound, bound);
        assert_eq!(d.modulus_product, mod_product);
        assert_eq!(s.modulus_product, mod_product);
        assert_eq!(d.accepted_fields, fields[..prefix]);
        assert_eq!(s.accepted_fields, fields[..prefix]);
        let expected_sparse: Vec<_> = expected
            .iter()
            .enumerate()
            .filter(|(_, x)| !x.is_zero())
            .map(|(i, x)| (i, x.checked_clone(&mut budget()).unwrap()))
            .collect();
        assert_eq!(s.entries, expected_sparse);
        verify_modular_integer_dense_network(&indices, &dense, &d, dl, &mut budget()).unwrap();
        verify_modular_integer_sparse_network(&indices, &sparse, &s, sl, &mut budget()).unwrap();
        cases += 1;
        coordinates += expected.len();
        wide += expected
            .iter()
            .filter(|x| x.try_to_i128().is_none())
            .count();
        nonzero += expected_sparse.len();
        zero_bounds += usize::from(bound.is_zero());
    }
    assert_eq!(cases, 96);
    assert!(coordinates > 96 && wide > 0 && nonzero > 0 && zero_bounds > 0);
    eprintln!(
        "{cases} exact networks, {coordinates} dense coordinates, {nonzero} nonzeros, {wide} wider than i128, {zero_bounds} zero bounds"
    );
}
