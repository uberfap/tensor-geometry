use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField, prime_tensor::PrimeDenseTensor},
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder as D, LabeledPrimeTensor as T, SparseNetworkLimits,
        SparseNetworkOrder as S, execute_prime_dense_network as dense,
        execute_prime_sparse_network as sparse,
    },
    network_plan::{NetworkIndex, NetworkPair},
};
fn b() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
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
#[test]
fn shared_prime_dense_sparse_core_parity() {
    let fields = [2, 3, 101, 18446744073709551557].map(|p| PrimeField::new(p).unwrap());
    let mut counters = [0u128; 4];
    let (mut runs, mut cells) = (0, 0);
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
        let data = f[4].split(';').map(xx).collect::<Vec<_>>();
        let out_labels = uu(f[5]);
        let out_extents = uu(f[6]);
        let expected = xx(f[7]);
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
        for field in fields {
            let expected = expected
                .iter()
                .map(|x| x.mod_u64(field.modulus(), &mut b()).unwrap())
                .collect::<Vec<_>>();
            let tensors = data
                .iter()
                .zip(&extents)
                .map(|(x, e)| {
                    let r = x
                        .iter()
                        .map(|x| x.mod_u64(field.modulus(), &mut b()).unwrap())
                        .collect::<Vec<_>>();
                    PrimeDenseTensor::new(field, e, &r, Limits::default()).unwrap()
                })
                .collect::<Vec<_>>();
            let dense_in = tensors
                .iter()
                .zip(&labels)
                .map(|(tensor, labels)| T { tensor, labels })
                .collect::<Vec<_>>();
            let sparse_zeros = tensors
                .iter()
                .map(|t| t.to_sparse(Limits::default()).unwrap())
                .collect::<Vec<_>>();
            let sparse_in = sparse_zeros
                .iter()
                .zip(&labels)
                .map(|(tensor, labels)| T { tensor, labels })
                .collect::<Vec<_>>();
            for (d, s) in [
                (D::Greedy, S::Greedy),
                (D::Schedule(&pairs), S::Schedule(&pairs)),
            ] {
                let result = dense(&idx, &dense_in, d, DenseNetworkLimits::default()).unwrap();
                assert_eq!(result.plan.output_labels, out_labels);
                assert_eq!(result.tensor.shape().extents(), out_extents);
                assert_eq!(result.tensor.entries(), expected);
                let sp = sparse(&idx, &sparse_in, s, SparseNetworkLimits::default()).unwrap();
                assert_eq!(sp.plan.output_labels, out_labels);
                assert_eq!(sp.tensor.shape().extents(), out_extents);
                let sp_expected = expected
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|x| x.1 != 0)
                    .collect::<Vec<_>>();
                assert_eq!(sp.tensor.entries(), sp_expected);
                counters[0] += result.execution_work as u128;
                counters[1] += result.requested_bytes as u128;
                counters[2] += sp.execution_work as u128;
                counters[3] += sp.requested_bytes as u128;
                runs += 2;
                cells += expected.len() * 2;
            }
        }
    }
    println!(
        "{runs} public prime dense/sparse executions, {cells} independent entry comparisons; dense work/bytes + sparse work/bytes {counters:?}"
    );
}
