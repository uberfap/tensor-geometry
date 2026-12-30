//! Exact sparse signed tensor outputs and independent verification.
use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    network_execute::{
        LabeledSparseIntegerTensor, ModularSparseIntegerNetworkLimits, SparseNetworkOrder,
        execute_modular_integer_sparse_network, verify_modular_integer_sparse_network,
    },
    network_plan::NetworkIndex,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let benchmark = std::env::args().nth(1).as_deref() == Some("--benchmark");
    let mut setup = BigIntBudget::new(BigIntLimits::default());
    let extent = 1_000_000;
    let indices = [NetworkIndex {
        label: 7,
        cardinality: extent as u64,
    }];
    let entries: Vec<_> = if benchmark {
        (0..256)
            .map(|i| {
                let v = (1i128 << 100) + (i as i128) * 719;
                BigInt::from_i128(if i % 2 == 0 { v } else { -v }, &mut setup)
                    .map(|x| (i * 1000 + 17, x))
            })
            .collect::<Result<_, _>>()?
    } else {
        [(17, 77), (123, -55), (999999, 35)]
            .into_iter()
            .map(|(i, x)| BigInt::from_i128(x, &mut setup).map(|v| (i, v)))
            .collect::<Result<_, _>>()?
    };
    let p: Vec<_> = (if benchmark {
        vec![
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103,
        ]
    } else {
        vec![5, 7, 11]
    })
    .into_iter()
    .map(PrimeField::new)
    .collect::<Result<_, _>>()?;
    let inputs = [LabeledSparseIntegerTensor {
        labels: &[7],
        extents: &[extent],
        entries: &entries,
    }];
    let l = ModularSparseIntegerNetworkLimits::default();
    let now = std::time::Instant::now();
    let r = execute_modular_integer_sparse_network(
        &indices,
        &inputs,
        SparseNetworkOrder::Greedy,
        &p,
        l,
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    let elapsed = now.elapsed();
    let v = verify_modular_integer_sparse_network(
        &indices,
        &inputs,
        &r,
        l,
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    assert_eq!(r.entries, entries);
    println!(
        "ambient={extent}, nonzeros={}, fields={}, execution_work={}, execution_bytes={}, arithmetic_work={}, arithmetic_bytes={}, verification_work={}, verification_bytes={}, elapsed_us={}",
        r.entries.len(),
        r.accepted_fields.len(),
        r.execution_work,
        r.requested_bytes,
        r.arithmetic_work,
        r.arithmetic_requested_bytes,
        v.execution_work,
        v.requested_bytes,
        elapsed.as_micros()
    );
    println!(
        "bound={} modulus={}",
        r.magnitude_bound.to_decimal(&mut setup)?,
        r.modulus_product.to_decimal(&mut setup)?
    );
    Ok(())
}
