//! Exact wide signed integer tensor-network reconstruction and verification.
use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::PrimeField,
    network_execute::{
        DenseNetworkOrder, LabeledIntegerTensor, ModularIntegerNetworkLimits,
        execute_modular_integer_dense_network, verify_modular_integer_dense_network,
    },
    network_plan::NetworkIndex,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let benchmark = std::env::args().nth(1).as_deref() == Some("--benchmark");
    let mut setup = BigIntBudget::new(BigIntLimits::default());
    let n = if benchmark { 12 } else { 3 };
    let m = if benchmark { 63 } else { (1i128 << 63) - 1 };
    let labels: Vec<_> = (0..n).map(|i| [i, i + 1]).collect();
    let arrays: Vec<Vec<_>> = (0..n)
        .map(|i| {
            [
                m + ((i * 7) % 29) as i128,
                -m,
                m - ((i * 3) % 17) as i128,
                m,
            ]
            .into_iter()
            .map(|x| BigInt::from_i128(x, &mut setup))
            .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let inputs: Vec<_> = labels
        .iter()
        .zip(&arrays)
        .map(|(labels, entries)| LabeledIntegerTensor {
            labels,
            extents: &[2, 2],
            entries,
        })
        .collect();
    let indices: Vec<_> = (0..=n)
        .map(|label| NetworkIndex {
            label,
            cardinality: 2,
        })
        .collect();
    let p: Vec<_> = (if benchmark {
        vec![
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103,
        ]
    } else {
        vec![
            18446744073709551557,
            18446744073709551533,
            18446744073709551521,
            18446744073709551437,
        ]
    })
    .into_iter()
    .map(PrimeField::new)
    .collect::<Result<Vec<_>, _>>()?;
    let l = ModularIntegerNetworkLimits::default();
    let now = std::time::Instant::now();
    let r = execute_modular_integer_dense_network(
        &indices,
        &inputs,
        DenseNetworkOrder::Greedy,
        &p,
        l,
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    let elapsed = now.elapsed();
    let v = verify_modular_integer_dense_network(
        &indices,
        &inputs,
        &r,
        l,
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    println!(
        "factors={n}, fields={}, scalar_ops={}, execution_work={}, execution_bytes={}, arithmetic_work={}, arithmetic_bytes={}, verification_work={}, verification_bytes={}, elapsed_us={}",
        r.accepted_fields.len(),
        r.scalar_operations,
        r.execution_work,
        r.requested_bytes,
        r.arithmetic_work,
        r.arithmetic_requested_bytes,
        v.execution_work,
        v.requested_bytes,
        elapsed.as_micros()
    );
    print!(
        "bound={} modulus={}:",
        r.magnitude_bound.to_decimal(&mut setup)?,
        r.modulus_product.to_decimal(&mut setup)?
    );
    for value in &r.entries {
        print!(" {}", value.to_decimal(&mut setup)?);
    }
    println!();
    Ok(())
}
