//! Compact exact rational mixed-storage CRT and optional materialization.
use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    network_execute::{
        ExactNetworkEntries, LabeledExactTensor, ModularSparseIntegerNetworkLimits,
        SparseNetworkOrder, execute_modular_rational_network, materialize_modular_rational_network,
        verify_modular_rational_network,
    },
    network_plan::NetworkIndex,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("--benchmark") {
        return benchmark();
    }
    worked_example()
}
fn worked_example() -> Result<(), Box<dyn std::error::Error>> {
    let mut budget = BigIntBudget::new(BigIntLimits::default());
    let a = [
        BigRational::from_i128(2, 3, &mut budget)?,
        BigRational::from_i128(-4, 3, &mut budget)?,
    ];
    let b = [
        (0, BigInt::from_i128(6, &mut budget)?),
        (1, BigInt::from_i128(9, &mut budget)?),
    ];
    let factors = [
        LabeledExactTensor {
            labels: &[0],
            extents: &[2],
            entries: ExactNetworkEntries::DenseRational(&a),
        },
        LabeledExactTensor {
            labels: &[0],
            extents: &[2],
            entries: ExactNetworkEntries::SparseInteger(&b),
        },
    ];
    let labels = [NetworkIndex {
        label: 0,
        cardinality: 2,
    }];
    let l = ModularSparseIntegerNetworkLimits::default();
    let r = execute_modular_rational_network(
        &labels,
        &factors,
        SparseNetworkOrder::Greedy,
        // Primitive factors [1, -2] and [2, 3] have global bound 9,
        // so strict signed reconstruction requires M > 18.
        &[PrimeField::new(19)?],
        l,
        &mut budget,
    )?;
    assert_eq!(r.numerator.magnitude_bound.try_to_i128(), Some(9));
    assert_eq!(r.numerator.modulus_product.try_to_i128(), Some(19));
    verify_modular_rational_network(&labels, &factors, &r, l, &mut budget)?;
    let v = materialize_modular_rational_network(&r, Limits::default(), &mut budget)?;
    assert_eq!(v.entries[0].1, BigRational::from_i128(-8, 1, &mut budget)?);
    let (n, d) = v.entries[0].1.to_decimal_parts(&mut budget)?;
    println!("Exact mixed rational scalar: {n}/{d}");
    Ok(())
}
fn benchmark() -> Result<(), Box<dyn std::error::Error>> {
    let mut setup = BigIntBudget::new(BigIntLimits::default());
    let a: Vec<_> = (1..=128)
        .map(|i| BigRational::from_i128(i, 7, &mut setup))
        .collect::<Result<_, _>>()?;
    let b = [BigRational::from_i128(3, 2, &mut setup)?];
    let c = [BigRational::from_i128(5, 3, &mut setup)?];
    let mut factors = vec![LabeledExactTensor {
        labels: &[0],
        extents: &[128],
        entries: ExactNetworkEntries::DenseRational(&a),
    }];
    for _ in 0..10 {
        factors.push(LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&b),
        });
    }
    for _ in 0..10 {
        factors.push(LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&c),
        });
    }
    let labels = [NetworkIndex {
        label: 0,
        cardinality: 128,
    }];
    let l = ModularSparseIntegerNetworkLimits::default();
    let r = execute_modular_rational_network(
        &labels,
        &factors,
        SparseNetworkOrder::Greedy,
        &[PrimeField::new(101)?, PrimeField::new(103)?],
        l,
        &mut setup,
    )?;
    let now = std::time::Instant::now();
    let m = materialize_modular_rational_network(
        &r,
        Limits::default(),
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    let elapsed = now.elapsed();
    assert_eq!(m.entries.len(), 128);
    for (i, value) in &m.entries {
        assert_eq!(
            *value,
            BigRational::from_i128(
                (*i as i128 + 1) * 5i128.pow(10),
                7 * 2i128.pow(10),
                &mut setup
            )?
        );
    }
    println!(
        "outputs={}, scales={}, work={}, bytes={}, arithmetic_work={}, arithmetic_bytes={}, elapsed_us={}",
        m.entries.len(),
        r.scales.len(),
        m.execution_work,
        m.requested_bytes,
        m.arithmetic_work,
        m.arithmetic_requested_bytes,
        elapsed.as_micros()
    );
    Ok(())
}

#[test]
fn worked_scalar_example_has_sufficient_crt_precision() -> Result<(), Box<dyn std::error::Error>> {
    worked_example()
}

#[test]
fn benchmark_output_matches_exact_scaled_coordinates() -> Result<(), Box<dyn std::error::Error>> {
    benchmark()
}
