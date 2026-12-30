//! Reconstruct one entire integer tensor output from shared prime-field observations.
use std::cmp::Ordering;
use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{DenseTensor, Limits, PrimeField, prime_tensor::PrimeDenseTensor},
    modular_reconstruction::{
        BatchMagnitudeBounds, ModularBatchReconstruction, ModularReconstruction,
    },
    network_execute::{DenseNetworkLimits, DenseNetworkOrder},
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_work: 150_000_000,
        max_bytes: 128 * 1024 * 1024,
        ..BigIntLimits::default()
    })
}

fn fields(count: usize) -> Vec<PrimeField> {
    let mut result = Vec::new();
    let mut p = u64::MAX;
    while result.len() < count {
        if let Ok(field) = PrimeField::new(p) {
            result.push(field);
        }
        p -= 2;
    }
    result
}

fn csv(values: &[BigInt], budget: &mut BigIntBudget) -> String {
    values
        .iter()
        .map(|x| x.to_decimal(budget).unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

fn contract() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let m = i64::MAX;
    let inputs = [
        DenseTensor::new(&[2, 2], &[m, m, -m, m], limits)?,
        DenseTensor::new(&[2, 2], &[m, -m, m, m], limits)?,
        DenseTensor::new(&[2, 2], &[m, 0, m, -m], limits)?,
    ];
    let network = EinsumNetwork::parse(
        "ij,jk,kl->il",
        &[&[2, 2], &[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )?;
    let fields = fields(5);
    let mut b = budget();
    // A conservative trusted coordinate bound: each network summand is
    // a product of one coefficient from every input. The product of entry
    // L1 norms sums absolute values over ALL coefficient tuples, including
    // incompatible tuples, so bounds each output entry of the contraction.
    let mut bound = BigInt::from_u64(1, &mut b)?;
    for input in &inputs {
        let mut norm = BigInt::zero();
        for &value in input.entries() {
            norm = norm.checked_add(&BigInt::from_u64(value.unsigned_abs(), &mut b)?, &mut b)?;
        }
        bound = bound.checked_mul(&norm, &mut b)?;
    }
    let threshold = bound.checked_mul_u64(2, &mut b)?;
    let mut block = ModularBatchReconstruction::new(4, fields.len(), &mut b)?;
    for field in fields {
        let factors = inputs
            .iter()
            .map(|input| PrimeDenseTensor::from_signed(field, input, limits))
            .collect::<Result<Vec<_>, _>>()?;
        let factors: Vec<_> = factors.iter().collect();
        let evaluated = network.execute_prime_dense(
            &factors,
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
        )?;
        block.add_prime(field, evaluated.tensor.entries(), &mut b)?;
        println!(
            "prime|{}|{}",
            field.modulus(),
            evaluated
                .tensor
                .entries()
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        if block.modulus_product().checked_cmp(&threshold, &mut b)? == Ordering::Greater {
            break;
        }
    }
    let values = block.reconstruct_signed(BatchMagnitudeBounds::Uniform(&bound), &mut b)?;
    block.verify_signed(&values, BatchMagnitudeBounds::Uniform(&bound), &mut b)?;
    // Direct algebra gives A*B = 2m² I; the exact output is 2m² C.
    // In particular, its three nonzero entries exceed i128 magnitude.
    let unit = BigInt::from_u64(m as u64, &mut b)?;
    let expected = unit
        .checked_mul(&unit, &mut b)?
        .checked_mul(&unit, &mut b)?
        .checked_mul_u64(2, &mut b)?;
    assert_eq!(
        values,
        [
            expected.checked_clone(&mut b)?,
            BigInt::zero(),
            expected.checked_clone(&mut b)?,
            expected.into_negated()
        ]
    );
    assert!(values[0].try_to_i128().is_none());
    println!("bound|{}", bound.to_decimal(&mut b)?);
    println!("product|{}", block.modulus_product().to_decimal(&mut b)?);
    println!("output|{}", csv(&values, &mut b));
    Ok(())
}

fn compare_scalar() -> Result<(), Box<dyn std::error::Error>> {
    let fields = fields(4);
    let values = (0..256)
        .map(|i| {
            let mut b = budget();
            let v = BigInt::parse_decimal(
                "1606938044258990275541962092341162602522202993782792835301376",
                &mut b,
            )?;
            let w = v.checked_add(&BigInt::from_u64(i * 941, &mut b)?, &mut b)?;
            Ok(if i % 2 == 0 { w } else { w.into_negated() })
        })
        .collect::<Result<Vec<_>, tensor_geometry::bigint::BigIntError>>()?;
    let bound = BigInt::parse_decimal(
        "3213876088517980551083924184682325205044405987565585670602752",
        &mut budget(),
    )?;
    let rows = fields
        .iter()
        .map(|f| {
            values
                .iter()
                .map(|v| v.mod_u64(f.modulus(), &mut budget()))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut b = budget();
    let start = std::time::Instant::now();
    let mut batched = ModularBatchReconstruction::new(values.len(), fields.len(), &mut b)?;
    for (&field, row) in fields.iter().zip(&rows) {
        batched.add_prime(field, row, &mut b)?;
    }
    let recovered = batched.reconstruct_signed(BatchMagnitudeBounds::Uniform(&bound), &mut b)?;
    let batch_elapsed = start.elapsed();
    assert_eq!(recovered, values);
    println!(
        "Batch: {} work, {} requested bytes, {:?}",
        b.work_used(),
        b.bytes_used(),
        batch_elapsed
    );
    let mut scalar_budget = budget();
    let start = std::time::Instant::now();
    let mut scalars = values
        .iter()
        .map(|_| ModularReconstruction::new(fields.len(), &mut scalar_budget))
        .collect::<Result<Vec<_>, _>>()?;
    for (&field, row) in fields.iter().zip(&rows) {
        for (scalar, &residue) in scalars.iter_mut().zip(row) {
            scalar.add_prime(field, residue, &mut scalar_budget)?;
        }
    }
    let recovered = scalars
        .iter()
        .map(|x| x.reconstruct_signed(&bound, &mut scalar_budget))
        .collect::<Result<Vec<_>, _>>()?;
    let scalar_elapsed = start.elapsed();
    assert_eq!(recovered, values);
    println!(
        "Scalar: {} work, {} requested bytes, {:?}",
        scalar_budget.work_used(),
        scalar_budget.bytes_used(),
        scalar_elapsed
    );
    assert!(b.work_used() < scalar_budget.work_used());
    // Requested bytes may increase because batch updates are atomic.
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("--compare-scalar") {
        compare_scalar()
    } else {
        contract()
    }
}
