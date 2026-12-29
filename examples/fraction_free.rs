//! Compare complete integer rank/determinant with the existing rational path.
//! Usage counts are logical budget charges, not timings or RSS.
use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{
        Limits,
        big_rational_linear::{BigRationalSquareMode, analyze_big_rational_square},
        big_rational_tensor::BigRationalDenseTensor,
        fraction_free::{
            fraction_free_integer_elimination, primitive_fraction_free_integer_elimination,
            replay_fraction_free_integer_elimination,
            replay_primitive_fraction_free_integer_elimination,
        },
    },
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 500_000_000,
        max_bytes: 256 * 1024 * 1024,
    })
}

fn compare(label: &str, order: usize, integers: &[BigInt]) {
    let limits = Limits::default();
    let direct =
        fraction_free_integer_elimination(order, order, integers, limits, &mut budget()).unwrap();
    let checked = replay_fraction_free_integer_elimination(
        order,
        order,
        integers,
        &direct.pivots,
        limits,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(direct.outcome, checked.outcome);
    let normalized =
        primitive_fraction_free_integer_elimination(order, order, integers, limits, &mut budget())
            .unwrap();
    let verified = replay_primitive_fraction_free_integer_elimination(
        order,
        order,
        integers,
        &normalized.pivots,
        limits,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(normalized.outcome, direct.outcome);
    assert_eq!(normalized.outcome, verified.outcome);
    assert_eq!(normalized.contents, verified.contents);

    let convert = &mut budget();
    let q: Vec<_> = integers
        .iter()
        .map(|x| BigRational::from_integer(x, convert).unwrap())
        .collect();
    let matrix = BigRationalDenseTensor::new(&[order, order], &q, limits, convert).unwrap();
    let rational = analyze_big_rational_square(
        &matrix,
        BigRationalSquareMode::DeterminantOnly,
        limits,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(direct.outcome.rank, rational.outcome.rank);
    let det = direct.outcome.determinant.as_ref().unwrap();
    assert_eq!(
        BigRational::from_integer(det, convert).unwrap(),
        rational.outcome.determinant
    );
    println!(
        "{label}\t{order}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        direct.outcome.rank,
        det.to_decimal(&mut budget()).unwrap(),
        direct.usage.arithmetic_work,
        rational.usage.arithmetic_work,
        direct.usage.arithmetic_requested_bytes,
        rational.usage.arithmetic_requested_bytes,
        direct.pivots.len(),
        normalized.usage.arithmetic_work,
        normalized.usage.arithmetic_requested_bytes,
    );
}

fn main() {
    println!(
        "case\torder\trank\tdeterminant\tbareiss_work\trational_work\tbareiss_bytes\trational_bytes\tpivots\tprimitive_work\tprimitive_bytes"
    );
    let a: Vec<_> = [0, 2, 3, 4, -5, 6, 7, 8, 9]
        .into_iter()
        .map(|x| BigInt::from_i128(x, &mut budget()).unwrap())
        .collect();
    compare("row_swap", 3, &a);
    let singular: Vec<_> = [1, 2, 3, 2, 4, 6, 3, 4, 5]
        .into_iter()
        .map(|x| BigInt::from_i128(x, &mut budget()).unwrap())
        .collect();
    compare("singular", 3, &singular);
    let wide =
        BigInt::parse_decimal("340282366920938463463374607431768211456", &mut budget()).unwrap();
    for n in [4usize, 6, 8] {
        let a: Vec<_> = (0..n * n)
            .map(|k| {
                let i = k / n;
                let j = k % n;
                let x = BigInt::from_i128(
                    if i == j {
                        13 + i as i128
                    } else {
                        ((i * 13 + j * 7) % 9) as i128 - 4
                    },
                    &mut budget(),
                )
                .unwrap();
                x.checked_mul(&wide, &mut budget()).unwrap()
            })
            .collect();
        compare("wide_scaled", n, &a);
        let b: Vec<_> = (0..n * n)
            .map(|k| {
                let i = k / n;
                let j = k % n;
                BigInt::from_i128(
                    if i == j {
                        13 + i as i128
                    } else {
                        ((i * 13 + j * 7) % 9) as i128 - 4
                    },
                    &mut budget(),
                )
                .unwrap()
            })
            .collect();
        compare("small_dense", n, &b);
    }
}
