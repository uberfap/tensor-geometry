//! Compare complete rational determinant/rank by two exact backends.
use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{
        Limits,
        big_rational_linear::{BigRationalSquareMode, analyze_big_rational_square},
        big_rational_tensor::BigRationalDenseTensor,
        denominator_cleared::{
            denominator_cleared_elimination, replay_denominator_cleared_elimination,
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

fn main() {
    println!("case\torder\trank\tcleared_work\trational_work\tcleared_bytes\trational_bytes");
    for n in [3usize, 5, 7] {
        for case in ["row_common", "mixed_columns"] {
            let entries: Vec<_> = (0..n * n)
                .map(|k| {
                    let i = k / n;
                    let j = k % n;
                    let numerator = if i == j {
                        13 + i as i128
                    } else {
                        ((i * 13 + j * 7) % 9) as i128 - 4
                    };
                    let denominator = if case == "row_common" {
                        2i128.pow(70) + i as i128 * 2 + 1
                    } else {
                        2 + ((i + j) % 7) as i128
                    };
                    BigRational::from_i128(numerator, denominator, &mut budget()).unwrap()
                })
                .collect();
            let limits = Limits::default();
            let result =
                denominator_cleared_elimination(n, n, &entries, limits, &mut budget()).unwrap();
            let checked = replay_denominator_cleared_elimination(
                n,
                n,
                &entries,
                &result.pivots,
                limits,
                &mut budget(),
            )
            .unwrap();
            assert_eq!(result.outcome, checked.outcome);
            assert_eq!(result.row_scales, checked.row_scales);
            let matrix =
                BigRationalDenseTensor::new(&[n, n], &entries, limits, &mut budget()).unwrap();
            let direct = analyze_big_rational_square(
                &matrix,
                BigRationalSquareMode::DeterminantOnly,
                limits,
                &mut budget(),
            )
            .unwrap();
            assert_eq!(result.outcome.rank, direct.outcome.rank);
            assert_eq!(
                result.outcome.determinant.as_ref(),
                Some(&direct.outcome.determinant)
            );
            println!(
                "{case}\t{n}\t{}\t{}\t{}\t{}\t{}",
                result.outcome.rank,
                result.usage.arithmetic_work,
                direct.usage.arithmetic_work,
                result.usage.arithmetic_requested_bytes,
                direct.usage.arithmetic_requested_bytes
            );
        }
    }
}
