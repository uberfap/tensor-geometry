use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::explicit::PrimeField;
use tensor_geometry::modular_reconstruction::{
    BatchMagnitudeBounds as Bounds, BatchReconstructionError as Error, ModularBatchReconstruction,
    ModularReconstruction,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_work: 150_000_000,
        max_bytes: 128 * 1024 * 1024,
        ..BigIntLimits::default()
    })
}

fn ints(v: &str) -> Vec<BigInt> {
    v.split(',')
        .map(|x| BigInt::parse_decimal(x, &mut budget()).unwrap())
        .collect()
}

fn words(v: &str) -> Vec<u64> {
    v.split(',').map(|x| x.parse().unwrap()).collect()
}

#[test]
fn independent_closed_form_crt_prefix_fixtures() {
    let mut total_prefixes = 0;
    let mut total_coordinates = 0;
    let mut cases = 0;
    let mut wide = false;
    for line in include_str!("fixtures/modular_batch_reconstruction.txt")
        .lines()
        .filter(|x| !x.starts_with('#'))
    {
        let v: Vec<_> = line.split('|').collect();
        let fields = words(v[0]);
        let bounds = ints(v[1]);
        let values = ints(v[2]);
        let products = ints(v[4]);
        let mut b = budget();
        let mut block =
            ModularBatchReconstruction::new(values.len(), fields.len(), &mut b).unwrap();
        let pairs = fields.iter().zip(v[3].split(';')).zip(v[5].split(';'));
        for (i, ((&prime, row), prefix)) in pairs.enumerate() {
            let field = PrimeField::new(prime).unwrap();
            let row = words(row);
            block.add_prime(field, &row, &mut b).unwrap();
            assert_eq!(block.representatives(), ints(prefix));
            assert_eq!(block.modulus_product(), &products[i]);
            assert_eq!(block.congruences()[i].field(), field);
            assert_eq!(block.congruences()[i].residues(), row);
            total_prefixes += 1;
            total_coordinates += values.len();
        }
        let reconstructed = block
            .reconstruct_signed(Bounds::PerCoordinate(&bounds), &mut b)
            .unwrap();
        assert_eq!(reconstructed, values);
        block
            .verify_signed(&values, Bounds::PerCoordinate(&bounds), &mut b)
            .unwrap();
        wide |= reconstructed.iter().any(|x| x.try_to_i128().is_none());
        cases += 1;
    }
    assert_eq!(cases, 80);
    assert!(total_prefixes > 200 && total_coordinates > 1000 && wide);
}

#[test]
fn strict_bounds_and_independent_replay() {
    let mut b = budget();
    let mut block = ModularBatchReconstruction::new(2, 3, &mut b).unwrap();
    let one = BigInt::from_u64(1, &mut b).unwrap();
    let zero = BigInt::zero();
    assert_eq!(
        block
            .reconstruct_signed(Bounds::Uniform(&zero), &mut b)
            .unwrap(),
        ints("0,0")
    );
    block.add_congruence(2, &[1, 0], &mut b).unwrap();
    assert_eq!(
        block.reconstruct_signed(Bounds::Uniform(&one), &mut b),
        Err(Error::InsufficientModulus { coordinate: 0 })
    );
    block.add_congruence(3, &[2, 0], &mut b).unwrap();
    assert_eq!(
        block
            .reconstruct_signed(Bounds::Uniform(&one), &mut b)
            .unwrap(),
        ints("-1,0")
    );
    assert_eq!(
        block.verify_signed(&ints("1,0"), Bounds::Uniform(&one), &mut b),
        Err(Error::ReplayMismatch {
            coordinate: 0,
            modulus: 3
        })
    );
    assert_eq!(
        block.verify_signed(&ints("-7,0"), Bounds::Uniform(&one), &mut b),
        Err(Error::NoBoundedCandidate { coordinate: 0 })
    );
    assert_eq!(
        block.reconstruct_signed(Bounds::PerCoordinate(&[zero]), &mut b),
        Err(Error::WidthMismatch {
            expected: 2,
            actual: 1
        })
    );
    let negative = ints("-1").pop().unwrap();
    assert_eq!(
        block.reconstruct_signed(Bounds::Uniform(&negative), &mut b),
        Err(Error::InvalidBound { coordinate: 0 })
    );
    let mut impossible = ModularBatchReconstruction::new(2, 1, &mut b).unwrap();
    impossible.add_congruence(5, &[0, 2], &mut b).unwrap();
    assert_eq!(
        impossible.reconstruct_signed(Bounds::Uniform(&one), &mut b),
        Err(Error::NoBoundedCandidate { coordinate: 1 })
    );
}

#[test]
fn complete_observation_insertion_is_transactional() {
    let mut b = budget();
    let mut block = ModularBatchReconstruction::new(3, 2, &mut b).unwrap();
    block.add_congruence(5, &[1, 2, 3], &mut b).unwrap();
    let pristine = || {
        let mut s = ModularBatchReconstruction::new(3, 2, &mut budget()).unwrap();
        s.add_congruence(5, &[1, 2, 3], &mut budget()).unwrap();
        s
    };
    assert_eq!(
        block.add_congruence(7, &[2, 3, 7], &mut b),
        Err(Error::NoncanonicalResidue {
            coordinate: 2,
            modulus: 7,
            residue: 7
        })
    );
    assert_eq!(block, pristine());
    assert_eq!(
        block.add_congruence(7, &[2, 3], &mut b),
        Err(Error::WidthMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(block, pristine());
    assert_eq!(
        block.add_congruence(5, &[1, 2, 3], &mut b),
        Err(Error::DuplicatePrime(5))
    );
    assert_eq!(block, pristine());
    assert!(matches!(
        block.add_congruence(9, &[1, 2, 3], &mut b),
        Err(Error::Field(_))
    ));
    assert_eq!(block, pristine());
    let field = PrimeField::new(7).unwrap();
    let mut measure = budget();
    let mut candidate = pristine();
    candidate
        .add_prime(field, &[2, 3, 4], &mut measure)
        .unwrap();
    for limits in [
        BigIntLimits {
            max_work: measure.work_used() - 1,
            ..BigIntLimits::default()
        },
        BigIntLimits {
            max_bytes: measure.bytes_used() - 1,
            ..BigIntLimits::default()
        },
    ] {
        let err = block
            .add_prime(field, &[2, 3, 4], &mut BigIntBudget::new(limits))
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Arithmetic(BigIntError::WorkLimit | BigIntError::ByteLimit)
        ));
        assert_eq!(block, pristine());
    }
    block
        .add_prime(
            field,
            &[2, 3, 4],
            &mut BigIntBudget::new(BigIntLimits {
                max_work: measure.work_used(),
                max_bytes: measure.bytes_used(),
                ..BigIntLimits::default()
            }),
        )
        .unwrap();
    assert_eq!(block, candidate);
    assert_eq!(
        block.add_congruence(11, &[0, 0, 0], &mut b),
        Err(Error::CongruenceLimit(2))
    );
    assert_eq!(block, candidate);
}

#[test]
fn initial_width_and_caps_checked_before_allocation() {
    assert_eq!(
        ModularBatchReconstruction::new(0, 4, &mut budget()).unwrap_err(),
        Error::ZeroWidth
    );
    assert!(matches!(
        ModularBatchReconstruction::new(usize::MAX, 1, &mut budget()),
        Err(Error::Arithmetic(
            BigIntError::WorkLimit | BigIntError::ByteLimit
        ))
    ));
    let mut b = budget();
    let mut block = ModularBatchReconstruction::new(128, 0, &mut b).unwrap();
    assert_eq!(
        block
            .reconstruct_signed(Bounds::Uniform(&BigInt::zero()), &mut b)
            .unwrap()
            .len(),
        128
    );
    assert_eq!(
        block.add_congruence(2, &[0; 128], &mut b),
        Err(Error::CongruenceLimit(0))
    );
}

#[test]
fn block_and_scalar_reconstruction_agree_with_less_shared_work() {
    let fields = [97, 101, 103, 107, 109].map(|p| PrimeField::new(p).unwrap());
    let values: Vec<_> = (0..256)
        .map(|i| BigInt::from_i128(i * 941 - 81933, &mut budget()).unwrap())
        .collect();
    let bound = BigInt::from_u64(1_000_000, &mut budget()).unwrap();
    let rows: Vec<Vec<_>> = fields
        .iter()
        .map(|f| {
            values
                .iter()
                .map(|v| v.mod_u64(f.modulus(), &mut budget()).unwrap())
                .collect()
        })
        .collect();
    let mut batch_budget = budget();
    let mut batch =
        ModularBatchReconstruction::new(values.len(), fields.len(), &mut batch_budget).unwrap();
    for (&field, row) in fields.iter().zip(&rows) {
        batch.add_prime(field, row, &mut batch_budget).unwrap();
    }
    assert_eq!(
        batch
            .reconstruct_signed(Bounds::Uniform(&bound), &mut batch_budget)
            .unwrap(),
        values
    );
    let mut scalar_budget = budget();
    let mut scalars: Vec<_> = values
        .iter()
        .map(|_| ModularReconstruction::new(fields.len(), &mut scalar_budget).unwrap())
        .collect();
    for (&field, row) in fields.iter().zip(&rows) {
        for (scalar, &residue) in scalars.iter_mut().zip(row) {
            scalar
                .add_prime(field, residue, &mut scalar_budget)
                .unwrap();
        }
    }
    for (scalar, expected) in scalars.iter().zip(&values) {
        assert_eq!(
            scalar
                .reconstruct_signed(&bound, &mut scalar_budget)
                .unwrap(),
            *expected
        );
    }
    assert!(batch_budget.work_used() < scalar_budget.work_used());
    // Transactional replacement buffers can cost more requested bytes;
    // only shared arithmetic-work reduction is claimed here.
}
