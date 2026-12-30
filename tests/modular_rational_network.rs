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

#[test]
fn raw_content_before_clearing_avoids_transient_limb_overflow() {
    // The true primitive coefficients [5,3], denominators 3/5 and content
    // 2^31 fit one limb. Naive LCM-cleared coefficients 5*2^31 and
    // 3*2^31 do not. Dividing the raw content first is exact.
    let a = rats(&[(1i128 << 31, 3), (1i128 << 31, 5)]);
    let inputs = [LabeledExactTensor {
        labels: &[7],
        extents: &[2],
        entries: ExactNetworkEntries::DenseRational(&a),
    }];
    let labels = [NetworkIndex {
        label: 7,
        cardinality: 2,
    }];
    let mut tiny = BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    let result = execute_modular_rational_network(
        &labels,
        &inputs,
        SparseNetworkOrder::Greedy,
        &[field(11)],
        ModularSparseIntegerNetworkLimits::default(),
        &mut tiny,
    )
    .unwrap();
    assert_eq!(result.numerator.entries, si(&[(0, 5), (1, 3)]));
    assert_eq!(result.scales, rats(&[(1i128 << 31, 15)]));
    assert_eq!(result.numerator.accepted_fields, [field(11)]);
}

#[test]
fn independent_rational_certificate_rederives_scales_and_primitive_support() {
    use tensor_geometry::network_execute::{
        ModularIntegerNetworkError, ModularRationalNetworkError as E,
        verify_modular_rational_network,
    };
    let a = rats(&[(2, 3), (-4, 3)]);
    let b = si(&[(0, 7), (1, 14)]);
    let input = [
        LabeledExactTensor {
            labels: &[2],
            extents: &[2],
            entries: ExactNetworkEntries::DenseRational(&a),
        },
        LabeledExactTensor {
            labels: &[2],
            extents: &[2],
            entries: ExactNetworkEntries::SparseInteger(&b),
        },
    ];
    let labels = [NetworkIndex {
        label: 2,
        cardinality: 2,
    }];
    let l = ModularSparseIntegerNetworkLimits::default();
    let run = || {
        execute_modular_rational_network(
            &labels,
            &input,
            SparseNetworkOrder::Greedy,
            &[field(11), field(17)],
            l,
            &mut budget(),
        )
        .unwrap()
    };
    let verify = |candidate: &_| {
        verify_modular_rational_network(&labels, &input, candidate, l, &mut budget())
    };
    let mut r = run();
    verify(&r).unwrap();
    r.scales[0] = rats(&[(2, 5)]).pop().unwrap();
    assert_eq!(verify(&r).unwrap_err(), E::ScaleMismatch { factor: 0 });
    let mut r = run();
    r.scales.pop();
    assert_eq!(
        verify(&r).unwrap_err(),
        E::ScaleCountMismatch {
            expected: 2,
            actual: 1
        }
    );
    let mut r = run();
    r.numerator.entries.clear();
    assert!(matches!(
        verify(&r),
        Err(E::Network(
            ModularIntegerNetworkError::ResidueMismatch { .. }
        ))
    ));
    let mut r = run();
    r.numerator.modulus_product = BigInt::zero();
    assert_eq!(
        verify(&r).unwrap_err(),
        E::Network(ModularIntegerNetworkError::ModulusProductMismatch)
    );
    let mut r = run();
    r.execution_work = usize::MAX;
    r.numerator.execution_work = usize::MAX;
    verify(&r).unwrap();
}

#[test]
fn materialize_cross_cancels_large_factored_products_before_multiplying() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::network_execute::{
        materialize_modular_rational_network, verify_modular_rational_network,
    };
    let big = (1i128 << 126) + 1;
    let a = rats(&[(big, 1)]);
    let b = rats(&[(1, big)]);
    let mut inputs = Vec::new();
    for _ in 0..10 {
        inputs.push(LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&a),
        });
    }
    for _ in 0..10 {
        inputs.push(LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&b),
        });
    }
    let limits = ModularSparseIntegerNetworkLimits::default();
    let il = BigIntLimits {
        max_limbs: 4,
        ..BigIntLimits::default()
    };
    let result = execute_modular_rational_network(
        &[],
        &inputs,
        SparseNetworkOrder::Greedy,
        &[field(3)],
        limits,
        &mut BigIntBudget::new(il),
    )
    .unwrap();
    assert_eq!(result.numerator.entries, si(&[(0, 1)]));
    verify_modular_rational_network(&[], &inputs, &result, limits, &mut BigIntBudget::new(il))
        .unwrap();
    let materialized = materialize_modular_rational_network(
        &result,
        Limits::default(),
        &mut BigIntBudget::new(il),
    )
    .unwrap();
    assert_eq!(materialized.entries, sr(&[(0, 1, 1)]));
}

#[test]
fn materialize_cancels_primitive_coordinate_before_large_numerator_product() {
    use tensor_geometry::{
        explicit::Limits, network_execute::materialize_modular_rational_network,
    };
    let a = rats(&[(1i128 << 31, 3), (-(1i128 << 31), 5)]);
    let input = [LabeledExactTensor {
        labels: &[7],
        extents: &[2],
        entries: ExactNetworkEntries::DenseRational(&a),
    }];
    let labels = [NetworkIndex {
        label: 7,
        cardinality: 2,
    }];
    let il = BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    };
    let r = execute_modular_rational_network(
        &labels,
        &input,
        SparseNetworkOrder::Greedy,
        &[field(11)],
        ModularSparseIntegerNetworkLimits::default(),
        &mut BigIntBudget::new(il),
    )
    .unwrap();
    let m = materialize_modular_rational_network(&r, Limits::default(), &mut BigIntBudget::new(il))
        .unwrap();
    assert_eq!(
        m.entries,
        sr(&[(0, 1i128 << 31, 3), (1, -(1i128 << 31), 5)])
    );
}

#[test]
fn materializing_empty_support_needs_no_scale_arithmetic_after_admission() {
    use tensor_geometry::{
        explicit::Limits,
        network_execute::{
            ModularRationalNetworkError, RationalScaleError, materialize_modular_rational_network,
        },
    };
    let a = rats(&[(1, 3), (-1, 3)]);
    let b = ints(&[1, 1]);
    let huge = rats(&[(1i128 << 120, 1)]);
    let mut input = vec![
        LabeledExactTensor {
            labels: &[1],
            extents: &[2],
            entries: ExactNetworkEntries::DenseRational(&a),
        },
        LabeledExactTensor {
            labels: &[1],
            extents: &[2],
            entries: ExactNetworkEntries::DenseInteger(&b),
        },
    ];
    for _ in 0..8 {
        input.push(LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseRational(&huge),
        });
    }
    let mut r = execute_modular_rational_network(
        &[NetworkIndex {
            label: 1,
            cardinality: 2,
        }],
        &input,
        SparseNetworkOrder::Greedy,
        &[field(5)],
        ModularSparseIntegerNetworkLimits::default(),
        &mut budget(),
    )
    .unwrap();
    assert!(r.numerator.entries.is_empty()); // cancellation, not literal zero input
    let tiny = BigIntLimits {
        max_limbs: 4,
        max_work: 0,
        max_bytes: 0,
    };
    let m =
        materialize_modular_rational_network(&r, Limits::default(), &mut BigIntBudget::new(tiny))
            .unwrap();
    assert!(m.entries.is_empty());
    assert_eq!(m.arithmetic_work, 0);
    assert_eq!(m.arithmetic_requested_bytes, 0);
    r.scales[0] = rats(&[(-1, 1)]).pop().unwrap();
    assert_eq!(
        materialize_modular_rational_network(&r, Limits::default(), &mut BigIntBudget::new(tiny))
            .unwrap_err(),
        ModularRationalNetworkError::Scale(RationalScaleError::NonpositiveScale)
    );
}

#[test]
fn topology_and_all_fields_are_admitted_before_big_denominator_clearing() {
    use tensor_geometry::network_execute::{
        ModularIntegerNetworkError, ModularRationalNetworkError as E, PrimeNetworkError,
    };
    use tensor_geometry::network_plan::NetworkPlanError;
    // Each denominator fits one limb, but their LCM does not.
    let a = rats(&[(1, 65537), (1, 65539)]);
    let input = [LabeledExactTensor {
        labels: &[1],
        extents: &[2],
        entries: ExactNetworkEntries::DenseRational(&a),
    }];
    let tiny = BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    };
    let run = |indices: &[NetworkIndex], fields: &[PrimeField]| {
        execute_modular_rational_network(
            indices,
            &input,
            SparseNetworkOrder::Greedy,
            fields,
            ModularSparseIntegerNetworkLimits::default(),
            &mut BigIntBudget::new(tiny),
        )
    };
    assert_eq!(
        run(&[], &[]).unwrap_err(),
        E::Network(ModularIntegerNetworkError::Prime(
            PrimeNetworkError::Planning(NetworkPlanError::UnknownIndex {
                tensor: 0,
                label: 1
            })
        ))
    );
    let indices = [NetworkIndex {
        label: 1,
        cardinality: 2,
    }];
    assert_eq!(
        run(&indices, &[field(5), field(5)]).unwrap_err(),
        E::Network(ModularIntegerNetworkError::DuplicatePrime(5))
    );
}

#[test]
fn all_rational_pipeline_stages_obey_exact_and_one_short_cumulative_limits() {
    use tensor_geometry::explicit::Limits;
    use tensor_geometry::network_execute::{
        SparseNetworkLimits, materialize_modular_rational_network, verify_modular_rational_network,
    };
    let a = rats(&[(2, 3), (-7, 11), (0, 1), (3, 5)]);
    let b = sr(&[(0, 13, 17), (1, -19, 23)]);
    let c = ints(&[6, 9]);
    let input = [
        LabeledExactTensor {
            labels: &[0, 1],
            extents: &[2, 2],
            entries: ExactNetworkEntries::DenseRational(&a),
        },
        LabeledExactTensor {
            labels: &[1],
            extents: &[2],
            entries: ExactNetworkEntries::SparseRational(&b),
        },
        LabeledExactTensor {
            labels: &[2],
            extents: &[2],
            entries: ExactNetworkEntries::DenseInteger(&c),
        },
    ];
    let labels = [
        NetworkIndex {
            label: 0,
            cardinality: 2,
        },
        NetworkIndex {
            label: 1,
            cardinality: 2,
        },
        NetworkIndex {
            label: 2,
            cardinality: 2,
        },
    ];
    let fields = [
        field(5),
        field(7),
        field(17),
        field(101),
        field(103),
        field(1009),
        field(1013),
    ];
    let l = ModularSparseIntegerNetworkLimits::default();
    let il = BigIntLimits::default();
    let run = |l, il| {
        execute_modular_rational_network(
            &labels,
            &input,
            SparseNetworkOrder::Greedy,
            &fields,
            l,
            &mut BigIntBudget::new(il),
        )
    };
    let r = run(l, il).unwrap();
    let exact = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: r.execution_work,
                max_bytes: r.requested_bytes,
                ..Limits::default()
            },
            ..l.network
        },
        ..l
    };
    let ie = BigIntLimits {
        max_work: r.arithmetic_work,
        max_bytes: r.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(run(exact, ie).unwrap(), r);
    let work = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: r.execution_work - 1,
                ..exact.network.execution
            },
            ..exact.network
        },
        ..exact
    };
    let bytes = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_bytes: r.requested_bytes - 1,
                ..exact.network.execution
            },
            ..exact.network
        },
        ..exact
    };
    assert!(run(work, ie).is_err());
    assert!(run(bytes, ie).is_err());
    assert!(
        run(
            exact,
            BigIntLimits {
                max_work: r.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        run(
            exact,
            BigIntLimits {
                max_bytes: r.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );

    let verify =
        |l, il| verify_modular_rational_network(&labels, &input, &r, l, &mut BigIntBudget::new(il));
    let v = verify(l, il).unwrap();
    let exact = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_work: v.execution_work,
                max_bytes: v.requested_bytes,
                ..Limits::default()
            },
            ..l.network
        },
        ..l
    };
    let ie = BigIntLimits {
        max_work: v.arithmetic_work,
        max_bytes: v.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(verify(exact, ie).unwrap(), v);
    assert!(
        verify(
            ModularSparseIntegerNetworkLimits {
                network: SparseNetworkLimits {
                    execution: Limits {
                        max_work: v.execution_work - 1,
                        ..exact.network.execution
                    },
                    ..exact.network
                },
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        verify(
            ModularSparseIntegerNetworkLimits {
                network: SparseNetworkLimits {
                    execution: Limits {
                        max_bytes: v.requested_bytes - 1,
                        ..exact.network.execution
                    },
                    ..exact.network
                },
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_work: v.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        verify(
            exact,
            BigIntLimits {
                max_bytes: v.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );

    let materialize =
        |l, il| materialize_modular_rational_network(&r, l, &mut BigIntBudget::new(il));
    let m = materialize(Limits::default(), il).unwrap();
    let exact = Limits {
        max_work: m.execution_work,
        max_bytes: m.requested_bytes,
        ..Limits::default()
    };
    let ie = BigIntLimits {
        max_work: m.arithmetic_work,
        max_bytes: m.arithmetic_requested_bytes,
        ..il
    };
    assert_eq!(materialize(exact, ie).unwrap(), m);
    assert!(
        materialize(
            Limits {
                max_work: m.execution_work - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        materialize(
            Limits {
                max_bytes: m.requested_bytes - 1,
                ..exact
            },
            ie
        )
        .is_err()
    );
    assert!(
        materialize(
            exact,
            BigIntLimits {
                max_work: m.arithmetic_work - 1,
                ..ie
            }
        )
        .is_err()
    );
    assert!(
        materialize(
            exact,
            BigIntLimits {
                max_bytes: m.arithmetic_requested_bytes - 1,
                ..ie
            }
        )
        .is_err()
    );
}
#[test]
fn mixed_storage_huge_ambient_and_malformed_inputs_are_checked() {
    use tensor_geometry::explicit::{Error, Limits};
    use tensor_geometry::network_execute::{
        ModularRationalNetworkError as E, SparseNetworkLimits, materialize_modular_rational_network,
    };
    let v = sr(&[(7, 1, 3), (9999999, -2, 5)]);
    let scalar = ints(&[21]);
    let inputs = [
        LabeledExactTensor {
            labels: &[1],
            extents: &[10000000],
            entries: ExactNetworkEntries::SparseRational(&v),
        },
        LabeledExactTensor {
            labels: &[],
            extents: &[],
            entries: ExactNetworkEntries::DenseInteger(&scalar),
        },
    ];
    let labels = [NetworkIndex {
        label: 1,
        cardinality: 10000000,
    }];
    let l = ModularSparseIntegerNetworkLimits {
        network: SparseNetworkLimits {
            execution: Limits {
                max_entries: 4,
                max_bytes: 64000,
                ..Limits::default()
            },
            ..SparseNetworkLimits::default()
        },
        ..ModularSparseIntegerNetworkLimits::default()
    };
    let run = |input: &[LabeledExactTensor<'_>]| {
        execute_modular_rational_network(
            &labels,
            input,
            SparseNetworkOrder::Greedy,
            &[field(17)],
            l,
            &mut budget(),
        )
    };
    let r = run(&inputs).unwrap();
    assert_eq!(r.numerator.plan.output_entries, 10000000);
    let m = materialize_modular_rational_network(
        &r,
        Limits {
            max_entries: 4,
            max_bytes: 64000,
            ..Limits::default()
        },
        &mut budget(),
    )
    .unwrap();
    assert_eq!(m.entries, sr(&[(7, 7, 1), (9999999, -42, 5)]));
    let unsorted = sr(&[(9, 1, 3), (7, -2, 5)]);
    let bad = [
        LabeledExactTensor {
            entries: ExactNetworkEntries::SparseRational(&unsorted),
            ..inputs[0]
        },
        inputs[1],
    ];
    assert_eq!(
        run(&bad).unwrap_err(),
        E::Storage(Error::UnsortedCoordinate {
            previous: 9,
            current: 7
        })
    );
    let duplicate = sr(&[(7, 1, 3), (7, -2, 5)]);
    let bad = [
        LabeledExactTensor {
            entries: ExactNetworkEntries::SparseRational(&duplicate),
            ..inputs[0]
        },
        inputs[1],
    ];
    assert_eq!(
        run(&bad).unwrap_err(),
        E::Storage(Error::DuplicateCoordinate(7))
    );
    let zero = sr(&[(7, 0, 1)]);
    let bad = [
        LabeledExactTensor {
            entries: ExactNetworkEntries::SparseRational(&zero),
            ..inputs[0]
        },
        inputs[1],
    ];
    assert_eq!(run(&bad).unwrap_err(), E::Storage(Error::ExplicitZero(7)));
}
