use tensor_geometry::{
    explicit::{Error, Resource},
    metric_wires::{FiniteMetric, MetricWireLimits},
    tree_metric::{
        FourPointObstruction, TreeMetricAnalysis, TreeMetricError, TreeMetricLimits,
        TreeMetricVertex, TreeMetricWitness, analyze_tree_metric, verify_four_point_obstruction,
        verify_tree_metric,
    },
};

fn metric(n: usize, d: &[u64]) -> FiniteMetric<'_> {
    FiniteMetric::from_row_major(n, d, MetricWireLimits::default()).unwrap()
}

// Independent all-quartet oracle, not the root-anchored constructor test.
fn four_point(n: usize, d: &[u64]) -> bool {
    let get = |a, b| u128::from(d[a * n + b]);
    for a in 0..n {
        for b in a + 1..n {
            for c in b + 1..n {
                for e in c + 1..n {
                    let mut sums = [
                        get(a, b) + get(c, e),
                        get(a, c) + get(b, e),
                        get(a, e) + get(b, c),
                    ];
                    sums.sort_unstable();
                    if sums[1] != sums[2] {
                        return false;
                    }
                }
            }
        }
    }
    true
}

#[test]
fn exhaustive_metrics_vs_all_quartets() {
    let mut valid = 0;
    let mut realized = 0;
    let mut obstructed = 0;
    for (n, alphabet) in [(4usize, 3u64), (5, 2)] {
        let edges = n * (n - 1) / 2;
        for mut code in 0..alphabet.pow(edges as u32) {
            let mut d = vec![0; n * n];
            for i in 0..n {
                for j in i + 1..n {
                    let v = 1 + code % alphabet;
                    code /= alphabet;
                    d[i * n + j] = v;
                    d[j * n + i] = v;
                }
            }
            // Independent metric filter; then invoke the production checker.
            if (0..n)
                .any(|i| (0..n).any(|j| (0..n).any(|k| d[i * n + j] > d[i * n + k] + d[k * n + j])))
            {
                continue;
            }
            let m = metric(n, &d);
            valid += 1;
            let expected = four_point(n, &d);
            match analyze_tree_metric(&m, TreeMetricLimits::default()).unwrap() {
                TreeMetricAnalysis::Realized(w) => {
                    realized += 1;
                    assert!(expected);
                    verify_tree_metric(&m, &w, TreeMetricLimits::default()).unwrap();
                }
                TreeMetricAnalysis::Obstruction(w) => {
                    obstructed += 1;
                    assert!(!expected);
                    verify_four_point_obstruction(&m, &w).unwrap();
                }
            }
        }
    }
    assert_eq!(valid, 1506);
    assert_eq!(realized, 328);
    assert_eq!(obstructed, 1178);
    assert_eq!(realized + obstructed, valid);
    assert!(realized > 0 && obstructed > 0);
    println!("valid {valid}, tree {realized}, obstructed {obstructed}");
}

#[test]
fn independently_generated_weighted_trees() {
    let mut state = 123u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state
    };
    for trial in 0..128 {
        let n = 3 + trial % 10;
        let mut d = vec![1000000; n * n];
        for i in 0..n {
            d[i * n + i] = 0;
        }
        for i in 1..n {
            let p = (next() as usize) % i;
            let w = 1 + next() % 17;
            d[i * n + p] = w;
            d[p * n + i] = w;
        }
        // Independent Floyd–Warshall path distances from an explicit tree.
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    d[i * n + j] = d[i * n + j].min(d[i * n + k] + d[k * n + j]);
                }
            }
        }
        let labels: Vec<_> = (0..n).filter(|i| (i + trial) % 3 != 0).collect();
        let m = labels.len();
        let reduced: Vec<_> = labels
            .iter()
            .flat_map(|&i| labels.iter().map(|&j| d[i * n + j]).collect::<Vec<_>>())
            .collect();
        let input = metric(m, &reduced);
        let TreeMetricAnalysis::Realized(w) =
            analyze_tree_metric(&input, TreeMetricLimits::default()).unwrap()
        else {
            panic!("tree rejected {trial}");
        };
        verify_tree_metric(&input, &w, TreeMetricLimits::default()).unwrap();
        assert!(w.vertices.len() < 2 * m);
    }
}

#[test]
fn half_ticks_wide_and_empty_cases() {
    let empty = metric(0, &[]);
    let TreeMetricAnalysis::Realized(w) =
        analyze_tree_metric(&empty, TreeMetricLimits::default()).unwrap()
    else {
        panic!()
    };
    assert!(w.vertices.is_empty());
    verify_tree_metric(&empty, &w, TreeMetricLimits::default()).unwrap();
    let singleton = metric(1, &[0]);
    let TreeMetricAnalysis::Realized(w) =
        analyze_tree_metric(&singleton, TreeMetricLimits::default()).unwrap()
    else {
        panic!()
    };
    assert_eq!(w.vertices.len(), 1);
    verify_tree_metric(&singleton, &w, TreeMetricLimits::default()).unwrap();
    for x in [1, u64::MAX] {
        let d = [0, x, x, x, 0, x, x, x, 0];
        let m = metric(3, &d);
        let TreeMetricAnalysis::Realized(w) =
            analyze_tree_metric(&m, TreeMetricLimits::default()).unwrap()
        else {
            panic!()
        };
        assert!(w.vertices.iter().any(|v| v.depth_twice == u128::from(x)));
        verify_tree_metric(&m, &w, TreeMetricLimits::default()).unwrap();
    }
}

#[test]
fn obstruction_and_untrusted_tree_mutations() {
    let cycle = [0, 1, 2, 1, 1, 0, 1, 2, 2, 1, 0, 1, 1, 2, 1, 0];
    let input = metric(4, &cycle);
    let TreeMetricAnalysis::Obstruction(w) =
        analyze_tree_metric(&input, TreeMetricLimits::default()).unwrap()
    else {
        panic!()
    };
    assert_eq!(
        w,
        FourPointObstruction {
            sites: [0, 1, 2, 3],
            sums: [2, 4, 2]
        }
    );
    verify_four_point_obstruction(&input, &w).unwrap();
    assert_eq!(
        verify_four_point_obstruction(
            &input,
            &FourPointObstruction {
                sites: [0, 1, 1, 3],
                ..w
            }
        ),
        Err(TreeMetricError::InvalidObstruction)
    );
    assert_eq!(
        verify_four_point_obstruction(
            &input,
            &FourPointObstruction {
                sums: [2, 5, 2],
                ..w
            }
        ),
        Err(TreeMetricError::InvalidObstruction)
    );

    let m = metric(2, &[0, 1, 1, 0]);
    let root = TreeMetricVertex {
        parent: None,
        depth_twice: 0,
    };
    let cyc = TreeMetricWitness {
        vertices: vec![
            root,
            TreeMetricVertex {
                parent: Some(2),
                depth_twice: 1,
            },
            TreeMetricVertex {
                parent: Some(1),
                depth_twice: 1,
            },
        ],
        labels: vec![0, 1],
    };
    assert_eq!(
        verify_tree_metric(&m, &cyc, TreeMetricLimits::default()),
        Err(TreeMetricError::InvalidTopology)
    );
    let bad = TreeMetricWitness {
        vertices: vec![
            root,
            TreeMetricVertex {
                parent: Some(99),
                depth_twice: 1,
            },
        ],
        labels: vec![0, 1],
    };
    assert_eq!(
        verify_tree_metric(&m, &bad, TreeMetricLimits::default()),
        Err(TreeMetricError::InvalidTopology)
    );
    let duplicate = TreeMetricWitness {
        vertices: vec![root],
        labels: vec![0, 0],
    };
    assert_eq!(
        verify_tree_metric(&m, &duplicate, TreeMetricLimits::default()),
        Err(TreeMetricError::DistanceMismatch { pair: [0, 1] })
    );
    let overflow = TreeMetricWitness {
        vertices: vec![
            root,
            TreeMetricVertex {
                parent: Some(0),
                depth_twice: u128::MAX,
            },
            TreeMetricVertex {
                parent: Some(0),
                depth_twice: u128::MAX,
            },
        ],
        labels: vec![1, 2],
    };
    assert_eq!(
        verify_tree_metric(&m, &overflow, TreeMetricLimits::default()),
        Err(TreeMetricError::Overflow)
    );
}

#[test]
fn exact_resource_boundaries() {
    let d = [0, 1, 1, 1, 0, 1, 1, 1, 0];
    let m = metric(3, &d);
    let limits = TreeMetricLimits::default();
    let TreeMetricAnalysis::Realized(w) = analyze_tree_metric(&m, limits).unwrap() else {
        panic!()
    };
    assert_eq!(
        analyze_tree_metric(
            &m,
            TreeMetricLimits {
                max_sites: 2,
                ..limits
            }
        ),
        Err(TreeMetricError::TooManySites)
    );
    assert_eq!(
        analyze_tree_metric(
            &m,
            TreeMetricLimits {
                max_vertices: 4,
                ..limits
            }
        ),
        Err(TreeMetricError::TooManyVertices)
    );
    assert_eq!(
        verify_tree_metric(
            &m,
            &w,
            TreeMetricLimits {
                max_vertices: w.vertices.len() - 1,
                ..limits
            }
        ),
        Err(TreeMetricError::TooManyVertices)
    );
    for verify in [false, true] {
        let run = |l| {
            if verify {
                verify_tree_metric(&m, &w, l)
            } else {
                analyze_tree_metric(&m, l).map(|_| ())
            }
        };
        for resource in [Resource::Work, Resource::Bytes] {
            let with = |v| {
                if resource == Resource::Work {
                    TreeMetricLimits {
                        max_work: v,
                        ..limits
                    }
                } else {
                    TreeMetricLimits {
                        max_bytes: v,
                        ..limits
                    }
                }
            };
            let first = (1..10000).find(|&v| run(with(v)).is_ok()).unwrap();
            assert!(run(with(first)).is_ok());
            assert_eq!(
                run(with(first - 1)),
                Err(TreeMetricError::Storage(Error::LimitExceeded(resource)))
            );
        }
    }
}
