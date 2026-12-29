//! Exact half-tick tree reconstruction and a wire-cut cost identity.
use tensor_geometry::{
    metric_wires::{FiniteMetric, MetricWire, MetricWireLimits, MetricWireNetwork},
    tree_metric::{
        TreeMetricAnalysis, TreeMetricLimits, analyze_tree_metric, verify_four_point_obstruction,
        verify_tree_metric,
    },
};

fn main() {
    // All distances one: the connecting branch point requires half ticks.
    let d = [0, 1, 1, 1, 0, 1, 1, 1, 0];
    let ml = MetricWireLimits::default();
    let metric = FiniteMetric::from_row_major(3, &d, ml).unwrap();
    let limits = TreeMetricLimits::default();
    let TreeMetricAnalysis::Realized(tree) = analyze_tree_metric(&metric, limits).unwrap() else {
        panic!("expected tree");
    };
    verify_tree_metric(&metric, &tree, limits).unwrap();
    let wires = [
        MetricWire {
            sites: [0, 1],
            bits: 2,
        },
        MetricWire {
            sites: [0, 2],
            bits: 3,
        },
        MetricWire {
            sites: [1, 2],
            bits: 5,
        },
    ];
    let network = MetricWireNetwork::new(3, &wires, ml).unwrap();
    let mut twice_tree_cost = 0u128;
    for (v, node) in tree.vertices.iter().enumerate().skip(1) {
        let parent = node.parent.unwrap();
        let twice_length = node.depth_twice - tree.vertices[parent].depth_twice;
        let side: Vec<_> = tree
            .labels
            .iter()
            .map(|&label| {
                let mut u = label;
                loop {
                    if u == v {
                        break true;
                    }
                    let Some(parent) = tree.vertices[u].parent else {
                        break false;
                    };
                    u = parent;
                }
            })
            .collect();
        if side.iter().all(|&x| x) || side.iter().all(|&x| !x) {
            continue;
        }
        let cut = network.cut(&metric, &side).unwrap();
        twice_tree_cost = twice_tree_cost
            .checked_add(twice_length.checked_mul(cut.rank_bits).unwrap())
            .unwrap();
        println!(
            "edge {parent}->{v}: twice-length {twice_length}, cut rank exponent {}",
            cut.rank_bits
        );
    }
    let direct = network.analyze(&metric).unwrap().total_bit_ticks;
    assert_eq!(twice_tree_cost, 2 * direct);
    println!("Direct wire cost {direct}; exact tree cut sum doubled {twice_tree_cost}");

    let cycle = [0, 1, 2, 1, 1, 0, 1, 2, 2, 1, 0, 1, 1, 2, 1, 0];
    let metric = FiniteMetric::from_row_major(4, &cycle, ml).unwrap();
    let TreeMetricAnalysis::Obstruction(w) = analyze_tree_metric(&metric, limits).unwrap() else {
        panic!("expected obstruction");
    };
    verify_four_point_obstruction(&metric, &w).unwrap();
    println!("Cycle obstruction {:?} gives sums {:?}", w.sites, w.sums);
}
