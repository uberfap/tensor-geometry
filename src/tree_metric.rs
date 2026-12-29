//! Exact recognition and constructive certificates for finite tree metrics.
//!
//! Distances are integer ticks; witness depths are twice the actual tick
//! depth, allowing half-tick branch points without floating-point rounding.
//! The input is an existing checked finite metric, not arbitrary dissimilarity.

use std::{error, fmt};

use crate::{
    explicit::{Error, ExecutionBudget, Limits},
    metric_wires::FiniteMetric,
};

/// Admission bounds for tree construction and independent replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeMetricLimits {
    /// Maximum number of metric sites.
    pub max_sites: usize,
    /// Maximum tree vertices, including auxiliary branch points.
    /// The constructor reserves at most 2n−1 vertices conservatively.
    pub max_vertices: usize,
    /// Cumulative logical coordinate/pointer work.
    pub max_work: usize,
    /// Cumulative requested buffer bytes, not peak memory.
    pub max_bytes: usize,
}

impl Default for TreeMetricLimits {
    fn default() -> Self {
        Self {
            max_sites: 128,
            max_vertices: 255,
            max_work: 10_000_000,
            max_bytes: 8 * 1024 * 1024,
        }
    }
}

/// A rooted weighted tree vertex. The edge length from its parent is half
/// the difference between their doubled depths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeMetricVertex {
    /// Parent vertex index; only vertex zero may have no parent.
    pub parent: Option<usize>,
    /// Twice the distance in ticks from the root.
    pub depth_twice: u128,
}

/// Rooted weighted-tree realization of the metric.
#[derive(Debug, Eq, PartialEq)]
pub struct TreeMetricWitness {
    /// Vertices; index zero is the root with depth zero.
    pub vertices: Vec<TreeMetricVertex>,
    /// Vertex index for each original metric site, in table order.
    pub labels: Vec<usize>,
}

/// Four distinct sites whose three pair sums have a unique maximum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FourPointObstruction {
    /// Increasing site indices `[a,b,c,d]`.
    pub sites: [usize; 4],
    /// In ticks, the sums ab+cd, ac+bd, and ad+bc, respectively.
    pub sums: [u128; 3],
}

/// A positive realization or an exact obstruction.
#[derive(Debug, Eq, PartialEq)]
pub enum TreeMetricAnalysis {
    /// An exact weighted-tree representation.
    Realized(TreeMetricWitness),
    /// No weighted-tree representation exists.
    Obstruction(FourPointObstruction),
}

/// Typed input, replay or resource failure. No partial result is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TreeMetricError {
    /// Site count exceeds its bound.
    TooManySites,
    /// Vertex count or constructor reservation exceeds its bound.
    TooManyVertices,
    /// Coordinate work, scratch bytes, or allocation admission.
    Storage(Error),
    /// A size or arithmetic quantity is unrepresentable.
    Overflow,
    /// The purported obstruction does not replay.
    InvalidObstruction,
    /// Incorrect root, parent index, depth order or a parent cycle.
    InvalidTopology,
    /// Missing, excess or out-of-range label indices.
    InvalidLabels,
    /// A pair of labels does not have the claimed metric distance.
    DistanceMismatch { pair: [usize; 2] },
}

impl From<Error> for TreeMetricError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}
impl fmt::Display for TreeMetricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tree metric error: {self:?}")
    }
}
impl error::Error for TreeMetricError {}

type Result<T> = std::result::Result<T, TreeMetricError>;

fn new_budget(limits: TreeMetricLimits) -> ExecutionBudget {
    ExecutionBudget::new(Limits {
        max_order: 0,
        max_entries: limits.max_vertices.max(limits.max_sites),
        max_bytes: limits.max_bytes,
        max_work: limits.max_work,
    })
}

fn distance(metric: &FiniteMetric<'_>, i: usize, j: usize) -> u128 {
    u128::from(metric.distance(i, j).expect("checked site indices"))
}

fn product_twice(metric: &FiniteMetric<'_>, i: usize, j: usize) -> u128 {
    // Triangle inequality gives a nonnegative difference; two u64
    // distances always sum in u128 without overflow.
    distance(metric, 0, i) + distance(metric, 0, j) - distance(metric, i, j)
}

fn sums(metric: &FiniteMetric<'_>, [a, b, c, d]: [usize; 4]) -> [u128; 3] {
    [
        distance(metric, a, b) + distance(metric, c, d),
        distance(metric, a, c) + distance(metric, b, d),
        distance(metric, a, d) + distance(metric, b, c),
    ]
}

fn unique_max(sums: &[u128; 3]) -> bool {
    let maximum = sums[0].max(sums[1]).max(sums[2]);
    sums.iter().filter(|&&sum| sum == maximum).count() == 1
}

/// Check the witness against the trusted finite metric. A unique maximum
/// of the three opposite pair sums is impossible in a nonnegative
/// weighted-tree metric. Only four sites are inspected.
pub fn verify_four_point_obstruction(
    metric: &FiniteMetric<'_>,
    obstruction: &FourPointObstruction,
) -> Result<()> {
    let [a, b, c, d] = obstruction.sites;
    if !(a < b && b < c && c < d && d < metric.site_count()) {
        return Err(TreeMetricError::InvalidObstruction);
    }
    let actual = sums(metric, obstruction.sites);
    if actual != obstruction.sums || !unique_max(&actual) {
        return Err(TreeMetricError::InvalidObstruction);
    }
    Ok(())
}

/// Recognize tree metrics via root-anchored four-point tests and construct
/// a witness by splitting existing root paths at doubled integer depths.
///
/// The number of root-anchored triples checked is `binom(n-1, 3)`;
/// construction adds at most one auxiliary vertex per insertion. Zero
/// edges are permitted (contraction gives an ordinary weighted tree).
/// Distinct original labels never have zero path distance. Empty input
/// returns the empty witness. No Euclidean or planar embedding is claimed.
pub fn analyze_tree_metric(
    metric: &FiniteMetric<'_>,
    limits: TreeMetricLimits,
) -> Result<TreeMetricAnalysis> {
    let n = metric.site_count();
    if n > limits.max_sites {
        return Err(TreeMetricError::TooManySites);
    }
    let mut budget = new_budget(limits);
    for i in 1..n {
        for j in i + 1..n {
            for k in j + 1..n {
                budget.work(1)?;
                let sites = [0, i, j, k];
                let sums = sums(metric, sites);
                if unique_max(&sums) {
                    return Ok(TreeMetricAnalysis::Obstruction(FourPointObstruction {
                        sites,
                        sums,
                    }));
                }
            }
        }
    }
    if n == 0 {
        return Ok(TreeMetricAnalysis::Realized(TreeMetricWitness {
            vertices: Vec::new(),
            labels: Vec::new(),
        }));
    }
    let capacity = n.checked_add(n - 1).ok_or(TreeMetricError::Overflow)?;
    if capacity > limits.max_vertices {
        return Err(TreeMetricError::TooManyVertices);
    }
    let mut vertices: Vec<TreeMetricVertex> = budget.reserve(capacity)?;
    let mut labels: Vec<usize> = budget.reserve(n)?;
    budget.work(1)?;
    vertices.push(TreeMetricVertex {
        parent: None,
        depth_twice: 0,
    });
    labels.push(0);
    for x in 1..n {
        let mut y = 0;
        let mut h = 0;
        for previous in 1..x {
            budget.work(1)?;
            let product = product_twice(metric, x, previous);
            if product > h {
                h = product;
                y = previous;
            }
        }
        let mut child = labels[y];
        // Find or create the vertex at the chosen depth along root-to-y.
        while vertices[child].depth_twice > h {
            budget.work(1)?;
            let parent = vertices[child]
                .parent
                .ok_or(TreeMetricError::InvalidTopology)?;
            if vertices[parent].depth_twice < h {
                let split = vertices.len();
                vertices.push(TreeMetricVertex {
                    parent: Some(parent),
                    depth_twice: h,
                });
                vertices[child].parent = Some(split);
                child = split;
                break;
            }
            child = parent;
        }
        budget.work(1)?;
        labels.push(vertices.len());
        vertices.push(TreeMetricVertex {
            parent: Some(child),
            depth_twice: 2 * distance(metric, 0, x),
        });
    }
    Ok(TreeMetricAnalysis::Realized(TreeMetricWitness {
        vertices,
        labels,
    }))
}

/// Verify an external weighted-tree realization against every distance in
/// the trusted finite metric. This does not assume the constructor's
/// insertion order or its four-point calculations. Replay validates
/// parents, nonnegative edges, connectivity/acyclicity, label binding
/// and exact doubled path lengths. Only a single level buffer is allocated.
pub fn verify_tree_metric(
    metric: &FiniteMetric<'_>,
    witness: &TreeMetricWitness,
    limits: TreeMetricLimits,
) -> Result<()> {
    let n = metric.site_count();
    let nodes = &witness.vertices;
    if n > limits.max_sites {
        return Err(TreeMetricError::TooManySites);
    }
    if nodes.len() > limits.max_vertices {
        return Err(TreeMetricError::TooManyVertices);
    }
    if witness.labels.len() != n {
        return Err(TreeMetricError::InvalidLabels);
    }
    if n == 0 {
        return if nodes.is_empty() {
            Ok(())
        } else {
            Err(TreeMetricError::InvalidTopology)
        };
    }
    if nodes.first()
        != Some(&TreeMetricVertex {
            parent: None,
            depth_twice: 0,
        })
    {
        return Err(TreeMetricError::InvalidTopology);
    }
    let mut budget = new_budget(limits);
    budget.work(n)?;
    if witness.labels.iter().any(|&v| v >= nodes.len()) {
        return Err(TreeMetricError::InvalidLabels);
    }
    for (v, node) in nodes.iter().enumerate().skip(1) {
        budget.work(1)?;
        let parent = node.parent.ok_or(TreeMetricError::InvalidTopology)?;
        if parent >= nodes.len() || parent == v || nodes[parent].depth_twice > node.depth_twice {
            return Err(TreeMetricError::InvalidTopology);
        }
    }
    let mut level = budget.reserve(nodes.len())?;
    for v in 0..nodes.len() {
        budget.work(1)?;
        let mut steps = 0;
        let mut current = v;
        while current != 0 {
            budget.work(1)?;
            current = nodes[current]
                .parent
                .ok_or(TreeMetricError::InvalidTopology)?;
            steps += 1;
            if steps >= nodes.len() {
                return Err(TreeMetricError::InvalidTopology);
            }
        }
        level.push(steps);
    }
    for i in 0..n {
        for j in i + 1..n {
            budget.work(1)?;
            let mut a = witness.labels[i];
            let mut b = witness.labels[j];
            let da = nodes[a].depth_twice;
            let db = nodes[b].depth_twice;
            // Lift by edge count, not numerical depth: zero-length edges
            // can otherwise obstruct progress.
            while a != b {
                budget.work(1)?;
                if level[a] >= level[b] {
                    a = nodes[a].parent.ok_or(TreeMetricError::InvalidTopology)?;
                } else {
                    b = nodes[b].parent.ok_or(TreeMetricError::InvalidTopology)?;
                }
            }
            let common = nodes[a].depth_twice;
            let path_twice = (da - common)
                .checked_add(db - common)
                .ok_or(TreeMetricError::Overflow)?;
            if path_twice != 2 * distance(metric, i, j) {
                return Err(TreeMetricError::DistanceMismatch { pair: [i, j] });
            }
        }
    }
    Ok(())
}
