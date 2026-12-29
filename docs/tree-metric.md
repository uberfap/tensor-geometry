# Exact finite tree-metric certificate (development API)

The optional `tree_metric` module takes an existing checked
`metric_wires::FiniteMetric`, i.e. a finite row-major symmetric integer
distance table with diagonal zero, positive distinct-site distances and
the triangle inequalities. It returns an exact weighted tree, or four
sites witnessing an obstruction. The empty metric returns an empty
witness; one site returns a root.

This uses the classical four-point characterization for finite metrics:
the largest of the three opposite pair sums must be attained twice or
three times. Reference: Peter Buneman, [A Note on the Metric Properties
of Trees](https://homepages.inf.ed.ac.uk/opb/homepagefiles/phylogeny-scans/metricproperties.pdf),
*Journal of Combinatorial Theory B* **17** (1974), 48–50,
Theorem 2 (finite metric, weighted-tree realization possibly with
additional vertices). The present construction and independently
checkable witness are specifically for integer tick metrics; they do
not assert Euclidean, planar, modular, or other realizability.

## Rooted construction and proof

Fix site 0. Write H(i,j) = d(0,i) + d(0,j) − d(i,j), twice the depth of
the common point of the two rooted paths in any tree realization.
Triangle inequalities give 0 ≤ H(i,j) ≤ min(2d(0,i),2d(0,j)).
For i,j,k distinct and nonroot, the three pair sums on 0,i,j,k
are the total d(0,i)+d(0,j)+d(0,k) minus the three values of H.
Thus absence of a unique maximum pair sum is precisely

    H(i,j) ≥ min(H(i,k), H(j,k))

and its permutations. This must hold in a rooted tree, because the two
root paths through a third one coincide up to the smaller common depth.
If a checked triple fails, returning this concrete quartet and its
three pair sums proves nonrealizability. The verifier recomputes them
against the trusted metric, including site range and distinctness.

If every root-anchored triple passes, insert sites in table order.
Choose a prior site y maximizing H(x,y) (first on ties). Root site 0
is also a candidate with H(x,0)=0. Split the existing root-to-y path
at doubled depth h=H(x,y), if necessary, and attach x at doubled depth
2d(0,x). For any prior z the rooted inequalities and maximality give

    H(x,z) = min(H(x,y), H(y,z)).

Indeed, H(x,y) ≥ H(x,z); if strict, the three inequalities force
H(y,z)=H(x,z), and if equal they force H(y,z)≥H(x,z). The attachment
therefore realizes exactly the required common path depth with every z.
Induction gives all required distances. This also proves the full
four-point condition from the anchored checks without assuming that
an arbitrary metric satisfying a local heuristic is tree-realizable.

Vertices store a parent and doubled root depth in u128. Edges have
nonnegative half-tick lengths; a zero-length edge may be contracted.
Original labels have distinct positions in the induced metric by strict
positive off-diagonal distances. A vertex may be an internal point;
there is no leaf-only or minimal-tree representation claim. At most
one auxiliary split point is inserted per added site.

## Independent replay

`verify_tree_metric` does not run the constructor or assume its
ordering. It verifies root, parent indices, depth order, parent chains
ending at root (including rejection of equal-depth cycles), and every
label's binding. It then climbs parent paths by *edge count*, not
numerical depth, to recompute each lowest common ancestor and the
doubled path length

    depth(a) − depth(lca) + depth(b) − depth(lca).

The sum is checked against overflow and must equal twice the original
distance. A malformed witness is an error, not a non-tree obstruction.
A supplied witness may contain extraneous unlabeled leaves; it need
not be the constructor's canonical form.

The `TreeMetricLimits` site cap is independent of the metric constructor's
validation. Construction reserves 2n−1 vertices conservatively (even
though some results use fewer), plus n label indices. Replay reserves
one level buffer, bounds vertices and charges work per parent walk.
Construction checks binom(n−1,3) quartets at most and uses O(n²)
insertion work; replay uses O(V²+n²V) time and O(V) scratch.
Byte counts cover requested buffers, not process RSS; work counts are
logical traversal/check credits, not elapsed time. No partial result
is returned when limits fail.

## Application: weighted wire cost as a tree cut sum

For independent two-site wires on a tree metric, every wire's path
crosses exactly the edges whose removal separates its labels. Therefore
the metric wire cost equals the sum over tree edges of their length
times the crossing bit weight (the log₂ flattening rank of the
wire-product cut). This is an exact finite tree identity, not a planar
Crofton formula or claim for general higher-arity tensor expressions.

The example verifies the half-tick equilateral tree and a four-cycle
obstruction, and checks this edge-cut cost identity against the
existing direct `MetricWireNetwork::analyze` API.

```sh
cargo run --locked --example tree_metric
cargo test --locked --test tree_metric
```

The test oracle exhaustively enumerates 1,753 symmetric four-/five-site
distance assignments with distances 1–3 (four sites) and 1–2 (five sites),
filters triangles independently, and checks all quartets rather than
just root-anchored ones. Of 1,506 valid metrics, 328 are tree metrics
and 1,178 have replayed obstructions. Another 128 independently
generated weighted trees are reduced to label subsets using Floyd–Warshall
path distances. Adversarial controls include half ticks at u64::MAX,
cycles, invalid parent/label indices, duplicate labels, forged sums,
overflow and exact/one-short work and byte limits.
