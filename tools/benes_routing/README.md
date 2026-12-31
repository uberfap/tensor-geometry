# Checked routing and trivalent sparse tensor networks (research prototype)

This isolated, dependency-free CommonJS prototype addresses the stable sorting, Beneš permutation routing, and Boolean circuit compilation items in the [tensor-geometry roadmap](https://github.com/uberfap/tensor-geometry/issues/223). It is **not part of the 0.15.0 Rust crate**, an API stabilization, a new release, or an oblivious unknown-key sorting network. It is an executable reference implementation and verifier design for a future optional module or companion.

## Replay

From the repository root with Node.js >= 18:

    node tools/benes_routing/selfcheck.js

The selfcheck has no npm dependencies, network access, random seed drift, or native compilation. It constructs actual routing certificates, compares finite integer sorting against a separate BigInt reference, and explicitly contracts tiny sparse networks with a finite-support join. It fails on the first mismatch. Resource limits are caller-chosen safe nonnegative integers; defaults are bounded and overridable. Limits cover specified logical counts, stage switches, decimal digits/comparison work, and network labels/factors/nonzeros, **not** peak allocator overhead or wall-clock time.

## 1. Physical Beneš route: `core.js`

For (N=2^k) physical wires, an input-to-output permutation (p[i]) has a switch certificate with (2k-1) stages for (k≥1), or zero stages for one wire. Each stage contains (N/2) binary switch settings in increasing lower-wire order. The physical stage bit schedule is

    0,1,...,k-1,k-2,...,1,0.

A bit-(b) stage joins wires differing in bit (b). No other connections are allowed. The construction is deterministic:

1. Form a bipartite graph whose left vertices are input wire pairs and right vertices are output wire pairs.
2. Each requested connection is an edge. Both endpoints have degree exactly two, counting parallel edges separately. Therefore every component is an even cycle (parallel edges give a length-two cycle).
3. Alternate two colors around each cycle. Each pair has exactly one edge of each color.
4. The first and last stages distribute wires between the two color subnetworks. Induction routes each subnetwork of half the size; the base is a single switch.

This gives (O(N\log N)) route operations and switch storage, not a claim of switch-minimal realization for a particular permutation. The verifier derives topology from the supplied physical size, replays switch stages independently of the constructive algorithm, and compares with the trusted requested permutation. It rejects nonbinary settings, malformed rows and over-budget sizes.

## 2. Arbitrary logical sizes and partial assignments: `logical.js`

Use the smallest power-of-two physical padding size, including a one-wire all-dummy network for zero logical wires. Unspecified inputs and outputs of a partial bijection are matched in increasing index order; padded dummy wires are fixed individually. Independent verification checks requested assignments, canonical padding, and dummy identities. The palindromic topology and involutive stage swaps imply that reversing stage order gives the inverse route, without a new routing search.

```js
const {routePermutation,verifyPermutation,invertLogical,routePartial,verifyPartial}
  = require('./tools/benes_routing/logical.js');
const p=[2,0,1], cert=routePermutation(p);
if(!verifyPermutation(p,cert)) throw Error('route');
if(!verifyPermutation([1,2,0],invertLogical(cert))) throw Error('inverse');
const partial=routePartial(5,[[0,4],[4,0]]);
if(!verifyPartial(5,[[0,4],[4,0]],partial)) throw Error('partial');
```

All certificate verification takes its expected permutation or assignments from the caller, rather than trusting a producer's assertion.

## 3. Exact known-key stable sort: `stable_sort.js`

Canonical signed decimal strings are compared exactly by sign, magnitude length, and lexicographic digit order, with no machine-integer narrowing. A deterministic mergesort orders `(key, original input index)`, then routes that permutation. The verifier independently checks the routed order and strictly increasing original indices among equal keys. Payload application is out-of-place and uses only verified order. It retains duplicate keys and arbitrary signed widths within explicit digit-count and comparison-digit allowances.

```js
const {stableSortRoute,applyVerifiedSort}=require('./tools/benes_routing/stable_sort.js');
const keys=['100','-20','100','0'];
const {certificate}=stableSortRoute(keys);
const result=applyVerifiedSort(keys,['a','b','c','d'],certificate);
if(result.payload.join()!=='b,d,a,c') throw Error('stable payload');
```

The plan depends on known key values. It **does not** implement comparisons on unknown tensor data in a fixed data-independent comparison network. Decimal work accounting is conservative character-count work, not a measured runtime bound.

## 4. Sparse tensor route graph: `sparse_route_network.js`

For uniform wire cardinality (d≥1), a fixed switch contributes two sparse equality matrices, rather than a dense (d^4) switch tensor. Each matrix has (d) nonzeros at ((i,i)), value one. For each physical stage use fresh labels; a stage swap chooses which next-layer wire receives the equality factor. For zero physical stages include a direct identity layer. Pin padded input and output labels to zero via unary one-hot tensors. Without these pins, tracing out a dummy equality chain would introduce an unwanted factor (d).

The network exports factors of the form

    {labels:[a,b], shape:[d,d], entries:[{indices:[i,i],value:1}, ...]}

and lists logical input/output label IDs. This is straightforward to translate to the crate's checked sparse storage or labeled-network APIs, but the prototype does not claim that such Rust integration has been compiled.

The verifier checks coefficient tables, boundary incidence (one occurrence), internal incidence (two occurrences), and graph components. Every component must join one logical input to one logical output, or be a closed chain fixed by two compatible zero pins. A free cycle, mismatched boundary path, duplicate port, or incorrect factor table is rejected. Each accepted component has exactly one compatible internal assignment given valid boundary values. The induced tensor is therefore the requested permutation indicator, with coefficients zero or one and no hidden scalar multiplier. The independent graph verifier need not trust or rerun the Beneš synthesizer.

With (L=\max(1,2k-1)) stages, (N) physical wires and (u=N-n) dummies, the compiler allocates exactly ((L+1)N) labels, (LN+2u) factors and (LNd+2u) nonzeros, after checking explicit limits. There is no ambient dense array.

```js
const {routePermutation}=require('./tools/benes_routing/logical.js');
const {compileRouteNetwork,verifyRouteNetwork}=require('./tools/benes_routing/sparse_route_network.js');
const p=[2,0,1], network=compileRouteNetwork(routePermutation(p),5);
if(!verifyRouteNetwork(p,5,network)) throw Error('network');
```

## 5. General Boolean DAG to trivalent tensor factors: `boolean_circuit.js`

A circuit has an input count, ordered gates with references to earlier signals only, and output signal references. Input signals are indexed first, then gate outputs. Supported gates are ZERO, ONE, NOT, AND, OR, XOR, NAND, NOR, XNOR. Fanout, repeated outputs, repeat operands, unused inputs/gates, and empty circuits are supported. Output references may repeat, but external labels are distinct.

Each gate is the sparse indicator of its deterministic truth table, with arity at most two and hence tensor rank at most three (here "rank" means number of axes, not algebraic decomposition rank). For each signal the compiler creates an independent fanout tree from the producer label to all consumer labels:

- zero uses: unary all-ones sum;
- one use: binary identity;
- multiple uses: a balanced binary tree of trivalent equality-copy tensors.

A fanout of (r≥2) needs (r-1) copy factors, (r-2) internal copy labels besides producer/consumer labels, and depth (lceil\log_2 r\rceil). Gate factors have (2^a) nonzeros for arity (a); every fanout factor has exactly two. All labels, uses, factors and entries are counted and checked before construction. The zero-input/zero-gate/zero-output case has empty factor product one.

The verifier independently matches trusted gate truth tables (explicit literal tables, separate from compiler truth computation), gate arguments, outputs, exact factor ownership, fanout tree reachability, unique labels and incidence. No gate specification is trusted from the network itself. For any fixed logical inputs, deterministic gate and copy functions assign every internal label uniquely. Every output is forced, including duplicates. An unused signal's unary all-ones factor sums only its unique producer-constrained value. Therefore contraction yields one on the circuit's graph and zero off it. This is an exact Boolean relation encoding, not circuit synthesis, unrestricted network optimization, or general contraction.

```js
const {compileBooleanCircuit,verifyBooleanCircuit}=require('./tools/benes_routing/boolean_circuit.js');
const circuit={inputs:2,gates:[{op:'XOR',args:[0,1]},{op:'AND',args:[2,2]}],outputs:[3,2,3]};
const network=compileBooleanCircuit(circuit);
console.log(verifyBooleanCircuit(circuit,network)); // exact sizes; invalid evidence throws
```

## Verified evidence and limitations

Run of the exact source in Node.js v24.24.0, using in-memory CommonJS loading because the available Linux executor filesystem was read-only:

| pass | exact checks |
|---|---:|
| physical routing | 40,347 exhaustive permutations through 8 wires; 240 seeded random routes through 4096 wires |
| logical routing | 5,914 exhaustive permutations, 5,914 inverse replays, 1,799 partial injections |
| stable sort | 19,531 exhaustive arrays and 125 seeded arrays up to 256 keys/300 digits, checked against BigInt |
| sparse route network | 78 tiny networks, 11,145 explicitly contracted coefficients, 50 random networks through 1024 wires |
| Boolean circuit | 305 tiny circuits, 4,204 explicitly contracted coefficients; 4096-output fanout tree depth 12 |
| negative controls | 40 rejected malformed, incorrect, or over-budget inputs across the five passes |

The coefficient oracle is a bounded independent support join, not the structural verifier. It enumerates compatible tuples under fixed external boundary values without inspecting route topology or circuit provenance. The network structural verifiers certify entire indicator relations without enumerating all boundary assignments. No asymptotic timing or native execution claim follows from these finite tests.

Base release `b17c61fd43da033237c49c8dfb2256213a8c7bf6` unchanged. The only modified paths are this prototype directory. Rust/Cargo were unavailable on the executor; no Rust API, package, tag, workflow, default dispatch, hosted CI or release changes. The next step, if chosen, is a Rust 1.85 port with typed limits/errors, small independent oracle integration and exact-source CI before any public API/release decision.
