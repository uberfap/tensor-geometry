# tensor-geometry roadmap

Build a dependency-free Rust library for exact tensor algebra, arithmetic, network computation, and independently checkable mathematical results. Keep planar cut analysis and spectral placement geometry as core capabilities.

[Issue #223](https://github.com/uberfap/tensor-geometry/issues/223) tracks live progress and links to the individual issues and pull requests. The milestones below are proposed, not dates or release commitments. See [GitHub Releases](https://github.com/uberfap/tensor-geometry/releases) for what has shipped.

## 0.11.0: exact arithmetic and interoperability

The source batch merged in [PR #220](https://github.com/uberfap/tensor-geometry/pull/220):

1. Bounded signed arbitrary-precision integers.
2. Modular reconstruction and certified integer determinants.
3. Direct sparse einsum.
4. Support-aware contraction plans.
5. Independently checked solution, inverse, and inconsistency witnesses, with versioned interchange.
6. Independent lower and upper rank witnesses, with a separate in-memory API.

Naming and documentation housekeeping is separate: the placement-certificate format gained its full name, with legacy reader compatibility; the README links both volumes and explicitly identifies their AI authorship and review limitations.

[Stable 0.11.0](https://github.com/uberfap/tensor-geometry/releases/tag/v0.11.0) is published and verified: [crates.io](https://crates.io/crates/tensor-geometry/0.11.0), clean Linux and Windows registry installs, and all 18 packaged README examples. Release evidence is tracked in [issue #221](https://github.com/uberfap/tensor-geometry/issues/221).

## Compatibility and correctness

- [Big-integer arithmetic gate #231](https://github.com/uberfap/tensor-geometry/pull/231) passed adversarial division, greatest common divisor, carry and borrow, overflow, and work, byte and limb budget tests before the normal-form features were integrated.
- [Certificate compatibility tests #239](https://github.com/uberfap/tensor-geometry/pull/239) pin released placement and linear-algebra fixtures and test malformed, unsupported and problem-mismatched input. The existing version 1 formats are unchanged. Keep those guarantees as future formats are developed.

## 0.12.0: exact algebra and tensor-network workflows

[0.12.0](https://github.com/uberfap/tensor-geometry/releases/tag/v0.12.0) promotes the six features from [integration PR #241](https://github.com/uberfap/tensor-geometry/pull/241) without changing the source, tests, or executable examples verified in [0.12.0-rc.1](https://github.com/uberfap/tensor-geometry/releases/tag/v0.12.0-rc.1). The candidate passed the [trusted release workflow](https://github.com/uberfap/tensor-geometry/actions/runs/51097960266) and all nineteen packaged README examples on clean Linux and Windows registry installs. Stable publication also passed its [exact release workflow](https://github.com/uberfap/tensor-geometry/actions/runs/51102896710), including clean installs and registry provenance on Linux and Windows.

| Feature | What 0.12.0 implements | Volume I reference | Implementation |
| --- | --- | --- | --- |
| Smith normal form and operation replay | Compute exact integral invariant factors and independently replay checked row and column operations. | Theorem 11.4 | [#236](https://github.com/uberfap/tensor-geometry/pull/236) |
| p-adic profiles and congruent integral lifts | Use verified Smith data for exact valuations, symbolic optimal errors and bounded minimum-rank lifts modulo a supplied integer. No modulus factorization. | Proposition 11.8; Corollaries 11.10 and 11.11 | [#240](https://github.com/uberfap/tensor-geometry/pull/240) |
| Exact prime-field tensor trains | Construct minimal bond dimensions in a supplied axis order and independently reconstruct the entries. General tree capacities are checked without synthesizing branching cores. | Theorem 2.6 | [#232](https://github.com/uberfap/tensor-geometry/pull/232) |
| Linear-code indicators and trellises | Compute exact prime-power cut ranks, build a bounded minimal-state trellis in the supplied order, and replay membership or export signed zero-one sparse factors. No decoding or order search. | Proposition 5.2; Theorem 5.6 | [#237](https://github.com/uberfap/tensor-geometry/pull/237) |
| Grouped determinant tensors and exterior multiplication | Compute signed exterior basis products, exact symbolic grouped determinant cut ranks and optional bounded sparse materializations. | Proposition 5.14 | [#234](https://github.com/uberfap/tensor-geometry/pull/234) |
| Conditional two-error hypergraph cut-rank bounds | Compute a conservative lower bound without materializing the reference tensor. The result assumes the stated arithmetic and norm bounds and does not verify a proposed decomposition. | Lemma 4.5; Theorem 4.6 | [#235](https://github.com/uberfap/tensor-geometry/pull/235) |

General typed rational tensor contraction, branching-tree
core synthesis, decoding and automatic order search remain outside this
scope. The two-error result is a finite conditional obstruction, not an
algorithm to find an approximation or certify that its hypotheses hold.

## 0.13.0: exact prime-field tensor execution

The [implemented scope](https://github.com/uberfap/tensor-geometry/pull/245)
adds separate checked dense and sparse tensor storage for canonical unsigned
residues over a validated `PrimeField`. Exact pair contractions, labeled
networks and restricted explicit-output einsum run within explicit resource
limits. The executable example checks both an inverse and solver residues
over a prime larger than `i64::MAX`. Numeric sparse execution does not
densify; the planner still uses dense-model shape and operation-count estimates.

[0.13.0](https://github.com/uberfap/tensor-geometry/releases/tag/v0.13.0)
preserves every verified source, test and executable example byte from
[0.13.0-rc.1](https://github.com/uberfap/tensor-geometry/releases/tag/v0.13.0-rc.1).
The candidate passed its [trusted release workflow](https://github.com/uberfap/tensor-geometry/actions/runs/51126504657)
and clean registry installs on Linux and Windows. Rational tensor execution,
mixed fields or mixed storage, and changes to existing certificate formats
are outside this milestone. See the [release checklist](https://github.com/uberfap/tensor-geometry/issues/246).

## 0.14.0: exact rational tensor and matrix workflows

[PR #250](https://github.com/uberfap/tensor-geometry/pull/250) merged
checked dense and sparse rational pair contraction, labeled networks and
restricted explicit-output einsum using the solver's reduced `LinearValue`.
The fixed-width coefficient kernel returns arithmetic errors for overflowing
intermediates.

[PR #252](https://github.com/uberfap/tensor-geometry/pull/252) merged
bounded arbitrary-precision reduced rational arithmetic and dense pair
contraction, using shared BigInt budgets and explicit conversion from the
fixed-width storage.

[PR #254](https://github.com/uberfap/tensor-geometry/pull/254) extended
the same arithmetic to non-densifying sparse pair contraction, checked
storage conversion/permutation, and dense or sparse labeled and
explicit-output einsum networks. Metadata and shared arithmetic budget
usage are reported separately. Mixed storage remains outside this scope.

[PR #256](https://github.com/uberfap/tensor-geometry/pull/256)
merged bounded dense rectangular rational elimination with a complete
particular-and-kernel solution or contradiction, plus independent
row-operation certificate replay. Existing certificate interchange
formats remain unchanged. Fraction-free acceleration and sparse elimination
stay separate.

[PR #258](https://github.com/uberfap/tensor-geometry/pull/258) merged
exact square determinants and optional inverses, with rank and
singularity, replayable row-operation factors, identity replay under shared
budgets, and direct verification of external inverse candidates. No new
certificate text format or fixed-width dispatch change.

Stable 0.14.0 promotes all five merged features from
[verified `0.14.0-rc.1`](https://github.com/uberfap/tensor-geometry/releases/tag/v0.14.0-rc.1)
without changing any source, test or executable example byte. The
candidate at commit `de9b3a417c5d0bc6d53c31365faf3c510b12ec90`
passed all six [trusted release jobs](https://github.com/uberfap/tensor-geometry/actions/runs/51414391902),
including clean Linux/Windows registry installations, and an independent
official 273-file archive audit (266 source/test/example paths byte-identical
to frozen main). Its official non-yanked registry archive has SHA-256
`dae75e7da27de81109f490d0b6f7a1651d36a3c00482ce4f984bace85995e4ad`.
Stable [0.14.0](https://crates.io/crates/tensor-geometry/0.14.0) is published
and verified at `d493aa305c1d77a19d33ce762cbf3fea50f31f6a`.
All six [trusted stable release jobs](https://github.com/uberfap/tensor-geometry/actions/runs/51419554445)
passed, including fresh Linux and Windows registry installs. Its non-yanked
official crate archive SHA-256 is
`1278512d6071d4e1abc70f45f378c1823c60fa79a1fcdc0689a4cc1885fa9c84`.
All 266 source/test/example paths are byte-identical across the two
released archives; [release issue #260](https://github.com/uberfap/tensor-geometry/issues/260)
is complete. Fraction-free integer elimination was not included in 0.14.0
and is included in 0.15.0.

## 0.15.0: certified CRT, exact elimination and metric certificates

The stable promotion retains the exact core Rust source and existing
tests of [review candidate #298](https://github.com/uberfap/tensor-geometry/pull/298),
`08a5366a5b78515edc5a511b4dc77897bb23b788`, which passed
[Linux and Windows CI](https://github.com/uberfap/tensor-geometry/actions/runs/52696299160).
The mixed rational network worked example has corrected prime precision
and an explicit runtime regression in the existing MSRV CI lane.
The scope integrates the nine engineering increments already on main
`7e6c5210262a71ad2abc6225c622ee22f7425a22` plus the reviewed modular
research and provenance drafts listed below. The stable version has its
own trusted registry publication and clean-install gates; the review
candidate was not published as a prerelease.

| Feature | Implementation |
| --- | --- |
| Fraction-free integer rank/determinant with checked replay | [#274](https://github.com/uberfap/tensor-geometry/pull/274) |
| Primitive row/column extraction with exact factor reconstruction | [#276](https://github.com/uberfap/tensor-geometry/pull/276) |
| Rational row-LCM denominator clearing | [#278](https://github.com/uberfap/tensor-geometry/pull/278) |
| Finite tree metrics and four-point obstructions | [#280](https://github.com/uberfap/tensor-geometry/pull/280) |
| Shape-capped sparse support planning | [#269](https://github.com/uberfap/tensor-geometry/pull/269) |
| Validated Laplacian-minor bounds and graph application | [#273](https://github.com/uberfap/tensor-geometry/pull/273) |
| Reproducible integral homology/torsion application | [#265](https://github.com/uberfap/tensor-geometry/pull/265) |
| Exact lattice partition functions | [#267](https://github.com/uberfap/tensor-geometry/pull/267) |
| Exact linear-code weight enumerators | [#271](https://github.com/uberfap/tensor-geometry/pull/271) |
| Exact multi-prime square integer solves | [#284](https://github.com/uberfap/tensor-geometry/pull/284) |
| Full pinned package payload provenance | [#287](https://github.com/uberfap/tensor-geometry/pull/287) |
| Certified rectangular rank/kernel/affine solves | [#288](https://github.com/uberfap/tensor-geometry/pull/288) |
| Shared-modulus batched CRT | [#290](https://github.com/uberfap/tensor-geometry/pull/290) |
| Integrated CRT block solves and exact integer tensor networks | [#292](https://github.com/uberfap/tensor-geometry/pull/292) |
| Mixed rational CRT, rational affine and integer/rational determinant witnesses | [#295](https://github.com/uberfap/tensor-geometry/pull/295) |
| Opt-in tighter and determinant-certified strategic square CRT | [#297](https://github.com/uberfap/tensor-geometry/pull/297) |

### Fraction-free integer rank and determinants

Issue [#259](https://github.com/uberfap/tensor-geometry/issues/259) adds an
opt-in checked Bareiss path with compact replayable pivots, independent
Leibniz/minor fixtures, and a reproducible work/allocation comparison.
See [the development guide](docs/fraction-free-integer.md). No automatic
algorithm selection or change to existing rational APIs.
Issue [#275](https://github.com/uberfap/tensor-geometry/issues/275) adds
explicit primitive row/column content extraction, checked factor
reconstruction, and normalized replay.

### Rational denominator-cleared rank and determinant

Issue [#277](https://github.com/uberfap/tensor-geometry/issues/277) adds
an opt-in row-denominator LCM bridge to the checked integer backend,
with canonical rational determinant recovery, checked replay, cumulative
budgets and independent rational minor fixtures. See the [development
guide](docs/denominator-cleared.md). No change to existing rational dispatch.

### Finite tree-metric certificates

Issue [#279](https://github.com/uberfap/tensor-geometry/issues/279) checks
the rooted four-point condition of a validated finite metric, constructs
a half-tick weighted tree or returns a specific obstruction, and
independently replays every path distance and the tree topology. See
the [development guide](docs/tree-metric.md). This does not certify
Euclidean, planar, or modular realizability.

### Multi-prime square integer block solving

Issue [#283](https://github.com/uberfap/tensor-geometry/issues/283) adds
opt-in exact integer nonsingular square solving with multiple RHS,
strict bounded reconstruction and a checked common-denominator witness.
See [the development guide](docs/modular-square-solve.md).

Issue [#285](https://github.com/uberfap/tensor-geometry/issues/285) extends
the shared bounded modular core to arbitrary positive-shape integer rank,
kernel and mixed-consistency block solving. A nonzero modular pivot minor
certifies a lower rank bound, exact replay proves its matching upper bound,
and the same coordinate system classifies each RHS. See the
[development guide](docs/modular-rectangular-solve.md). Sparse elimination
and automatic dispatch remain separate.

### Shared-modulus batched CRT

Issue [#289](https://github.com/uberfap/tensor-geometry/issues/289) shares
the modulus product and modular inverse across a fixed block of signed
integer output coordinates, with atomic complete-row insertion and bounded
independent replay. See [the development guide](docs/modular-batch-reconstruction.md).
The paired and network contraction engines retain their existing dispatch;
a checked application example reconstructs a wide integer network output
using internally derived prime-field observations and an explicit bound.
Issue [#291](https://github.com/uberfap/tensor-geometry/issues/291)
integrates that batch into exact determinant/Cramer block solving and
adds opt-in certified wide integer network execution in both dense and
sparse storage. See the [development guide](docs/modular-integer-network.md).
Automatic field generation, automatic arithmetic dispatch, and
value-aware sparse schedule selection remain separate future work.

### Certified rational CRT pipelines

The mixed-storage rational network, rational rectangular affine and signed
integer/rational determinant bridges are included as opt-in APIs, with primitive content and denominator scaling,
independent verification and cancellable factored materialization.
Support matching and SCC diagonal blocks certify structural singularity,
reduce determinant precision and restrict clearing to relevant entries.
See the [development guide](docs/modular-rational-pipelines.md). Remaining
work includes automatic prime
scheduling and broader sparse matrix elimination. The strategic square
solver also includes tighter column-L1 caps and determinant-certified
early multiply-back. Default dispatch is unchanged.

## Later directions

- **Arithmetic and tensor networks:** sparse arbitrary-precision elimination and automatic precision scheduling; broader exact modular operations; interchangeable certificates, projective and compound heights, and larger bounded tensor trains.
- **Network algorithms and verification:** checked substitutions, wire-width and trace certificates, network interchange, and better contraction plans measured on reproducible workloads. Stable sorting plans, Beneš routing and replay, and Boolean circuit compilation to sparse trivalent networks belong in examples or an opt-in module, not the core defaults. Consider a separate crate only if requested; do not add dependencies or start a separate project by default.
- **Geometry and spectral research:** rational distance constraints and finite metric obstruction certificates; independently audit each proposed four-point, CAT(0), six-point, or weighted wire-energy inequality and cite its exact hypotheses before certifying it. Passing a finite ordinary-pseudometric check does not establish modular realizability. Other directions include stronger certified planar cut integration, two-error bounds, placement certificates, and structured minimum-rank bounds. Quadratic-field traces, certified dyadic rounding, and number-field approximation remain exploratory.

The modular-plane existence proof, unrestricted asymptotic tensor rank, and general adelic spectral comparison are research directions, not implemented or guaranteed algorithms. Placement work distinguishes attained optima, infima, and unresolved gaps.

## Readiness for 1.0

- Audit API consistency, field choice, errors, and resource limits; define a deliberate compatibility policy.
- Audit and stabilize certificate formats against the cross-version, mutation, and malformed-input tests already in place.
- Maintain independent mathematical oracles, reproducible benchmarks, examples, and tutorials.
- Validate a WebAssembly build; consider separate foreign-language bindings only if justified.
- Reconcile completed or superseded issues with shipped evidence while preserving research records.

Release gates retain exact-source Linux and Windows checks on stable Rust and Rust 1.85, clean package and registry installation checks, zero production dependencies, and no unsafe Rust in the core. Document which answers are exact, enclosed, or heuristic, and what the budgets cover. Small benchmarks are not universal performance guarantees.

## Mathematical references

- [Arithmetic Tensor Geometry, Volume I: Multilinear algebra and Diophantine approximation](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view)
- [Arithmetic Tensor Geometry, Volume II: The modular plane](https://drive.google.com/file/d/1h-fTkHzh8B8temB1gvj5s6GIDwRd7Wma/view)
- [Both PDFs and the TeX sources](https://drive.google.com/drive/folders/1e5Yf121oOEzIHhhOHv9O85xL77fxs7Pi)

These AI-authored books credit GPT-6.3 Astra; the linked sources are the December 2026 revisions. The books have not been independently reviewed in full. Independently check the finite result and hypotheses used by each implementation; a citation is not a claim that the full theorem or research program was verified.
