# Exact rational CRT pipelines (development)

These opt-in interfaces extend the certified integer CRT core. They do
not change existing rational, fraction-free, prime-field or tensor
dispatch. The production library has no dependencies or unsafe Rust;
the existing Rust 1.85 floor is preserved. These are development APIs,
not claims about the released 0.14.0 package.

## Choose a workflow

| Need | Construct | Verify against trusted original inputs | Materialize |
| --- | --- | --- | --- |
| Mixed dense/sparse integer/rational network | `execute_modular_rational_network` | `verify_modular_rational_network` | `materialize_modular_rational_network` |
| Arbitrary rational rectangle, rank, kernel, mixed-consistency RHSs | `solve_modular_rational_rectangular_system` | `verify_modular_rational_rectangular_solution` | `materialize_modular_rational_rectangular_solution` |
| Signed arbitrary-precision integer square determinant, including zero | `determinant_modular_integer_matrix` | `verify_modular_integer_determinant` | already exact |
| Arbitrary rational square determinant | `determinant_modular_rational_matrix` | `verify_modular_rational_determinant` | `materialize_modular_rational_determinant` |

The network API is in `network_execute`; matrix workflows are in
`modular_reconstruction`. Every caller supplies validated distinct
`PrimeField` values and explicit limits. Integer coefficients and output
proofs need not fit i128. Prime choice and dynamic precision scheduling
remain caller-controlled; insufficient finite prime supply is a typed
error, not an approximate result.

## Primitive clearing and compact scale evidence

For reduced fractions nⱼ/dⱼ with dⱼ positive, let L be the LCM of the
denominators and c the gcd of the absolute raw numerators. The gcd of
cleared integers nⱼ(L/dⱼ) equals c: for any prime p dividing L, a
denominator with maximal p-adic exponent is coprime to its numerator and
produces a p-unit cleared integer; for p not dividing L, each L/dⱼ is a
p-unit. Thus the primitive integer coefficient is

```text
(nⱼ/c) (L/dⱼ),    original = primitive × (c/L).
```

This ordering avoids oversized *uncancelled* intermediate cleared
coefficients. The grouped scale is always positive (sign remains in the
primitive coefficients). The group is one network factor, one entire
augmented equation row, or one determinant-relevant row. A zero
augmented row has unit scale. For a literal-zero network factor,
all primitive factors are represented by empty support and all scales
are unit, after complete admission of the original topology, fields,
shapes, offsets and limbs.

### Mixed-storage networks

`LabeledExactTensor` borrows labels, extents and one of the four
`ExactNetworkEntries` variants. Dense factors must have exactly the
physical volume of coefficients; sparse flat offsets must be sorted,
unique, in range and nonzero. Dense factors are scanned to sparse
nonzeros. Sparse ambient arrays and sparse outputs are not densified.
Greedy, explicit and saved-plan schedules use the same checked sparse
topology. The constructor returns `ModularRationalNetworkExecution`,
containing the certified sparse primitive integer numerator and scales:

```text
output[index] = numerator[index] × product(scales).
```

Omitted coordinates are certified zero by the integer CRT support
union. The verifier re-derives the exact canonical scales and primitive
inputs from trusted originals and replays the complete integer witness.
The separate materializer admits stored compact shape, offsets and
positive scales, but does **not** substitute for checking an untrusted
witness against its original factors.

### Rational affine systems

`ModularRationalRectangularSystem` borrows positive row/column counts,
row-major coefficient and RHS blocks. RHS count may be zero. Primitive
clearing acts on the entire joint [A | B] row, so RHS-only denominators
are included. Invertible positive row scaling preserves the rational
rank, kernel, affine solution sets and first failed row classifications.
The integer modular result supplies the exact minor/row-span evidence
and compact coordinates in original variable order.

Both discovery schedules of the underlying integer rectangular solver
remain available; materialization returns the full common-denominator
kernel and consistent particular vectors only after trusted-input
verification, subject to output storage limits. Rank zero need not
materialize a dense identity kernel just to certify rank/consistency.

## Signed determinant CRT and structural bounds

A nonzero Leibniz term needs a perfect matching of nonzero entries.
Iterative augmenting paths find such a matching or prove the determinant
identically zero. This includes Hall-deficient matrices without an
empty row or column; no prime precision is needed in this case.

Given a matching π, set B[i,j] = A[i,π(j)]. The matched support graph
has edge i→j iff B[i,j] is nonzero. A simultaneous row/column
permutation in SCC topological order makes B block triangular, so

```text
det(A) = sign(π) × product_C det(B[C,C]).
|det(A)| ≤ product_C min(product of local row L1 norms,
                          product of local column L1 norms).
```

Stack-safe SCC traversal uses no second dense adjacency matrix. The
prime pass reduces and eliminates the diagonal blocks only; singleton
blocks need only a residue, and the matching's sign is computed by
cycle parity. A field in which a diagonal block is singular yields a
valid zero determinant observation, never a skipped field. The supplied
prime prefix must give M > 2B for the certified bound B. Independent
verification recomputes the original support and bound, exact distinct
prime product M, and signed field residues. It may accept a wider valid
bound or a nonminimal reordered field set if the strict uniqueness
inequality is still satisfied.

For rational determinants, only matched-support diagonal blocks undergo
primitive row clearing; deleting all other entries leaves the determinant
unchanged. This avoids irrelevant large denominator LCMs. The same
trusted support proof feeds integer bound derivation and field passes,
so the graph is not rebuilt after clearing. On structural zero, the
integer surrogate is logically zero with unit scales, but another dense
zero matrix is not allocated. Otherwise
`ModularRationalDeterminant` carries a signed integer determinant and
one canonical positive scale per retained row. The original rational
determinant is the product of those scales with the signed integer
value. Its independent verifier re-derives the contributing support and
row scales, rejecting algebraically compensated noncanonical witnesses.

## Materialization and resource contracts

For both mixed networks and rational determinants, scale numerator and
denominator factors are first cancelled pairwise across the entire
product. Then the primitive signed output numerator cancels against
remaining denominator factors before either product is formed. A
conservatively admitted common denominator may be aggregated and reused;
otherwise its factors remain separate. A zero result never needs a
scale product. This avoids false limb failures from unreduced products,
not a promise that arbitrarily large exact outputs or every possible
intermediate fit a given cap.

Every phase honors a cumulative `ExecutionBudget` (logical work,
requested allocation bytes, shape/order/entry constraints) and a caller
owned `BigIntBudget` (limbs, logical arithmetic work, requested bytes).
Reported counters are deltas including all stages of that invocation;
they are diagnostic only and never trusted by verifiers. No wall-time,
RSS or speed guarantee follows from logical counters. Failed operations
return typed errors, never partial numeric certificates.

## Reproducible example

`cargo +1.85.0 run --example modular_rational_graph` builds an exact
rational grounded Laplacian of a four-vertex graph. The determinant
CRT gives the weighted spanning-tree sum 64951/30030, independently
equal to the enumeration of all 16 trees. The rational affine CRT
voltage solution yields effective resistance 92482/64951, independently
checked by a principal cofactor ratio.

The integration tests and their independent deterministic Python
generators include full-assignment mixed network references and direct
Fraction/Leibniz determinant references. The latter enumerates the
support union of actual nonzero permutation products independently of
the Rust matching/SCC algorithm. To regenerate:

```text
python tools/modular_rational_determinant_oracle.py tests/fixtures/modular_rational_determinant.txt
cargo +1.85.0 test --test modular_rational_determinant_oracle
```

Examples of measured logical-cost savings, not universal timings:

- Triangular 64×64 integer matrix, one field, exact determinant 1:
  blockwise elimination reduced explicit work 39,842→25,730,
  explicit requested bytes 37,576→4,872, integer work 8,615→551.
- 240 exact rational determinant runs (120 direct Fraction matrices,
  two field orders): support-plan reuse and the structural-zero no-buffer
  shortcut reduced aggregate explicit work 288,202→227,514 and requested
  bytes 262,864→199,368. All exact values, scales and prefixes matched the
  independent oracle.
- A 128×128 Hall-deficient rational matrix with every row and column
  nonempty certifies zero with zero primes and 12,288 explicit requested
  bytes, under a 16 KiB cap.
- A diagonal matrix with ten 120-bit scale factors and ten reciprocal
  factors materializes exact determinant −1 at a four-limb limit; an
  uncancelled numerator product of approximately 1,200 bits would fail.

No automated conversion to a different scalar representation, sparse
matrix determinant elimination, arbitrary rank growth guarantee,
automatic prime generation or production-default dispatch is introduced.
