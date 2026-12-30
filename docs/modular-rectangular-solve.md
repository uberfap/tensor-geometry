# Exact modular rectangular integer systems

Development API, not a change to the published 0.14.0 API or existing
fraction-free and rational dispatch. Supported inputs are dense
row-major arbitrary-precision integer matrices with positive dimensions
(m rows, n columns) and k ≥ 0 right-hand sides. Solutions are over ℚ,
not integer points or modular approximations. All primes are validated
`PrimeField` values and must be distinct.

## One compact certificate for the whole affine system

Let A be m×n and B be m×k. A successful solve returns:

- rank r, selected original row indices I and strictly increasing original
  column indices J (both of cardinality r);
- a positive common denominator d and row-major integer numerator
  array [C | Y] of shape r×(n−r+k), where F is the increasing complement of J;
- a field p proving the selected r×r minor A[I,J] is nonsingular
  modulo p (absent exactly when r=0);
- one first failed row index per inconsistent RHS, or None for consistency.

The equations verified over integers are

    A[:,J] C = d A[:,F],
    A[I,J] Y = d B[I,:].

For each RHS l, the verifier tests A[:,J] Y[:,l] = d B[:,l] on **all**
original rows, returning the first row at which it fails.

The nonsingular minor proves rank over ℚ at least r. The exact column
span identity proves rank at most r, so both bounds hold. For r=0, the
span identity requires every entry of A to be exactly zero. Define
dimension n−r kernel basis columns in original variable order by

    K[J,:] = −C/d,
    K[F,:] = I_(n−r).

Direct substitution gives A K = 0, and the identity on the free
coordinates proves the columns independent. Their count equals nullity,
so they span the full kernel. For a consistent RHS l, choose particular
solution x_l[J] = Y[:,l]/d and x_l[F]=0. Then all solutions are x_l + K u
for arbitrary u∈ℚ^(n−r). A failed row proves B[:,l] is outside the column
span of A, since any coordinates in this span are uniquely determined
by the selected rows I. Merely returning the failed row without the
selected-row coordinate identity would not prove inconsistency.

Neither CRT precision nor rank modulo p alone proves exact rank. An
external witness must pass independent verification against the
original A and B. The verifier performs Gauss–Jordan elimination on the
original minor, not on the discovered elimination matrix, and exact
integer replay of all coordinates. It does not repeat the CRT.

The compact representation avoids allocating an n×(n−r) basis when r is
small. `materialize_modular_rectangular_solution` first verifies the
compact certificate, then expands the kernel and consistent particular
vectors with one positive denominator. Its output allocations are checked
under the same budget as replay. No reduced-fraction or canonical
pivot-order claim is made. For the construction, d is the absolute
selected-minor determinant, except the literal zero and full-column-rank
rank-only paths where d=1.

## Discovery

For each supplied prime, forward elimination on the rectangular matrix
with original row tracking finds a pivot minor. Its determinant is
nonzero modulo that prime. Two schedules are exposed:

- `LargestObserved` (default): discover the largest rank seen across
  available primes, stopping immediately at rank min(m,n). Reconstruct
  the first pivot minor of that rank. If its CRT product is insufficient,
  revisit fields for alternate same-rank pivot minors.
- `ProofDriven`: try exact certification as soon as each strictly
  increasing modular rank is encountered. If the span checks succeed,
  skip further discovery. If exact span replay fails or the selected
  minor's CRT product is insufficient, continue discovery of greater
  rank. Insufficient precision also allows a different minor of the same
  rank, whereas exact span failure excludes every minor of that rank.
  Resource failures or other errors stop immediately. The two schedules
  skip previously attempted ordered pivot profiles at the current rank.

Both schedules use the existing bounded square integer solver on
A[I,J] with concatenated RHS [A[I,F] | B[I,:]]. It reconstructs
determinant-scaled Cramer numerators using a strict magnitude bound and
skips prime reductions where the selected minor becomes singular.
Full column rank with k=0 needs only the independent minor check, with
no CRT reconstruction. A literal zero coefficient matrix needs no prime
at all, but still verifies all RHS. A finite prime list can miss all
nonzero minors or leave insufficient CRT modulus even if a solution
exists. Such failures never return a partial answer.

For r>0, the leading modular elimination cost per examined prime is
O(m n r); CRT solves the small r×r pivot system with n−r+k RHS per
accepted prime. Exact span replay performs at most m r (n−r+k)
integer multiply-add pairs plus target products. Actual bit complexity
depends on input and reconstructed coefficient magnitudes. No
asymptotically faster arbitrary-integer rank or sparse solver claim
is made.

## Resource accounting

The operation limits bound the number of supplied primes, individual
entry buffer sizes, cumulative requested element bytes and logical work
units. The independently supplied mutable BigIntBudget constrains limb
sizes, integer work and requested integer-storage bytes across calls.
Discovery, selected square reconstruction and certificate replay use one
execution budget and the same integer budget. All failed proof-driven
attempts consume these cumulative budgets as well. Statistics
`reconstruction_fields` and `skipped_fields` describe the final successful
minor, not failed trials. These are explicit requested-allocation and
logical-work counters, not resident memory or wall-clock guarantees.

## Reproduce

    cargo +1.85.0 test --locked --test modular_rectangular_solve
    cargo +1.85.0 run --locked --example modular_rectangular_solve
    python tools/modular_rectangular_oracle.py --check
    cargo +1.85.0 run --locked --release --example modular_rectangular_solve -- --oracle > rectangular-evidence.tsv
    python tools/modular_rectangular_oracle.py --check-rust rectangular-evidence.tsv
    cargo +1.85.0 run --locked --release --example modular_rectangular_solve -- --oracle-proof-driven > rectangular-proof-evidence.tsv
    python tools/modular_rectangular_oracle.py --check-rust rectangular-proof-evidence.tsv
    cargo +1.85.0 run --locked --release --example modular_rectangular_solve -- --compare-discovery

The 168 deterministic Fraction fixtures include rectangular, singular,
rank-zero, signed, wide-integer and mixed-consistency cases. Independent
Python rational Gauss–Jordan checks the actual Rust-selected minor and
every returned coordinate; modular determinant elimination checks the
prime witness; exact kernel and RHS multiplies validate materialized
outputs in original coordinate order. The proof-driven comparison uses
one deterministic 100×96 matrix of rank 5 with 4 RHS and a unit leading
minor. It checks identical output before comparing counters and reports
elapsed time only for the local run. No universal speedup is implied.

Source: [rectangular solver](../src/modular_reconstruction/rectangular_solve.rs).
The square core's shared-budget refactor does not change public square
solver output semantics.
