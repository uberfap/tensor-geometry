# Multi-prime square integer solution (development API)

The opt-in `solve_modular_square_integer_system` accepts a positive-order
integer matrix `A` and a positive number of integer RHS columns `B`.
Both are borrowed row-major slices of checked `BigInt` entries. The
result is a common-denominator representation `X = N/d`, with `d > 0`.
Pass the identity as `B` for the inverse. The constructor returns
`d = |det A|`, not a globally reduced common denominator. Use
`BigRational::from_ratio` for individually reduced entries.

The caller supplies distinct validated `PrimeField` values. At each prime,
one block Gauss–Jordan elimination is applied to `[A|B]`. Unnormalized
pivots and row exchanges accumulate the determinant residue. If rank
drops at this prime, the reduction is skipped. Otherwise the residues of
`det(A) X` are the Cramer numerators. One exact batch CRT accumulator
recovers the row-major numerator block and the determinant together, sharing
the field inverse and modulus product. The common-bound proof is unchanged.

For row `i` use the conservative bound

    R_i = sum_j |A_ij| + max_l |B_il|.
    M = product_i R_i.

The usual Hadamard determinant inequality bounds each determinant, since
its Euclidean row norm is at most its absolute row sum. Every Cramer
matrix differs by replacing just one column of `A` with one of `B`'s
columns, so its row sum also does not exceed `R_i`.
The accumulated product of the nonsingular primes must be **strictly
greater than `2M`** before reconstruction, regardless of the residue's
apparent size. The constructor uses `ModularBatchReconstruction::reconstruct_signed`
and its direct congruence replay for the entire determinant/Cramer block,
then transfers the determinant's sign to all numerators.

A caller can supply different primes to get a new result. A singular
reduction does not imply singularity over the rationals. A lack of
nonsingular observations, a small combined modulus or a budget error
is inconclusive, and never returns a partial rank or solution. General
singular, rectangular and sparse affine systems are not part of this API.

## Independent solution verification

`verify_modular_square_solution` accepts a trusted `A, B` and an
untrusted positive-denominator witness. It checks all dimensions and
integer limb caps, recomputes nonsingularity over one supplied prime
by forward elimination on the coefficient residuals only (not the
constructor's block Gauss–Jordan path), and checks the exact integer
identity `A N = d B`. Thus the result is the unique rational solution:
the prime witness proves `det A ≠ 0` over the integers and the product
identity proves existence. This verifier does not certify that an
external denominator is the exact determinant magnitude or that it is
reduced. It verifies the solution without repeating any CRT computation.

The caller's shared integer budget charges bound formation, reductions,
CRT limb arithmetic and multiply-back. The separate `Limits` covers
cumulative logical modular / verification work and requested buffers,
including all primes (with a separate supplied-prime cap). Integer
allocation and execution buffer consumption are recorded independently.
These are not real-time or process-RSS guarantees. The conservative
bound can be excessive, and retaining complete observations and transactional
replacement coordinates costs memory. This is a separate opt-in alternative; the existing
dense rational and fraction-free backends are unchanged.

Run:

    cargo run --locked --example modular_square_solve
    cargo run --locked --example modular_square_solve -- --benchmark
    cargo test --locked --test modular_square_solve
    python tools/modular_square_solve_oracle.py --check

The 160 deterministic Cramer fixtures use independent signed Leibniz
permutation sums for each determinant, up to 5x5 and three RHS columns.
They include genuinely wide coefficients and exact negative determinant
sign recovery. Checks also cover bad primes, positive common denominators,
insufficient CRT, forged multiply-back and prime witnesses, malformed
dimensions, and exact versus one-short cumulative resource limits.

## Batched reconstruction accounting comparison

On the deterministic `--benchmark` workload (order 8, 32 RHS columns),
the scalar-CRT baseline and batched candidate use the same three accepted
and three skipped primes and produce exactly the same determinant and
all 256 Cramer numerators. With Rust 1.85 debug, the deterministic
arithmetic work decreases from 190,551 to 112,993 (40.7%); the explicit
execution work decreases from 33,395 to 32,374. Requested execution-buffer
bytes decrease from 54,896 to 22,152, while requested arithmetic bytes
increase from 169,720 to 180,208 due to transactional replacement blocks.
The counters are logical resource charges, not elapsed time or RSS.
Do not infer a general speedup from this one example.
