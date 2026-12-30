# Opt-in strategic square CRT solves (development API)

The existing `solve_modular_square_integer_system` and the rectangular pivot-minor solver retain their established strict behavior. The separately named `solve_modular_square_integer_system_strategic` offers two explicit modes for nonsingular square integer systems with one or more RHS columns:

- `ModularSquareStrategy::TightBounds`: intersect row and column Hadamard magnitude bounds, then require strict CRT uniqueness for the determinant and every Cramer numerator.
- `ModularSquareStrategy::ProofDriven`: certify the signed determinant first. Try centered representatives for Cramer coordinates; accept only after exact multiply-back. A mismatching early candidate is discarded and more distinct primes are collected. This is not a universal performance improvement.

The return value retains the same `ModularSquareSolution` (positive `|det A|` denominator and row-major determinant-scaled Cramer numerators). Separate determinant and optional Cramer bounds, prime lists, rejected replay counts and cumulative resource counters report construction evidence. An absent Cramer bound means the conservative nonnegative products exceeded the admitted normalized limb cap; a valid proof-driven exact candidate can still fit. No resource failure other than an optional mathematical bound's normalized limb excess is ignored.

## Cheap global bound

For the positive row/column L1 norms

    r_i = sum_j |A_ij|
    c_j = sum_i |A_ij|
    b_l = sum_i |B_il|

Hadamard gives `|det A| <= min(product r_i, product c_j)`. For every Cramer numerator obtained by replacing column j with RHS l,

    |C_jl| <= b_l * product_(h != j) c_h
           <= (max_l b_l) * product_(h != j_min) c_h

where `j_min` is the index of a smallest positive column norm. This is computed without division or square roots. The original common row bound `product_i (r_i + max_l |B_il|)` also bounds every Cramer numerator, so take the minimum of the two Cramer-wide bounds. In the literal zero-row/column case no nonsingular witness can exist. All nonnegative products are exact and checked. When one conservative orientation exceeds the caller's limb cap, another finite valid orientation may be used. No approximate bound is used.

The determinant and Cramer gates are separately checked with strict inequalities `M > 2 B_det` and `M > 2 B_cramer`. Comparison via `M - B > B` avoids constructing an unnecessary oversized `2 B` before enough primes exist.

## Proof-driven mode

For a fixed nonsingular integer A, the determinant and determinant-scaled Cramer values are recovered modulo every accepted validated prime. Once `M > 2 B_det`, the signed determinant is uniquely determined by its residues and trusted determinant bound. Denote its positive magnitude by d.

For each Cramer coordinate choose a centered representative of the combined congruence class, using the positive representative at an exact midpoint tie, and normalize by the sign of the recovered determinant. Independently replay the retained residues before this sign normalization. If the proposed numerator matrix N satisfies exact original-equation multiplication

    A N = d B

then nonsingularity over Q (independently witnessed by a prime field) forces `N = d A^{-1} B`, regardless of whether the modulus already exceeds the Cramer-wide bound. This certifies the exact Cramer numerator block. Midpoint candidates are not accepted from CRT alone. Failed product identities are inconclusive; continue only under the same cumulative work/byte/limb budgets. When the full bound is sufficient, use ordinary strict signed CRT. Error or exhausted supplied primes return no partial solution.

## Independent exact determinant verifier

The existing `verify_modular_square_solution` verifies the unique rational solution, not that an arbitrary proposed denominator equals the determinant magnitude.

For untrusted strategic evidence, use `verify_modular_square_strategic_solution`. It re-derives a determinant-only bound from trusted coefficient data, validates distinct supplied certificate fields and their strict modulus, independently computes every signed determinant residue by forward elimination on A alone, and requires one consistent sign of the proposed positive denominator across every field. It then independently verifies nonsingularity and the exact integer multiply-back. The strict signed bound proves that the positive denominator is exactly `|det A|`, and uniqueness proves the Cramer numerators. Neither constructor residues, claimed Cramer/other bounds, prefix order nor counters are trusted. A valid certificate may contain a longer sufficient set of distinct nonsingular primes.

## Example and reproducibility

See [modular_square_strategic.rs](../examples/modular_square_strategic.rs). Regenerate the independent 244 exact Fraction golden cases with Python standard library only:

    python tools/strategic_square_oracle.py
    cargo +1.85.0 test --offline --release --test modular_square_strategic

The fixtures include 240 prior broad signed, wide Cramer cases and four identity/diagonal-style wide-RHS systems unavailable under the old conservative bound. Explicit tests include a one-limb proof where both Cramer bounds exceed the cap, exact midpoint ambiguity, forged mixed-sign determinant residues that satisfy the old rational-only verifier, malformed fields and exact one-short shared budgets.

Local independent matched workload (240 systems, both prime order schedules): old / tight / proof-driven field passes 1,229 / 1,188 / 1,163. Tight charged integer work 2,462,968 -> 2,463,531; proof-driven 2,794,369, including failed early multiply-back attempts. Costs are logical accounting, not wall-clock estimates or universal acceleration. For the four wide RHS cases, the old supplied-field set is insufficient while both explicit alternatives succeed. No release, automatic dispatch change or universal bound optimality claim.
