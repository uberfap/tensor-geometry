# Fraction-free integer elimination (development API)

The opt-in `explicit::fraction_free` module accepts a borrowed row-major
matrix of exact signed `BigInt` values. It returns the rank over ℚ and,
for square matrices, the signed integer determinant. Rectangular
inputs return no determinant. Singular squares return exactly zero.
The dimensions must both be positive; no sparse or fraction-valued input
conversion is implicit. The existing modular and rational APIs are unchanged.

```rust
use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{
        Limits, fraction_free::{
            fraction_free_integer_elimination, replay_fraction_free_integer_elimination,
        },
    },
};
let b = &mut BigIntBudget::new(BigIntLimits::default());
let a = [0, 2, 3, 5].into_iter()
    .map(|x| BigInt::from_i128(x, b).unwrap()).collect::<Vec<_>>();
let report = fraction_free_integer_elimination(2, 2, &a, Limits::default(), b).unwrap();
assert_eq!(report.outcome.rank, 2);
assert_eq!(report.outcome.determinant.as_ref().unwrap().try_to_i128(), Some(-6));
let replay = replay_fraction_free_integer_elimination(
    2, 2, &a, &report.pivots, Limits::default(), b,
).unwrap();
assert_eq!(report.outcome, replay.outcome);
```

## Mathematical invariant and replay

After selecting k pivot rows and columns, the trailing entries are determinants
of the ordered selected k×k minor bordered by the given active row and column.
For k=0 these are the original matrix entries, with the empty minor equal to 1.
Choose a nonzero bordered minor as the next pivot, swapping only active rows.
The Desnanot–Jacobi/Sylvester bordered-minor identity says that the next
bordered minor is exactly (pivot × entry − column entry × row entry) divided
by the preceding selected minor. The divisor is nonzero and the quotient
is integral; the implementation checks the remainder, including negative
pivots. When an active column is all zero, the Schur-complement column is
zero and cannot increase rank. When every remaining active column is zero
(or all rows are selected), the Schur complement has rank zero; the selected
minor has order equal to the full rational rank. For a nonsingular square
the final selected minor is the full determinant in pivot row order;
swap parity restores the original sign.

The tape records physical row and column indices at each pivot, not the
determinants themselves. Verification scans every active column, rejects a
missing, extra, wrongly positioned, inactive or zero pivot, and recomputes
the same checked updates with any supplied valid active-row choices. It
derives the answer from the trusted matrix; it is not an independent
alternative arithmetic implementation or a serialized identity certificate.

## Resources and comparison

`Limits` covers the admitted matrix, reserved worst-case pivot buffer,
logical coordinate work and requested buffer bytes. The caller's
`BigIntBudget` covers scalar copies, integer limb bounds, arithmetic work
and requested integer allocation bytes. Replay needs no owned pivot tape.
Successful charges are not refunded on failure. Intermediate products may
exceed the admitted limb cap even when the final answer fits. The result is
exact or an error; no partial rank estimate or automatic backend selection.

Reproduce the exact fixture set independently with:

```sh
python tools/fraction_free_oracle.py --check
cargo test --locked --test fraction_free
cargo run --locked --example fraction_free
```

The Python oracle expands determinants by Leibniz permutations and enumerates
all minors for rank. Its 1,622 cases include every ternary 2×2, 2×3 and 3×2
matrix, 1×1 matrices, and seeded up-to-5×5 wide, singular, sparse and
skipped-column cases. Rust also checks alternate tapes, malformed tapes,
exact and one-short resource ceilings, and cumulative budgets.

The example compares the new solver with complete rational determinant-only
elimination on identical integer matrices, asserts exact agreement and
replays the integer tape. Observed logical integer arithmetic work and
requested integer bytes from Rust 1.85.0 on Linux:

| Matrix | Work: fraction-free / rational | Bytes: fraction-free / rational |
| --- | ---: | ---: |
| 3×3 row swap | 75 / 1,102 | 124 / 1,800 |
| 3×3 singular | 68 / 632 | 112 / 1,072 |
| 4×4 dense small | 235 / 2,922 | 348 / 4,668 |
| 6×6 dense small | 1,004 / 11,401 | 1,392 / 17,576 |
| 8×8 dense small | 2,624 / 29,140 | 3,556 / 44,388 |
| 4×4 scaled by 2¹²⁸ | 66,332 / 7,031 | 2,708 / 8,896 |
| 6×6 scaled by 2¹²⁸ | 593,176 / 26,520 | 14,428 / 31,624 |
| 8×8 scaled by 2¹²⁸ | 2,571,487 / 66,469 | 45,516 / 76,388 |

These counters exclude input preparation, rational conversion, replay,
and formatting; they are neither measured time nor peak memory. A compact
pivot tape is useful, but large common factors can make the integer
division work substantially worse than rational elimination's cancellations.
No general performance dominance, pivot heuristic, or automatic fallback
is claimed. The two paths produce different certificate types.


## Optional primitive content reduction

`primitive_fraction_free_integer_elimination` first extracts positive
row gcds and then positive column gcds of the row-normalized matrix.
Zero lines use factor one. If the original matrix is A, the resulting
primitive matrix is B with A = D_r B D_c, where both diagonal factor
matrices have positive integer entries. Every nonzero column of B is
primitive by construction. A common divisor of a nonzero row of B
would divide that row before the column division, contradicting its
primitive row content. Thus B has primitive nonzero rows and columns.

Invertible diagonal scaling preserves rational rank. For a nonsingular
square, det(A) = det(B) times the product of all row/column factors; the
positive factors preserve the determinant sign. The implementation
multiplies the primitive determinant by each non-unit factor, never
forming a separate combined product on singular or rectangular input.
The largest magnitude of a partial product is at most that of the final
nonzero determinant, although the integer arithmetic implementation
can still require larger scratch/admission limits.

Replay recomputes content from the trusted original entries before
checking its pivots. There is no untrusted normalization metadata to
validate. The report returns both factor vectors; the combined usage
includes preprocessing, the same admitted matrix buffer, elimination,
pivot tape (only producer), and final reconstruction. Integer GCD and
division work consume the same caller-owned budget. Existing direct
elimination is unchanged.

Reproduce with `cargo test --locked --test primitive_fraction_free`
and `cargo run --locked --example fraction_free`. The normalized path
and replay match all 1,622 independent exact fixtures. A separate
wide separable-factor case verifies a negative determinant and factors
wider than i128, and tests a singular case where multiplying factors
would exceed the permitted limb count. Both producer and replay have
exact and one-short combined budget tests.

The same eight cases above now report content-normalized work and
requested integer bytes (stable Rust 1.101.0 on Linux):

| Matrix | Primitive work | Primitive bytes |
| --- | ---: | ---: |
| 3×3 row swap | 183 | 328 |
| 3×3 singular | 155 | 288 |
| 4×4 dense small | 326 | 532 |
| 6×6 dense small | 1,138 | 1,668 |
| 8×8 dense small | 2,819 | 3,960 |
| 4×4 scaled by 2¹²⁸ | 2,855 | 2,208 |
| 6×6 scaled by 2¹²⁸ | 6,455 | 5,492 |
| 8×8 scaled by 2¹²⁸ | 12,302 | 10,828 |

For the 8×8 common-content case this is about 209 times less logical
integer work than direct Bareiss and 5.4 times less than the rational
path. Already-primitive controls incur extra work. These are exact
budget charges, not elapsed-time measurements. No automatic selection,
general speedup, or sparse elimination promise is made.
