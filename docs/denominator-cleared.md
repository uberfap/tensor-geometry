# Denominator-cleared exact rational rank and determinant (development API)

The opt-in `explicit::denominator_cleared` module accepts a borrowed
positive-dimensional row-major matrix of canonical `BigRational` values
and returns exact rational rank and (for square input) a reduced
rational determinant. It depends only on the existing checked
fraction-free integer backend. The existing Gauss–Jordan APIs remain
available and unchanged; there is no automatic backend selection.

For each row i let d_i be the LCM of the positive input denominators.
Compute b_ij = d_i a_ij by exact division followed by multiplication.
Then B = diag(d_i) A has integral entries, and all d_i are nonzero.
Thus rank(B) = rank(A), with det(A) = det(B)/(product d_i) for squares.
After checked Bareiss elimination, the determinant is reconstructed by
successively cancelling gcd(numerator,d_i) before multiplying the
remaining scale into the denominator. Previous denominator factors
stay coprime to the numerator, because each step replaces the numerator
by a divisor of itself. No product of row scales is formed for singular
or rectangular matrices. Zero has canonical rational representation.

```rust
use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{
        Limits, denominator_cleared::{
            denominator_cleared_elimination, replay_denominator_cleared_elimination,
        },
    },
};
let b = &mut BigIntBudget::new(BigIntLimits::default());
let a = [(1, 2), (-1, 3), (2, 5), (1, 7)]
    .into_iter().map(|(n,d)| BigRational::from_i128(n,d,b).unwrap())
    .collect::<Vec<_>>();
let report = denominator_cleared_elimination(2, 2, &a, Limits::default(), b).unwrap();
assert_eq!(report.outcome.rank, 2);
assert_eq!(report.row_scales[0].try_to_i128(), Some(6));
assert_eq!(report.row_scales[1].try_to_i128(), Some(35));
assert_eq!(report.outcome.determinant.as_ref().unwrap(),
    &BigRational::from_i128(43,210,b).unwrap());
let checked= replay_denominator_cleared_elimination(
    2, 2, &a, &report.pivots, Limits::default(), b,
).unwrap();
assert_eq!(checked.outcome, report.outcome);
assert_eq!(checked.row_scales, report.row_scales);
```

Replay receives trusted original rationals and the integer pivot tape,
not supplied scale metadata. It independently recomputes scales, checks
each pivot via the existing integer verifier, and derives the same
determinant recovery. Alternate legal pivot rows are accepted. Missing,
invalid and extra pivots are rejected. The certificate is in memory;
it is not a serialized witness format and is not an independent
alternative to the underlying Bareiss arithmetic.

The caller's shared integer budget covers all LCM, exact division,
multiplication, elimination and determinant recovery operations. A
coordinate budget accounts for two input scans, row scale storage,
integer storage, and a conservative reconstruction credit on squares;
only the remaining byte/work allowance is passed to the integer backend.
Counters cover cumulative requested memory and logical work, not peak
allocation/RSS or time. A large row LCM or integral minor can exceed
limits even if a different exact elimination path could succeed. There
is no partial output, solve, inverse or sparse execution in this module.

## Reproducible checks

```sh
python tools/denominator_cleared_oracle.py --check
cargo test --locked --test denominator_cleared
cargo run --locked --example denominator_cleared
```

The Python Fraction oracle evaluates exact determinants by signed
permutations, rank by exhaustive minors, and row LCMs separately.
The 1,606 fixtures span every ternary 1×1, 2×2, 2×3 and 3×2 rational
matrix over {-1/2, 0, 2/3}, and wide seeded square/rectangular matrices,
including zero columns and row dependencies. Rust checks every result
and replay plus alternate and mutated pivot tapes, cumulative budget
boundaries, wrong shapes and a singular matrix whose combined
denominator would exceed the supplied limb cap.

The example compares the cleared backend to existing rational
determinant-only Gauss–Jordan on the same six exact inputs. Observed
logical integer work and requested integer bytes in a stable Rust
1.101.0 Linux debug invocation (excluding input construction, replay
and final display):

| Control | order | cleared / direct work | cleared / direct bytes |
|---|---:|---:|---:|
| row-common wide denominators | 3 | 824 / 2,065 | 1,096 / 2,756 |
| mixed small denominators | 3 | 375 / 1,197 | 576 / 1,936 |
| row-common wide denominators | 5 | 2,231 / 14,051 | 3,216 / 15,380 |
| mixed small denominators | 5 | 1,526 / 7,342 | 2,256 / 11,416 |
| row-common wide denominators | 7 | 5,264 / 47,862 | 6,844 / 46,228 |
| mixed small denominators | 7 | 8,595 / 56,564 | 5,700 / 43,088 |

These are counters, not wall-clock measurements or a claim that
denominator clearing always wins. The two methods produce different
certificate types, and the input-dependent size of cleared integer
minors is an important limitation.
