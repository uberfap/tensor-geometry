# Certified modular integer networks (development API)

The opt-in dense and sparse entry points accept borrowed exact signed
`BigInt` inputs. These are row-major tensors with explicit extents and
physical labels. A scalar has shape `[]` and one dense entry (or no
stored sparse entry for zero). Sparse inputs contain sorted, distinct,
nonzero `(flat offset, value)` pairs; no explicit zero, repeated offset,
or out-of-range offset is accepted.

Use `execute_modular_integer_dense_network` or
`execute_modular_integer_sparse_network` in `network_execute`.
Each receives declared `NetworkIndex` cardinalities, labeled operands,
a greedy order / specified schedule / saved plan, distinct validated
`PrimeField` values, resource limits, and one caller-owned
`BigIntBudget`. Both return the exact signed result, sorted open
labels, output extents, recomputable magnitude bound, product of fields
actually used, and resource diagnostics. See the [dense
example](../examples/modular_integer_network.rs) and [sparse
example](../examples/modular_sparse_integer_network.rs).
This is a new, explicit API. It does not change arithmetic or storage
defaults, automatically generate primes, or turn the stable 0.14.0
crate into a different version.

## Global coordinate magnitude theorem

The existing pairwise topology convention is important: every label
appears in one factor (open coordinate) or exactly two distinct factors
(summed coordinate). Assign each summed label to exactly one incident
factor, creating a partition of the summed labels into owned sets
`O_i`. For each assignment u to the labels in `O_i`, define

    E_i(u) = max |A_i(entry)| over all assignments of that factor's
             other labels (including open coordinates),
    B_i = sum_u E_i(u).

For a fixed output coordinate, the absolute value of each summand in
the original network is bounded by the product of `E_i(u_i)`.
The variables u_i range independently because the owned sets partition
the summed labels. Therefore

    |output| <= sum_(all u_i) product_i E_i(u_i)
             = product_i B_i.

This is independent of the contraction order, valid for arbitrary
pairwise network topology, cycles, multiple edges and disconnected
components. Each B_i is at most the ordinary factor L1 norm and at most
the owned group count times the maximum absolute entry. Consequently
the product never exceeds either the product of full factor L1 norms,
or the number of summed-coordinate assignments times the product of
factor maxima. We compute both orientations (owner at lower and higher
input factor index) and take their smaller product. Either orientation
is a valid bound; the minimum remains valid. The bound is canonical
for the supplied factor order. It need not be optimal.

For dense inputs, the implementation stores a reference to the maximum
absolute coefficient in each owned-coordinate group. For sparse input,
only nonempty groups contribute; stored entries are sorted by their
group key, never expanding ambient groups. Comparisons are budgeted
without cloning each proposed maximum. All sums/products are exact
checked signed integer operations, with nonnegative magnitudes.

If an orientation exceeds the normalized integer limb cap, a successfully
represented other orientation is necessarily smaller. It is valid to
use the latter; a work/byte/allocation error is never ignored. A zero
factor yields bound zero after all topology, shape, schedule (including
intermediate orders) and input limb admission. No field computation
is needed in that case.

## Internal prime evaluation and strict CRT

All supplied fields are admitted and checked for duplicates, even if a
shorter prefix suffices. Before numeric contraction, multiply fields
until the first prefix with M > 2B. If the entire supplied list fails
that strict inequality, return an inconclusive insufficient-modulus
error, not an approximate tensor. A zero bound needs no observations
(M=1).

The topology is checked once and its physical contraction axes are
compiled once. For each accepted prime, reduce every exact input under
the same field, then run the ordinary checked prime-field contraction
kernel with exactly the validated schedule. Field input buffers are
adopted under the same execution budget rather than copied again.
The dense output coordinates are fed as a block to
[shared-modulus CRT](modular-batch-reconstruction.md). Signed
reconstruction independently replays the retained observations; the
strict inequality guarantees that at most one integer in [-B,B]
can lie in each congruence class.

### Sparse output support is exact

Every true zero coordinate yields zero in every accepted prime.
Conversely a nonzero integer x satisfying |x|<=B cannot vanish modulo
all accepted primes: their product divides x, but M>2B>|x|. Thus

    support(integer output) = union_p support(output modulo p).

Retain the complete sparse prime outputs, merge their sorted support
offsets and reconstruct only the union. An absent coordinate in one
prime supplies residue zero there. No bitmap or dense ambient result
is allocated. Every returned nonzero coordinate is backed by at least
one nonzero prime observation; omitted coordinates are proved zero.
An empty union may certify cancellation even if no input is zero.
An output-support limit is checked for the union itself, not just
for each individual field.

## Independent trusted-input replay

`verify_modular_integer_dense_network` and
`verify_modular_integer_sparse_network` recompute and check:

1. Trusted physical input shapes, labels, schedule and final output shape.
2. The exact input-derived envelope bound and product of distinct accepted
   fields; require the strict CRT uniqueness inequality again.
3. Every proposed coordinate is within that bound. Sparse certificates
   must additionally be canonical nonzero offsets.
4. Every accepted prime is evaluated against the original trusted factors,
   comparing **complete** output residues to the proposed integer tensor.
   Sparse comparison detects missing, moved and extra coordinates.

These verifiers do not reconstruct CRT, consult the constructor's
representatives or trust its observations/diagnostic counts. They share
the exact field contraction implementation; this is independent
certificate replay, not an independently coded prime kernel. The
Python oracle separately computes original-network integer sums without
any pairwise contraction or CRT. Accepted primes need not be provided
in the original order to verify a certificate. No external guessed
magnitude bound or untrusted residue rows are accepted by these APIs.

## Bounded resources and limitations

Planning occurs once and has its separate `NetworkPlanLimits`. The
caller-owned arithmetic budget covers bound formation, integer modulo
reduction, field product, CRT and replay. The explicit work/byte budget
covers construction/verification metadata, residue vectors, compiled
axes, every prime contraction and permutation, and sparse support union.
Dense scalar-operation preflight checks the plan's abstract operation
count multiplied by the number of accepted primes, before computation.
Sparse numeric joins instead use the actual checked sparse kernel's
entry/work/byte caps; reported multiplied pairs include cancellations.
No cumulative limits are reset between fields. The counters are logical
credits/requested capacity, not elapsed time, machine instructions or
peak RSS. Constructor and verifier have separate explicit limits; the
caller may reuse one arithmetic budget across both.

Dense entry caps apply to individual materialized shapes and peak
entries in the verified schedule. Sparse entry caps apply to stored
and temporary join buffers and the final support union, not the ambient
volume. Sparse ambient row-major offsets must fit usize, and the shared
shape planner still computes dense-model costs in u128, so an abstract
shape/cost overflow is a typed refusal even for tiny stored support.

The APIs do not infer missing primes, automatically select contraction
orders from sparse values, allow repeated/hyperedge labels, or widen
the existing fixed-width tensor API. All failures are typed and return
no partial signed tensor. They do not reconstruct rationals from
unbounded samples or imply any timing or universal storage improvement.

## Reproduce

    cargo +1.85.0 test --locked --release --test modular_integer_network --test modular_sparse_integer_network --test modular_integer_network_oracle
    python tools/modular_integer_network_oracle.py --check
    cargo +1.85.0 run --locked --release --example modular_integer_network
    cargo +1.85.0 run --locked --release --example modular_sparse_integer_network
    cargo +1.85.0 run --locked --release --example modular_integer_network -- --benchmark
    cargo +1.85.0 run --locked --release --example modular_sparse_integer_network -- --benchmark

The included 96 deterministic direct-assignment Python fixtures exercise
chains, cycles, parallel edges, disconnected factors and scalars, varied
axis orders, wide signed data and zeros. They verify 731 dense output
coordinates including 523 nonzeros and 163 wider than i128, 19 zero
bounds, the exact oriented bound, modulus and prime prefix for both
storage APIs, and independent verification. Further adversarial tests
check forged evidence, strict midpoint refusal, 100-million ambient
sparse shapes under tiny stored-entry limits, and exact versus one-short
work/byte/entry/limb/cumulative dense scalar caps.

Measured deterministic accounting (same exact inputs/prime schedules
and output, Rust 1.85 debug; elapsed measurements were variable):

| Workload | Explicit work before → after | Explicit requested bytes before → after |
|---|---:|---:|
| 12 dense factors, 20 fields, 2640 abstract scalar operations | 26,814 → 23,320 | 138,536 → 88,096 |
| 1,000,000 ambient sparse positions, 256 nonzeros, 22 fields | 54,765 → 46,210 | 192,282 → 114,458 |

Dense comparison is against the prior exact repeated-axis/duplicate
reduction-buffer implementation (draft checkpoint 1379959).
Sparse comparison is against the prior exact copied-union/per-field
alignment implementation (draft checkpoint 4ddc4d2). The arithmetic
counts are identical in both comparisons. These are reproducible
logical resource savings, not claims of faster execution on every
workload.
