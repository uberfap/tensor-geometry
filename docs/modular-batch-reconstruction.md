# Shared-modulus exact signed block reconstruction

Development API, issue #289. Existing scalar
[modular reconstruction](modular-reconstruction.md) and existing
default dispatch remain unchanged. The opt-in square/rectangular block
solver and the new [integer network reconstruction](modular-integer-network.md)
reuse this batch.

## Algorithm and correctness

One `ModularBatchReconstruction` has positive fixed width w, a maximum
number of accepted distinct prime fields, a common positive modulus M,
and integer representatives x_i∈[0,M). Initially M=1 and every x_i=0.
For one complete observation row r_i in the validated prime field F_p,
reject noncanonical residues and repeated fields. When p is distinct
from previously accepted primes, M is invertible modulo p. Define

    u = (M mod p)^(-1) mod p,
    t_i = ((r_i − x_i mod p) u) mod p,
    x'_i = x_i + M t_i,
    M' = M p.

Compute u at most once per field (and avoid it when M mod p = 1 or every
difference vanishes). Each t_i lies in [0,p), so x'_i∈[0,Mp).
The old residues are preserved because the correction is a multiple of
M, and x'_i=r_i modulo p by construction. Thus the vector invariant
holds by induction, with a unique canonical representative per
coordinate. New values, new modulus, and the complete row of retained
observations are committed only after all fallible computations and
allocations succeed. Rejected insertions do not change the logical
state; consumed work and byte charges remain consumed.

For a signed bound B_i≥0, the condition M>2B_i guarantees that at most
one integer in [−B_i,B_i] lies in the residue class: any difference of
two distinct candidates has absolute value at least M. To find the
candidate, choose x_i if x_i≤B_i, or choose x_i−M if M−x_i≤B_i.
Otherwise no bounded candidate exists. If any coordinate lacks a unique
bounded candidate, the whole reconstruction returns a typed error.
Equality M=2B_i is deliberately **insufficient**, even if a particular
representative looks reasonable. The bound zero and M=1 certify a
literal zero coordinate without prime observations.

The bound policy is either `BatchMagnitudeBounds::Uniform(&bound)` or
`PerCoordinate(&bounds)`, with exactly one bound for each coordinate
in the latter case. `reconstruct_signed` independently reduces every
candidate modulo every retained field and checks each original residue.
`verify_signed` checks the same strict uniqueness threshold and magnitude
bounds, then direct replay without consulting the accumulated
representatives. `replay_integers` checks congruences alone, not bounds or
uniqueness. This is a certificate **relative to supplied exact
observations and trusted magnitude bounds**; a coherently corrupted
canonical residue row can encode other bounded data.

## Costs and resource limits

Compared to w independent scalar accumulators, the batch stores and
multiplies the modulus once per field, determines its residue once, and
computes its inverse at most once. Coordinate corrections and replay
still need O(w) operations per field, with arbitrary-precision costs
dependent on integer bit length. No asymptotic improvement over that
coordinate count is claimed.

The mutable BigIntBudget covers integer arithmetic, all requested owned
vectors (including metadata for representatives and retained observation
rows), and conservative loop charges. Width and congruence count are
fixed before admission. Atomic updates require a temporary replacement
vector, so cumulative requested bytes may exceed repeated scalar
accumulators. Scalar callers may also allocate their aggregate state
headers out of band. Compare the work counters and report both byte
totals; neither is an RSS or elapsed-time guarantee. The example uses
identical residue rows for the scalar and batched arithmetic comparison.

## Exact tensor network application

The [runnable example](../examples/modular_batch_reconstruction.rs)
performs the contraction ij,jk,kl→il on three signed 2×2 integer factors
with entries ±(2^63−1) and 0. For a fixed output, the contraction is a
sum of products of one entry from each factor. Its terms are a subset
of all entry tuples, since each contracted variable occurs in the
factors. Consequently the sum of absolute values over all tuples,
the product of the three factor-entry L1 norms, bounds every output
entry. This computable integer bound is deliberately conservative.
Field observations are produced internally by exact prime-field tensor
execution; each complete output vector is fed to one batch. Four
validated near-u64 primes make M exceed twice the proven bound. Three
nonzero output entries have magnitude 2(2^63−1)^3, well beyond i128.
Python separately multiplies the integer matrices, checks all emitted
prime-field residues, bound, modulus product and final CRT result.
This is a reproducible application rather than a new production network
compiler; individual prime network operations retain their existing
network limits, while the shared integer budget covers all CRT work.

## Reproduce

    cargo +1.85.0 test --locked --test modular_batch_reconstruction
    python tools/modular_batch_oracle.py --check
    cargo +1.85.0 run --locked --release --example modular_batch_reconstruction > batch-tensor.tsv
    python tools/modular_batch_oracle.py --check-tensor batch-tensor.tsv
    cargo +1.85.0 run --locked --release --example modular_batch_reconstruction -- --compare-scalar

The 80 deterministic independent fixtures use the closed-form CRT
summation formula (not the incremental correction recurrence). Every
prefix product and coordinate representative is checked, including
signed outputs, prime order permutations, near-u64 moduli, wide results,
zero coordinates and individual magnitude bounds. Additional tests
check malformed and duplicate observations, ambiguous bounds,
independent verification, exact one-short work/byte rollback and parity
with existing scalar reconstruction.

The [square solver](modular-square-solve.md) now reuses the batch for
determinant and Cramer coordinates. The [certified integer network APIs](modular-integer-network.md)
reuse it for internally evaluated dense and sparse tensor output. This does not claim that finite samples
certify an unknown magnitude bound or that an arbitrary prime execution
was correct merely because its residues are mutually consistent.
