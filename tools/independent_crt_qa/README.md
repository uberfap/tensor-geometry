# Independent modular CRT quality audit — 2026-12-30

Review-only support for #291 / #292, #288 and #290. The harness is deliberately not a production dependency or part of default package tests. It uses separate deterministic Python standard-library exact arithmetic or direct Rust signed-integer enumeration, not the crate's CRT algorithm, as its oracle.

## Reproduce

From a clean checkout containing the dense integer network API and the oriented envelope bound:

```sh
python tools/independent_crt_qa/run.py --source . --toolchain 1.85.0
```

For the portable archive, run `python run.py --source /path/to/checkout --toolchain 1.85.0` from its extracted folder. The runner copies only crate metadata, source, tests and examples into a temporary directory, regenerates all four fixture files, adds temporary integration tests and invokes Cargo offline. It does not modify the source checkout or perform publication. The Rust toolchain must already be installed. If available, set `TMPDIR` or `CARGO_TARGET_DIR` to an appropriate scratch volume.

## Verified checkpoints and scope

Dense integration head **9bfee42c482551d2dd3e01c360e5bd4b9dfda89b** (local tree `3735936355d06c67e9942c60fe1c212a0e867a4c`). Independent readback matched the eight computational source blobs:

| File | Git blob |
|---|---|
| src/bigint.rs | fd9273e75dd43f33a9e71febd2ac35d029180352 |
| src/network_execute/modular_integer.rs | 9605b6c7dbe99ce6687212a97db62edda5ff6d83 |
| src/network_execute.rs | 59f2de1c58bd1b7326db1ab1df7e08ca5ddf0efe |
| src/network_execute/prime.rs | 6af5727b4fa607ae22e1fb5a7425f40c8391224b |
| src/explicit/prime_tensor.rs | 9ee4df7818d14287f824593450ace72f0fa76d59 |
| src/modular_reconstruction/square_solve.rs | 2f8755099775851e91b85e9d27d620ad0ceed48d |
| src/modular_reconstruction/rectangular_solve.rs | 7144844dd13f5421bf8ee4d50df8d8f0a5b3ca94 |
| src/modular_reconstruction/batch.rs | a4919acd96b8466118b282ce53603762e991454f |

All 13 integration tests passed on Linux Rust **1.85.0**, optimized, from a newly copied snapshot with freshly regenerated fixtures. These independent tests do not assert universal correctness or universal performance, and do not replace release acceptance. No native Windows replay was performed by this harness.

## Results

- **Batch CRT:** 1,233 exact prefixes and 33,651 bound outcomes (16,094 unique reconstructions, 16,639 impossible, 918 insufficient-uniqueness); 1,957 exact single-unit work/byte/limb cutoff failures refused atomically, 125 retries identical to successful state.
- **Field validation:** 4,811 moduli, with 266 accepted primes / 4,545 composite refusals incl. strong pseudoprimes, and 1,596 separate field/CRT arithmetic comparisons.
- **Rational CRT:** exhaustive independent bounded reduced-fraction enumeration: 18,660 unique, 86,421 impossible, 75,459 insufficient-uniqueness cases. Additional 500 signed full-u64-cap fractions, 3,400 prefix decisions, 784 deliberately tightened-bound and 1,000 one-short failures refused.
- **Square CRT:** 240 Python Fraction fixtures, 8,736 determinant-scaled Cramer coordinates, exact bound and sign, 1,229 accepted / 343 skipped fields; 240 exact cumulative-cap replays with precharged caller budgets; 1,680 one-short / malformed fields refused. Against old scalar solver at #288 checkpoint `7ee3110f0cc80b10d608a9614069ea6a45e83a23`, total logical integer work 6,608,904 → 2,462,968 (-62.7%); requested execution bytes 2,346,280 → 1,237,904 (-47.2%); requested arithmetic bytes 5,232,372 → 4,987,352 (-4.7%). Exact same fixtures and field sequences; these are charged resource counters, not timing or resident memory.
- **Rectangular CRT:** exhaustive small ternary/binary matrices with independent signed-minor enumeration; 8,852 solves, both discovery schedules and both field orders, 26,556 consistency decisions, 69,320 exact kernel/particular identities.
- **Existing prime network compatibility:** 1,920 public dense/sparse executions, 14,288 exact modular entries, dense and sparse execution counters identical before and after the shared internal execution refactor. Input topology includes independent/scalar factors, cycles, parallel edges, shuffled indices and directions.
- **New integer network CRT:** 120 deterministic arbitrary signed networks with a Python simultaneously enumerated index-assignment oracle. 960 executions including checked plan replay, 7,144 exact entries including 1,776 beyond i128, 224 zero-bound executions. Exact independent two-orientation envelope proof values; 568 tighter bounds versus L1 product, accepted fields 4,088 → 3,924 (-4.0%) for this workload. No universal savings claim. 2,161 forged certificates refused; 423 valid original/alternative/nonminimal or diagnostic-only mutations accepted. 120 exact constructor and 120 independent verifier cap replays; 1,434 one-short or malformed-field refusals.
- **Order-cap bug:** original network constructor accepted a zero-factor network with a rank-four intermediate under max_order=2 while its nonzero counterpart refused; independent reproduction confirmed on original constructor `74e4cc4ee899c6c8315db42c72f593a1b42d17d0`. Corrected verifier/preflight `366e1725eac2ebe7a7ef1fa34cfa0f3c390dfa3c` and dense checkpoint reject both zero/nonzero; a legal cap accepts and verifies the correct result.

The scalar rational oracle tests are regression coverage, not new rational batch functionality. No sparse integer CRT path is claimed by this checkpoint.

## Optional sparse integration acceptance

On a checkout containing both the sparse integer CRT constructor and verifier, add `--sparse` to the same command. This adds three opt-in integration checks (16 total). The original dense-only checkpoint remains runnable with the default command.

Exact later verification checkpoint **b277305f9a9d56db4e01870819c4556aa96025da**: source blobs `src/network_execute.rs` bb5ecc3a3fdbf9ffc9fce4fcd6756f405f10601e, `src/network_execute/modular_integer.rs` e1f3a7c6f901b6ff128768b1da26ac858b8316a7, and `src/network_execute/modular_integer/sparse.rs` 22cb3f3d4a11acaf6752f6159cee3c9c029cc127 matched pinned remote readback. All 16 independent tests passed Linux Rust 1.85 optimized on that snapshot, including dense/oriented-envelope replay after shared compiled-axis refactoring. New sparse checks:

- 960 sparse graph executions with checked plan replay, 4,640 nonzero coordinates against brute-force Python including 1,776 beyond i128 and 224 zero-bound runs. Independently checked complete sparse verification; 736 missing or explicit-zero coefficient forgeries rejected.
- Late support union with disjoint prime reductions, including 6, 10, 15 across primes 2, 3, 5 and a sufficient later prime.
- 10^18 ambient positions with one exact negative coordinate of magnitude (2^64−1)^2, under the explicit entry cap of 100; no dense ambient allocation.
- Cumulative constructor/verifier budgets reproduced at their exact reported caps with nonzero caller precharge; eight one-short refusals, at an ambient shape of 10^8 positions.

This is final integration acceptance for the audited snapshot, not an additional research round. Any later source changes (including sparse bound tightening) require rerunning the opt-in suite on the new exact head. The sparse oracle intentionally checks the exact entries, strict bound, prefix and verifier, not equality to the older L1 bound, so valid tighter bounds remain compatible.
