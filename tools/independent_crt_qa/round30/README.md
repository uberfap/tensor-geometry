# Independent CRT arithmetic/certification audit: 30-round follow-up

Review-only, no production dependency, no implementation branch merge and no release. This
addendum extends the first 15-round audit. Python generators use only the standard
library (integer, Fraction, brute-value assignment and independent Gaussian/Leibniz
determinants); Rust tests use public APIs. Counters are resource-accounting
observations, not measured elapsed performance. All exact determinant assertions
were checked at the indicated pins; later implementation changes need replay.

## Replay against the appropriate checkout

This review-only branch contains the tests and research generators, not the
new APIs. Keep separate checkouts at the exact source pins:

- #292 (baseline): `73539af0cb5c87059f3efe06a66116b7cbff01c9`.
- #295 (mixed rational network): `228f8e39ed13e231693bd7ba6ea795503731ba13`
  initial constructor/verifier/materializer; rational affine API at
  `3abd8eeb8593ccf4911c35ab390ae4af215c83eb`; determinant/SCC implementation at
  `92622a1018428765a7f0c8c78f6d19c777e5cd24`. The latter contains all previous APIs.
- #297 (opt-in strategic square solver): `201f2e5c5bd71987427de03d2e1cce36e5ba6a3a`;
  its public independent strategy fixture is committed there. Do not expect
  #295 APIs in the #297 checkout until reviewed integration.

Run from this audit checkout, replacing the source path:
```sh
python3 tools/independent_crt_qa/round30/run.py --source /path/crt-292 --baseline
python3 tools/independent_crt_qa/round30/run.py --source /path/rational-295 --baseline --rational --determinant --exact-scc
python3 tools/independent_crt_qa/round30/run.py --source /path/strategic-297 --strategic
python3 tools/independent_crt_qa/round30/run.py --source /path/crt-292 --research
```
Rust 1.85.0 is selected by default; override with `--toolchain stable`.
The Python runner creates a temporary source copy, verifies fixture hashes,
runs only the selected test groups offline and never mutates the source.
`--exact-scc` intentionally pins the exact SCC L1 bound; omit this flag on
subsequently improved bounds (independent upper bound and sufficient shortest-prefix
checks still apply). On a space-constrained host set TMPDIR and CARGO_TARGET_DIR
to a scratch volume with enough space.

## Results / decision log

| Rounds | Independent result |
|---|---|
| 1–2 | Exact Frobenius and disconnected-component/orientation bounds. Frobenius improves 114/420, orientation dominates 131/420; combination saves only two prime passes in this fixture, so no universal eager optimization. |
| 3–5 | Primitive factor content and cross-cancellation. 184/195 networks improve bound; 1,149/2,466 feasible factors rescued from naive limb-limit overflow by pre-clear gcd. |
| 6–7 | 412 Fraction arithmetic pairs (2,060 operations), 160 rational affine systems; independent exact row-clearing and original-coordinate equations. |
| 8–11 | Cheap determinant+column L1 Cramer bounds and proof-driven exact multiply-back. 488 golden solves / 19,392 exact Cramer outputs; legacy accepted 1,229 fields → 1,188 tight → 1,163 proof-driven. Proof-driven adds 13.5% arithmetic work on this small fixture; four wide-RHS legacy failures recovered. Separate opt-in implementation #297. |
| 12–15 | 792 mixed rational network solves; exact canonical content, signed CRT, sparse support, 3,526 malformed + 163 compensated equivalent noncanonical witnesses refused. |
| 16–18 | Self-contained exact strategy fixture generation, adversarial global determinant sign proof, one-limb and midpoint certificates, strict Rust 1.85 build, stable Clippy/docs and package verification on #297. |
| 19 | Latest mixed rational preflight, global and per-coordinate cancellation and 10^18 ambient mixed sparse case; 594 cumulative cap replays and 2,271 one-short refusals. |
| 20–23 | 640 actual rational affine solves, 1,240 labels, 5,572 original unscaled identities; 2,817 forged coordinate proofs refused; 480 cumulative cap replays, 1,920 one-short refusals. One-limb augmented clearing and rank-zero compact large kernel. |
| 24 | Exact perfect-matching/SCC global determinant proof. 300 broader support cases: 104 tighter, 103 no matching, 8 singular despite matching. |
| 25–26 | 320 signed determinant cases including 130 singular and 38 beyond i128; legitimate zero field observations not skipped; direct external verifier refuses 1,882 malformed witnesses. |
| 27–28 | Hall-deficient occupied rows/columns certify zero with no primes under one-limb cap; exact SCC L1 cap agrees in all 320 cases, 68 tighter than old bound, 76 field evaluations saved. 640 cumulative budget replays, 2,560 one-short refusals, 1,870 malformed cert variants refused at exact SCC pin. |
| 29–30 | Portable source-independent tool bundle, deterministic fixture checksums, pinned remote repository readback and replay. |

The sparse/rational scale is factored until explicit materialization;
the original rational problem is verified, not only the cleared integer
surrogate. A provided zero matrix is not sufficient evidence for a wildly
malformed candidate. Support-only structural singularity is independent of
modular arithmetic; a perfect support matching does not imply nonsingularity.
A smaller certified modulus requirement is not by itself a performance
guarantee; the opt-in proof-driven strategy reports its failed exact replays.
