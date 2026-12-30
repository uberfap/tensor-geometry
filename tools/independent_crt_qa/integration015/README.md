# Independent integration acceptance: tensor-geometry 0.15.0-rc.1

Review-only, no production or default test change. This harness targets the
combined source of #282, #284, #287, #288, #290, #292, #295 and #297.
GitHub `compare_commits` verified all eight as ancestors of the exact
candidate `08a5366a5b78515edc5a511b4dc77897bb23b788`, tree
`0279df640105bd2fb929b743715692bf63a9160e`. #293 deliberately remains a
separate audit branch. Local build used the identical tree at synthetic
checkout commit `b97568220066bb4a7e132524c9ffd257c91a1caf`.

The independent fixture enumerates every nonzero Leibniz term to derive
determinant-relevant support and canonical positive primitive row scales
without using the Rust support-matching or SCC implementation. It also
clears the original augmented rational system separately and constructs
a known exact RHS; the two different row-clearing paths must agree with
the direct Fraction determinant, the signed integer determinant of the
respective cleared matrix, the rational affine rank and original-variable
particular coordinates, and both opt-in integer strategic square methods.

On a **disposable** checkout of the exact candidate source:

```sh
python3 /path/to/this/audit/independent_cross_feature.py tests/fixtures/qa15rc_cross_feature.txt
cp /path/to/this/audit/qa15rc_cross_feature.rs tests/
cargo +1.85.0 test --offline --locked --release --test qa15rc_cross_feature -- --nocapture
```

Fixture SHA-256:
`23bd7670a24583e11f72264cb4d8ce6aa3cff2a15e1b6ecef7faf609dd24d0c4`.
220 input matrices (143 nonsingular, 61 support-deficient, 16 zero by
cancellation, 112 containing nonzero entries omitted from determinant
support, 19 exact determinants wider than 127 bits), tested with both
prime schedules. All 440 cross-feature runs, 572 strategic solves,
880 consistent RHS labels, 2,640 original rational equation identities
and 1,320 falsified scale/determinant witness refusals passed.

## Integration package and replay gate

At the exact tree above, Linux Rust 1.85.0 offline:
- 39 independent/strategic Rust tests passed (16 first audit, 17 second
  audit, 5 strategic tests, 1 integrated cross-feature test).
- Seven package provenance tamper tests passed.
- Clean local crate archive: 335 files, 1,148,485 bytes (1.1 MiB compressed),
  SHA-256 `bd56027855814ff7753d540cd689cba690d15443968ac9b3aad3a45740a278a5`.
- 332 original tracked source/fixture files verified byte-for-byte, exact
  version 0.15.0-rc.1, Rust edition 2024, MIT, zero production/build
  dependencies and one-package version-locked graph.
- A clean unpacked crate consumer compiled and ran 28 current README
  examples and 70 compatibility examples from five pinned prior README
  revisions plus verified stable v0.14.0, using the established old import
  rename where applicable.

The archive checksum is **local only**: Cargo VCS metadata refers to
the synthetic local commit above, not actual remote publication. This
is a Linux source-tree/package acceptance, not proof of registry upload,
release tag, Windows execution, hosted CI or future main provenance.
Those remain separate release workflow gates.
