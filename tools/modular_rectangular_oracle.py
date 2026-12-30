#!/usr/bin/env python3
"""Independent exact Fraction fixtures and replay for rectangular modular systems."""

import argparse
from fractions import Fraction
from pathlib import Path
import random

FIXTURE = Path(__file__).parents[1] / "tests/fixtures/modular_rectangular_solve.txt"


def rank(matrix):
    """Independent exact rational row reduction, not a prime-field rank."""
    a = [[Fraction(x) for x in row] for row in matrix]
    r = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        a[r] = [x / a[r][col] for x in a[r]]
        for i in range(r + 1, len(a)):
            v = a[i][col]
            a[i] = [x - v * y for x, y in zip(a[i], a[r])]
        r += 1
    return r


def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def make_cases():
    rng = random.Random(0x285C0DE)
    yield [[0, 0, 0], [0, 0, 0]], [[0, 0, -2], [0, 5, 0]]
    yield [[2, 0], [0, 3], [4, 6]], [[4, 4], [6, 6], [20, 19]]
    yield [[1, 0, 1], [0, 1, 2]], [[3], [5]]
    yield [[0, 0, 0], [1, 2, 4]], [[0, 1], [2, 2]]
    yield [[0, 6], [5, 0]], [[], []]
    yield [[0, 6], [5, 0]], [[1, 0], [0, 1]]
    yield [[3, 5, 7]], [[1, -2]]
    yield [[15, 0], [0, 1]], [[3, 0], [0, 7]]
    for t in range(160):
        m, n = rng.randrange(1, 10), rng.randrange(1, 10)
        r = rng.randrange(0, min(m, n) + 1)
        k = t % 5
        if r:
            # Independently chosen integer factors, including balance, zeros,
            # signed row/column permutations, and wide coefficients.
            l = [[rng.randrange(-5, 6) for _ in range(r)] for _ in range(m)]
            v = [[rng.randrange(-5, 6) for _ in range(n)] for _ in range(r)]
            if t % 9 == 0:
                for i in range(m):
                    for j in range(r):
                        l[i][j] *= (1 << (77 + j)) + 15
            if t % 11 == 0:
                v = [[x * 15 for x in row] for row in v]
            a = multiply(l, v)
        else:
            a = [[0] * n for _ in range(m)]
        # Construct some RHS by multiplying A by a random coefficient block;
        # perturb others. Actual consistency is calculated independently.
        z = [[rng.randrange(-5, 6) for _ in range(k)] for _ in range(n)]
        b = multiply(a, z) if k else [[] for _ in range(m)]
        for j in range(k):
            if (t + j) % 2:
                b[rng.randrange(m)][j] += rng.choice([-3, -1, 1, 3])
        yield a, b


def flat(a):
    return ",".join(str(x) for row in a for x in row)


def expected(a, b):
    r = rank(a)
    k = len(b[0])
    return r, "".join("1" if rank([row + [rhs[j]] for row, rhs in zip(a, b)]) == r else "0" for j in range(k))


def fixtures():
    lines = ["# rows|columns|rhs_columns|coefficient|rhs|rational rank|rhs consistency bits"]
    for a, b in make_cases():
        r, consistency = expected(a, b)
        lines.append("|".join(map(str, (len(a), len(a[0]), len(b[0]), flat(a), flat(b), r, consistency))))
    return "\n".join(lines) + "\n"


def exact_coordinates(minor, targets):
    """Solve a selected square minor by independent Fraction Gauss-Jordan."""
    n = len(minor)
    if not n:
        return []
    a = [[Fraction(x) for x in row + rhs] for row, rhs in zip(minor, targets)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if a[i][j])
        a[j], a[pivot] = a[pivot], a[j]
        d = a[j][j]
        a[j] = [x / d for x in a[j]]
        for i in range(n):
            if i != j:
                c = a[i][j]
                a[i] = [x - c * y for x, y in zip(a[i], a[j])]
    return [row[n:] for row in a]


def prime_minor_nonzero(minor, p):
    # Independent determinant elimination modulo the reported prime.
    a = [[x % p for x in row] for row in minor]
    n = len(a)
    for j in range(n):
        i = next((i for i in range(j, n) if a[i][j]), None)
        if i is None:
            return False
        a[j], a[i] = a[i], a[j]
        unit = pow(a[j][j], -1, p)
        for i in range(j + 1, n):
            c = a[i][j] * unit % p
            a[i] = [(x - c * y) % p for x, y in zip(a[i], a[j])]
    return True


def parse_ints(value, sep=","):
    return list(map(int, value.split(sep))) if value else []


def check_rust(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = list(make_cases())
    assert len(lines) == len(cases)
    checks = {"coordinates": 0, "kernel_entries": 0, "particular_entries": 0,
              "failed_rows": 0}
    for case, (line, (a, b)) in enumerate(zip(lines, cases)):
        index, rows, columns, d, nums, failed, kernel, particular, prime = line.split("|")
        assert int(index) == case
        d, prime = int(d), int(prime)
        rows, columns, nums, kernel = map(parse_ints, (rows, columns, nums, kernel))
        failed = [None if x == "-" else int(x) for x in failed.split(",")] if failed else []
        particular = [None if x == "-" else parse_ints(x) for x in particular.split(";")] if particular else []
        m, n, k = len(a), len(a[0]), len(b[0])
        r, consistency = expected(a, b)
        assert d > 0 and len(rows) == len(columns) == r
        assert len(set(rows)) == r and columns == sorted(set(columns))
        assert all(0 <= i < m for i in rows) and all(0 <= j < n for j in columns)
        assert len(failed) == len(particular) == k
        free = [j for j in range(n) if j not in columns]
        f, width = len(free), len(free) + k
        assert len(nums) == r * width and len(kernel) == n * f
        minor = [[a[i][j] for j in columns] for i in rows]
        target = [[a[i][j] for j in free] + b[i] for i in rows]
        if r:
            assert prime >= 2 and prime_minor_nonzero(minor, prime)
        else:
            assert prime == 0
        coord = exact_coordinates(minor, target)
        assert [x for row in coord for x in row] == [Fraction(x, d) for x in nums]
        checks["coordinates"] += len(nums)
        # Exact kernel entries in ORIGINAL variable order and nonzero
        # identity on free rows imply a full basis even for rectangular A.
        expected_kernel = [[Fraction(int(j == fcol)) for fcol in free] for j in range(n)]
        for p, j in enumerate(columns):
            expected_kernel[j] = [-x for x in coord[p][:f]]
        assert [x for row in expected_kernel for x in row] == [Fraction(x, d) for x in kernel]
        if f:
            assert multiply(a, expected_kernel) == [[0] * f for _ in range(m)]
        checks["kernel_entries"] += len(kernel)
        for j in range(k):
            x = [Fraction(0)] * n
            for p, col in enumerate(columns):
                x[col] = coord[p][f + j]
            residual = [sum(v * y for v, y in zip(row, x)) - rhs[j] for row, rhs in zip(a, b)]
            mismatch = next((i for i, value in enumerate(residual) if value), None)
            assert all(residual[i] == 0 for i in rows)
            assert mismatch == failed[j]
            if consistency[j] == "1":
                assert mismatch is None and x == [Fraction(v, d) for v in particular[j]]
                checks["particular_entries"] += n
            else:
                assert mismatch is not None and particular[j] is None
                checks["failed_rows"] += 1
    print(f"Verified {len(cases)} Rust certificates independently with Fraction: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare generated fixtures without replacing them")
    parser.add_argument("--check-rust", type=Path, help="independently replay Rust example output")
    args = parser.parse_args()
    generated = fixtures()
    if args.check:
        if generated != FIXTURE.read_text(encoding="utf-8"):
            raise SystemExit("rectangular fixtures differ")
        print(f"Verified {len(generated.splitlines()) - 1} independent exact rectangular fixtures")
    elif not args.check_rust:
        FIXTURE.write_text(generated, encoding="utf-8", newline="\n")
    if args.check_rust:
        check_rust(args.check_rust)


if __name__ == "__main__":
    main()
