"""Generate exact Cramer fixtures without using the Rust algorithm."""
import argparse
import itertools
from pathlib import Path
import random

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/modular_square_solve.txt"


def determinant(rows):
    n = len(rows)
    total = 0
    for p in itertools.permutations(range(n)):
        inversions = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        term = (-1) ** inversions
        for i, j in enumerate(p):
            term *= rows[i][j]
        total += term
    return total


def fixture_lines():
    rng = random.Random(1234957)
    lines = ["# order|rhs_columns|A row-major|B row-major|positive denominator|N row-major"]
    for case in range(160):
        n = 1 + case % 5
        k = 1 + case % 3
        while True:
            a = [[rng.randrange(-9, 10) for _ in range(n)] for _ in range(n)]
            b = [[rng.randrange(-9, 10) for _ in range(k)] for _ in range(n)]
            if case % 8 == 0:
                # Genuine >128-bit coefficients and many singular small primes.
                factor = (1 << (150 + case % 43)) * 30 + 30
                a[0] = [x * factor for x in a[0]]
                b[0] = [x * factor for x in b[0]]
            d = determinant(a)
            if d:
                break
        sign = 1 if d > 0 else -1
        nums = []
        for j in range(n):
            for l in range(k):
                replaced = [r[:] for r in a]
                for i in range(n):
                    replaced[i][j] = b[i][l]
                nums.append(sign * determinant(replaced))
        flat = lambda rows: ",".join(str(x) for r in rows for x in r)
        lines.append("|".join((str(n), str(k), flat(a), flat(b), str(abs(d)), ",".join(map(str, nums)))))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = fixture_lines()
    if args.check:
        if FIXTURE.read_text() != expected:
            raise SystemExit("fixture mismatch")
        print("160 exact Cramer fixtures verified")
    else:
        FIXTURE.write_text(expected)
