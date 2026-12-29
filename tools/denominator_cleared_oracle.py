"""Generate exact rational rank and determinant controls via Leibniz minors."""
import argparse
import itertools
import math
import random
from fractions import Fraction
from pathlib import Path


def determinant(square):
    n = len(square)
    return sum(
        (-1) ** sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        * math.prod(square[i][p[i]] for i in range(n))
        for p in itertools.permutations(range(n))
    )


def rank(a, rows, columns):
    for k in range(min(rows, columns), 0, -1):
        for rr in itertools.combinations(range(rows), k):
            for cc in itertools.combinations(range(columns), k):
                if determinant([[a[i * columns + j] for j in cc] for i in rr]):
                    return k
    return 0


def fixtures():
    alphabet = (Fraction(-1, 2), Fraction(0), Fraction(2, 3))
    for rows, columns in [(1, 1), (2, 2), (2, 3), (3, 2)]:
        for a in itertools.product(alphabet, repeat=rows * columns):
            yield rows, columns, a
    rng = random.Random(277)
    for rows, columns in [(3, 3), (4, 4), (3, 5), (5, 3)]:
        for i in range(16):
            common = 2 ** 129 + 7 if i % 4 == 0 else 1
            a = [
                Fraction(rng.randrange(-7, 8), common * rng.choice((2, 3, 5, 7)))
                for _ in range(rows * columns)
            ]
            if i % 4 == 1:
                for r in range(rows):
                    a[r * columns] = Fraction(0)
            elif i % 4 == 2:
                a[-columns:] = [2 * x - y for x, y in zip(a[:columns], a[columns:2 * columns])]
            elif i % 4 == 3:
                a = [Fraction(0) if rng.randrange(3) else x for x in a]
            yield rows, columns, a


def frac(x):
    return f"{x.numerator}/{x.denominator}"


def render():
    lines = ["# rows columns | row-major rational entries | exact rank | determinant or - | row LCMs"]
    for rows, columns, a in fixtures():
        d = frac(determinant([a[i * columns:(i + 1) * columns] for i in range(rows)])) if rows == columns else "-"
        scales = [math.lcm(*(x.denominator for x in a[i * columns:(i + 1) * columns])) for i in range(rows)]
        lines.append(f"{rows} {columns} | {' '.join(map(frac, a))} | {rank(a, rows, columns)} | {d} | {' '.join(map(str, scales))}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests/fixtures/denominator_cleared_oracle.txt"
    data = render()
    if args.check:
        if file.read_text(encoding="utf-8") != data:
            raise SystemExit("denominator clearing fixture mismatch")
        print(f"Verified {len(data.splitlines()) - 1} independent rational minor-based fixtures")
    else:
        file.write_text(data, encoding="utf-8")
