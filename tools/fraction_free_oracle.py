"""Generate exact integer rank/determinant fixtures by enumerating signed minors."""
import argparse
import itertools
import math
import random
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
    for rows, columns in [(1, 1), (2, 2), (2, 3), (3, 2)]:
        for a in itertools.product((-1, 0, 1), repeat=rows * columns):
            yield rows, columns, a
    rng = random.Random(259)
    for rows, columns in [(3, 3), (3, 5), (5, 3), (4, 4), (5, 5)]:
        for i in range(16):
            a = [rng.randrange(-9, 10) for _ in range(rows * columns)]
            if i % 4 == 0:
                a = [x * (2**141 + 17) for x in a]
            if i % 4 == 1:
                for r in range(rows):
                    a[r * columns] = 0
            if i % 4 == 2:
                a[-columns:] = [2 * x - y for x, y in zip(a[:columns], a[columns:2 * columns])]
            if i % 4 == 3:
                a = [0 if rng.randrange(3) else x * (2**97 + 1) for x in a]
            yield rows, columns, a


def render():
    lines = ["# rows columns | row-major entries | exact rank | determinant or -"]
    for rows, columns, a in fixtures():
        d = determinant([a[i * columns:(i + 1) * columns] for i in range(rows)]) if rows == columns else "-"
        lines.append(f"{rows} {columns} | {' '.join(map(str, a))} | {rank(a, rows, columns)} | {d}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests/fixtures/fraction_free_oracle.txt"
    data = render()
    if args.check:
        if file.read_text(encoding="utf-8") != data:
            raise SystemExit("fraction-free fixture mismatch")
        print(f"Verified {len(data.splitlines()) - 1} independent minor-based fixtures")
    else:
        file.write_text(data, encoding="utf-8")
