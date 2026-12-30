"""Generate exact direct Fraction/Leibniz determinant and canonical row-scale fixtures.

Independent support proof: enumerate every nonzero permutation product,
take the union of its matrix entries, then clear only those entries. This
does not reproduce the Rust bipartite matching or SCC implementation.
"""
from fractions import Fraction
from itertools import permutations
from math import gcd, lcm, prod
from random import Random
from pathlib import Path
import sys


def parity(p):
    return (-1) ** sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))


def oracle(a):
    n = len(a)
    keep = set()
    value = Fraction(0)
    for p in permutations(range(n)):
        term = prod(a[i][p[i]] for i in range(n))
        if term:
            keep.update((i, p[i]) for i in range(n))
            value += parity(p) * term
    if not keep:
        return value, [Fraction(1)] * n, 0, len(keep)
    scales = []
    primitive = []
    for i, row in enumerate(a):
        row = [x if (i, j) in keep else Fraction(0) for j, x in enumerate(row)]
        denominator = lcm(*(x.denominator for x in row))
        cleared = [int(x * denominator) for x in row]
        content = gcd(*cleared)
        assert content > 0
        scales.append(Fraction(content, denominator))
        primitive.append([x // content for x in cleared])
    exact = sum(
        parity(p) * prod(primitive[i][p[i]] for i in range(n))
        for p in permutations(range(n))
    )
    assert Fraction(exact) * prod(scales) == value
    return value, scales, exact, len(keep)


def encode(xs):
    return ",".join(f"{x.numerator}/{x.denominator}" if isinstance(x, Fraction) else str(x) for x in xs)


def main(path):
    rng = Random(29420261230)
    lines = []
    counts = [0, 0, 0]
    for case in range(120):
        n = 1 + case % 5
        mode = (case // 5) % 8
        wide = [1, (1 << 31) - 1, (1 << 63) + 1, (1 << 89) - 1][(case // 7) % 4]
        basic = lambda: Fraction(rng.choice([0, 0, -3, -1, 1, 2, wide, -wide]), rng.choice([1, 2, 3, 5, 7, 11, 13]))
        a = [[basic() for _ in range(n)] for _ in range(n)]
        if mode == 1:
            a[-1] = a[0][:] if n > 1 else [Fraction(0)]
        elif mode == 2:
            a[0] = [Fraction(0)] * n
        elif mode == 3:
            a = [[basic() if i < j else Fraction(rng.choice([-wide, 1, 3]), rng.choice([2, 7])) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
        elif mode == 4:
            if n > 1:
                a[0] = [Fraction(1, 3)] + [Fraction(0)] * (n - 1)
                a[1] = [Fraction(7, 5)] + [Fraction(0)] * (n - 1)
        elif mode == 5:
            a = [[basic() if i // 2 == j // 2 or i < j else Fraction(0) for j in range(n)] for i in range(n)]
        elif mode == 6:
            a = [[Fraction(1 if i != 0 else -1, 1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
        for i in range(n):
            factor = rng.choice([Fraction(1), Fraction(wide, 17), Fraction(17, wide)])
            a[i] = [factor * x for x in a[i]]
        rp, cp = list(range(n)), list(range(n))
        rng.shuffle(rp)
        rng.shuffle(cp)
        a = [[a[i][j] for j in cp] for i in rp]
        value, scales, primitive, kept = oracle(a)
        counts[0] += value == 0
        counts[1] += value.numerator.bit_length() > 127 or value.denominator.bit_length() > 127
        counts[2] += kept < sum(x != 0 for row in a for x in row)
        lines.append("|".join([str(n), encode(x for row in a for x in row), encode(scales), str(primitive), encode([value]), str(kept)]))
    path.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} independently derived Fraction fixtures; {counts[0]} singular, {counts[1]} wide, {counts[2]} discard noncontributing support")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
