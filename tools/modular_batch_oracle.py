#!/usr/bin/env python3
"""Independent closed-form CRT fixtures for signed integer blocks."""
import argparse
from math import prod
from pathlib import Path
import random

FIXTURE = Path(__file__).parents[1] / "tests/fixtures/modular_batch_reconstruction.txt"
PRIMES = [2, 3, 5, 7, 11, 97, 101, 65537, 4294967291, 18446744073709551557, 18446744073709551533]


def global_crt(fields, residues):
    m = prod(fields)
    # Simultaneous sum formula, not incremental corrections.
    return sum(r * (m // p) * pow(m // p, -1, p) for p, r in zip(fields, residues)) % m


def csv(values):
    return ",".join(map(str, values))


def fixtures():
    randomizer = random.Random(0x289C0DE)
    lines = ["# primes|bounds|signed_values|prime-major residue rows|prefix products|prefix representatives"]
    for case in range(80):
        width = 1 + case % 12
        if case == 0:
            primes = [2, 3]
        elif case == 1:
            primes = PRIMES[-2:]
        elif case % 7 == 0:
            primes = PRIMES[:]
            randomizer.shuffle(primes)
        else:
            primes = randomizer.sample(PRIMES, 1 + case % 6)
        modulus = prod(primes)
        bound = (modulus - 1) // 2
        values = [randomizer.randrange(-bound, bound + 1) for _ in range(width)]
        values[0] = 0 if case % 2 == 0 else -bound
        if width > 1:
            values[1] = bound
        caps = [randomizer.randrange(abs(x), bound + 1) for x in values]
        rows = [[x % p for x in values] for p in primes]
        products, prefixes = [], []
        for j in range(1, len(primes) + 1):
            products.append(prod(primes[:j]))
            prefixes.append([global_crt(primes[:j], [row[i] for row in rows[:j]]) for i in range(width)])
        lines.append("|".join((csv(primes), csv(caps), csv(values), ";".join(map(csv, rows)), csv(products), ";".join(map(csv, prefixes)))))
    return "\n".join(lines) + "\n"


def check_tensor(path):
    m = (1 << 63) - 1
    inputs = [[[m, m], [-m, m]], [[m, -m], [m, m]], [[m, 0], [m, -m]]]
    def matmul(a, b):
        return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
    expected = [x for row in matmul(matmul(inputs[0], inputs[1]), inputs[2]) for x in row]
    bound = prod(sum(abs(x) for row in a for x in row) for a in inputs)
    primes, residue_rows = [], []
    output = product = reported_bound = None
    for line in path.read_text(encoding="utf-8").splitlines():
        pieces = line.split("|")
        kind = pieces[0]
        if kind == "prime":
            p = int(pieces[1])
            row = list(map(int, pieces[2].split(",")))
            assert p not in primes and row == [x % p for x in expected]
            primes.append(p)
            residue_rows.append(row)
        elif kind == "bound":
            reported_bound = int(pieces[1])
        elif kind == "product":
            product = int(pieces[1])
        elif kind == "output":
            output = list(map(int, pieces[1].split(",")))
        else:
            raise AssertionError(f"unrecognized evidence {line}")
    assert reported_bound == bound and product == prod(primes) and product > 2 * bound
    assert output == expected
    for i, value in enumerate(output):
        assert global_crt(primes, [row[i] for row in residue_rows]) == value % product
    assert max(map(abs, output)) > (1 << 127) - 1
    print(f"Verified {len(primes)} prime fields × {len(output)} tensor coordinates, complete exact signed reconstruction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-tensor", type=Path)
    args = parser.parse_args()
    content = fixtures()
    if args.check:
        assert FIXTURE.read_text(encoding="utf-8") == content
        print("Verified 80 independent block CRT fixtures with global summation and exact prefix representatives")
    elif not args.check_tensor:
        FIXTURE.write_text(content, encoding="utf-8", newline="\n")
    if args.check_tensor:
        check_tensor(args.check_tensor)


if __name__ == "__main__":
    main()
