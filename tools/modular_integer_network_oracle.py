#!/usr/bin/env python3
"""Independent full-assignment integer tensor-network fixtures, no CRT."""
from collections import defaultdict
from itertools import product
from math import prod
from pathlib import Path
import argparse
import random

FIELDS = (2, 3, 5, 7, 17, 101, 2305843009213693951,
          18446744073709551557, 18446744073709551533,
          18446744073709551521, 18446744073709551437)
ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "modular_integer_network.txt"


def flat(labels, coordinates, sizes):
    offset = 0
    for label in labels:
        offset = offset * sizes[label] + coordinates[label]
    return offset


def generate():
    rng = random.Random(29112026)
    rows = ["# sizes|operand labels|operand entries|output labels|output entries|bound|modulus|prefix"]
    stats = defaultdict(int)
    for case in range(96):
        n = 1 + case % 5
        labels = [[] for _ in range(n)]
        sizes = {}

        def new_label(*factors):
            label = 5 + len(sizes) * 17
            sizes[label] = rng.choice((2, 2, 3))
            for i in factors:
                labels[i].append(label)

        # Chains, cycles, disconnected pieces, multiple edges and isolated scalars.
        if case % 4 != 0:
            for i in range(n - 1):
                if case % 6 != 0 or i % 2 == 0:
                    new_label(i, i + 1)
        if case % 4 == 2 and n >= 3:
            new_label(n - 1, 0)
        if case % 4 == 3 and n >= 2:
            new_label(0, 1)
        for i in range(n):
            if (case + i) % 3 != 0:
                new_label(i)
        for axes in labels:
            rng.shuffle(axes)
        # Keep the independent assignment oracle bounded, not the checked API.
        if prod(sizes.values()) > 100_000:
            sizes = {k: 2 for k in sizes}
        arrays = []
        for i, axes in enumerate(labels):
            a = []
            for j in range(prod(sizes[k] for k in axes)):
                v = rng.randrange(-8, 9)
                if (case + i + j) % 5 == 0:
                    v = 0
                elif case % 3 == 2:
                    v *= (1 << 56) + i * 31 + j
                a.append(v)
            if case % 13 == 0 and i == 0:
                a = [0] * len(a)
            arrays.append(a)

        owners = defaultdict(list)
        for i, axes in enumerate(labels):
            for label in axes:
                owners[label].append(i)
        ordered = sorted(sizes)
        open_labels = sorted(k for k in ordered if len(owners[k]) == 1)
        out = [0] * prod(sizes[k] for k in open_labels)
        for assignment in product(*(range(sizes[k]) for k in ordered)):
            coordinates = dict(zip(ordered, assignment))
            value = prod(a[flat(axes, coordinates, sizes)] for a, axes in zip(arrays, labels))
            out[flat(open_labels, coordinates, sizes)] += value

        def envelope(orient):
            result = 1
            for i, (axes, a) in enumerate(zip(labels, arrays)):
                owned = [k for k in axes if len(owners[k]) == 2 and owners[k][orient] == i]
                maxima = defaultdict(int)
                for digits, value in zip(product(*(range(sizes[k]) for k in axes)), a):
                    coords = dict(zip(axes, digits))
                    key = tuple(coords[k] for k in owned)
                    maxima[key] = max(maxima[key], abs(value))
                result *= sum(maxima.values())
            return result

        bound = min(envelope(0), envelope(-1))
        assert all(abs(v) <= bound for v in out)
        mod, count = 1, 0
        while mod <= 2 * bound:
            mod *= FIELDS[count]
            count += 1
        stats["outputs"] += len(out)
        stats["nonzero"] += sum(v != 0 for v in out)
        stats["wide"] += sum(not -(1 << 127) <= v < (1 << 127) for v in out)
        stats["zero_bound"] += bound == 0

        csv = lambda values: ",".join(map(str, values))
        rows.append("|".join((
            ",".join(f"{k}:{sizes[k]}" for k in ordered),
            ";".join(csv(axes) if axes else "-" for axes in labels),
            ";".join(csv(a) for a in arrays),
            csv(open_labels),
            csv(out),
            str(bound), str(mod), str(count),
        )))
    return "\n".join(rows) + "\n", dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text, stats = generate()
    if args.check:
        assert FIXTURE.read_text() == text, "fixture regeneration mismatch"
    else:
        FIXTURE.write_text(text)
    print("96 direct-assignment integer networks:", stats)
