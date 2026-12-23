#!/usr/bin/env python3
"""Independent verifier for K_{3,3}-free (s=3, t=3) Zarankiewicz witness matrices."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import sys


def load_matrix(path: Path) -> list[str]:
    rows = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows:
        raise ValueError(f"No matrix rows found in {path}")
    n = len(rows[0])
    for idx, row in enumerate(rows):
        if len(row) != n or not set(row) <= {"0", "1"}:
            raise ValueError(f"Invalid row {idx + 1} in {path}: {row!r}")
    return rows


def verify_matrix(rows: list[str], s: int = 3, t: int = 3) -> dict:
    m = len(rows)
    n = len(rows[0])

    # Method 1: Row bitmasks
    row_masks = [int(r, 2) for r in rows]
    ones_rows = sum(mask.bit_count() for mask in row_masks)
    row_inter = Counter()
    row_violations = 0
    for a, b, c in combinations(row_masks, s):
        k = (a & b & c).bit_count()
        row_inter[k] += 1
        if k >= t:
            row_violations += 1

    # Method 2: Column support sets
    col_sets = [{i for i, r in enumerate(rows) if r[j] == "1"} for j in range(n)]
    ones_cols = sum(len(c) for c in col_sets)
    col_inter = Counter()
    col_violations = 0
    for a, b, c in combinations(col_sets, t):
        k = len(a & b & c)
        col_inter[k] += 1
        if k >= s:
            col_violations += 1

    assert ones_rows == ones_cols, "Row/column weight mismatch!"
    assert (row_violations == 0) == (col_violations == 0), "Verifier disagreement!"

    return {
        "m": m,
        "n": n,
        "ones": ones_rows,
        "admissible": row_violations == 0,
        "row_violations": row_violations,
        "col_violations": col_violations,
        "row_weights": sorted(Counter(r.count("1") for r in rows).items()),
        "col_weights": sorted(Counter(len(c) for c in col_sets).items()),
        "row_inter": dict(sorted(row_inter.items())),
        "col_inter": dict(sorted(col_inter.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a Zarankiewicz witness file.")
    parser.add_argument("file", type=Path, help="Path to 0/1 witness matrix file")
    parser.add_argument("--s", type=int, default=3)
    parser.add_argument("--t", type=int, default=3)
    args = parser.parse_args()

    rows = load_matrix(args.file)
    res = verify_matrix(rows, s=args.s, t=args.t)
    sha256 = hashlib.sha256(args.file.read_bytes()).hexdigest()

    status = "VALID" if res["admissible"] else "INVALID"
    print(f"[{status}] {args.file.name}: {res['m']}x{res['n']}, ones={res['ones']}")
    print(f"  Row weights: {res['row_weights']}")
    print(f"  Col weights: {res['col_weights']}")
    print(f"  Row {args.s}-triple intersections: {res['row_inter']}")
    print(f"  Col {args.t}-triple intersections: {res['col_inter']}")
    print(f"  SHA-256: {sha256}")
    return 0 if res["admissible"] else 1


if __name__ == "__main__":
    sys.exit(main())
