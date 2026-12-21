#!/usr/bin/env python3
"""Independent exact verifier: pair-line census for no-three-in-line sets.

Method (deliberately different from the C miner's slope-count and from
c8/verify.py): for every pair of points compute the normalized line
(A, B, C) with A*x + B*y = C, gcd(|A|,|B|,|C|) = 1 and a canonical
sign; count points per line; collinear triples = sum over lines of
C(cnt, 3). Each collinear triple lies on exactly one line, so the sum
is the exact triple count. Also checks: points distinct, in-bounds,
count matches the JSON "points" field when present.

Usage: verify_pairline.py file.json [file.json ...]
Exit code 0 iff every file verifies with triples == 0.
"""
import json
import sys
from collections import Counter
from math import gcd


def pairline_triples(pts):
    lines = Counter()
    m = len(pts)
    for i in range(m):
        x1, y1 = pts[i]
        for j in range(i + 1, m):
            x2, y2 = pts[j]
            a = y2 - y1
            b = x1 - x2
            c = a * x1 + b * y1
            g = gcd(gcd(abs(a), abs(b)), abs(c))
            if g > 0:
                a //= g
                b //= g
                c //= g
            if a < 0 or (a == 0 and b < 0):
                a, b, c = -a, -b, -c
            lines[(a, b, c)] += 1
    triples = 0
    max_on_line = 0
    for cnt in lines.values():
        # cnt = number of pairs on the line = C(k,2) for k points
        k = int((1 + (1 + 8 * cnt) ** 0.5) // 2)
        if k * (k - 1) // 2 != cnt:
            raise ValueError(f"pair count {cnt} is not triangular; census inconsistent")
        max_on_line = max(max_on_line, k)
        triples += k * (k - 1) * (k - 2) // 6
    return triples, max_on_line


def verify_file(path):
    d = json.load(open(path))
    pts = [tuple(q) for q in d["set"]]
    n = d["n"]
    problems = []
    if len(set(pts)) != len(pts):
        problems.append("duplicate points")
    if any(not (0 <= x < n and 0 <= y < n) for x, y in pts):
        problems.append("point out of bounds")
    if "points" in d and d["points"] != len(pts):
        problems.append(f"points field {d['points']} != set size {len(pts)}")
    t, maxk = pairline_triples(pts)
    if t != 0:
        problems.append(f"triples={t}")
    ok = not problems
    print(f"{path}: n={n} points={len(pts)} ratio={len(pts)/n:.4f} "
          f"triples(pairline)={t} max_on_line={maxk} {'OK' if ok else 'FAIL: ' + '; '.join(problems)}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(0 if all(verify_file(p) for p in sys.argv[1:]) else 1)
