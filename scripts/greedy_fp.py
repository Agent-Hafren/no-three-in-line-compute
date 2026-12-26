#!/usr/bin/env python3
"""From-scratch footprint-priced greedy construction.

Usage: greedy_fp.py N OUT_JSON RNG_SEED K NOISE

Insert points one at a time. A cell is addable iff no pair of existing
points is collinear with it (block count 0, maintained incrementally).
Each step samples K addable cells and inserts the one minimizing the
approximate footprint increment
  delta(c) = sum over direction groups of existing points seen from c
             of g*(L-1-g)
(g existing points on that line through c, L = lattice cells of the
line in the board), optionally with multiplicative noise for basin
diversity. Stops when no addable cell remains (maximal set). Output is
census-verified by the iterated loop runner before use.
"""
import json, os, random, sys, time
from math import gcd


def line_len(px, py, dx, dy, n):
    tmin, tmax = -10**9, 10**9
    for c0, d0 in ((px, dx), (py, dy)):
        if d0 == 0:
            continue
        if d0 > 0:
            lo, hi = -(c0 // d0), (n - 1 - c0) // d0
        else:
            lo, hi = -((n - 1 - c0) // (-d0)), c0 // (-d0)
        tmin = max(tmin, lo); tmax = min(tmax, hi)
    return tmax - tmin + 1


def main():
    n = int(sys.argv[1]); out_path = sys.argv[2]
    rng = random.Random(int(sys.argv[3]))
    K = int(sys.argv[4]); noise = float(sys.argv[5])
    t0 = time.time()
    block = {}
    pts = []; ptset = set()
    addable = set((x, y) for x in range(n) for y in range(n))

    def delta(c):
        cx, cy = c; groups = {}
        for qx, qy in pts:
            dx, dy = qx - cx, qy - cy
            g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            groups[(dx, dy)] = groups.get((dx, dy), 0) + 1
        return sum(g * (line_len(cx, cy, dx, dy, n) - 1 - g)
                   for (dx, dy), g in groups.items())

    while addable:
        if not pts:
            c = (rng.randrange(n), rng.randrange(n))
        else:
            cand = rng.sample(sorted(addable), min(K, len(addable)))
            c = min(cand, key=lambda c: delta(c) *
                    (1 + rng.uniform(-noise, noise)))
        for qx, qy in pts:
            dx, dy = c[0] - qx, c[1] - qy
            g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
            x, y = qx, qy
            while 0 <= x - dx < n and 0 <= y - dy < n:
                x -= dx; y -= dy
            while 0 <= x < n and 0 <= y < n:
                if (x, y) not in ptset and (x, y) != c:
                    if block.get((x, y), 0) == 0:
                        addable.discard((x, y))
                    block[(x, y)] = block.get((x, y), 0) + 1
                x += dx; y += dy
        pts.append(c); ptset.add(c); addable.discard(c)
    out = {"n": n, "set": sorted([list(p) for p in pts]),
           "greedy_K": K, "greedy_noise": noise,
           "wall_s": round(time.time() - t0, 1)}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, out_path)
    print(json.dumps({"n": n, "greedy_size": len(pts),
                      "ratio": round(len(pts) / n, 4),
                      "wall_s": out["wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
