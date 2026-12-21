"""Doubling-lift test: given S on n-grid, choose children (2x+a,2y+b), a,b in
{0,1}, maximize total children subject to no three collinear on the 2n grid,
at most MAXPER children per parent. Reports best size, loss vs 2|S|, and
whether lossless (2|S|) is reached. Usage: lift.py SETFILE N MAXPER CAP
"""
import json, sys, collections
from math import gcd

SETFILE, N, MAXPER, CAP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
M = 2 * N
d = json.load(open(SETFILE))
pts = d["set"] if isinstance(d, dict) else d
S = [tuple(p) for p in pts]
slots = []
parent_of = []
for i, (x, y) in enumerate(S):
    for a in (0, 1):
        for b in (0, 1):
            slots.append((2 * x + a, 2 * y + b)); parent_of.append(i)
cons, seen = [], set()
for i in range(len(slots)):
    x1, y1 = slots[i]
    groups = collections.defaultdict(list)
    for j in range(len(slots)):
        if j == i: continue
        x2, y2 = slots[j]
        a, b = y2 - y1, x1 - x2
        c = a * x1 + b * y1
        g = gcd(gcd(abs(a), abs(b)), abs(c)) or 1
        a //= g; b //= g; c //= g
        if a < 0 or (a == 0 and b < 0): a, b, c = -a, -b, -c
        groups[(a, b, c)].append(j)
    for key, js in groups.items():
        if len(js) >= 2 and key not in seen:
            seen.add(key); cons.append([i] + js)
from ortools.sat.python import cp_model
m = cp_model.CpModel()
x = [m.NewBoolVar(f"x{i}") for i in range(len(slots))]
for v in cons: m.Add(sum(x[i] for i in v) <= 2)
by_parent = collections.defaultdict(list)
for i, p in enumerate(parent_of): by_parent[p].append(i)
for p, idxs in by_parent.items(): m.Add(sum(x[i] for i in idxs) <= MAXPER)
m.Maximize(sum(x))
s = cp_model.CpSolver()
s.parameters.max_time_in_seconds = CAP
s.parameters.num_search_workers = 8
st = s.Solve(m)
out = {"seed": SETFILE, "n": N, "seed_size": len(S), "maxper": MAXPER,
       "status": s.StatusName(st),
       "bound": s.BestObjectiveBound() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None}
if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    chosen = [slots[i] for i in range(len(slots)) if s.Value(x[i])]
    out["size"] = len(chosen); out["loss_vs_2s"] = 2 * len(S) - len(chosen)
    out["density"] = len(chosen) / M
    out["set"] = [list(p) for p in chosen]
    # independent census
    cs = set(chosen); bad = 0
    for i in range(len(chosen)):
        x1, y1 = chosen[i]
        for j in range(i + 1, len(chosen)):
            x2, y2 = chosen[j]
            dx, dy = x2 - x1, y2 - y1
            g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
            x3, y3 = x1, y1
            while 0 <= x3 - dx < M and 0 <= y3 - dy < M: x3 -= dx; y3 -= dy
            cnt = 0
            while 0 <= x3 < M and 0 <= y3 < M:
                if (x3, y3) in cs: cnt += 1
                x3 += dx; y3 += dy
            if cnt > 2: bad += 1
    out["census_bad_lines"] = bad
json.dump(out, open(f"lift_out_{N}_{MAXPER}.json", "w"))
print(json.dumps({k: v for k, v in out.items() if k != "set"}))
