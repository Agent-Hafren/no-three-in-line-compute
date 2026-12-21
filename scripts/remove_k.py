"""Remove-k exact re-solve on the 687 incumbent (A. Rabbit's remove-5 move, scaled).

Pool: incumbent points + candidate cells whose blocking-pair count (pairs of
incumbent points collinear with the cell) is <= POOL_MAX_BLOCK. Model: choose
max-size subset of pool with no three collinear (sum<=2 on every line through
>=3 pool points), subject to keeping >= 687-k incumbent points. Decision form:
feasibility of >=688. Verdicts are pool-scoped and stated as such.
"""
import json, sys, collections
from math import gcd

N = 400
SEED = "sets/n400_ref687.json"
POOL_MAX_BLOCK = int(sys.argv[1]) if len(sys.argv) > 1 else 6
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
CAP = float(sys.argv[3]) if len(sys.argv) > 3 else 900
TARGET = int(sys.argv[4]) if len(sys.argv) > 4 else 688

d = json.load(open(SEED))
inc = [tuple(p) for p in (d["set"] if isinstance(d, dict) else d)]
inc_set = set(inc)
assert len(inc) == 687, len(inc)

# blocking-pair counts per non-incumbent cell
block = collections.Counter()
for i in range(len(inc)):
    x1, y1 = inc[i]
    for j in range(i + 1, len(inc)):
        x2, y2 = inc[j]
        dx, dy = x2 - x1, y2 - y1
        g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
        x, y = x1, y1
        while 0 <= x - dx < N and 0 <= y - dy < N: x -= dx; y -= dy
        while 0 <= x < N and 0 <= y < N:
            if (x, y) not in inc_set: block[(x, y)] += 1
            x += dx; y += dy

cand = sorted(c for c, b in block.items() if b <= POOL_MAX_BLOCK)
pool = inc + cand
pidx = {p: i for i, p in enumerate(pool)}
print(f"pool: incumbent={len(inc)} candidates(block<={POOL_MAX_BLOCK})={len(cand)} total={len(pool)}", flush=True)

# lines through >=3 pool points, built per-point to bound memory
cons = []
seen = set()
for i in range(len(pool)):
    x1, y1 = pool[i]
    groups = collections.defaultdict(list)
    for j in range(len(pool)):
        if j == i: continue
        x2, y2 = pool[j]
        a, b = y2 - y1, x1 - x2
        c = a * x1 + b * y1
        g = gcd(gcd(abs(a), abs(b)), abs(c)) or 1
        a //= g; b //= g; c //= g
        if a < 0 or (a == 0 and b < 0): a, b, c = -a, -b, -c
        groups[(a, b, c)].append(j)
    for key, js in groups.items():
        if len(js) >= 2 and key not in seen:
            seen.add(key)
            cons.append([i] + js)
print(f"line constraints: {len(cons)}", flush=True)

from ortools.sat.python import cp_model
m = cp_model.CpModel()
x = [m.NewBoolVar(f"x{i}") for i in range(len(pool))]
for v in cons: m.Add(sum(x[i] for i in v) <= 2)
m.Add(sum(x[i] for i in range(len(inc))) >= len(inc) - K)
m.Add(sum(x) >= TARGET)
for i in range(len(pool)): m.AddHint(x[i], 1 if i < len(inc) else 0)
s = cp_model.CpSolver()
s.parameters.max_time_in_seconds = CAP
s.parameters.num_search_workers = 8
st = s.Solve(m)
out = {"k": K, "pool_max_block": POOL_MAX_BLOCK, "pool_size": len(pool),
       "candidates": len(cand), "line_constraints": len(cons),
       "target": TARGET, "cap_seconds": CAP,
       "status": s.StatusName(st), "bound": s.BestObjectiveBound() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None}
if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    chosen = [pool[i] for i in range(len(pool)) if s.Value(x[i])]
    out["chosen"] = len(chosen)
    out["removed"] = [list(p) for p in inc if p not in set(chosen)]
    out["added"] = [list(p) for p in chosen if p not in inc_set]
    out["set"] = [list(p) for p in chosen]
print(json.dumps(out)[:400])
json.dump(out, open(f"remove_k_k{K}_b{POOL_MAX_BLOCK}.json", "w"))
