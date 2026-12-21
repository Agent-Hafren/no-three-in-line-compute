"""Remove-k CP-SAT polish (miner-fix probe). Maximize |S| over pool =
incumbent + cells with blocking-pair count <= BLOCK, keeping >= |inc|-K
incumbent points, no three collinear. Two rounds: round 2 polishes round 1's
output. Usage: polish_rk.py SETFILE N BLOCK K CAP ROUNDS
"""
import json, sys, collections
from math import gcd

SETFILE, N = sys.argv[1], int(sys.argv[2])
BLOCK, K, CAP, ROUNDS = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])

def load(p):
    d = json.load(open(p))
    pts = d["set"] if isinstance(d, dict) else d
    return [tuple(x) for x in pts]

def polish(inc, cap):
    inc_set = set(inc)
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
    cand = sorted(c for c, b in block.items() if b <= BLOCK)
    pool = inc + cand
    cons, seen = [], set()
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
                seen.add(key); cons.append([i] + js)
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(pool))]
    for v in cons: m.Add(sum(x[i] for i in v) <= 2)
    m.Add(sum(x[i] for i in range(len(inc))) >= len(inc) - K)
    m.Maximize(sum(x))
    for i in range(len(pool)): m.AddHint(x[i], 1 if i < len(inc) else 0)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = cap
    s.parameters.num_search_workers = 8
    st = s.Solve(m)
    info = {"pool": len(pool), "candidates": len(cand), "constraints": len(cons),
            "status": s.StatusName(st),
            "bound": s.BestObjectiveBound() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        chosen = [pool[i] for i in range(len(pool)) if s.Value(x[i])]
        info["size"] = len(chosen)
        return chosen, info
    info["size"] = len(inc)
    return inc, info

cur = load(SETFILE)
rounds = []
for r in range(ROUNDS):
    cur, info = polish(cur, CAP)
    rounds.append(info)
    print(f"round {r}: size={info['size']} status={info['status']} bound={info['bound']}", flush=True)
out = {"setfile": SETFILE, "n": N, "block": BLOCK, "k": K, "rounds": rounds,
       "final_size": len(cur), "set": [list(p) for p in cur]}
json.dump(out, open("polish_out.json", "w"))
print("FINAL", len(cur))
