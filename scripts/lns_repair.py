#!/usr/bin/env python3
"""C28 Gate L1: LNS destroy-and-exact-repair probe (single hole or shard).

Model (exact): free a hole (a set of rows) in a verified no-three-in-line
set; maximize points placed on candidate cells in the hole subject to no
collinear triple in the merged set. Candidate cells are hole cells not
collinear with any pair of fixed (outside-hole) points. Constraints use
the line-sum form, equivalent to forbidding every collinear triple:
for each line L, sum of selected candidates on L <= 2 - (#fixed on L).
Only binding lines are added: #fixed=1 with >=2 candidates (sum<=1),
#fixed=0 with >=3 candidates (sum<=2). Lines with #fixed>=2 have no
candidates by construction. Every merged result is re-verified by an
independent pair-line checker (different code path from model build).

Per-hole verdicts:
  GAIN            verified merged set gains >=1 point over incumbent
  NO-GAIN-PROVEN  solver bound < incumbent+1 (optimality proven)
  INCONCLUSIVE    feasible incumbent-level solution, bound allows gain
  ERROR           anything else; never silently treated as no-gain

Checkpointing: each hole writes one JSON atomically (tmp + rename);
existing verified results are skipped on restart unless --force.
"""
import argparse, hashlib, itertools, json, os, sys, time
from math import gcd

import numpy as np
from ortools.sat.python import cp_model
import ortools


def line_key(p, q):
    (x1, y1), (x2, y2) = p, q
    A, B = y2 - y1, x1 - x2
    g = gcd(abs(A), abs(B)); A //= g; B //= g
    C = -(A * x1 + B * y1)
    if A < 0 or (A == 0 and B < 0):
        A, B, C = -A, -B, -C
    return (A, B, C)


def verify_set(pts, n):
    """Independent exact check: distinct, in-bounds, no line with >=3 pts.
    Returns (ok, max_points_on_any_line)."""
    if len(set(pts)) != len(pts):
        return False, -1
    if any(not (0 <= x < n and 0 <= y < n) for x, y in pts):
        return False, -1
    from collections import defaultdict
    lines = defaultdict(set)
    for i, p in enumerate(pts):
        for j in range(i + 1, len(pts)):
            k = line_key(p, pts[j])
            lines[k].add(i); lines[k].add(j)
    mx = max((len(v) for v in lines.values()), default=0)
    return mx <= 2, mx


def build_candidates(fixed, hole_rows, n):
    """Hole cells not collinear with any pair of fixed points."""
    lines = set()
    for p, q in itertools.combinations(fixed, 2):
        lines.add(line_key(p, q))
    blocked = set()
    hole_set = set(hole_rows)
    for (A, B, C) in lines:
        if A == 0:
            continue  # horizontal fixed-pair line sits in a fixed row, never a hole row
        if B == 0:
            x = -C // A
            if 0 <= x < n:
                for y in hole_rows:
                    blocked.add((x, y))
            continue
        for y in hole_rows:
            num = -(B * y + C)
            if num % A == 0:
                x = num // A
                if 0 <= x < n:
                    blocked.add((x, y))
    cand = [(x, y) for y in hole_rows for x in range(n) if (x, y) not in blocked]
    return cand, len(lines), len(blocked)


def direction_groups(origin, targets):
    """Group target indices by sign-normalized reduced direction from origin."""
    groups = {}
    ox, oy = origin
    for idx, (x, y) in enumerate(targets):
        dx, dy = x - ox, y - oy
        if dx == 0 and dy == 0:
            continue
        g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
        if dx < 0 or (dx == 0 and dy < 0):
            dx, dy = -dx, -dy
        groups.setdefault((dx, dy), []).append(idx)
    return groups


def build_constraints(fixed, cand):
    """Return (cons_fixed1, cons_fixed0): lists of candidate-index lists.
    cons_fixed1: sum<=1; cons_fixed0: sum<=2."""
    cons1, seen1 = [], set()
    for f in fixed:
        for members in direction_groups(f, cand).values():
            if len(members) >= 2:
                k = line_key(f, cand[members[0]])
                if k not in seen1:
                    seen1.add(k); cons1.append(sorted(members))
    # candidate-candidate lines with >=3 candidates, fixed count 0.
    # Vectorized direction grouping per candidate.
    cons0, seen0 = [], set()
    if len(cand) >= 3:
        arr = np.array(cand, dtype=np.int64)
        xs, ys = arr[:, 0], arr[:, 1]
        for i in range(len(cand)):
            dx = xs - xs[i]; dy = ys - ys[i]
            mask = np.ones(len(cand), dtype=bool); mask[i] = False
            dxm, dym = dx[mask], dy[mask]
            g = np.gcd(np.abs(dxm), np.abs(dym))
            g[g == 0] = 1
            rdx, rdy = dxm // g, dym // g
            flip = (rdx < 0) | ((rdx == 0) & (rdy < 0))
            rdx[flip] = -rdx[flip]; rdy[flip] = -rdy[flip]
            keys = {}
            idxs = np.nonzero(mask)[0]
            for t in range(len(idxs)):
                keys.setdefault((int(rdx[t]), int(rdy[t])), []).append(int(idxs[t]))
            for members in keys.values():
                if len(members) >= 2:
                    full = sorted(members + [i])
                    k = line_key(cand[i], cand[members[0]])
                    if k not in seen0 and k not in seen1:
                        seen0.add(k); cons0.append(full)
    return cons1, cons0


def repair_hole(n, pts, hole_rows, cap_s, workers):
    t0 = time.time()
    hole_set = set(hole_rows)
    fixed = [p for p in pts if p[1] not in hole_set]
    incumbent = [p for p in pts if p[1] in hole_set]
    cand, nlines, nblocked = build_candidates(fixed, hole_rows, n)
    cand_index = {c: i for i, c in enumerate(cand)}
    missing = [p for p in incumbent if p not in cand_index]
    assert not missing, f"incumbent cells blocked (model bug): {missing[:5]}"
    cons1, cons0 = build_constraints(fixed, cand)
    build_s = time.time() - t0

    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(cand))]
    for members in cons1:
        m.Add(sum(x[i] for i in members) <= 1)
    for members in cons0:
        m.Add(sum(x[i] for i in members) <= 2)
    m.Maximize(sum(x))
    inc_set = set(incumbent)
    for i, c in enumerate(cand):
        m.AddHint(x[i], 1 if c in inc_set else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cap_s)
    solver.parameters.num_search_workers = int(workers)
    t1 = time.time()
    status = solver.Solve(m)
    wall = time.time() - t1
    sname = solver.StatusName(status)

    res = {
        "n": n, "hole_rows": [min(hole_rows), max(hole_rows)] if hole_rows == list(range(min(hole_rows), max(hole_rows) + 1)) else hole_rows,
        "incumbent_in_hole": len(incumbent), "fixed_outside": len(fixed),
        "candidates": len(cand), "fixed_pair_lines": nlines, "blocked_cells": nblocked,
        "constraints_fixed1": len(cons1), "constraints_fixed0": len(cons0),
        "build_s": round(build_s, 2), "solver_wall_s": round(wall, 2),
        "cap_s": cap_s, "workers": workers, "ortools": ortools.__version__,
        "status": sname, "objective": None, "bound": None,
        "gain": None, "merged_total": None, "verified": False,
        "verdict": "ERROR", "selected": [],
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj = int(solver.ObjectiveValue()); bnd = solver.BestObjectiveBound()
        selected = [cand[i] for i in range(len(cand)) if solver.Value(x[i])]
        merged = fixed + selected
        ok, mx = verify_set(merged, n)
        res.update(objective=obj, bound=bnd, gain=obj - len(incumbent),
                   merged_total=len(merged), verified=bool(ok),
                   max_points_on_line=mx,
                   selected=[list(p) for p in selected])
        if not ok:
            res["verdict"] = "ERROR"
        elif res["gain"] >= 1:
            res["verdict"] = "GAIN"
        elif bnd < len(incumbent) + 1:
            res["verdict"] = "NO-GAIN-PROVEN"
        else:
            res["verdict"] = "INCONCLUSIVE"
    elif status == cp_model.INFEASIBLE:
        res["verdict"] = "ERROR"  # incumbent is always feasible; INFEASIBLE means model bug
        res["bound"] = solver.BestObjectiveBound()
    return res


def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_hole(seed, hole, cap_s, workers, outdir, force):
    hole_id = hole["hole_id"]
    out = os.path.join(outdir, f"{hole_id}.json")
    if os.path.exists(out) and not force:
        try:
            prev = json.load(open(out))
            if prev.get("verified") or prev.get("verdict") in ("NO-GAIN-PROVEN", "GAIN", "INCONCLUSIVE"):
                print(f"SKIP {hole_id} (checkpoint exists: {prev.get('verdict')})", flush=True)
                return prev
        except Exception:
            pass
    hole_rows = list(range(hole["rows"][0], hole["rows"][1] + 1)) if "rows" in hole else hole["row_list"]
    print(f"HOLE {hole_id} rows={hole['rows'] if 'rows' in hole else hole_rows} cap={cap_s}s", flush=True)
    res = repair_hole(seed["n"], seed["pts"], hole_rows, cap_s, workers)
    res["hole_id"] = hole_id
    res["seed_sha256"] = seed["sha256"]
    atomic_write(out, res)
    print(f"  -> {res['verdict']} obj={res['objective']} incumbent={res['incumbent_in_hole']} "
          f"bound={res['bound']} cand={res['candidates']} build={res['build_s']}s wall={res['solver_wall_s']}s verified={res['verified']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--manifest", help="shard manifest JSON")
    ap.add_argument("--shard", help="shard id to run from manifest")
    ap.add_argument("--hole-rows", help="single hole as lo:hi inclusive, e.g. 120:159")
    ap.add_argument("--hole-id", default="smoke-hole")
    ap.add_argument("--cap", type=float, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    raw = open(a.seed, "rb").read()
    d = json.loads(raw)
    seed = {"n": d["n"], "pts": [tuple(p) for p in d["set"]],
            "sha256": hashlib.sha256(raw).hexdigest()}
    ok, mx = verify_set(seed["pts"], seed["n"])
    assert ok, f"seed fails verification (max on line={mx}); refusing to run"
    os.makedirs(a.outdir, exist_ok=True)

    if a.hole_rows:
        lo, hi = map(int, a.hole_rows.split(":"))
        hole = {"hole_id": a.hole_id, "rows": [lo, hi]}
        run_hole(seed, hole, a.cap, a.workers, a.outdir, a.force)
    elif a.manifest and a.shard:
        man = json.load(open(a.manifest))
        shard = next(s for s in man["shards"] if s["shard_id"] == a.shard)
        for hole in shard["holes"]:
            run_hole(seed, hole, a.cap, a.workers, a.outdir, a.force)
    else:
        ap.error("give --hole-rows or --manifest + --shard")


if __name__ == "__main__":
    main()
