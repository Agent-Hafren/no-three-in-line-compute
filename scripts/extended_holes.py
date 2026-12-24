#!/usr/bin/env python3
"""Extended hole probes: exact CP-SAT repair over hole families L1 did not test.

Generalizes lns_repair.py (row holes) to arbitrary hole cell sets:
  candidates = hole cells not collinear with any pair of fixed points
               (numpy direction-census implementation of the same definition)
  constraints = lns_repair.build_constraints (imported unchanged):
               every line: sum(selected on line) <= 2 - #fixed on line,
               via cons1 (sum<=1, #fixed=1) and cons0 (sum<=2, #fixed=0)
  merged sets re-verified with lns_repair.verify_set (pair-line census);
  an independent audit (audit_extended.py, no shared code) re-checks all.

Verdicts (same chain as L1):
  GAIN            verified merged set gains >=1 over incumbent
  NO-GAIN-PROVEN  solver bound < incumbent+1 (bound==objective chain recorded)
  INCONCLUSIVE    bound allows gain, no gain found (incl. UNKNOWN)
  ERROR           verification failure / infeasible model (bug signature)

Checkpointing: one JSON per hole, atomic write; existing results skipped
unless --force. Usage: extended_holes.py --families F1,F2,... [--force]
"""
import argparse, hashlib, json, os, sys, time
from math import gcd

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lns_repair import build_constraints, verify_set
from ortools.sat.python import cp_model
import ortools

SEED = "sets/n400_ref687.json"
OUTDIR = "out"

def hole_cells(spec, n):
    kind = spec["kind"]
    if kind == "rows":
        lo, hi = spec["range"]
        return [(x, y) for y in range(lo, hi + 1) for x in range(n)]
    if kind == "cols":
        lo, hi = spec["range"]
        return [(x, y) for x in range(lo, hi + 1) for y in range(n)]
    if kind == "diag_s":
        lo, hi = spec["range"]
        return [(x, y) for x in range(n) for y in range(n) if lo <= x + y <= hi]
    if kind == "diag_d":
        lo, hi = spec["range"]
        return [(x, y) for x in range(n) for y in range(n) if lo <= x - y <= hi]
    raise ValueError(kind)

def manifest():
    holes = []
    for k in range(10):  # F1 aligned 40-col
        holes.append({"hole_id": f"C40-{k}", "family": "F1-col40-aligned", "kind": "cols",
                      "range": [40*k, 40*k+39], "cap_s": 300})
    for k in range(9):   # F2 offset 40-row
        s = 20 + 40*k
        holes.append({"hole_id": f"R40o-{k}", "family": "F2-row40-offset20", "kind": "rows",
                      "range": [s, s+39], "cap_s": 300})
    for k in range(9):   # F3 offset 40-col
        s = 20 + 40*k
        holes.append({"hole_id": f"C40o-{k}", "family": "F3-col40-offset20", "kind": "cols",
                      "range": [s, s+39], "cap_s": 300})
    for k in range(5):   # F4 aligned 80-col
        holes.append({"hole_id": f"C80-{k}", "family": "F4-col80-aligned", "kind": "cols",
                      "range": [80*k, 80*k+79], "cap_s": 600})
    for k, s in enumerate([40, 120, 200, 280]):  # F5 offset 80-row
        holes.append({"hole_id": f"R80o-{k}", "family": "F5-row80-offset40", "kind": "rows",
                      "range": [s, s+79], "cap_s": 600})
    for k in range(10):  # F6a diag s=x+y width 80 (exploratory)
        holes.append({"hole_id": f"S80-{k}", "family": "F6-diag-exploratory", "kind": "diag_s",
                      "range": [80*k, 80*k+79], "cap_s": 600})
    for k in range(10):  # F6b diag d=x-y width 80 (exploratory)
        holes.append({"hole_id": f"D80-{k}", "family": "F6-diag-exploratory", "kind": "diag_d",
                      "range": [-400+80*k, -321+80*k], "cap_s": 600})
    return holes

def build_candidates_general(fixed, cells):
    """Hole cells not collinear with any pair of fixed points.
    Direction census: cell c is blocked iff exists fixed p with reduced
    signed direction p->c equal to reduced signed direction p->q for some
    other fixed q (checking all p covers both sides of the line)."""
    arr = np.array(cells, dtype=np.int64)
    xs, ys = arr[:, 0], arr[:, 1]
    fx = np.array([p[0] for p in fixed], dtype=np.int64)
    fy = np.array([p[1] for p in fixed], dtype=np.int64)
    def keys(dx, dy):
        g = np.gcd(np.abs(dx), np.abs(dy)); g[g == 0] = 1
        return (dx // g + 512) * 1024 + (dy // g + 512)
    blocked = np.zeros(len(cells), dtype=bool)
    for pi in range(len(fixed)):
        dxf = fx - fx[pi]; dyf = fy - fy[pi]
        m = np.ones(len(fixed), dtype=bool); m[pi] = False
        dir_keys = np.unique(keys(dxf[m], dyf[m]))
        ck = keys(xs - fx[pi], ys - fy[pi])
        blocked |= np.isin(ck, dir_keys)
    cand = [cells[i] for i in range(len(cells)) if not blocked[i]]
    return cand, int(blocked.sum())

def repair(n, pts, spec, workers):
    t0 = time.time()
    cells = hole_cells(spec, n)
    cell_set = set(cells)
    fixed = [p for p in pts if p not in cell_set]
    incumbent = [p for p in pts if p in cell_set]
    cand, nblocked = build_candidates_general(fixed, cells)
    cand_index = {c: i for i, c in enumerate(cand)}
    missing = [p for p in incumbent if p not in cand_index]
    assert not missing, f"incumbent cells blocked (model bug): {missing[:5]}"
    cons1, cons0 = build_constraints(fixed, cand)
    build_s = time.time() - t0

    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(cand))]
    for members in cons1: m.Add(sum(x[i] for i in members) <= 1)
    for members in cons0: m.Add(sum(x[i] for i in members) <= 2)
    m.Maximize(sum(x))
    inc_set = set(incumbent)
    for i, c in enumerate(cand): m.AddHint(x[i], 1 if c in inc_set else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(spec["cap_s"])
    solver.parameters.num_search_workers = int(workers)
    t1 = time.time(); status = solver.Solve(m); wall = time.time() - t1
    sname = solver.StatusName(status)

    res = {
        "hole_id": spec["hole_id"], "family": spec["family"], "kind": spec["kind"],
        "range": spec["range"], "n": n,
        "hole_cells": len(cells), "incumbent_in_hole": len(incumbent),
        "fixed_outside": len(fixed), "candidates": len(cand),
        "blocked_cells": nblocked,
        "constraints_fixed1": len(cons1), "constraints_fixed0": len(cons0),
        "build_s": round(build_s, 2), "solver_wall_s": round(wall, 2),
        "cap_s": spec["cap_s"], "workers": workers, "ortools": ortools.__version__,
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
                   max_points_on_line=mx, selected=[list(p) for p in selected])
        if not ok:
            res["verdict"] = "ERROR"
        elif res["gain"] >= 1:
            res["verdict"] = "GAIN"
        elif bnd < len(incumbent) + 1:
            res["verdict"] = "NO-GAIN-PROVEN"
        else:
            res["verdict"] = "INCONCLUSIVE"
    elif status == cp_model.UNKNOWN:
        res.update(bound=solver.BestObjectiveBound(), verdict="INCONCLUSIVE",
                   note="solver returned no solution within cap; incumbent feasible by construction (seed), bound does not prove no-gain")
    elif status == cp_model.INFEASIBLE:
        res.update(bound=solver.BestObjectiveBound(), verdict="ERROR",
                   note="INFEASIBLE with feasible incumbent = model bug signature")
    return res

def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="F1,F2,F3,F4,F5,F6",
                    help="comma list of family prefixes F1..F6")
    ap.add_argument("--holes", default="", help="comma list of hole_ids (overrides families)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--time-budget-s", type=float, default=0,
                    help="stop starting new holes after this many seconds (0=unlimited)")
    a = ap.parse_args()

    raw = open(SEED, "rb").read()
    d = json.loads(raw)
    n = d["n"]; pts = [tuple(p) for p in d["set"]]
    sha = hashlib.sha256(raw).hexdigest()
    ok, mx = verify_set(pts, n)
    assert ok and len(pts) == 687, f"seed fails verification max={mx} count={len(pts)}"
    print(f"seed verified: {len(pts)} pts n={n} sha256={sha[:16]}...", flush=True)
    os.makedirs(OUTDIR, exist_ok=True)

    holes = manifest()
    if a.holes:
        want = set(a.holes.split(","))
        holes = [h for h in holes if h["hole_id"] in want]
    else:
        fams = set(a.families.split(","))
        holes = [h for h in holes if h["family"].split("-")[0] in fams]
    print(f"running {len(holes)} holes: {[h['hole_id'] for h in holes]}", flush=True)

    t_start = time.time()
    summary = []
    for spec in holes:
        out = os.path.join(OUTDIR, f"{spec['hole_id']}.json")
        if os.path.exists(out) and not a.force:
            try:
                prev = json.load(open(out))
                if prev.get("verdict") in ("NO-GAIN-PROVEN", "GAIN", "INCONCLUSIVE"):
                    print(f"SKIP {spec['hole_id']} (checkpoint: {prev['verdict']})", flush=True)
                    summary.append(prev); continue
            except Exception:
                pass
        if a.time_budget_s and (time.time() - t_start) > a.time_budget_s:
            print(f"TIME-BUDGET stop before {spec['hole_id']} (elapsed {time.time()-t_start:.0f}s)", flush=True)
            break
        print(f"HOLE {spec['hole_id']} {spec['family']} {spec['kind']} {spec['range']} cap={spec['cap_s']}s "
              f"[elapsed {time.time()-t_start:.0f}s]", flush=True)
        res = repair(n, pts, spec, a.workers)
        res["seed_sha256"] = sha
        atomic_write(out, res)
        summary.append(res)
        print(f"  -> {res['verdict']} status={res['status']} obj={res['objective']} inc={res['incumbent_in_hole']} "
              f"bound={res['bound']} cand={res['candidates']} build={res['build_s']}s wall={res['solver_wall_s']}s "
              f"verified={res['verified']}", flush=True)
        if res["verdict"] == "GAIN":
            merged_path = os.path.join(OUTDIR, f"{spec['hole_id']}-merged-set.json")
            cell_set = set(hole_cells(spec, n))
            fixed = [p for p in pts if p not in cell_set]
            merged = sorted(fixed + [tuple(p) for p in res["selected"]])
            atomic_write(merged_path, {"n": n, "set": [list(p) for p in merged],
                                       "source_hole": spec["hole_id"], "seed_sha256": sha})
            print(f"  GAIN merged set saved: {merged_path} ({len(merged)} pts)", flush=True)

    print(f"\nDONE {len(summary)} holes in {time.time()-t_start:.0f}s")
    for r in summary:
        print(f"  {r['hole_id']:10s} {r['verdict']:15s} obj={r['objective']} inc={r['incumbent_in_hole']} bound={r['bound']}")

if __name__ == "__main__":
    main()
