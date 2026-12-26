#!/usr/bin/env python3
"""Chunk-delete exact re-solve, footprint-guarded objective.

Same model as chunk_delete.py; objective is lexicographic:
  maximize 10^11 * points - 1000 * footprint_penalty - overlap
footprint_penalty[c] = sum over direction groups of fixed points seen
from candidate c of g*(L-1-g), g = fixed points on that line through c,
L = lattice cells of the line in the board: the approximate added pair
footprint of selecting c against the fixed set (selected-selected pairs
and empty-cell recount ignored). Scale bound: penalty[c] <= |fixed|*n
<= 590*400 = 236000 here; total penalty <= sum of all penalty[c] <=
~5.7e8, so 1000*penalty + overlap < 10^11 and one point strictly
dominates any footprint difference; 1000x makes footprint strictly
dominate the overlap tie-break (overlap <= ~290 < 1000).

Usage: chunk_delete.py CELL SEED_JSON OUT_JSON CAP_S X0 Y0 X1 Y1 RING

Free region: rectangle [X0..X1]x[Y0..Y1] expanded by RING cells on every
side (clipped to the board). Fixed = incumbent points outside the free
region. Candidates = free-region cells not collinear with any pair of fixed
points (extended_holes.build_candidates_general, unchanged). Constraints =
lns_repair.build_constraints, unchanged (cons1 sum<=1: lines with one fixed
point; cons0 sum<=2: lines with none), plus row/col capacity <=2.

Objective: maximize 1000*(points selected) - (overlap with incumbent chunk
selection). One extra point outweighs any overlap change, so point count is
strictly primary; equal-count optima are pushed toward a different set.
Incumbent hinted in full: merged >= seed size is feasible by construction.

Verdicts: GAIN (census-verified merged > seed), BASIN-MOVE (merged == seed,
symmetric difference reported), NO-GAIN-PROVEN only if the converted bound
(bound + incumbent_in_chunk)/1000 < incumbent_in_chunk + 1 (single-solver
strength), else INCONCLUSIVE (including UNKNOWN at cap). Any returned set
is re-verified by independent pair-line census (lns_repair.verify_set)
before reporting. The merged set is also written next to OUT_JSON as
<CELL>-merged.json for the polish step.
"""
import json, os, sys, time
from math import gcd
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lns_repair import build_constraints, verify_set
from extended_holes import build_candidates_general
from ortools.sat.python import cp_model
import ortools


def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main():
    cell, seed_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    cap = float(sys.argv[4])
    x0, y0, x1, y1, ring = (int(v) for v in sys.argv[5:10])
    t_start = time.time()
    seed = json.load(open(seed_path))
    n = seed["n"]
    pts = [tuple(p) for p in seed["set"]]
    ok, mx = verify_set(pts, n)
    assert ok, f"seed fails census (max on line={mx}); refusing to run"
    cells = [(x, y)
             for x in range(max(0, x0 - ring), min(n, x1 + ring + 1))
             for y in range(max(0, y0 - ring), min(n, y1 + ring + 1))]
    cell_set = set(cells)
    fixed = [p for p in pts if p not in cell_set]
    incumbent = [p for p in pts if p in cell_set]
    inc_set = set(incumbent)
    cand, nblocked = build_candidates_general(fixed, cells)
    cand_set = set(cand)
    missing = [p for p in incumbent if p not in cand_set]
    assert not missing, f"incumbent cells blocked (model bug): {missing[:5]}"
    cons1, cons0 = build_constraints(fixed, cand)
    build_s = time.time() - t_start

    out = {"cell": cell, "rect": [x0, y0, x1, y1], "ring": ring, "n": n,
           "seed_size": len(pts), "incumbent_in_chunk": len(incumbent),
           "fixed_outside": len(fixed), "free_cells": len(cells),
           "candidates": len(cand), "blocked_cells": nblocked,
           "cons1_lines": len(cons1), "cons0_lines": len(cons0),
           "build_s": round(build_s, 1), "cap_s": cap,
           "ortools": ortools.__version__, "status": "BUILD-DONE",
           "verdict": None}
    atomic_write(out_path, out)
    print(json.dumps({k: out[k] for k in
                      ("cell", "incumbent_in_chunk", "candidates",
                       "cons1_lines", "cons0_lines", "build_s")}),
          flush=True)

    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(cand))]
    for members in cons1:
        m.Add(sum(x[i] for i in members) <= 1)
    for members in cons0:
        m.Add(sum(x[i] for i in members) <= 2)
    rows = defaultdict(list)
    cols = defaultdict(list)
    for i, (cx, cy) in enumerate(cand):
        rows[cy].append(i)
        cols[cx].append(i)
    for idxs in list(rows.values()) + list(cols.values()):
        if len(idxs) > 2:
            m.Add(sum(x[i] for i in idxs) <= 2)
    overlap = [i for i, c in enumerate(cand) if c in inc_set]
    def line_len(px, py, dx, dy):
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
    penalty = []
    for (cx, cy) in cand:
        groups = {}
        for (qx, qy) in fixed:
            dx, dy = qx - cx, qy - cy
            g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            groups[(dx, dy)] = groups.get((dx, dy), 0) + 1
        pen = 0
        for (dx, dy), g in groups.items():
            pen += g * (line_len(cx, cy, dx, dy) - 1 - g)
        penalty.append(pen)
    out["penalty_max"] = max(penalty) if penalty else 0
    out["penalty_sum_all"] = sum(penalty)
    assert out["penalty_sum_all"] * 1000 + len(incumbent) < 10**11, \
        "objective scale bound violated"
    m.Maximize(10**11 * sum(x)
               - 1000 * sum(penalty[i] * x[i] for i in range(len(cand)))
               - sum(x[i] for i in overlap))
    for i, c in enumerate(cand):
        m.AddHint(x[i], 1 if c in inc_set else 0)
    degree = defaultdict(int)
    for members in cons1:
        for i in members:
            degree[i] += 1
    priority = sorted(range(len(cand)), key=lambda i: -degree[i])
    m.AddDecisionStrategy([x[i] for i in priority],
                          cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = cap
    s.parameters.num_search_workers = 8
    t1 = time.time()
    st = s.Solve(m)
    wall = round(time.time() - t1, 1)
    out["status"] = s.StatusName(st)
    out["solver_wall_s"] = wall
    try:
        out["objective_bound"] = s.BestObjectiveBound()
    except Exception:
        out["objective_bound"] = None
    if out["objective_bound"] is not None:
        out["points_bound_converted"] = (
            (out["objective_bound"] + 1000 * out.get("penalty_sum_all", 0)
             + len(incumbent)) / 1e11)

    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sel = [cand[i] for i in range(len(cand)) if s.Value(x[i])]
        merged = fixed + sel
        ok2, mx2 = verify_set(merged, n)
        symdiff = len(set(merged) ^ set(pts))
        out.update(selected=len(sel), merged_total=len(merged),
                   gain=len(merged) - len(pts), verified=bool(ok2),
                   max_on_line=mx2, symdiff_vs_seed=symdiff,
                   overlap_in_chunk=sum(1 for p in sel if p in inc_set))
        if not ok2:
            out["verdict"] = "ERROR"
        elif out["gain"] >= 1:
            out["verdict"] = "GAIN"
        elif out.get("points_bound_converted", 1e18) < len(incumbent) + 1:
            out["verdict"] = "NO-GAIN-PROVEN"
        elif symdiff > 0:
            out["verdict"] = "BASIN-MOVE"
        else:
            out["verdict"] = "INCONCLUSIVE"
        merged_path = os.path.join(os.path.dirname(out_path) or ".",
                                   f"{cell}-merged.json")
        atomic_write(merged_path,
                     {"n": n, "set": [list(p) for p in sorted(merged)],
                      "source_cell": cell})
        out["merged_path"] = merged_path
        out["selected_set"] = [list(p) for p in sorted(sel)]
    elif st == cp_model.INFEASIBLE:
        out["verdict"] = "ERROR"  # incumbent feasible by construction
        out["note"] = "INFEASIBLE with feasible incumbent = model bug"
    else:  # UNKNOWN
        out["verdict"] = "INCONCLUSIVE"
        out["note"] = ("no solution returned within cap; incumbent feasible "
                       "by construction, bound does not prove no-gain")
    atomic_write(out_path, out)
    print(json.dumps({k: out.get(k) for k in
                      ("cell", "status", "verdict", "merged_total", "gain",
                       "symdiff_vs_seed", "points_bound_converted",
                       "solver_wall_s")}), flush=True)


if __name__ == "__main__":
    main()
