#!/usr/bin/env python3
"""Phase C seam-trade slices for one unresolved edge band.

Usage: phase_c_seam.py BAND SEED_JSON OUT_JSON SLICE_CAP_S [T_LIST]
BAND in E0/E4/C80-0. Design: next-stones-design-2026-12-19.md section 3.2
Phase C. Enumerate net seam trade t = (#selected in lower half) -
(lower-half incumbent) over t in {-3..+8} (t=0 appended last for
completeness; the design range excludes it, but half-optimality given the
other half's incumbent *selection* does not logically exclude a same-count
lower-half reselection, so the slice is run and reported separately).
Slice order: 1,-1,2,-2,3,-3,4,5,6,7,8,0 (small trades first).

Per slice: CP-SAT joint model over both halves (coupling is global, not
seam-local), Phase A strengthening (explicit row/col capacities), decision
constraint sum >= incumbent+1, lower-half sum == lower_incumbent + t,
objective maximize sum (dual bound reported per slice), incumbent hint,
decision strategy branching first on candidates appearing in cross-half
cons1 lines, then by cons1 degree descending.

Exactness: cons1/cons0 from lns_repair.build_constraints (same encoder as
Phases A/B); candidates from extended_holes.build_candidates_general.
Any gain selection is re-verified by independent pair-line census
(lns_repair.verify_set) on the merged set before it is reported.

Verdicts per pre-stated criteria (edge-bands-stone-2026-12-21.md):
DECIDED-GAIN if a slice returns a census-verified selection >= incumbent+1
(band stops early); DECIDED-NO-GAIN only if every slice is proven
INFEASIBLE (cross-confirmation still required by the criteria, handled at
harvest); otherwise INCONCLUSIVE with per-slice status/bounds.
"""
import json, os, sys, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lns_repair import build_constraints, verify_set
from extended_holes import build_candidates_general, hole_cells
from ortools.sat.python import cp_model

SPECS = {"E0": {"kind": "rows", "range": [0, 79]},
         "E4": {"kind": "rows", "range": [320, 399]},
         "C80-0": {"kind": "cols", "range": [0, 79]}}
T_ORDER = [1, -1, 2, -2, 3, -3, 4, 5, 6, 7, 8, 0]


def main():
    band, seed_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    slice_cap = float(sys.argv[4])
    t_list = ([int(x) for x in sys.argv[5].split(",")]
              if len(sys.argv) > 5 else T_ORDER)
    spec = SPECS[band]
    seed = json.load(open(seed_path)); n = seed["n"]
    pts = [tuple(p) for p in seed["set"]]
    cells = hole_cells(spec, n); cell_set = set(cells)
    fixed = [p for p in pts if p not in cell_set]
    incumbent = [p for p in pts if p in cell_set]
    inc_set = set(incumbent)
    cand, _ = build_candidates_general(fixed, cells)
    cons1, cons0 = build_constraints(fixed, cand)
    # halves split at band mid seam: rows bands split on y, cols band on x
    lo, hi = spec["range"]; seam = (lo + hi + 1) // 2
    axis = 1 if spec["kind"] == "rows" else 0
    lower = [i for i, c in enumerate(cand) if c[axis] < seam]
    lower_inc = sum(1 for p in incumbent if p[axis] < seam)
    # branching priority: cross-half cons1 candidates first, then degree
    lower_set = set(lower)
    cross = set()
    degree = defaultdict(int)
    for members in cons1:
        halves = {i in lower_set for i in members}
        for i in members:
            degree[i] += 1
            if len(halves) > 1:
                cross.add(i)
    priority = sorted(range(len(cand)),
                      key=lambda i: (i not in cross, -degree[i]))
    # capacities: per row (rows bands) or per col (cols band), cap 2
    cap_groups = defaultdict(list)
    for i, c in enumerate(cand):
        cap_groups[c[axis]].append(i)

    out = {"band": band, "incumbent": len(incumbent),
           "lower_incumbent": lower_inc, "seam": seam,
           "candidates": len(cand), "cons1_lines": len(cons1),
           "cons0_lines": len(cons0), "cross_half_cons1_candidates": len(cross),
           "slice_cap_s": slice_cap, "slices": [], "verdict": None,
           "gain_selection": None, "merged_total": None}
    print(json.dumps({k: out[k] for k in
                      ("band", "incumbent", "lower_incumbent", "candidates",
                       "cons1_lines", "cons0_lines")}), flush=True)

    for t in t_list:
        m = cp_model.CpModel()
        x = [m.NewBoolVar(f"x{i}") for i in range(len(cand))]
        for members in cons1:
            m.Add(sum(x[i] for i in members) <= 1)
        for members in cons0:
            m.Add(sum(x[i] for i in members) <= 2)
        for idxs in cap_groups.values():
            if len(idxs) > 2:
                m.Add(sum(x[i] for i in idxs) <= 2)
        m.Add(sum(x) >= len(incumbent) + 1)
        m.Add(sum(x[i] for i in lower) == lower_inc + t)
        m.Maximize(sum(x))
        for i, c in enumerate(cand):
            m.AddHint(x[i], 1 if c in inc_set else 0)
        m.AddDecisionStrategy([x[i] for i in priority],
                              cp_model.CHOOSE_FIRST,
                              cp_model.SELECT_MAX_VALUE)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = slice_cap
        s.parameters.num_search_workers = 8
        t0 = time.time()
        st = s.Solve(m)
        wall = round(time.time() - t0, 1)
        rec = {"t": t, "status": s.StatusName(st), "wall_s": wall,
               "objective": None, "bound": None}
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            sel = [cand[i] for i in range(len(cand)) if s.Value(x[i])]
            ok, mx = verify_set(fixed + sel, n)
            rec.update(objective=len(sel), bound=s.BestObjectiveBound(),
                       verified=bool(ok), max_on_line=mx,
                       merged_total=len(fixed) + len(sel))
            if ok and len(sel) >= len(incumbent) + 1:
                out["verdict"] = "DECIDED-GAIN"
                out["gain_selection"] = [list(p) for p in sel]
                out["merged_total"] = len(fixed) + len(sel)
        elif st == cp_model.INFEASIBLE:
            rec["bound"] = None
        else:  # UNKNOWN: bound may still be available
            try:
                rec["bound"] = s.BestObjectiveBound()
            except Exception:
                pass
        out["slices"].append(rec)
        print(json.dumps(rec), flush=True)
        # write progress atomically after every slice
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, out_path)
        if out["verdict"] == "DECIDED-GAIN":
            break

    if out["verdict"] is None:
        if all(r["status"] == "INFEASIBLE" for r in out["slices"]) and \
           len(out["slices"]) == len(t_list):
            out["verdict"] = "ALL-SLICES-INFEASIBLE (cross-confirmation pending)"
        else:
            out["verdict"] = "INCONCLUSIVE"
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, out_path)
    print(json.dumps({"band": band, "verdict": out["verdict"],
                      "merged_total": out["merged_total"]}), flush=True)


if __name__ == "__main__":
    main()
