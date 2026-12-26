#!/usr/bin/env python3
"""Iterated chunk-delete LNS walk on an incumbent no-three-in-line set.

Usage: iterated_chunk.py JOB SEED_JSON OUTDIR BUDGET_S MAX_ROUNDS RNG_SEED PROFILE

Each round: pick a random coherent rectangle (edge/corner-biased), delete it
from the current set, and exact-re-solve via scripts/chunk_delete_fp.py as a
subprocess (encoders and pair-line census unchanged; objective lexicographic
points > approximate footprint > overlap). Footprint of a set = sum over
point pairs of empty grid cells on the line through the pair, computed
exactly in this runner each round. Acceptance (footprint-invariant
hypothesis): census-verified merged set with count > current always
accepted; count == current accepted only if exact footprint <= current
footprint (zero tolerance); otherwise rejected and logged with reason.
Best-ever tracked by (count, -footprint), checkpointed atomically after
every round with current set, round log (JSONL) and summary, so a job
timeout still yields the best set found.

Profiles (rectangle side range, per-round solver cap range):
  small  140-175, cap 60-90s    medium 170-215, cap 120-180s
  large  210-260, cap 240s      mixed  140-260, cap by area 60-240s
After 3 consecutive symdiff-0 rounds one large chunk is forced.
"""
import json, os, random, subprocess, sys, time
from math import gcd

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES = {"small": (140, 175, 60, 90), "medium": (170, 215, 120, 180),
            "large": (210, 260, 240, 240), "mixed": (140, 260, 60, 240)}


def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _line_len(px, py, dx, dy, n):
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


def total_footprint(pts, n):
    """Exact sum over pairs of empty cells on the line through the pair.

    Per point, a direction group of g others means its line holds k=g+1
    points among L cells; adding (g/2)*(L-k) per point sums to
    C(k,2)*(L-k) per line. O(m^2). Verified against brute force and
    against the 687 probe (mean 6.9009/pair)."""
    total = 0.0
    for (x1, y1) in pts:
        groups = {}
        for (x2, y2) in pts:
            if (x2, y2) == (x1, y1):
                continue
            dx, dy = x2 - x1, y2 - y1
            g = gcd(abs(dx), abs(dy)); dx //= g; dy //= g
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            groups[(dx, dy)] = groups.get((dx, dy), 0) + 1
        for (dx, dy), g in groups.items():
            total += (g / 2.0) * (_line_len(x1, y1, dx, dy, n) - (g + 1))
    return total


def pick_rect(rng, n, profile, force_large):
    lo, hi, cap_lo, cap_hi = PROFILES["large" if force_large else profile]
    scale = n / 400.0
    lo, hi = max(8, int(lo * scale)), max(9, int(hi * scale))
    w = rng.randint(lo, hi)
    h = rng.randint(lo, hi)
    # Edge/corner bias: candidate counts are rich at edges, poor interior.
    def pos(side):
        r = rng.random()
        if r < 0.3:
            return 0
        if r < 0.6:
            return n - side
        return rng.randint(0, n - side)
    x0, y0 = pos(w), pos(h)
    ring = rng.choice([0, 8, 8])
    if profile == "mixed" and not force_large:
        cap = max(60, min(240, int(240 * (w * h) / (260 * 260))))
    else:
        cap = rng.randint(cap_lo, cap_hi)
    return x0, y0, x0 + w - 1, y0 + h - 1, ring, cap


def main():
    job, seed_path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    budget = float(sys.argv[4])
    max_rounds = int(sys.argv[5])
    rng = random.Random(int(sys.argv[6]))
    profile = sys.argv[7]
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time()
    seed = json.load(open(seed_path))
    n = seed["n"]
    cur = sorted(tuple(p) for p in seed["set"])
    best = list(cur)
    cur_fp = total_footprint(cur, n)
    best_fp = cur_fp
    cur_path = os.path.join(outdir, f"{job}-current.json")
    best_path = os.path.join(outdir, f"{job}-best.json")
    log_path = os.path.join(outdir, f"{job}-rounds.jsonl")
    summary_path = os.path.join(outdir, f"{job}-summary.json")
    atomic_write(cur_path, {"n": n, "set": [list(p) for p in cur]})
    atomic_write(best_path, {"n": n, "set": [list(p) for p in best],
                             "source_job": job})
    stats = {"job": job, "profile": profile, "n": n, "seed_size": len(cur),
             "budget_s": budget, "rounds": 0, "accepted": 0,
             "basin_moves": 0, "gains": 0, "unknown_rounds": 0,
             "no_gain_proven_rounds": 0, "best_size": len(best),
             "current_size": len(cur), "symdiff_walk_total": 0,
             "seed_footprint": cur_fp, "current_footprint": cur_fp,
             "best_footprint": best_fp, "rejected_footprint": 0,
             "rejected_other": 0}
    atomic_write(summary_path, stats)
    zero_streak = 0
    rnd = 0
    while rnd < max_rounds:
        elapsed = time.time() - t_start
        x0, y0, x1, y1, ring, cap = pick_rect(
            rng, n, profile, force_large=zero_streak >= 3)
        if elapsed + cap + 30 > budget and rnd > 0:
            break
        rnd += 1
        cell = f"{job}-r{rnd}"
        out_json = os.path.join(outdir, f"{cell}.json")
        t1 = time.time()
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "chunk_delete_fp.py"), cell,
             cur_path, out_json, str(cap), str(x0), str(y0), str(x1),
             str(y1), str(ring)],
            capture_output=True, text=True, timeout=cap + 600)
        wall = round(time.time() - t1, 1)
        rec = {"round": rnd, "rect": [x0, y0, x1, y1], "ring": ring,
               "cap_s": cap, "wall_s": wall, "rc": proc.returncode,
               "elapsed_s": round(time.time() - t_start, 1)}
        try:
            res = json.load(open(out_json))
        except Exception:
            res = {}
            rec["error"] = (proc.stderr or proc.stdout)[-500:]
        rec.update({k: res.get(k) for k in
                    ("status", "verdict", "incumbent_in_chunk", "candidates",
                     "merged_total", "gain", "symdiff_vs_seed", "verified",
                     "points_bound_converted")})
        merged_path = os.path.join(outdir, f"{cell}-merged.json")
        accepted = False
        reject_reason = None
        merged_fp = None
        if (res.get("verified") and res.get("merged_total") is not None
                and os.path.exists(merged_path)):
            merged = sorted(tuple(p) for p in
                            json.load(open(merged_path))["set"])
            if len(merged) != res["merged_total"]:
                reject_reason = "size-mismatch"
            else:
                merged_fp = total_footprint(merged, n)
                if len(merged) > len(cur):
                    accepted = True
                elif len(merged) == len(cur) and merged_fp <= cur_fp:
                    accepted = True
                elif len(merged) == len(cur):
                    reject_reason = "footprint-increase"
                    stats["rejected_footprint"] += 1
                else:
                    reject_reason = "count-decrease"
            if accepted:
                if len(merged) > len(cur):
                    stats["gains"] += 1
                if res.get("symdiff_vs_seed"):
                    stats["basin_moves"] += 1
                    stats["symdiff_walk_total"] += res["symdiff_vs_seed"]
                    zero_streak = 0
                else:
                    zero_streak += 1
                cur = merged
                cur_fp = merged_fp
                atomic_write(cur_path,
                             {"n": n, "set": [list(p) for p in cur]})
                if (len(cur), -cur_fp) > (len(best), -best_fp):
                    best = list(cur)
                    best_fp = cur_fp
                    atomic_write(best_path,
                                 {"n": n, "set": [list(p) for p in best],
                                  "source_job": job, "source_round": rnd,
                                  "footprint": best_fp})
        else:
            reject_reason = "unverified-or-no-solution"
        if not accepted and reject_reason != "footprint-increase":
            stats["rejected_other"] += 1
        rec["merged_footprint"] = merged_fp
        rec["current_footprint"] = cur_fp
        rec["best_footprint"] = best_fp
        rec["reject_reason"] = reject_reason
        if res.get("status") == "UNKNOWN":
            stats["unknown_rounds"] += 1
            zero_streak += 1
        if res.get("verdict") == "NO-GAIN-PROVEN":
            stats["no_gain_proven_rounds"] += 1
        rec["accepted"] = accepted
        rec["current_size"] = len(cur)
        rec["best_size"] = len(best)
        stats["rounds"] = rnd
        stats["accepted"] += 1 if accepted else 0
        stats["best_size"] = len(best)
        stats["current_size"] = len(cur)
        stats["current_footprint"] = cur_fp
        stats["best_footprint"] = best_fp
        stats["elapsed_s"] = round(time.time() - t_start, 1)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        atomic_write(summary_path, stats)
        print(json.dumps(rec), flush=True)
        # Round files are bulky; keep only the log line unless it gained.
        if not (res.get("gain") or 0) >= 1:
            for p in (out_json, merged_path):
                if os.path.exists(p):
                    os.remove(p)
    stats["final_elapsed_s"] = round(time.time() - t_start, 1)
    stats["verdict"] = ("GAIN" if len(best) > stats["seed_size"]
                        else "NO-GAIN-AT-BUDGET")
    atomic_write(summary_path, stats)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
