import argparse, json, time
from solver import ExactIncrementalTripleSolver

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--budget", type=float, required=True)
ap.add_argument("--seed", type=float, default=0.314159265)
ap.add_argument("--out", required=True)
a = ap.parse_args()

# JIT warmup
_w = ExactIncrementalTripleSolver(n=20, target_k=30)
_w.solve(time_budget_sec=0.5, arm=a.arm)

t0 = time.monotonic()
s = ExactIncrementalTripleSolver(n=a.n, target_k=a.k, seed=a.seed)
triples, pts = s.solve(time_budget_sec=a.budget, arm=a.arm)
dt = time.monotonic() - t0
result = {"arm": a.arm, "n": a.n, "k": a.k, "budget": a.budget, "seed": a.seed,
          "triples": triples, "moves": s.iter_num, "wall": dt, "points": pts}
json.dump(result, open(a.out, "w"))
print(f"{a.arm} {a.k}@{a.n} seed={a.seed} triples={triples} moves={s.iter_num} wall={dt:.1f}s")
