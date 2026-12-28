#!/usr/bin/env python3
"""Rot4 exact: orbit vars, ALL line constraints (lines with >=3 cells),
maximize orbits. Any CP-SAT incumbent is automatically clean; still
census-verified independently before recording. Callback checkpoints
best incumbent atomically. Bound = CP-SAT dual bound (orbits)."""
import argparse, json, math, os, time
from collections import defaultdict
from ortools.sat.python import cp_model
from rot4_search import orbits, census, selftest

def all_lines(n, pt2orb):
    dirs=set()
    for a in range(-n+1,n):
        for b in range(-n+1,n):
            if a==b==0: continue
            g=math.gcd(abs(a),abs(b)); dx,dy=a//g,b//g
            if dx<0 or (dx==0 and dy<0): dx,dy=-dx,-dy
            dirs.add((dx,dy))
    cons=[]; seen=set()
    for dx,dy in dirs:
        # start cells: predecessor outside grid
        for x in range(n):
            for y in range(n):
                px,py=x-dx,y-dy
                if 0<=px<n and 0<=py<n: continue
                pts=[]; cx,cy=x,y
                while 0<=cx<n and 0<=cy<n:
                    pts.append((cx,cy)); cx+=dx; cy+=dy
                if len(pts)>=3:
                    w=defaultdict(int)
                    for p in pts: w[pt2orb[p]]+=1
                    if sum(w.values())>2:
                        key=tuple(sorted(w.items()))
                        if key not in seen:
                            seen.add(key); cons.append(dict(w))
    return cons

class CB(cp_model.CpSolverSolutionCallback):
    def __init__(self,xs,obs,n,out):
        super().__init__(); self.xs=xs; self.obs=obs; self.n=n; self.out=out
        self.best=0
    def on_solution_callback(self):
        sel=[i for i,x in enumerate(self.xs) if self.Value(x)]
        if len(sel)<=self.best: return
        self.best=len(sel)
        pts=sorted(p for i in sel for p in self.obs[i])
        assert not census(pts,self.n)
        rec={"n":self.n,"orbits":len(sel),"points":len(pts),
             "ratio":round(len(pts)/self.n,4),"pts":[list(p) for p in pts],
             "t":round(self.WallTime(),1)}
        tmp=self.out+".tmp"
        with open(tmp,"w") as f: json.dump(rec,f)
        os.replace(tmp,self.out)
        print(f" incumbent orbits={len(sel)} pts={len(pts)} t={self.WallTime():.0f}s",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,required=True)
    ap.add_argument("--cap",type=float,default=1800)
    ap.add_argument("--target-orbits",type=int,default=None)
    ap.add_argument("--out",required=True)
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args(); selftest()
    n=a.n; obs=orbits(n); m=len(obs)
    pt2orb={p:i for i,o in enumerate(obs) for p in o}
    t0=time.time(); cons=all_lines(n,pt2orb)
    print(f"n={n} orbits={m} line_constraints={len(cons)} build={time.time()-t0:.0f}s",flush=True)
    model=cp_model.CpModel()
    xs=[model.NewBoolVar(f"x{i}") for i in range(m)]
    for w in cons:
        model.Add(sum(c*xs[i] for i,c in w.items())<=2)
    if a.target_orbits: model.Add(sum(xs)>=a.target_orbits)
    model.Maximize(sum(xs))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=a.cap
    solver.parameters.num_search_workers=a.workers
    solver.parameters.random_seed=777
    solver.parameters.log_search_progress=False
    cb=CB(xs,obs,n,a.out+".incumbent.json")
    st=solver.Solve(model,cb)
    res={"n":n,"status":solver.StatusName(st),"cap_s":a.cap,
         "line_constraints":len(cons),"orbits_vars":m,
         "bound_orbits":solver.BestObjectiveBound(),
         "bound_pts":4*solver.BestObjectiveBound(),
         "elapsed_s":round(time.time()-t0,1),
         "target_orbits":a.target_orbits,
         "threshold_pts":math.floor(1.8*n)+1}
    if st in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        sel=[i for i in range(m) if solver.Value(xs[i])]
        pts=sorted(p for i in sel for p in obs[i])
        assert not census(pts,n)
        res.update({"orbits":len(sel),"points":len(pts),
                    "ratio":round(len(pts)/n,4),
                    "pts":[list(p) for p in pts]})
    tmp=a.out+".tmp"
    with open(tmp,"w") as f: json.dump(res,f)
    os.replace(tmp,a.out)
    print(json.dumps({k:v for k,v in res.items() if k!="pts"},indent=1))

if __name__=="__main__":
    main()
