#!/usr/bin/env python3
"""Rot4 no-three-in-line search: orbit vars + lazy line constraints.

Even n only (orbits all size 4). Maximize selected orbits s.t. for
generated lines L: sum_o w(o,L)*x_o <= 2, w = #points of orbit o on L.
Census each incumbent with independent direction-repeat checker;
add all violated lines; iterate until clean or cap. CP-SAT dual
bound of relaxed model = valid upper bound on rot4 optimum (orbits).
"""
import argparse, json, math, os, sys, time
from collections import defaultdict
from ortools.sat.python import cp_model

def orbits(n):
    seen=set(); obs=[]
    for x in range(n):
        for y in range(n):
            if (x,y) in seen: continue
            o=[(x,y),(n-1-y,x),(n-1-x,n-1-y),(y,n-1-x)]
            assert len(set(o))==4, (n,x,y,o)
            seen.update(o); obs.append(o)
    return obs

def census(pts,n=10000):
    """Independent checker: direction-repeat per point. Returns
    (triples_count, violated_lines dict key->pts). Spaced triples
    caught: for each point, group others by primitive direction
    both signs canonical; >=2 in a direction => collinear triple."""
    S=set(pts); viol={}
    for p in pts:
        dirs=defaultdict(list)
        for q in pts:
            if q==p: continue
            dx,dy=q[0]-p[0],q[1]-p[1]
            g=math.gcd(abs(dx),abs(dy)); dx//=g; dy//=g
            if dx<0 or (dx==0 and dy<0): dx,dy=-dx,-dy
            dirs[(dx,dy)].append(q)
        for d,qs in dirs.items():
            if len(qs)>=2:
                # line through p direction d: collect all pts on it
                line=[p]
                for s in (1,-1):
                    t=1
                    while True:
                        r=(p[0]+s*t*d[0],p[1]+s*t*d[1])
                        if r in S: line.append(r)
                        t+=1
                        if not (0<=r[0]<n and 0<=r[1]<n): break
                        if t>2000: break
                key=tuple(sorted(set(line)))
                if len(key)>=3: viol[key]=key
    return viol

def selftest():
    # spaced triple, boundary triple, wrap-like diagonal, clean set
    assert census([(0,0),(2,2),(5,5),(0,5)]) , "spaced missed"
    assert census([(0,0),(0,3),(0,9),(4,4)]), "boundary missed"
    assert census([(0,9),(3,6),(9,0),(1,1)]), "diag missed"
    assert not census([(0,0),(1,2),(2,5),(3,1),(4,4)]), "false pos"
    print("census selftest OK")

def solve(n, cap_s, target_orbits=None, seed_hint=None, workers=8):
    obs=orbits(n); m=len(obs)
    pt2orb={}
    for i,o in enumerate(obs):
        for p in o: pt2orb[p]=i
    lines={}  # key tuple pts -> dict orb->weight
    # initial redundant families: rows, cols, both diagonals
    fams=[]
    for c in range(n):
        fams.append([(c,y) for y in range(n)])
        fams.append([(x,c) for x in range(n)])
    for c in range(-n+1,n):
        fams.append([(x,x-c) for x in range(n) if 0<=x-c<n])
        fams.append([(x,c-x) for x in range(n) if 0<=c-x<n])
    for fam in fams:
        if len(fam)>=3:
            w=defaultdict(int)
            for p in fam: w[pt2orb[p]]+=1
            lines[tuple(sorted(fam))]=dict(w)
    t0=time.time(); best=None; bound=m; it=0; status="?"
    while time.time()-t0 < cap_s:
        it+=1
        model=cp_model.CpModel()
        xs=[model.NewBoolVar(f"x{i}") for i in range(m)]
        for key,w in lines.items():
            model.Add(sum(c*xs[i] for i,c in w.items())<=2)
        if target_orbits: model.Add(sum(xs)>=target_orbits)
        model.Maximize(sum(xs))
        if seed_hint:
            hs=set(seed_hint)
            for i in range(m): model.AddHint(xs[i],1 if i in hs else 0)
        solver=cp_model.CpSolver()
        solver.parameters.max_time_in_seconds=max(1.0,cap_s-(time.time()-t0))
        solver.parameters.num_search_workers=workers
        solver.parameters.random_seed=12345+it
        st=solver.Solve(model)
        status=solver.StatusName(st)
        if st in (cp_model.OPTIMAL,cp_model.FEASIBLE):
            bound=min(bound, solver.BestObjectiveBound())
            sel=[i for i in range(m) if solver.Value(xs[i])]
            pts=[p for i in sel for p in obs[i]]
            viol=census(pts,n)
            print(f"n={n} it={it} {status} orbits={len(sel)} pts={len(pts)} "
                  f"bound_orb={bound:.1f} viol_lines={len(viol)} "
                  f"t={time.time()-t0:.0f}s",flush=True)
            if not viol:
                best=(sel,pts); break
            for key in viol:
                w=defaultdict(int)
                for p in key: w[pt2orb[p]]+=1
                lines[key]=dict(w)
            seed_hint=sel
        else:
            if st==cp_model.INFEASIBLE: bound=min(bound,target_orbits-1 if target_orbits else bound)
            print(f"n={n} it={it} {status} bound_orb={bound} t={time.time()-t0:.0f}s",flush=True)
            break
    res={"n":n,"status":status,"iterations":it,"lines_generated":len(lines),
         "bound_orbits":bound,"bound_pts":4*bound,
         "elapsed_s":round(time.time()-t0,1),"cap_s":cap_s,
         "target_orbits":target_orbits}
    if best:
        sel,pts=best
        assert not census(pts,n)
        res.update({"orbits":len(sel),"points":len(pts),
                    "ratio":round(len(pts)/n,4),
                    "threshold_pts":math.floor(1.8*n)+1,
                    "pts":sorted([list(p) for p in pts])})
    return res

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,required=True)
    ap.add_argument("--cap",type=float,default=300)
    ap.add_argument("--target-orbits",type=int,default=None)
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    selftest()
    r=solve(a.n,a.cap,a.target_orbits)
    print(json.dumps({k:v for k,v in r.items() if k!="pts"},indent=1))
    if a.out:
        tmp=a.out+".tmp"
        with open(tmp,"w") as f: json.dump(r,f)
        os.replace(tmp,a.out)
