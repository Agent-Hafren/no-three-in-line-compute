/* C8 Track 1: Geometry-aware MCTS miner for no-three-in-line.
 * Architecture after Zhang-Zhuang-Wang-Kaplan (arXiv:2606.26399):
 *  - Incremental feasible action space via ray casting: blockcnt[cell] =
 *    number of point pairs whose line covers the cell; cell feasible iff
 *    unoccupied and blockcnt==0. Add/remove maintain feas list exactly.
 *  - UCT selection, reward R = exp(2*(mT-n)/n), exploration decay
 *    C(t) = Cbase * (1 - 0.85*sqrt(r)), r = iter/iters_this_decision.
 *  - Canonical pruning: candidate actions restricted to orbit reps under
 *    Stab(s) <= D4 at node creation (expansion only).
 *  - Symmetric batch transitions: C4-orbit actions, all-or-nothing.
 *  - Subtree reuse across decisions; anytime optimal tracking.
 * Additions for hour-scale budgets (deviations recorded in step path):
 *  - Progressive widening with damage-ranked candidates (damage proxy =
 *    sum over placed points of 1/max(|sx|,|sy|) of primitive direction).
 *  - Rollout policy: sample K feasible cells, pick min-damage with prob
 *    1-eps (Zhang rollouts are uniform; bias is our hour-scale adaptation).
 *  - Swap/ILS polish of the best sets found (relocate/add/delete/swap
 *    annealing with triple penalty, after C7 track_b).
 * Usage: ./mcts n seed budget_sec out_prefix [iters_per_decision]
 * Output: <out_prefix>_n<n>_s<seed>.json with exact-verified best set.
 *
 * MCTS LADDER VARIANT (2026-12-20, mcts_ladder.c; design:
 * campaign/mcts-ladder-design-2026-12-19.md section 2). Two arms,
 * selected by argv[11] ("c8" default | "zf"; env MCTS_ARM fallback):
 *  - Arm C8 (default): the deposited C8 behaviour, unchanged. With
 *    the arm switch off/absent every code path below reduces to the
 *    original mcts.c algorithm (the only shared change is freeing
 *    candidate arrays on tree-pool reset, a memory-only change that
 *    consumes no RNG and alters no decision).
 *  - Arm ZF (Zhang-faithful construction): uniform rollouts
 *    (roll_eps effective 1.0; no damage ranking anywhere in the
 *    construction phase), canonical pruning with the D4 stabilizer
 *    mask at ALL depths (C8 lifts it only at depth_m<40), candidate
 *    lists drawn as uniformly random orbit representatives (no
 *    damage-ranked sampling), and progressive widening DISABLED
 *    (an untried candidate is always expanded before UCB descent,
 *    standard MCTS expansion). C4 batch transitions and subtree
 *    reuse are kept, as in Zhang-Zhuang-Wang-Kaplan.
 * Documented ZF deviations from a fully Zhang-faithful miner
 * (stated, never silent):
 *  (a) Candidate-pool cap: ZF stores at most 256 orbit
 *      representatives per node on small boards (n<=64, where the
 *      full representative set is nearly affordable) and 64 at
 *      larger n (all of them when fewer exist), each as a single
 *      + C4-batch candidate pair. Zhang's action space is the
 *      full representative set; a per-node stored list of the
 *      full set at n=122 would cost ~10^4 candidates/node and
 *      exhaust runner memory at hour-scale iteration counts. The
 *      cap is on stored candidates, drawn uniformly at random
 *      from the full representative set at node creation; the
 *      effective cap is recorded in the JSON (cand_reps_cap).
 *  (b) Tree-pool reset threshold is 0.8M nodes for ZF on small
 *      boards and 1.5M at larger n (C8: 4M), bounding candidate-
 *      array memory to ~3GB worst case; the reset mechanism
 *      itself (discard tree, keep state) is C8's own.
 *  (c) Polish phase is SHARED and identical in both arms
 *      (swap/ILS annealing + region-MCTS rebuild with min-damage
 *      region rollouts, C8's polish_hybrid). ZF switches govern
 *      the construction phase only. Rationale: the Rung-1 gate
 *      (216@122) is the C8 harvest, which includes this polish;
 *      giving ZF the same polish makes the gate test the
 *      construction variant, not polish absence. The JSON records
 *      polish_mode so harvest can audit this.
 *  (d) iters_per_decision default remains 25n^2/100 (matched
 *      wall-clock mode), not Zhang's 25n^2; iteration response is
 *      Rung 2's measured variable. Recorded in JSON.
 * Output JSON records arm, roll_eps, roll_K, prune_mode,
 * widening_mode, cand_mode, iters_pd, Cbase, polish_frac and
 * polish_mode so harvest can audit arm identity per cell.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

static int n, N;
static uint8_t *occ;
static int16_t *blockcnt;
static int *feas, *fpos, nfeas;
static int *px, *py, *pidx; /* point coords; pidx[cell]=point index or -1 */
static int m, mcap;
static int *bestx, *besty, bestm;
static unsigned long long rngstate;
static struct timespec T0;
/* ladder arm switches (see header). arm_zf=0 => C8 exactly. */
static int arm_zf=0;
static int zf_cand_reps=64;          /* ZF per-node orbit-rep cap, deviation (a) */
static int pool_reset_nodes=4000000; /* ZF sets 1500000, deviation (b) */

static unsigned long long xr(void){ rngstate^=rngstate<<13; rngstate^=rngstate>>7; rngstate^=rngstate<<17; return rngstate; }
static int rnd(int k){ return (int)(xr() % (unsigned)k); }
static double rndd(void){ return (xr()>>11) * (1.0/9007199254740992.0); }
static int igcd(int a,int b){ if(a<0)a=-a; if(b<0)b=-b; while(b){int t=a%b;a=b;b=t;} return a; }
static double elapsed(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (ts.tv_sec-T0.tv_sec)+(ts.tv_nsec-T0.tv_nsec)*1e-9; }

static void feas_remove(int cell){
    int i=fpos[cell]; if(i<0) return;
    int last=feas[--nfeas]; feas[i]=last; fpos[last]=i; fpos[cell]=-1;
}
static void feas_add(int cell){
    if(fpos[cell]>=0) return;
    feas[nfeas]=cell; fpos[cell]=nfeas++;
}

/* walk line through (x,y) and (xi,yi); for each cell != (x,y),(xi,yi):
   blockcnt += delta; maintain feas on 0<->1 transitions */
static int16_t *sxtab,*sytab; static int Wd3;
static void line_update(int x,int y,int xi,int yi,int delta){
    int dx=x-xi, dy=y-yi; int ti=(dx+n)*Wd3+(dy+n); int sx=sxtab[ti], sy=sytab[ti];
    int cx=x+sx, cy=y+sy;
    while(cx>=0&&cx<n&&cy>=0&&cy<n){
        int c=cy*n+cx;
        if(!(cx==xi&&cy==yi)){
            int16_t before=blockcnt[c]; blockcnt[c]+=delta;
            if(delta>0 && before==0 && !occ[c]) feas_remove(c);
            if(delta<0 && blockcnt[c]==0 && !occ[c]) feas_add(c);
        }
        cx+=sx; cy+=sy;
    }
    cx=x-sx; cy=y-sy;
    while(cx>=0&&cx<n&&cy>=0&&cy<n){
        int c=cy*n+cx;
        if(!(cx==xi&&cy==yi)){
            int16_t before=blockcnt[c]; blockcnt[c]+=delta;
            if(delta>0 && before==0 && !occ[c]) feas_remove(c);
            if(delta<0 && blockcnt[c]==0 && !occ[c]) feas_add(c);
        }
        cx-=sx; cy-=sy;
    }
}

static void add_point(int cell){
    int x=cell%n, y=cell/n;
    occ[cell]=1; feas_remove(cell);
    for(int i=0;i<m;i++) line_update(x,y,px[i],py[i],+1);
    if(m==mcap){ mcap*=2; px=realloc(px,mcap*sizeof(int)); py=realloc(py,mcap*sizeof(int)); }
    px[m]=x; py[m]=y; pidx[cell]=m; m++;
}
static void remove_point(int cell){
    int x=cell%n, y=cell/n;
    int idx=pidx[cell];
    /* decrement lines vs all other points */
    for(int i=0;i<m;i++){ if(i==idx) continue; line_update(x,y,px[i],py[i],-1); }
    occ[cell]=0; pidx[cell]=-1;
    m--; int lc=py[m]*n+px[m];
    px[idx]=px[m]; py[idx]=py[m]; pidx[lc]=idx;
    if(blockcnt[cell]==0) feas_add(cell);
}
static int cell_feasible(int cell){ return !occ[cell] && blockcnt[cell]==0; }

/* damage proxy: sum_i 1/max(|sx|,|sy|) over primitive dirs to placed pts.
   invh table indexed by (dx+n)*Wd2+(dy+n), built in main. */
static float *invh; static int Wd2;
static double damage_proxy(int cell){
    int x=cell%n, y=cell/n; double s=0;
    for(int i=0;i<m;i++){
        int dx=px[i]-x, dy=py[i]-y;
        s += invh[(dx+n)*Wd2+(dy+n)];
    }
    return s;
}

/* C4 orbit of cell (rotations about center). Returns count (1,2,4). */
static int c4_orbit(int cell, int out[4]){
    int x=cell%n, y=cell/n;
    int xs[4]={x, y, n-1-x, n-1-y}, ys[4]={y, n-1-x, n-1-y, x};
    int k=0;
    for(int i=0;i<4;i++){ int c=ys[i]*n+xs[i]; int dup=0; for(int j=0;j<k;j++) if(out[j]==c) dup=1; if(!dup) out[k++]=c; }
    return k;
}
/* try batch: add whole orbit if sequentially feasible; else rollback, add single */
static void batch_or_single(int cell, int *added, int *nadded){
    int orb[4]; int k=c4_orbit(cell,orb);
    *nadded=0;
    if(k>1){
        int ok=1;
        for(int i=0;i<k;i++){
            if(!cell_feasible(orb[i])){ ok=0; break; }
            add_point(orb[i]); added[(*nadded)++]=orb[i];
        }
        if(ok) return;
        while(*nadded>0) remove_point(added[--(*nadded)]);
    }
    add_point(cell); added[0]=cell; *nadded=1;
}

/* D4 transforms of cell: 0 id,1 rot90,2 rot180,3 rot270,4 reflx,5 refly,6 diag,7 antidiag */
static int d4_apply(int g,int cell){
    int x=cell%n, y=cell/n, a,b;
    switch(g){
        case 0: a=x; b=y; break;
        case 1: a=y; b=n-1-x; break;
        case 2: a=n-1-x; b=n-1-y; break;
        case 3: a=n-1-y; b=x; break;
        case 4: a=n-1-x; b=y; break;
        case 5: a=x; b=n-1-y; break;
        case 6: a=y; b=x; break;
        default: a=n-1-y; b=n-1-x; break;
    }
    return b*n+a;
}
static int stabilizer_mask(void){
    int mask=1; /* identity always */
    for(int g=1;g<8;g++){
        int ok=1;
        for(int i=0;i<m;i++){ int c=d4_apply(g,py[i]*n+px[i]); if(!occ[c]){ ok=0; break; } }
        if(ok) mask|=1<<g;
    }
    return mask;
}
static int orbit_rep(int mask,int cell){
    int rep=cell;
    for(int g=1;g<8;g++) if(mask&(1<<g)){ int c=d4_apply(g,cell); if(c<rep) rep=c; }
    return rep;
}

/* ---------------- MCTS tree ---------------- */
typedef struct Node {
    int parent, first_child, next_sibling;
    int action;      /* cell placed to reach this node (-1 root) */
    int batch;       /* action is C4 batch on action cell */
    int visits;
    double value;    /* sum of rewards */
    int *cand;       /* candidate action cells (ranked), lazy */
    int *cand_batch; /* per-candidate batch flag */
    int ncand, cand_next; /* next untried candidate index */
    int nchildren;
    int depth_m;     /* points in state at this node */
    int terminal;
} Node;
static Node *pool; static int pool_n, pool_cap;
/* discard tree, freeing candidate arrays (original code leaked them;
   freeing consumes no RNG and changes no decision in either arm) */
static void pool_reset(void){
    for(int i=0;i<pool_n;i++){ free(pool[i].cand); free(pool[i].cand_batch); pool[i].cand=NULL; pool[i].cand_batch=NULL; }
    pool_n=0;
}
static int new_node(int parent,int action,int batch,int depth_m){
    if(pool_n==pool_cap){ pool_cap=pool_cap?pool_cap*2:65536; pool=realloc(pool,pool_cap*sizeof(Node)); }
    Node *nd=&pool[pool_n];
    nd->parent=parent; nd->first_child=-1; nd->next_sibling=-1;
    nd->action=action; nd->batch=batch; nd->visits=0; nd->value=0;
    nd->cand=NULL; nd->cand_batch=NULL; nd->ncand=0; nd->cand_next=0;
    nd->nchildren=0; nd->depth_m=depth_m; nd->terminal=0;
    return pool_n++;
}

/* generate ranked candidates for node at current state (state must be applied) */
static int cand_sample=96, cand_keep=48;
static void gen_candidates(Node *nd){
    if(arm_zf){
        /* ZF: stabilizer mask at ALL depths (full-depth canonical
           pruning); candidates = uniform random orbit reps, no
           damage ranking; single + C4-batch pair per rep. */
        int mask = stabilizer_mask();
        int *reps=malloc((nfeas+4)*sizeof(int)); int nr=0;
        for(int i=0;i<nfeas;i++){ int c=feas[i]; if(orbit_rep(mask,c)==c) reps[nr++]=c; }
        int K = nr<zf_cand_reps ? nr : zf_cand_reps;
        for(int i=0;i<K;i++){ int j=i+rnd(nr-i); int t=reps[i]; reps[i]=reps[j]; reps[j]=t; }
        nd->cand=malloc((2*K+4)*sizeof(int)); nd->cand_batch=malloc((2*K+4)*sizeof(int));
        int w=0;
        for(int i=0;i<K;i++){
            nd->cand[w]=reps[i]; nd->cand_batch[w]=0; w++;
            int orb[4]; int k=c4_orbit(reps[i],orb);
            if(k>1){ nd->cand[w]=reps[i]; nd->cand_batch[w]=1; w++; }
        }
        nd->ncand=w; nd->cand_next=0;
        free(reps);
        return;
    }
    int mask = nd->depth_m<40 ? stabilizer_mask() : 1;
    int S=cand_sample; if(S>nfeas) S=nfeas;
    int *cells=malloc((S+8)*sizeof(int)); double *sc=malloc((S+8)*sizeof(double));
    int cnt=0;
    static int *cstamp=NULL; static int cstamp_cur=0;
    if(!cstamp) cstamp=calloc(N,sizeof(int));
    cstamp_cur++;
    for(int t=0;t<S*4 && cnt<S;t++){
        int c=feas[rnd(nfeas)];
        if(cstamp[c]==cstamp_cur) continue;
        if(mask!=1 && orbit_rep(mask,c)!=c) continue;
        cstamp[c]=cstamp_cur;
        cells[cnt]=c; sc[cnt]=damage_proxy(c); cnt++;
    }
    /* partial selection: keep smallest cand_keep via simple selection passes */
    int keep0=cnt<cand_keep?cnt:cand_keep;
    for(int i=0;i<keep0;i++){ int bi=i; for(int j=i+1;j<cnt;j++) if(sc[j]<sc[bi]) bi=j; int tc=cells[i]; cells[i]=cells[bi]; cells[bi]=tc; double ts=sc[i]; sc[i]=sc[bi]; sc[bi]=ts; }
    int keep=cnt<cand_keep?cnt:cand_keep;
    nd->cand=malloc((2*keep+4)*sizeof(int)); nd->cand_batch=malloc((2*keep+4)*sizeof(int));
    int w=0;
    for(int i=0;i<keep;i++){
        nd->cand[w]=cells[i]; nd->cand_batch[w]=0; w++;
        /* add batch variant for top candidates whose orbit is nontrivial */
        if(i<24){ int orb[4]; int k=c4_orbit(cells[i],orb); if(k>1){ nd->cand[w]=cells[i]; nd->cand_batch[w]=1; w++; } }
    }
    nd->ncand=w; nd->cand_next=0;
    free(cells); free(sc);
}

/* apply node action (batch or single); records added cells in stack */
static int apply_action(int cell,int batch,int *stack,int *sp){
    if(batch){ int added[4], na; batch_or_single(cell,added,&na); for(int i=0;i<na;i++) stack[(*sp)++]=added[i]; return na; }
    add_point(cell); stack[(*sp)++]=cell; return 1;
}
static void undo_to(int *stack,int *sp,int target){
    while(*sp>target) remove_point(stack[--(*sp)]);
}

/* rollout from current state to terminal; returns terminal m.
   Records added cells on stack; caller undoes. Updates anytime best. */
static int roll_K=32; static double roll_eps=0.12, roll_batchp=1.0; static double dmg_alpha=1.5;
static long rollouts_done=0;
static const char *out_prefix_glob="out";
static void dump_best(void){
    char fn[512]; snprintf(fn,sizeof fn,"%s_best.json",out_prefix_glob);
    FILE *f=fopen(fn,"w"); if(!f) return;
    fprintf(f,"{\"n\": %d, \"arm\": \"%s\", \"points\": %d, \"ratio\": %.6f, \"set\": [",n,arm_zf?"zf":"c8",bestm,(double)bestm/n);
    for(int i=0;i<bestm;i++) fprintf(f,"%s[%d,%d]",i?",":"",bestx[i],besty[i]);
    fprintf(f,"]}\n"); fclose(f);
}
static void snapshot_best(void){
    if(m>bestm){ bestm=m; memcpy(bestx,px,m*sizeof(int)); memcpy(besty,py,m*sizeof(int)); dump_best(); }
}
/* exact damage: feasible cells that adding cell would block */
static int exact_damage(int cell){
    int x=cell%n, y=cell/n; int tot=0;
    for(int i=0;i<m;i++){
        int dx=x-px[i], dy=y-py[i]; int ti=(dx+n)*Wd3+(dy+n); int sx=sxtab[ti], sy=sytab[ti];
        int cx=x+sx, cy=y+sy;
        while(cx>=0&&cx<n&&cy>=0&&cy<n){ int c=cy*n+cx; if(!(cx==px[i]&&cy==py[i]) && !occ[c] && blockcnt[c]==0) tot++; cx+=sx; cy+=sy; }
        cx=x-sx; cy=y-sy;
        while(cx>=0&&cx<n&&cy>=0&&cy<n){ int c=cy*n+cx; if(!(cx==px[i]&&cy==py[i]) && !occ[c] && blockcnt[c]==0) tot++; cx-=sx; cy-=sy; }
    }
    return tot;
}
static int rollout(int *stack,int *sp){
    rollouts_done++;
    while(nfeas>0){
        int cell;
        if(arm_zf){
            cell=feas[rnd(nfeas)]; /* ZF: uniform rollout, no damage bias */
        } else if(rndd()<roll_eps || nfeas<=roll_K){
            cell=feas[rnd(nfeas)];
        } else {
            int bc=-1; double bs=1e300;
            for(int k=0;k<roll_K;k++){
                int c=feas[rnd(nfeas)];
                double s=damage_proxy(c);
                if(s<bs){ bs=s; bc=c; }
            }
            cell=bc;
        }
        if(rndd()<roll_batchp){ int added[4],na; batch_or_single(cell,added,&na); for(int i=0;i<na;i++) stack[(*sp)++]=added[i]; }
        else { add_point(cell); stack[(*sp)++]=cell; }
    }
    snapshot_best();
    return m;
}

static double reward_of(int mT){ return exp(2.0*((double)mT-n)/n); }

/* state snapshot buffers (memcpy restore beats recompute-undo) */
static uint8_t *snap_occ; static int16_t *snap_bc; static int *snap_feas,*snap_fpos,*snap_pidx,*snap_px,*snap_py;
static int snap_m, snap_nfeas;
static void snapshot_state(void){
    memcpy(snap_occ,occ,N); memcpy(snap_bc,blockcnt,N*sizeof(int16_t));
    memcpy(snap_feas,feas,N*sizeof(int)); memcpy(snap_fpos,fpos,N*sizeof(int)); memcpy(snap_pidx,pidx,N*sizeof(int));
    memcpy(snap_px,px,m*sizeof(int)); memcpy(snap_py,py,m*sizeof(int));
    snap_m=m; snap_nfeas=nfeas;
}
static void restore_state(void){
    memcpy(occ,snap_occ,N); memcpy(blockcnt,snap_bc,N*sizeof(int16_t));
    memcpy(feas,snap_feas,N*sizeof(int)); memcpy(fpos,snap_fpos,N*sizeof(int)); memcpy(pidx,snap_pidx,N*sizeof(int));
    memcpy(px,snap_px,snap_m*sizeof(int)); memcpy(py,snap_py,snap_m*sizeof(int));
    m=snap_m; nfeas=snap_nfeas;
}
/* one MCTS iteration from root (root state = current applied state) */
static int *path_stack; static int path_cap;
static void mcts_iteration(int root, double C){
    snapshot_state();
    int sp=0;
    int node=root;
    int path_nodes[4096]; int pn=0;
    path_nodes[pn++]=node;
    /* selection */
    while(1){
        Node *nd=&pool[node];
        if(nd->terminal) break;
        if(!nd->cand && nfeas>0) gen_candidates(nd);
        if(nfeas==0){ nd->terminal=1; break; }
        /* progressive widening: expand new child if untried and children < 6+sqrt(visits)*3.
           ZF: widening disabled (widen = ncand, so an untried candidate is
           always expanded before UCB descent). */
        int widen = arm_zf ? nd->ncand : (int)(6+3.0*sqrt((double)nd->visits));
        if(nd->cand_next<nd->ncand && nd->nchildren<widen){
            /* expand next candidate that is currently feasible (batch may fallback) */
            int expanded=-1;
            while(nd->cand_next<nd->ncand){
                int ci=nd->cand_next++;
                int cell=nd->cand[ci], batch=nd->cand_batch[ci];
                if(!batch && !cell_feasible(cell)) continue;
                if(batch && !cell_feasible(cell)) continue;
                int before=sp;
                apply_action(cell,batch,path_stack,&sp);
                expanded=new_node(node,cell,batch,m);
                nd=&pool[node];
                Node *ch=&pool[expanded];
                ch->next_sibling=nd->first_child; nd->first_child=expanded; nd->nchildren++;
                (void)before;
                break;
            }
            if(expanded>=0){ node=expanded; path_nodes[pn++]=node; break; }
            /* no expandable candidate: fall through to UCB */
        }
        if(nd->first_child<0){ /* no children and no candidates: terminal-ish */
            nd->terminal=1; break;
        }
        /* UCB select */
        double logN=log((double)(nd->visits>0?nd->visits:1));
        int bestc=-1; double bestu=-1e300;
        for(int c=nd->first_child;c>=0;c=pool[c].next_sibling){
            Node *ch=&pool[c];
            double u;
            if(ch->visits==0) u=1e100;
            else u=ch->value/ch->visits + C*sqrt(logN/ch->visits);
            if(u>bestu){ bestu=u; bestc=c; }
        }
        Node *ch=&pool[bestc];
        apply_action(ch->action,ch->batch,path_stack,&sp);
        node=bestc; path_nodes[pn++]=node;
        if(pn>4000) break;
    }
    /* simulation */
    int mT;
    if(pool[node].terminal || nfeas==0){ mT=m; snapshot_best(); }
    else mT=rollout(path_stack,&sp);
    double R=reward_of(mT);
    /* backprop */
    for(int i=0;i<pn;i++){ pool[path_nodes[i]].visits++; pool[path_nodes[i]].value+=R; }
    (void)sp;
    restore_state();
}


/* ---- MCTS-rebuild LNS polish ----
 * Destroy a rectangle (or row band), rebuild the region with a mini-MCTS
 * (cell placement restricted to region cells, outside points fixed),
 * refill globally, keep if improved. Targets the ILS plateau. */
static uint8_t *rmask;
static int *rfeas; static int nrfeas;
static void build_rfeas(void){
    nrfeas=0;
    for(int i=0;i<nfeas;i++){ int c=feas[i]; if(rmask[c]) rfeas[nrfeas++]=c; }
}
static int region_rollout(int *stack,int *sp){
    rollouts_done++;
    build_rfeas();
    while(1){
        int cell=-1; double bs=1e300;
        int tries=0;
        for(int k=0;k<roll_K && nrfeas>0;k++){
            int c=rfeas[rnd(nrfeas)];
            if(!cell_feasible(c)){ tries++; continue; }
            double s=damage_proxy(c);
            if(s<bs){ bs=s; cell=c; }
        }
        if(cell<0){
            /* check if any region cell feasible */
            int any=0;
            for(int i=0;i<nrfeas;i++) if(cell_feasible(rfeas[i])){ any=1; cell=rfeas[i]; break; }
            if(!any) break;
        }
        if(rndd()<roll_batchp){
            int orb[4]; int kk=c4_orbit(cell,orb); int added[4],na=0,ok=1;
            if(kk>1){
                for(int i=0;i<kk;i++){ if(!rmask[orb[i]]||!cell_feasible(orb[i])){ ok=0; break; } add_point(orb[i]); added[na++]=orb[i]; }
                if(!ok){ while(na>0) remove_point(added[--na]); add_point(cell); stack[(*sp)++]=cell; }
                else for(int i=0;i<na;i++) stack[(*sp)++]=added[i];
            } else { add_point(cell); stack[(*sp)++]=cell; }
        } else { add_point(cell); stack[(*sp)++]=cell; }
    }
    snapshot_best();
    return m;
}
static void region_gen_candidates(Node *nd){
    build_rfeas();
    int S=cand_sample; if(S>nrfeas) S=nrfeas;
    int *cells=malloc((S+8)*sizeof(int)); double *sc=malloc((S+8)*sizeof(double));
    static int *cstamp=NULL; static int cstamp_cur=0;
    if(!cstamp) cstamp=calloc(N,sizeof(int));
    cstamp_cur++; int cnt=0;
    for(int t=0;t<S*4&&cnt<S;t++){
        int c=rfeas[rnd(nrfeas)];
        if(cstamp[c]==cstamp_cur) continue;
        cstamp[c]=cstamp_cur;
        cells[cnt]=c; sc[cnt]=damage_proxy(c); cnt++;
    }
    int keep0=cnt<cand_keep?cnt:cand_keep;
    for(int i=0;i<keep0;i++){ int bi=i; for(int j=i+1;j<cnt;j++) if(sc[j]<sc[bi]) bi=j; int tc=cells[i]; cells[i]=cells[bi]; cells[bi]=tc; double ts=sc[i]; sc[i]=sc[bi]; sc[bi]=ts; }
    nd->cand=malloc((2*keep0+4)*sizeof(int)); nd->cand_batch=malloc((2*keep0+4)*sizeof(int));
    int w=0;
    for(int i=0;i<keep0;i++){
        nd->cand[w]=cells[i]; nd->cand_batch[w]=0; w++;
        if(i<24){ int orb[4]; int k=c4_orbit(cells[i],orb); if(k>1){ nd->cand[w]=cells[i]; nd->cand_batch[w]=1; w++; } }
    }
    nd->ncand=w; nd->cand_next=0;
    free(cells); free(sc);
}
static void region_iteration(int root,double C){
    snapshot_state();
    int sp=0; int node=root;
    int path_nodes[4096]; int pn=0; path_nodes[pn++]=node;
    while(1){
        Node *nd=&pool[node];
        if(nd->terminal) break;
        build_rfeas();
        if(nrfeas==0){ nd->terminal=1; break; }
        if(!nd->cand) region_gen_candidates(nd);
        int widen=(int)(6+3.0*sqrt((double)nd->visits));
        if(nd->cand_next<nd->ncand && nd->nchildren<widen){
            int expanded=-1;
            while(nd->cand_next<nd->ncand){
                int ci=nd->cand_next++;
                int cell=nd->cand[ci], batch=nd->cand_batch[ci];
                if(!cell_feasible(cell)||!rmask[cell]) continue;
                if(batch){
                    int orb[4]; int kk=c4_orbit(cell,orb); int ok=1;
                    for(int i=0;i<kk;i++) if(!rmask[orb[i]]){ ok=0; break; }
                    if(!ok) continue;
                }
                apply_action(cell,batch,path_stack,&sp);
                expanded=new_node(node,cell,batch,m);
                nd=&pool[node];
                pool[expanded].next_sibling=nd->first_child; nd->first_child=expanded; nd->nchildren++;
                break;
            }
            if(expanded>=0){ node=expanded; path_nodes[pn++]=node; break; }
        }
        if(nd->first_child<0){ nd->terminal=1; break; }
        double logN=log((double)(nd->visits>0?nd->visits:1));
        int bestc=-1; double bestu=-1e300;
        for(int c=nd->first_child;c>=0;c=pool[c].next_sibling){
            Node *ch=&pool[c];
            double u=ch->visits==0?1e100:ch->value/ch->visits+C*sqrt(logN/ch->visits);
            if(u>bestu){ bestu=u; bestc=c; }
        }
        apply_action(pool[bestc].action,pool[bestc].batch,path_stack,&sp);
        node=bestc; path_nodes[pn++]=node;
        if(pn>4000) break;
    }
    int mT=region_rollout(path_stack,&sp);
    double R=reward_of(mT);
    for(int i=0;i<pn;i++){ pool[path_nodes[i]].visits++; pool[path_nodes[i]].value+=R; }
    restore_state();
}

/* ---------------- polish: swap/ILS annealing (after C7 track_b) ---------------- */
static int *dirtab; static int Wd;
static int *dcnt,*dstamp,dstamp_cur,*touched,ntouched,*dirpts,*dirstart;
static int *tcnt; static long Tglob;
static long group_pass(int x,int y,int excl,long cap,int want_pts){
    dstamp_cur++; ntouched=0; long t=0;
    for(int i=0;i<m;i++){
        if(i==excl) continue;
        int dx=px[i]-x, dy=py[i]-y; if(dx==0&&dy==0) continue;
        int d=dirtab[(dx+n)*Wd+(dy+n)];
        if(dstamp[d]!=dstamp_cur){ dstamp[d]=dstamp_cur; dcnt[d]=0; touched[ntouched++]=d; }
        t+=dcnt[d]; dcnt[d]++;
        if(cap>=0&&t>cap) return t;
    }
    if(want_pts){
        int off=0; for(int k=0;k<ntouched;k++){ dirstart[k]=off; off+=dcnt[touched[k]]; }
        static int *cursor=NULL,*cstamp=NULL;
        if(!cursor){ cursor=malloc((n+1)*Wd*sizeof(int)); cstamp=calloc((n+1)*Wd,sizeof(int)); }
        for(int k=0;k<ntouched;k++){ int d=touched[k]; cstamp[d]=dstamp_cur; cursor[d]=dirstart[k]; }
        for(int i=0;i<m;i++){
            if(i==excl) continue;
            int dx=px[i]-x, dy=py[i]-y; if(dx==0&&dy==0) continue;
            int d=dirtab[(dx+n)*Wd+(dy+n)];
            dirpts[cursor[d]++]=i;
        }
    }
    return t;
}
static void recompute_tcnt(void){
    for(int i=0;i<m;i++) tcnt[i]=(int)group_pass(px[i],py[i],i,-1,0);
    Tglob=0; for(int i=0;i<m;i++) Tglob+=tcnt[i]; Tglob/=3;
}
static void tcnt_after_removal(int x,int y,int excl){
    group_pass(x,y,excl,-1,1);
    for(int k=0;k<ntouched;k++){ int d=touched[k]; int cnt=dcnt[d]; if(cnt<2) continue;
        int st=dirstart[k]; for(int s=0;s<cnt;s++) tcnt[dirpts[st+s]]-=(cnt-1); }
}
static void tcnt_after_addition(int x,int y,int newidx){
    long t=group_pass(x,y,newidx,-1,1);
    for(int k=0;k<ntouched;k++){ int d=touched[k]; int cnt=dcnt[d]; if(cnt<2) continue;
        int st=dirstart[k]; for(int s=0;s<cnt;s++) tcnt[dirpts[st+s]]+=(cnt-1); }
    tcnt[newidx]=(int)t;
}
/* polish uses raw arrays px/py/m + occ only (blockcnt/feas not maintained) */
static void praw_add(int x,int y){ if(m==mcap){ mcap*=2; px=realloc(px,mcap*sizeof(int)); py=realloc(py,mcap*sizeof(int)); tcnt=realloc(tcnt,mcap*sizeof(int)); bestx=realloc(bestx,mcap*sizeof(int)); besty=realloc(besty,mcap*sizeof(int)); } px[m]=x; py[m]=y; tcnt[m]=0; m++; occ[y*n+x]=1; }
static void praw_del(int i){ occ[py[i]*n+px[i]]=0; m--; px[i]=px[m]; py[i]=py[m]; tcnt[i]=tcnt[m]; }
static void pdo_add(int x,int y){ praw_add(x,y); tcnt_after_addition(x,y,m-1); Tglob+=tcnt[m-1]; }
static void pdo_del(int i){ tcnt_after_removal(px[i],py[i],i); Tglob-=tcnt[i]; praw_del(i); }
static void psnapshot(void){ if(Tglob==0&&m>bestm){ bestm=m; memcpy(bestx,px,m*sizeof(int)); memcpy(besty,py,m*sizeof(int)); dump_best(); } }
static void pload_best(void){ memset(occ,0,N); m=0; for(int i=0;i<bestm;i++) praw_add(bestx[i],besty[i]); recompute_tcnt(); }
static void prepair_refill(void){
    while(Tglob>0){
        int worst=-1,wt=0;
        for(int i=0;i<m;i++) if(tcnt[i]>wt){ wt=tcnt[i]; worst=i; }
        if(worst<0){ recompute_tcnt(); if(Tglob==0) break; continue; }
        pdo_del(worst);
    }
    int *cells=malloc(N*sizeof(int)); double *scores=malloc(N*sizeof(double));
    while(1){
        int nc=0;
        for(int c=0;c<N;c++) if(!occ[c]) cells[nc++]=c;
        int nf=0;
        for(int i=0;i<nc;i++){ int x=cells[i]%n,y=cells[i]/n;
            if(group_pass(x,y,-1,0,0)>0) continue;
            scores[nf]=damage_proxy(cells[i])*(0.9+0.2*rndd()); cells[nf++]=cells[i]; }
        if(nf==0) break;
        int added=0;
        for(int a=0;a<8;a++){
            int bi=-1; double bs=1e300;
            for(int i=0;i<nf;i++) if(scores[i]<bs){ bs=scores[i]; bi=i; }
            if(bi<0) break; scores[bi]=1e300;
            int x=cells[bi]%n,y=cells[bi]/n;
            if(occ[y*n+x]) continue;
            if(group_pass(x,y,-1,0,0)==0){ pdo_add(x,y); added++; }
        }
        if(!added) break;
    }
    free(scores); free(cells);
}
static void polish(double seconds){
    double end=elapsed()+seconds;
    int cycle=0;
    while(elapsed()<end){
        cycle++;
        pload_best();
        int q=4+rnd(26);
        for(int k=0;k<q&&m>0;k++){
            int i=rnd(m); int x,y,tr=0;
            do{ x=rnd(n); y=rnd(n); }while(occ[y*n+x]&&++tr<20);
            if(occ[y*n+x]) continue;
            pdo_del(i); pdo_add(x,y);
        }
        if(cycle%2==0){
            /* LNS: destroy random rectangle, re-optimize region only */
            int w=24+rnd(n/2+1), h=24+rnd(n/2+1);
            if(w>n) w=n; /* ladder fix: original divides by <=0 for n<48 */
            if(h>n) h=n;
            int x0=rnd(n-w+1), y0=rnd(n-h+1);
            for(int i=m-1;i>=0;i--) if(px[i]>=x0&&px[i]<x0+w&&py[i]>=y0&&py[i]<y0+h) pdo_del(i);
            long rsteps=30000+150L*n;
            for(long s=0;s<rsteps;s++){
                if(m==0) break; /* ladder fix: rnd(m) below divides by zero at m==0 */
                double temp=1.1*pow(0.02/1.1,(double)s/rsteps);
                double W=2.0+2.5*(double)s/rsteps;
                double u=rndd();
                if(u<0.45){
                    int i=-1; for(int tr=0;tr<14;tr++){ int c=rnd(m); if(px[c]>=x0&&px[c]<x0+w&&py[c]>=y0&&py[c]<y0+h){ i=c; break; } }
                    if(i<0) continue;
                    long told=tcnt[i]; int bx=-1,by=-1; long bt=1L<<60;
                    for(int k=0;k<8;k++){ int x=x0+rnd(w), y=y0+rnd(h); if(occ[y*n+x]) continue;
                        long t=group_pass(x,y,i,bt==(1L<<60)?-1:bt,0);
                        if(t<bt){ bt=t; bx=x; by=y; if(bt==0) break; } }
                    if(bx<0) continue;
                    double dE=W*(double)(bt-told);
                    if(dE<=0||rndd()<exp(-dE/temp)){ pdo_del(i); pdo_add(bx,by); }
                } else if(u<0.8){
                    int bx=-1,by=-1; long bt=1L<<60;
                    for(int k=0;k<8;k++){ int x=x0+rnd(w), y=y0+rnd(h); if(occ[y*n+x]) continue;
                        long t=group_pass(x,y,-1,bt==(1L<<60)?-1:bt,0);
                        if(t<bt){ bt=t; bx=x; by=y; if(bt==0) break; } }
                    if(bx<0) continue;
                    double dE=W*(double)bt-1.0;
                    if(dE<=0||rndd()<exp(-dE/temp)) pdo_add(bx,by);
                } else {
                    int i=-1; for(int tr=0;tr<14;tr++){ int c=rnd(m); if(tcnt[c]>0&&px[c]>=x0&&px[c]<x0+w&&py[c]>=y0&&py[c]<y0+h){ i=c; break; } }
                    if(i<0) continue;
                    double dE=-W*(double)tcnt[i]+1.0;
                    if(dE<=0||rndd()<exp(-dE/temp)) pdo_del(i);
                }
                if(Tglob==0) psnapshot();
            }
            prepair_refill(); psnapshot();
            continue;
        }
        long steps=40000+200L*n;
        for(long s=0;s<steps;s++){
            double temp=1.1*pow(0.02/1.1,(double)s/steps);
            double W=2.0+2.5*(double)s/steps;
            double u=rndd();
            if(u<0.5){
                int i=-1; for(int tr=0;tr<10;tr++){ int c=rnd(m); if(tcnt[c]>0){ i=c; break; } }
                if(i<0) i=rnd(m);
                long told=tcnt[i]; int bx=-1,by=-1; long bt=1L<<60;
                for(int k=0;k<8;k++){ int x,y;
                    if(k<3){ x=rnd(n); y=py[i]; } else if(k<5){ x=px[i]; y=rnd(n); } else { x=rnd(n); y=rnd(n); }
                    if(occ[y*n+x]) continue;
                    long t=group_pass(x,y,i,bt==(1L<<60)?-1:bt,0);
                    if(t<bt){ bt=t; bx=x; by=y; if(bt==0) break; } }
                if(bx<0) continue;
                double dE=W*(double)(bt-told);
                if(dE<=0||rndd()<exp(-dE/temp)){ pdo_del(i); pdo_add(bx,by); }
            } else if(u<0.65){
                int i=rnd(m),j=rnd(m);
                if(i==j||py[i]==py[j]||px[i]==px[j]) continue;
                int x1=px[i],y1=py[i],x2=px[j],y2=py[j];
                if(occ[y1*n+x2]||occ[y2*n+x1]) continue;
                long Tsave=Tglob;
                pdo_del(i);
                int jj=-1; for(int k=0;k<m;k++) if(px[k]==x2&&py[k]==y2){ jj=k; break; }
                pdo_del(jj); pdo_add(x2,y1); pdo_add(x1,y2);
                double dE=W*(double)(Tglob-Tsave);
                if(!(dE<=0||rndd()<exp(-dE/temp))){ pdo_del(m-1); pdo_del(m-1); pdo_add(x1,y1); pdo_add(x2,y2); }
            } else if(u<0.85){
                int bx=-1,by=-1; long bt=1L<<60;
                for(int k=0;k<6;k++){ int x=rnd(n),y=rnd(n); if(occ[y*n+x]) continue;
                    long t=group_pass(x,y,-1,bt==(1L<<60)?-1:bt,0);
                    if(t<bt){ bt=t; bx=x; by=y; if(bt==0) break; } }
                if(bx<0) continue;
                double dE=W*(double)bt-1.0;
                if(dE<=0||rndd()<exp(-dE/temp)) pdo_add(bx,by);
            } else {
                int i=-1; for(int tr=0;tr<10;tr++){ int c=rnd(m); if(tcnt[c]>0){ i=c; break; } }
                if(i<0) continue;
                double dE=-W*(double)tcnt[i]+1.0;
                if(dE<=0||rndd()<exp(-dE/temp)) pdo_del(i);
            }
            if(Tglob==0) psnapshot();
        }
        prepair_refill(); psnapshot();
    }
    pload_best();
}


static void load_set_to_state(void);
static void reset_state(void);
static int *curx,*cury,curm;
static void load_cur_to_state(void){
    reset_state();
    for(int i=0;i<curm;i++) add_point(cury[i]*n+curx[i]);
}
static void polish_hybrid(double seconds){
    double end=elapsed()+seconds;
    int cycle=0;
    if(!curx){ curx=malloc(mcap*sizeof(int)); cury=malloc(mcap*sizeof(int)); }
    memcpy(curx,bestx,bestm*sizeof(int)); memcpy(cury,besty,bestm*sizeof(int)); curm=bestm;
    while(elapsed()<end){
        cycle++;
        if(cycle%3==0){
            double rem=end-elapsed(); if(rem<1) break;
            polish(rem<8?rem:8);
            memcpy(curx,bestx,bestm*sizeof(int)); memcpy(cury,besty,bestm*sizeof(int)); curm=bestm;
            continue;
        }
        load_cur_to_state();
        /* choose destroy region */
        memset(rmask,0,N);
        int dtype=rnd(3);
        if(dtype==0){
            int w=n/4+rnd(n/4+1), h=n/4+rnd(n/4+1);
            int x0=rnd(n-w+1), y0=rnd(n-h+1);
            for(int y=y0;y<y0+h;y++) for(int x=x0;x<x0+w;x++) rmask[y*n+x]=1;
        } else if(dtype==1){
            int h=n/4+rnd(n/4+1); int y0=rnd(n-h+1);
            for(int y=y0;y<y0+h;y++) for(int x=0;x<n;x++) rmask[y*n+x]=1;
        } else {
            int w=n/4+rnd(n/4+1); int x0=rnd(n-w+1);
            for(int y=0;y<n;y++) for(int x=x0;x<x0+w;x++) rmask[y*n+x]=1;
        }
        for(int i=m-1;i>=0;i--) if(rmask[py[i]*n+px[i]]) remove_point(py[i]*n+px[i]);
        /* mini-MCTS rebuild (anytime sampling) */
        pool_reset();
        int root=new_node(-1,-1,0,m);
        double slice_end=elapsed()+6.0; if(slice_end>end) slice_end=end;
        int it=0;
        while(elapsed()<slice_end){
            double r=(double)(it%2000)/2000.0;
            double C=2.0*(1.0-0.85*sqrt(r));
            region_iteration(root,C);
            it++;
            if(pool_n>2000000){ pool_reset(); root=new_node(-1,-1,0,m); }
        }
        while(nfeas>0){
            int bc=-1; double bs=1e300;
            int K=nfeas<24?nfeas:24;
            for(int k=0;k<K;k++){ int c=feas[rnd(nfeas)]; double s=damage_proxy(c); if(s<bs){ bs=s; bc=c; } }
            add_point(bc);
        }
        snapshot_best();
        if(m>=bestm-2){ memcpy(curx,px,m*sizeof(int)); memcpy(cury,py,m*sizeof(int)); curm=m; }
        else if(rndd()<0.15){ memcpy(curx,px,m*sizeof(int)); memcpy(cury,py,m*sizeof(int)); curm=m; }
    }
    load_set_to_state();
}

/* exact total triples via slope counting (independent check) */
static long verify_total(void){
    long s=0; for(int i=0;i<m;i++) s+=group_pass(px[i],py[i],i,-1,0); return s/3;
}

static void reset_state(void){
    memset(occ,0,N); memset(blockcnt,0,N*sizeof(int16_t));
    for(int c=0;c<N;c++){ feas[c]=c; fpos[c]=c; pidx[c]=-1; }
    nfeas=N; m=0;
}
static void load_set_to_state(void){ /* load bestx/besty into MCTS state */
    reset_state();
    for(int i=0;i<bestm;i++) add_point(besty[i]*n+bestx[i]);
}

int main(int argc,char**argv){
    n=atoi(argv[1]); long seed=atol(argv[2]);
    double budget=atof(argv[3]); const char *prefix=argv[4]; out_prefix_glob=prefix;
    int iters_pd = argc>5?atoi(argv[5]):0;
    double Cbase = argc>6?atof(argv[6]):2.0;
    double polish_frac = argc>7?atof(argv[7]):0.25;
    if(argc>8) roll_batchp=atof(argv[8]);
    if(argc>9) dmg_alpha=atof(argv[9]);
    /* ladder arm: argv[11] ("zf"|"c8", "--zf"/"--c8" accepted);
       argv[10] remains the optional warm-start file ("none" = none).
       Env MCTS_ARM is the fallback when argv[11] is absent. */
    {
        const char *armstr = argc>11 ? argv[11] : getenv("MCTS_ARM");
        if(armstr && (strcmp(armstr,"zf")==0 || strcmp(armstr,"--zf")==0)) arm_zf=1;
        else if(armstr && strcmp(armstr,"c8")!=0 && strcmp(armstr,"--c8")!=0){
            fprintf(stderr,"unknown arm '%s' (expected c8|zf)\n",armstr); return 2;
        }
    }
    clock_gettime(CLOCK_MONOTONIC,&T0);
    rngstate=0x9E3779B97F4A7C15ULL ^ (unsigned long long)(seed*1000003L+n*9176L);
    for(int i=0;i<20;i++) xr();
    N=n*n;
    if(arm_zf){
        zf_cand_reps = (N<=4096) ? 256 : 64;
        pool_reset_nodes = (N<=4096) ? 800000 : 1500000;
    }
    occ=calloc(N,1); blockcnt=calloc(N,sizeof(int16_t));
    feas=malloc(N*sizeof(int)); fpos=malloc(N*sizeof(int)); pidx=malloc(N*sizeof(int));
    mcap=4*n+16; px=malloc(mcap*sizeof(int)); py=malloc(mcap*sizeof(int));
    bestx=malloc(mcap*sizeof(int)); besty=malloc(mcap*sizeof(int)); bestm=0;
    if(argc>10){
        FILE *wf=fopen(argv[10],"r");
        if(wf){
            char *buf=malloc(1<<22); size_t len=fread(buf,1,(1<<22)-1,wf); buf[len]=0; fclose(wf);
            char *p=strstr(buf,"\"set\":");
            int cnt=0;
            if(p){ p+=6; while(*p && cnt<mcap){ int x,y; if(sscanf(p,"[%d,%d]",&x,&y)==2){ bestx[cnt]=x; besty[cnt]=y; cnt++; char *q=strchr(p,']'); if(!q) break; p=q+1; } else p++; } }
            if(cnt>0){ bestm=cnt; printf("warm start: %d points from %s\n",cnt,argv[10]); fflush(stdout); }
            free(buf);
        }
    }
    tcnt=malloc(mcap*sizeof(int));
    path_cap=4*n+4096; path_stack=malloc(path_cap*sizeof(int));
    snap_occ=malloc(N); snap_bc=malloc(N*sizeof(int16_t));
    snap_feas=malloc(N*sizeof(int)); snap_fpos=malloc(N*sizeof(int)); snap_pidx=malloc(N*sizeof(int));
    snap_px=malloc(mcap*sizeof(int)); snap_py=malloc(mcap*sizeof(int));
    rmask=calloc(N,1); rfeas=malloc(N*sizeof(int));
    Wd=2*n+1; dirtab=malloc(Wd*Wd*sizeof(int));
    for(int dx=-n;dx<=n;dx++) for(int dy=-n;dy<=n;dy++){
        if(dx==0&&dy==0){ dirtab[(dx+n)*Wd+(dy+n)]=0; continue; }
        int g=igcd(dx,dy); int rdx=dx/g, rdy=dy/g;
        if(rdx<0||(rdx==0&&rdy<0)){ rdx=-rdx; rdy=-rdy; }
        dirtab[(dx+n)*Wd+(dy+n)]=rdx*Wd+(rdy+n);
    }
    Wd2=Wd; Wd3=Wd; sxtab=malloc(Wd*Wd*sizeof(int16_t)); sytab=malloc(Wd*Wd*sizeof(int16_t));
    for(int dx=-n;dx<=n;dx++) for(int dy=-n;dy<=n;dy++){
        if(dx==0&&dy==0){ sxtab[(dx+n)*Wd+(dy+n)]=0; sytab[(dx+n)*Wd+(dy+n)]=0; continue; }
        int g=igcd(dx,dy); sxtab[(dx+n)*Wd+(dy+n)]=(int16_t)(dx/g); sytab[(dx+n)*Wd+(dy+n)]=(int16_t)(dy/g);
    }
    invh=malloc(Wd*Wd*sizeof(float));
    for(int dx=-n;dx<=n;dx++) for(int dy=-n;dy<=n;dy++){
        if(dx==0&&dy==0){ invh[(dx+n)*Wd+(dy+n)]=0; continue; }
        int g=igcd(dx,dy); int ax=abs(dx/g), ay=abs(dy/g); int h=ax>ay?ax:ay;
        invh[(dx+n)*Wd+(dy+n)]=(float)pow(1.0/h,dmg_alpha);
    }
    dcnt=calloc((n+1)*Wd,sizeof(int)); dstamp=calloc((n+1)*Wd,sizeof(int));
    touched=malloc((n+1)*Wd*sizeof(int)); dirstart=malloc((n+1)*Wd*sizeof(int));
    dirpts=malloc((N+16)*sizeof(int)); dstamp_cur=0;

    if(iters_pd<=0) iters_pd=(int)(25.0*n*n/100.0); /* default ~25n^2/100 */
    double mcts_budget=budget*(1.0-polish_frac);
    fprintf(stderr,"n=%d seed=%ld budget=%.0fs iters_pd=%d Cbase=%.2f arm=%s roll_eps=%.3f prune=%s widening=%s\n",
            n,seed,budget,iters_pd,Cbase,arm_zf?"zf":"c8",arm_zf?1.0:roll_eps,
            arm_zf?"full_depth":"depth_m<40",arm_zf?"disabled":"progressive");

    int construction=0;
    long total_iters=0;
    while(elapsed()<mcts_budget && (construction==0 || (mcts_budget-elapsed())>0.3*mcts_budget)){
        construction++;
        reset_state();
        pool_reset();
        int root=new_node(-1,-1,0,0);
        int decision=0;
        while(nfeas>0 && elapsed()<mcts_budget){
            decision++;
            /* iterations this decision: shrink if time is short */
            double remain=mcts_budget-elapsed();
            int expect_dec=(2*n-m)>0?(2*n-m):1;
            int ipd=iters_pd; /* fixed iterations per decision (matched-budget mode) */
            if(remain<10) ipd=iters_pd/4+10;
            (void)expect_dec;
            for(int it=0;it<ipd;it++){
                double r=(double)it/ipd;
                double C=Cbase*(1.0-0.85*sqrt(r));
                mcts_iteration(root,C);
                total_iters++;
                if((it&63)==0 && elapsed()>=mcts_budget) break;
            }
            /* choose most-visited child; apply; subtree reuse */
            Node *rt=&pool[root];
            int bestc=-1,bv=-1;
            for(int c=rt->first_child;c>=0;c=pool[c].next_sibling) if(pool[c].visits>bv){ bv=pool[c].visits; bestc=c; }
            if(bestc<0){ /* no child expanded (should not happen): greedy step */
                int cell=feas[rnd(nfeas)]; add_point(cell); snapshot_best();
                pool_reset(); root=new_node(-1,-1,0,m);
                continue;
            }
            int sp=0; apply_action(pool[bestc].action,pool[bestc].batch,path_stack,&sp);
            snapshot_best();
            root=bestc; pool[root].parent=-1;
            if(pool_n>pool_reset_nodes){ /* pool pressure: reset tree, keep state */
                pool_reset(); root=new_node(-1,-1,0,m);
            }
            if(decision%20==0) fprintf(stderr,"cons %d dec %d m=%d best=%d r=%.4f el=%.1f rollouts=%ld pool=%d\n",construction,decision,m,bestm,(double)bestm/n,elapsed(),rollouts_done,pool_n);
        }
        snapshot_best();
        fprintf(stderr,"construction %d done: m=%d best=%d ratio=%.4f el=%.1f\n",construction,m,bestm,(double)bestm/n,elapsed());
        /* polish this construction briefly if time allows (interleaved) */
        double prem=budget-elapsed();
        if(prem>5){
            load_set_to_state(); /* ensure best in arrays */
            pload_best();
            double psec=prem*0.3; if(psec>30) psec=30;
            polish_hybrid(psec);
            fprintf(stderr,"  polish: best=%d ratio=%.4f el=%.1f\n",bestm,(double)bestm/n,elapsed());
        }
    }
    /* final polish with remaining time */
    int best_pre_final_polish=bestm;
    double construction_elapsed=elapsed();
    double prem=budget-elapsed();
    if(prem>2){ polish_hybrid(prem-1); }
    pload_best();
    long vt=verify_total();
    char fn[512]; snprintf(fn,sizeof fn,"%s_n%d_s%ld.json",prefix,n,seed);
    FILE *f=fopen(fn,"w");
    fprintf(f,"{\"n\": %d, \"seed\": %ld, \"arm\": \"%s\", \"points\": %d, \"ratio\": %.6f, \"triples\": %ld, \"iters\": %ld, \"rollouts\": %ld, \"constructions\": %d, "
              "\"roll_eps\": %.3f, \"roll_K\": %d, \"roll_batchp\": %.3f, \"prune_mode\": \"%s\", \"widening_mode\": \"%s\", \"cand_mode\": \"%s\", \"cand_reps_cap\": %d, "
              "\"iters_pd\": %d, \"Cbase\": %.3f, \"polish_frac\": %.3f, \"polish_mode\": \"shared_c8_polish_hybrid\", \"pool_reset_nodes\": %d, "
              "\"budget_sec\": %.1f, \"construction_elapsed_sec\": %.2f, \"elapsed_sec\": %.2f, \"best_pre_final_polish\": %d, \"set\": [",
            n,seed,arm_zf?"zf":"c8",bestm,(double)bestm/n,vt,total_iters,rollouts_done,construction,
            arm_zf?1.0:roll_eps,roll_K,roll_batchp,
            arm_zf?"full_depth_stabilizer":"stabilizer_depth_m_lt_40",
            arm_zf?"disabled_expand_untried_first":"progressive_6_plus_3sqrt_visits",
            arm_zf?"uniform_orbit_reps":"damage_ranked_sample96_keep48",
            arm_zf?zf_cand_reps:48,
            iters_pd,Cbase,polish_frac,pool_reset_nodes,
            budget,construction_elapsed,elapsed(),best_pre_final_polish);
    for(int i=0;i<bestm;i++) fprintf(f,"%s[%d,%d]",i?",":"",bestx[i],besty[i]);
    fprintf(f,"]}\n"); fclose(f);
    printf("n=%d seed=%ld arm=%s best=%d ratio=%.4f triples=%ld iters=%ld rollouts=%ld constructions=%d prepolish=%d\n",n,seed,arm_zf?"zf":"c8",bestm,(double)bestm/n,vt,total_iters,rollouts_done,construction,best_pre_final_polish);
    return 0;
}
