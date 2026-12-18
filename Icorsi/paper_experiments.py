"""Steps 9-11. Exhaustive policy checks and finite-plan scenario generation."""
import csv
import itertools
import json
import math
import platform
import time
from pathlib import Path
import numpy as np

TOL = 1e-6
GRIDS = {
    "Gamma": [0,1,2,3,4],
    "Budget": [0,2,4,5,6,8,10],
    "Charge": [0,.25,.5,2/3,math.sqrt(.5),.75,1],
    "Duration": [1,2,3],
    "Load": [.8,.9,1,1.1,1.2],
    "Placement": [0,.5,1,1.5,2],
}


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def outdir(d, step):
    path=Path(d["RESULTS_DIR"])/f"paper_step{step}_{time.time_ns()}"
    path.mkdir(parents=True)
    gp,_=d["need_gurobi"]()
    meta=dict(step=step, python=platform.python_version(), gurobi=gp.gurobi.version(),
              numpy=np.__version__, threads_per_LP=1, comparison_tolerance=TOL,
              grids=GRIDS if step==10 else None)
    (path/"run.json").write_text(json.dumps(meta,indent=2))
    print("Saving Step",step,"in",path.resolve(),flush=True)
    return path


def label(p):
    items=[f"W{j}" for j,v in p["x"].items() if v]
    if p["y"]: items.append("ICU")
    if p["z"]: items.append("OR")
    items.extend(f"B{j}" for j,v in p["b"].items() if v)
    return "+".join(items) or "None"


def scenarios(d,I):
    # Enumerate sparse binary paths without traversing the full hypercube.
    keys=sorted(I["lbar"])
    for n in range(min(len(keys),int(I["Gam"]))+1):
        for active in itertools.combinations(keys,n):
            g=dict.fromkeys(keys,0)
            g.update(dict.fromkeys(active,1))
            if d["in_omega"](I,g):
                yield g


class FlowLP:
    """Reuse the constraint matrix and basis. Only RHS and objective change."""
    def __init__(self,d,I,lp):
        self.d,self.I,self.lp=d,I,lp
        gp,self.G=d["need_gurobi"]()
        self.F=F=d["brute_prepare"](I)
        self.x=[lp.addVar() for k in F["names"]]
        def expr(row):
            idx=np.flatnonzero(row)
            return gp.LinExpr(row[idx].tolist(),[self.x[i] for i in idx])
        self.expr=expr
        self.rows=[]
        self.specs=[]
        for key,sense in (("eq","="),("ub","<")):
            self.specs.extend(F[key+"_spec"])
            for row in F["A"+key]:
                self.rows.append(lp.addLConstr(expr(row),sense,0))
        self.admin=expr(F["P"])
        self.primary=expr(F["cF"])
        self.placement=expr(F["cM"])
        self.pairs=0
        self.solves=0

    def solve(self,obj,sense):
        self.lp.setObjective(obj,sense)
        self.lp.optimize()
        self.solves+=1
        if self.lp.Status!=self.G.OPTIMAL:
            raise ArithmeticError(f"Follower LP status {self.lp.Status}")
        return self.lp.ObjVal

    def evaluate(self,p,g,charge=None):
        # charge=None computes only the uncharged pessimistic response.
        K,R=self.d["capacities"](self.I,p)
        lam=self.d["arrivals"](self.I,g)
        rhs=self.d["rhs_values"](self.specs,K,R,lam)
        self.lp.setAttr("RHS",self.rows,rhs.tolist())
        self.pairs+=1
        def tied(c, optimistic):
            obj=self.primary+c*self.placement
            val=self.solve(obj,1)
            lock=self.lp.addConstr(obj==val)
            low=self.solve(self.admin,1) if optimistic else None
            high=self.solve(self.admin,-1)
            self.d["close"](obj.getValue(),val)
            self.lp.remove(lock)
            return low,high
        if charge is None:
            return tied(0,False)[1]
        central=self.solve(self.admin,1)
        opt,base=tied(0,True)
        charged=tied(charge,False)[1] if charge else base
        if central>opt+TOL or opt>base+TOL or central>charged+TOL:
            raise ArithmeticError("Policy ordering failed")
        return central,opt,base,charged


def policies(d,I,charge):
    plans=d["all_plans"](I)
    paths=list(scenarios(d,I))
    if len(I["lbar"])<=10 and len(paths)!=len(d["all_scenarios"](I)):
        raise ArithmeticError("Scenario count mismatch")
    rows=[]
    with d["model"]("policy_sweep",1) as lp:
        flow=FlowLP(d,I,lp)
        for p in plans:
            values=np.max([flow.evaluate(p,g,charge) for g in paths],axis=0)+d["plan_cost"](I,p)
            rows.append(dict(plan=label(p),investment=d["plan_cost"](I,p),
                             **dict(zip(["central","optimistic","baseline","charged"],values))))
    return rows,len(paths)


def summarize(rows):
    def winners(key):
        v=min(r[key] for r in rows)
        return [r for r in rows if r[key]<=v+TOL]
    central=winners("central")
    out=dict(plans=len(rows),central_ties=len(central))
    for key in ("central","optimistic","baseline","charged"):
        best=winners(key)
        out[key]=min(r[key] for r in best)
        out[key+"_plans"]=" / ".join(r["plan"] for r in best)
    for key,name in (("baseline","PoM"),("charged","PoM_charge")):
        values=[r[key] for r in central]
        out["central_under_"+key]=values[0]
        out[name]=max(0,values[0]-out[key])
        out[name+"_min"]=max(0,min(values)-out[key])
        out[name+"_max"]=max(0,max(values)-out[key])
    return out


def sensitivity(d,step=10):
    path=outdir(d,step)
    results=[]
    details=[]
    base=d["simple_hospital"]()
    _,default,_=d["alignment"](base)
    d["print_instance"](base,"Exhaustive policy comparison | one thread per LP","four policies",default)
    grids=GRIDS if step==10 else {"Base":[1]}
    for factor,grid in grids.items():
        for v in grid:
            I=d["simple_hospital"]()
            charge=default
            if factor in ("Gamma","Budget","Duration"):
                I[{"Gamma":"Gam","Budget":"B","Duration":"L"}[factor]]=v
            elif factor=="Charge":
                charge=v
            elif factor=="Load":
                for k in ("lbar","lhat"):
                    I[k]={a:b*v for a,b in I[k].items()}
            elif factor=="Placement":
                I["r"]={a:b*v for a,b in I["r"].items()}
            print(f"{factor} = {v:g} | Gamma {I['Gam']} B {I['B']} L {I['L']} charge {charge:.8g}",flush=True)
            t=time.perf_counter()
            rows,n=policies(d,I,charge)
            r=summarize(rows)
            kappa,_,demand=d["alignment"](I)
            bound=(kappa-1)*r["central"]
            if r["PoM_max"]>bound+max(I["r"].values())*demand+TOL:
                raise ArithmeticError("Proposition 4")
            if 2/3<=charge<=.75 and r["PoM_charge_max"]>bound+TOL:
                raise ArithmeticError("Proposition 5")
            if I==base and abs(charge-default)<TOL:
                for k,x in dict(central=9.625,optimistic=9.625,baseline=56.25,charged=9.625,PoM=3.75).items():
                    d["close"](r[k],x)
            print("PoM",round(r["PoM"],6),"charged",round(r["PoM_charge"],6),flush=True)
            results.append(dict(factor=factor,value=v,charge=charge,paths=n,seconds=time.perf_counter()-t,**r))
            details.extend(dict(factor=factor,value=v,**row) for row in rows)
            save(path/"summary.csv",results)
            save(path/"plans.csv",details)
    return path


def scale_instance(d,n,T):
    """Extend the baseline with a five-bed ward for each extra elective type."""
    I=d["simple_hospital"]()
    I.update(T=T,Gam_t=[1]*T,name=f"synthetic-{n}types-{T}days")
    for s in range(2,n):
        j=s+1
        I["S"].append(s)
        I["SE"].append(s)
        I["W"].append(j)
        I["J"].append(j)
        for key,value in dict(K0=5,kappa=2,bbar=1,cx=3).items():
            I[key][j]=value
        for key,value in dict(home=j,ubar=0,dz=1,w=6,cW=2,rho=9,rhoW=3).items():
            I[key][s]=value
        I["R0"]+=2
    for s in I["S"]:
        for j in I["W"]:
            if (s,j) not in I["A"]:
                I["A"].append((s,j))
                I["nbar"][s,j]=3 if j==s+1 else 0
                I["delta"][s,j]=.5
                I["r"][s,j]=0 if j==s+1 else (2 if s==0 else 3)
    I["lbar"]={(s,t):3 if s==0 else 2 for s in I["S"] for t in range(1,T+1)}
    I["lhat"]=dict.fromkeys(I["lbar"],2)
    return I


def finite_ccg(d,I,plans,paths):
    """Evaluate the restricted master over finite plans and separate over finite paths."""
    history=[]
    cache={}
    D=[0]
    ub=math.inf
    started=time.perf_counter()
    with d["model"]("finite_plan",1) as lp:
        flow=FlowLP(d,I,lp)
        def cost(i,j):
            if (i,j) not in cache:
                cache[i,j]=d["plan_cost"](I,plans[i])+flow.evaluate(plans[i],paths[j])
            return cache[i,j]
        while True:
            lb,i=min((max(cost(i,j) for j in D),i) for i in range(len(plans)))
            total,j=max((cost(i,j),j) for j in range(len(paths)))
            if total<ub:
                ub=total
                best=i
            if lb>ub+TOL or history and lb<history[-1]["LB"]-TOL:
                raise ArithmeticError("Inconsistent bounds")
            history.append(dict(instance=I["name"],iteration=len(D),LB=lb,UB=ub,
                                gap=max(0,ub-lb),candidate=label(plans[i]),best=label(plans[best]),
                                adverse_path=str([k for k,v in paths[j].items() if v]),
                                pairs=len(cache),seconds=time.perf_counter()-started))
            print("Finite-plan CCG",len(D),"LB",lb,"UB",ub,"pairs",len(cache),flush=True)
            if ub-lb<=TOL:
                return history
            if j in D:
                raise ArithmeticError("Repeated scenario")
            D.append(j)


def scalability(d):
    path=outdir(d,11)
    rows=[]
    history=[]
    for n,T in [(2,t) for t in (2,3,4,5,7,10)]+[(3,5),(4,7),(5,10)]:
        I=scale_instance(d,n,T)
        d["print_instance"](I,"Finite-plan CCG | one thread | no time limit","pes")
        plans=d["all_plans"](I)
        paths=list(scenarios(d,I))
        if len(paths)!=1+n*T+math.comb(T,2)*n*n:
            raise ArithmeticError("Path count")
        # Master size implied by block(): two dual systems per flow.
        st=d["follower_structure"](I)
        v=len(st["vars"])
        m=len(st["cons"])
        u=sum(row[2]!="=" for row in st["cons"])
        h=finite_ccg(d,I,plans,paths)
        history.extend(h)
        save(path/"iterations.csv",history)
        final=h[-1]
        k=len(h)
        row=dict(instance=I["name"],types=n,wards=n,days=T,plans=len(plans),paths=len(paths),
                 all_pairs=len(plans)*len(paths),evaluated=final["pairs"],iterations=k,
                 LB=final["LB"],UB=final["UB"],gap=final["gap"],plan=final["best"],
                 finite_seconds=final["seconds"],enum_objective=None,enum_seconds=None,
                 implied_master_vars=2*n+3+k*(v+u+2*(m+v)+1),
                 implied_master_rows=2+k*(m+2*v+1),implied_master_sos=2*k*(v+u))
        if n==2:
            start=time.perf_counter()
            with d["model"]("full_sweep",1) as lp:
                flow=FlowLP(d,I,lp)
                opt=min(d["plan_cost"](I,p)+max(flow.evaluate(p,g) for g in paths) for p in plans)
            d["close"](opt,final["UB"])
            row.update(enum_objective=opt,enum_seconds=time.perf_counter()-start)
            if T==4:
                d["close"](opt,56.25)
        rows.append(row)
        save(path/"summary.csv",rows)
    return path


def figures(path,step):
    """Create vector figures from the exact CSV saved with this run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (path/"summary.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    blue,orange="#185576","#ae460e"
    if step==10:
        fig,axs=plt.subplots(2,3,figsize=(11,6),layout="constrained")
        titles=["Surge budget","Investment budget","Placement charge",
                "Minimum surge days","Arrival multiplier","Placement penalty multiplier"]
        for ax,key,title in zip(axs.flat,GRIDS,titles):
            group=[r for r in rows if r["factor"]==key]
            x=[float(r["value"]) for r in group]
            col="PoM_charge" if key=="Charge" else "PoM"
            ax.plot(x,[float(r[col]) for r in group],"o-",color=orange if key=="Charge" else blue)
            ax.set_xlabel(title)
            ax.set_ylabel("Charged PoM" if key=="Charge" else "PoM")
            ax.set_ylim(bottom=-.25)
            if key=="Charge":
                ax.axvspan(2/3,.75,color=orange,alpha=.12)
                ax.set_xticks([0,.25,.5,.75,1])
            else:
                ax.set_xticks(x)
        fig.suptitle("Price of misalignment in planning units",fontsize=15)
        name="sensitivity"
    else:
        fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        group=[r for r in rows if r["types"]=="2"]
        for key,color,title in [("finite_seconds",blue,"Finite-plan CCG"),("enum_seconds",orange,"Full enumeration")]:
            axs[0].plot([int(r["days"]) for r in group],[float(r[key]) for r in group],
                        "o-",color=color,label=title)
        axs[0].legend(frameon=False)
        axs[0].set(xlabel="Horizon (days)",ylabel="Wall time (seconds, log scale)",
                   yscale="log",title="Two types and two wards")
        axs[1].bar([r["types"]+"x"+r["days"] for r in rows],
                   [100*int(r["evaluated"])/int(r["all_pairs"]) for r in rows],color=blue)
        axs[1].set(xlabel="Types x days",ylabel="Share of all pairs (%)",title="Plan and path pairs evaluated by CCG")
        axs[1].tick_params(axis="x",labelrotation=45)
        name="scalability"
    for ax in axs.flat:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(path/(name+".pdf"))
    fig.savefig(path/(name+".png"),dpi=180)
    plt.close(fig)


def sos_controls(d, path):
    """Run the original untimed SOS1 algorithm on the two shortest horizons."""
    with (path/"summary.csv").open() as f:
        expected={r["instance"]:float(r["UB"]) for r in csv.DictReader(f)}
    rows=[]
    for T in (2,3):
        I=scale_instance(d,2,T)
        r=d["run_ccg"](I,threads=d["THREADS"],limit=None,delta=d["TOL"])
        d["record"](path/"sos",f"sos_{T}days",dict(r,case=I["name"],policy="baseline",engine="kkt"))
        if r["status"]=="within_tolerance":
            d["close"](r["UB"],expected[I["name"]])
        rows.append(dict(instance=I["name"],threads=d["THREADS"],**{k:r[k] for k in
                         ("iterations","status","LB","UB","gap_absolute","seconds")}))
        save(path/"sos_controls.csv",rows)

