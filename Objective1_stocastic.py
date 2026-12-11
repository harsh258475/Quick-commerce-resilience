"""
Replication of Raj, Das & Sawik (2026), "Mitigating disruption impact in Q-commerce
through optimization of dark store resilient portfolio", TR-E 205, 104518.

Risk-neutral (Eq. 1-19) and risk-averse CVaR (Eq. 22-24) MILPs, using gurobipy.

Deviations / assumptions (paper is ambiguous or inconsistent):
  * Eq.(23): per-scenario cost for scenario k (the sum over k printed in the paper is a typo).
  * Eq.(10): c_j -> c_i.
  * rho_ij ~ U[0.0005, 0.05].
  * beta (minimum order) not given -> parameter.
  * Table 4 demand/capacity is infeasible (sum a*d >> sum c) -> `util` rescales demand so
    that total space need = util * total capacity.
  * h_ij ~ U[500,100000] is kept as in the paper, but cannot give cost/unit ~531.
    Use h_scale to shrink it if you want comparable magnitudes.
"""
import itertools
import numpy as np
import gurobipy as gp
from gurobipy import GRB


def make_data(nI=10, nJ=50, seed=0, p_star=0.001, p_range=(0.0, 0.06),
              util=0.55, h_scale=1.0, beta_frac=0.01):
    rng = np.random.default_rng(seed)
    d = rng.uniform(300, 3000, nJ)
    a = rng.uniform(3, 9, (nI, nJ))
    c = rng.uniform(15000, 50000, nI)
    b = rng.uniform(500, 2000, nJ)
    f = rng.uniform(75000, 250000, nI)
    g = rng.uniform(50000, 150000, nI)
    h = rng.uniform(500, 100000, (nI, nJ)) * h_scale
    e = 0.3 * h
    rho = rng.uniform(0.0005, 0.05, (nI, nJ))
    p = rng.uniform(*p_range, nI)
    # rescale demand so the problem is feasible (see header)
    need = (a.mean(0) * d / (1 - rho.mean(0))).sum()
    d = d * util * c.sum() / need
    beta = beta_frac * d.sum() / nI
    return dict(nI=nI, nJ=nJ, d=d, a=a, c=c, b=b, f=f, g=g, h=h, e=e, rho=rho,
                p=p, p_star=p_star, beta=beta, D=d.sum())


def scenarios(p, p_star):
    """Return (up, P): up[k,i]=1 if store i not internally disrupted (i in I_k); P[k]."""
    nI = len(p)
    up = np.array(list(itertools.product([1, 0], repeat=nI)), dtype=int)
    R = np.prod(np.where(up == 1, 1 - p, p), axis=1)
    P = (1 - p_star) * R
    empty = up.sum(1) == 0
    P[empty] = p_star + (1 - p_star) * np.prod(p)
    assert abs(P.sum() - 1) < 1e-9
    return up, P


def build_and_solve(dat, risk_averse=False, alpha=0.95, time_limit=36000,
                    mip_gap=1e-4, verbose=True):
    I, J = range(dat['nI']), range(dat['nJ'])
    d, a, c, b, f, g, h, e, rho = (dat[k] for k in
                                   ['d', 'a', 'c', 'b', 'f', 'g', 'h', 'e', 'rho'])
    D, beta = dat['D'], dat['beta']
    up, P = scenarios(dat['p'], dat['p_star'])
    K = range(len(P))
    adj = 1.0 / (1.0 - rho)  # 1/(1-rho_ij)

    m = gp.Model("dark_store_resilience")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap

    q = m.addVars(I, vtype=GRB.BINARY, name="q")
    r = m.addVars(I, vtype=GRB.BINARY, name="r")
    u = m.addVars(I, J, lb=0, ub=1, name="u")
    v = m.addVars(I, J, lb=0, ub=1, name="v")
    x = m.addVars(I, J, lb=0, ub=1, name="x")
    y = m.addVars(I, J, K, lb=0, ub=1, name="y")
    z = m.addVars(J, K, lb=0, name="z")

    # (2)-(5) selection / protection
    for i in I:
        m.addConstr(gp.quicksum(x[i, j] for j in J) <= q[i])
        m.addConstr(q[i] <= r[i])
        for j in J:
            m.addConstr(u[i, j] <= r[i])
            m.addConstr(u[i, j] <= 1 - q[i])
            m.addConstr(v[i, j] <= q[i])
    # (6) full allocation
    for j in J:
        m.addConstr(gp.quicksum(u[i, j] + v[i, j] for i in I) == 1)
    for i in I:
        # (7),(8) capacity
        m.addConstr(gp.quicksum(a[i, j] * d[j] * adj[i, j] * u[i, j] for j in J)
                    <= c[i] * (r[i] - q[i]))
        m.addConstr(gp.quicksum(a[i, j] * d[j] * adj[i, j] * v[i, j] for j in J)
                    <= c[i] * q[i])
        # (9) min order, unprotected
        m.addConstr(gp.quicksum(d[j] * adj[i, j] * u[i, j] for j in J)
                    >= beta * (r[i] - q[i]))
    # (10),(11),(12)
    for k in K:
        down = [i for i in I if up[k, i] == 0]
        for i in I:
            m.addConstr(gp.quicksum(d[j] * adj[i, j] * v[i, j]
                                    + c[i] * y[i, j, k] / a[i, j] for j in J)
                        >= beta * q[i])
            for j in J:
                m.addConstr(y[i, j, k] <= x[i, j])
        for j in J:
            lost = gp.quicksum(d[j] * adj[i, j] * u[i, j] for i in down)
            m.addConstr(z[j, k] == lost - gp.quicksum(c[i] * y[i, j, k] / a[i, j]
                                                      for i in I))

    # cost terms
    base = (gp.quicksum(e[i, j] * c[i] * x[i, j] / a[i, j] for i in I for j in J) / D
            + gp.quicksum(f[i] * q[i] for i in I) / D
            + gp.quicksum(g[i] * r[i] for i in I) / D
            + gp.quicksum(h[i, j] * d[j] * (u[i, j] + v[i, j]) * adj[i, j]
                          for i in I for j in J) / D)

    def scen_cost(k):
        down = [i for i in I if up[k, i] == 0]
        sc = (gp.quicksum(b[j] * z[j, k] for j in J)
              + gp.quicksum(h[i, j] * c[i] * y[i, j, k] / a[i, j] for i in I for j in J)
              - gp.quicksum(h[i, j] * d[j] * u[i, j] * adj[i, j] for i in down for j in J))
        return base + sc / D

    if not risk_averse:
        EC = base + gp.quicksum(P[k] * (scen_cost(k) - base) for k in K)
        m.setObjective(EC, GRB.MINIMIZE)
    else:
        VaR = m.addVar(lb=-GRB.INFINITY, name="VaR")
        T = m.addVars(K, lb=0, name="T")
        for k in K:
            m.addConstr(T[k] >= scen_cost(k) - VaR)
        m.setObjective(VaR + (1 / (1 - alpha)) * gp.quicksum(P[k] * T[k] for k in K),
                       GRB.MINIMIZE)
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError(f"No solution, status {m.Status} (try larger util margin / smaller beta)")

    qv = np.array([q[i].X for i in I]).round().astype(int)
    rv = np.array([r[i].X for i in I]).round().astype(int)
    w = np.array([sum(u[i, j].X + v[i, j].X for j in J) / dat['nJ'] for i in I])
    rmi = np.array([sum(c[i] * x[i, j].X / a[i, j] for j in J) for i in I])
    costs = np.array([scen_cost(k).getValue() for k in K])
    mean_cost = float((P * costs).sum())
    order = np.argsort(costs)
    cum = np.cumsum(P[order])
    var_emp = float(costs[order][np.searchsorted(cum, alpha)])
    tail = costs[order][cum >= alpha]
    cvar_emp = float(np.average(tail, weights=P[order][cum >= alpha]))
    res = dict(selected=int(rv.sum()), protected=int(qv.sum()), q=qv, r=rv, w=w,
               RMI_total=float(rmi.sum()), RMI_by_store=rmi, mean_cost=mean_cost,
               VaR=var_emp, CVaR=cvar_emp, obj=m.ObjVal, gap=m.MIPGap)
    return res


if __name__ == "__main__":
    # start small to debug: nI=6, nJ=10 -> 64 scenarios, then scale to nI=10, nJ=50
    for label, ps, pr in [("low risk", 0.001, (0, 0.06)), ("high risk", 0.01, (0.06, 0.15))]:
        dat = make_data(nI=6, nJ=30, p_star=ps, p_range=pr, h_scale=0.01)
        rn = build_and_solve(dat, risk_averse=False, verbose=True)
        print(f"[{label}] RN: sel/prot={rn['selected']}/{rn['protected']} "
              f"EC={rn['mean_cost']:.2f} RMI={rn['RMI_total']:.0f}")
        for al in (0.5, 0.75, 0.9, 0.95, 0.99):
            ra = build_and_solve(dat, risk_averse=True, alpha=al, verbose=True)
            print(f"   RA a={al}: sel/prot={ra['selected']}/{ra['protected']} "
                  f"CVaR={ra['CVaR']:.2f} VaR={ra['VaR']:.2f} mean={ra['mean_cost']:.2f} "
                  f"RMI={ra['RMI_total']:.0f}")