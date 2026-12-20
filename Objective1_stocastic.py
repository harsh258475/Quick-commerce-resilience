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
import os
import warnings


# Set CPU thread limits before importing numerical libraries.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = str(os.cpu_count() or 1)

import numpy as np
import gurobipy as gp
from gurobipy import GRB


def get_acceleration_info():
    """Report CPU availability and the CUDA device available to scenario generation."""
    info = {"cpu_count": os.cpu_count() or 1, "gpu_name": None, "gpu_error": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except (ImportError, OSError, RuntimeError) as exc:
        info["gpu_error"] = f"{type(exc).__name__}: {exc}"
    return info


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


def _cpu_scenarios(p, p_star):
    nI = len(p)
    up = np.array(list(itertools.product([1, 0], repeat=nI)), dtype=int)
    R = np.prod(np.where(up == 1, 1 - p, p), axis=1)
    P = (1 - p_star) * R
    empty = up.sum(1) == 0
    P[empty] = p_star + (1 - p_star) * np.prod(p)
    assert abs(P.sum() - 1) < 1e-9
    return up, P


def scenarios(p, p_star, prefer_gpu=True):
    """Return scenario states and probabilities, using CUDA when available."""
    nI = len(p)
    if prefer_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                device = torch.device("cuda")
                scenario_ids = torch.arange(1 << nI, device=device, dtype=torch.int64)
                store_ids = torch.arange(nI, device=device, dtype=torch.int64)
                up_t = ((scenario_ids[:, None] >> store_ids[None, :]) & 1).to(torch.int64)
                p_t = torch.as_tensor(p, dtype=torch.float64, device=device)
                R = torch.prod(torch.where(up_t == 1, 1.0 - p_t, p_t), dim=1)
                P_t = (1.0 - p_star) * R
                empty = up_t.sum(dim=1) == 0
                P_t = torch.where(
                    empty,
                    torch.as_tensor(p_star + (1.0 - p_star) * torch.prod(p_t).item(),
                                    dtype=torch.float64, device=device),
                    P_t,
                )
                up = up_t.cpu().numpy().astype(int)
                P = P_t.cpu().numpy()
                assert abs(P.sum() - 1) < 1e-9
                return up, P
        except (ImportError, OSError, RuntimeError) as exc:
            warnings.warn(
                f"GPU scenario generation failed; using CPU instead: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return _cpu_scenarios(p, p_star)


def build_and_solve(dat, risk_averse=False, alpha=0.95, time_limit=36000,
                    mip_gap=1e-4, verbose=True):
    I, J = range(dat['nI']), range(dat['nJ'])
    d, a, c, b, f, g, h, e, rho = (dat[k] for k in
                                   ['d', 'a', 'c', 'b', 'f', 'g', 'h', 'e', 'rho'])
    D, beta = dat['D'], dat['beta']
    up, P = scenarios(dat['p'], dat['p_star'],True)
    K = range(len(P))
    adj = 1.0 / (1.0 - rho)  # 1/(1-rho_ij)

    m = gp.Model("dark_store_resilience")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    # 0 lets Gurobi use all available logical processors.
    m.Params.Threads = 0
    # Gurobi solves the MILP on CPU; this selects the barrier method for LP relaxations.
    m.Params.Method = 2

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
               VaR=var_emp, CVaR=cvar_emp, obj=m.ObjVal, gap=m.MIPGap,
               solve_time_sec=float(m.Runtime))
    return res


def _print_table(title, headers, rows):
    """Print a compact, aligned text table."""
    widths = [
        max(len(str(row[column])) for row in [headers] + rows)
        for column in range(len(headers))
    ]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    print(f"\n{title}")
    print(border)
    for row_index, row in enumerate([headers] + rows):
        print("| " + " | ".join(
            str(value).ljust(widths[column])
            for column, value in enumerate(row)
        ) + " |")
        if row_index == 0:
            print(border)
    print(border)


if __name__ == "__main__":
    acceleration = get_acceleration_info()
    if acceleration["gpu_name"]:
        print(f"Hardware: {acceleration['cpu_count']} logical CPU threads; "
              f"GPU: {acceleration['gpu_name']} (scenario generation); "
              "Gurobi MILP: CPU")
    else:
        gpu_detail = acceleration["gpu_error"] or "CUDA is not available"
        print(f"Hardware: {acceleration['cpu_count']} logical CPU threads; "
              f"GPU: unavailable ({gpu_detail}); scenario generation and "
              "Gurobi MILP will use CPU")
    # Start small to debug: nI=6, nJ=10 -> 64 scenarios, then scale to nI=10, nJ=50.
    cases = [
        ("low risk", 0.001, (0.0, 0.06)),
        ("high risk", 0.01, (0.06, 0.15)),
    ]
    results = []
    for label, ps, pr in cases:
        dat = make_data(nI=10   , nJ=15, p_star=ps, p_range=pr, h_scale=0.01)
        rn = build_and_solve(dat, risk_averse=False, verbose=True)
        risk_averse_results = []
        for al in (0.5, 0.75, 0.9, 0.95, 0.99):
            ra = build_and_solve(dat, risk_averse=True, alpha=al, verbose=False)
            risk_averse_results.append((al, ra))
        results.append((label, ps, pr, rn, risk_averse_results))

    risk_neutral_rows = [
        ("Mean cost", *(f"{case[3]['mean_cost']:,.2f}" for case in results)),
        ("No. of dark stores selected (protected)", *(
            f"{case[3]['selected']} ({case[3]['protected']})" for case in results
        )),
        ("RMI", *(f"{case[3]['RMI_total']:,.0f}" for case in results)),
        ("Solver time (s)", *(f"{case[3]['solve_time_sec']:.2f}" for case in results)),
    ]
    risk_neutral_headers = ["Metric"] + [
        f"p* = {ps:g}; p_i = [{pr[0]:g}, {pr[1]:g}]"
        for _, ps, pr, _, _ in results
    ]
    _print_table("Risk-neutral solutions", risk_neutral_headers, risk_neutral_rows)

    risk_averse_metrics = (
        ("CVaR", "CVaR"),
        ("VaR", "VaR"),
        ("Mean cost", "mean_cost"),
        ("No. of dark stores selected (protected)", "stores"),
        ("RMI", "RMI_total"),
        ("Solver time (s)", "solve_time_sec"),
    )
    for _, ps, pr, _, risk_averse_results in results:
        rows = []
        for metric, result_key in risk_averse_metrics:
            if result_key == "stores":
                values = [
                    f"{ra['selected']} ({ra['protected']})"
                    for _, ra in risk_averse_results
                ]
            elif result_key in ("RMI_total", "solve_time_sec"):
                values = [
                    f"{ra[result_key]:,.0f}" if result_key == "RMI_total"
                    else f"{ra[result_key]:.2f}"
                    for _, ra in risk_averse_results
                ]
            else:
                values = [f"{ra[result_key]:,.2f}" for _, ra in risk_averse_results]
            rows.append((metric, *values))

        headers = ["Confidence level (alpha)"] + [
            f"{alpha:g}" for alpha, _ in risk_averse_results
        ]
        _print_table(
            f"Risk-averse solutions: p* = {ps:g}, p_i = [{pr[0]:g}, {pr[1]:g}]",
            headers,
            rows,
        )