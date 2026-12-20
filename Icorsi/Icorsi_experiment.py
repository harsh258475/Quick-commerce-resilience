"""Hospital planning experiments (Python 3.10 or newer).
1. Edit SETTINGS below.
2. At the bottom, remove # from the steps you want. Add # to skip a step.
3. Press Run or type python "IcorsiPython file.py"
Install once with python -m pip install numpy gurobipy matplotlib
All optimization uses Gurobi. NumPy handles numeric arrays.
"""

# ===================== SETTINGS YOU CAN CHANGE =====================
TIER = "rml"          # rml, safdarjung, aiims, tiny, small or medium
SEEDS = 1             # Number of instances per experiment, starting at seed 0
VERIFY_SEEDS = 1      # Number of random tiny checks in Step 1
ENGINE = "kkt"       # "auto" enumerates tiny, uses KKT otherwise
                      # "kkt" uses Gurobi CCG even on tiny
                      # "enum" enumerates tiny or small (small can be slow)
THREADS = 0             # Gurobi chooses the maximum useful CPU threads; set to 10 for the prior configuration.
TIME_LIMIT = 7200     # Seconds per optimization
TOL = 0.00001         # Absolute CCG gap in planning units
RESULTS_DIR = "results"
BIG_TIERS = ["rml", "safdarjung", "aiims"]  # Step 6 only. Remove a size to skip it.

# Synthetic hospital inputs
PEN_RATIO = 2.0
R_OFF = 3.0
L = 2                 # Minimum surge duration, truncated at horizon
GAMMA = None          # None uses a size-based surge budget
LOAD = 1.00           # Hospital tiers: 1.00 reproduces the published daily admission rate
COST_SCALE = 1.0
OR_HOURS = 8.0        # Hours per theatre per period for hospital tiers
READY = 0.0           # Initial fraction of ICU patients ready for transfer
DRAWS = 10            # Step 7 stress samples. Set to 0 to skip sampling.
SENSITIVITY = {       # Step 5 varies one setting at a time
    "Lsurge": [1, 3], "Gam": [1, 4], "pen_ratio": [1.0, 4.0],
    "r_off": [0.0, 6.0], "load": [0.7, 1.25], "cost_scale": [0.25, 1.5],
    "discharge": [0.8],
}

# Published aggregate inputs. One period is one calendar day.
# Total beds INCLUDE ICU. Admissions are a proxy for served demand.
# These mixed-period scenarios are for research, not operational staffing.
SOURCES = {
    "activity": "https://www.mohfw-dohfw.gov.in/static/uploads/2025/09/45b06af4508a53a059c74efc930d955e.pdf",
    "beds": "https://sansad.in/getFile/debatestextmk/18/IV/07.02.2025.pdf?source=loksabhadocs#page=301",
    "icu_ot": "https://sansad.in/getFile/annex/271/AU2662_6AITah.pdf?source=pqars#page=3",
    "aiims_activity": "https://ncr-105-122.primenet.in/images/pdf/annual_reports/Annual%20Report-2024-25_english.pdf#page=11",
    "aiims_capacity": "https://sansad.in/getFile/rsnew/Committee_site/Committee_File/ReportFile/14/212/171_2026_3_18.pdf?source=rajyasabha#page=18",
}
# MoHFW Annual Report 2024-25 sections 3.2.4 and 3.2.5.
# Total beds: Lok Sabha Q741 (Feb 2025). ICU/OT: Rajya Sabha Q2662 (Aug 2026).
# AIIMS at a Glance 2024-25 includes centres outside Delhi, including Jhajjar.
# Committee report 171 sections 3.3.1-3.3.6: functional counts, 112-26 major OTs.
PROFILES = {
    "rml": dict(beds=1538, icu=139, ot=21, admissions=82926, days=349, major=13462,
                period="2024-01-01 to 2024-12-14", capacity="LS 741 + RS 2662"),
    "safdarjung": dict(beds=2995, icu=305, ot=57, admissions=133997, days=274, major=35705,
                period="2024-01-01 to 2024-09-30", capacity="LS 741 + RS 2662"),
    "aiims": dict(beds=3335, icu=352, ot=86, admissions=361236, days=365, major=None,
                period="FY 2024-25, institute-wide", capacity="Report 171, functional, March 2026"),
}
# Explicit assumptions. No published unit-level rates or actual prices are inferred.
WARD_FILL = 0.85
ICU_FILL = 0.90
ICU_TREATMENT_DAYS = 4.0
MAJOR_HOURS = 2.5       # Effective hours per major procedure
SURGE_EXTRA = 0.30      # Extra arrivals per affected patient type and day
WARD_ADD_SHARE = 0.05   # Temporary additions as a share of each aggregate ward
# ICU beds per unit, max ICU units, max additional theatre equivalents.
# RML follows the manuscript ceiling. Others are illustrative policy scenarios.
EXPANSION = {"rml": (11,9,18), "safdarjung": (10,3,6), "aiims": (9,9,26)}

# ===================== MODEL AND SOLVER =====================
import csv, itertools, math, time, json, platform
from pathlib import Path
from time import monotonic as clock
import numpy as np
import os

PROGRESS_SECONDS = 5
PROGRESS_LOG = Path(RESULTS_DIR) / f"progress_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"


def progress(*parts):
    line = time.strftime("[%H:%M:%S] ") + " ".join(map(str, parts))
    print(line, flush=True)
    PROGRESS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with PROGRESS_LOG.open("a", encoding="utf8") as log:
        print(line, file=log)


def print_instance(I, solver, mode, charge=0, fixed=None):
    """Report the actual model inputs, including any scenario or test overrides."""
    W, S = I["W"], I["S"]
    K, R = capacities(I, fixed) if fixed is not None else (I["K0"], I["R0"])
    def series(values):
        vals = list(values)
        if len(set(vals)) == 1:
            return f"{vals[0]:.6g} (constant)"
        return " ".join(f"{v:.6g}" for v in vals)

    lines = ["="*78, f"INSTANCE {I['name']} | {I['T']} periods | {len(S)} types | {len(W)} wards",
             f"{solver} | policy {mode} | placement charge {charge:.8g}"]
    add = lines.append
    if fixed is not None:
        add(f"Fixed plan {fixed} | investment {plan_cost(I, fixed):.6g}")
    add(f"Base beds {sum(I['K0'].values()):g} (including ICU) | ward beds {sum(I['K0'][j] for j in W):g}"
        f" | ICU {I['K0'][0]:g} | OR hours/period {I['R0']:g}")
    if "report_inputs" in I:
        h = I["report_inputs"]
        add(f"Stylised profile | {h['ot']} theatres | {h['nominal_per_day']:.4f} nominal arrivals/day")
    add("Unit    Base beds   Initial occupancy   Expansion/unit   Unit cost   Conversion cap")
    for j in I["J"]:
        occ = sum(v for (_,unit),v in I["nbar"].items() if unit == j)
        inc, price, cap = (I["kappa"][j], I["cx"][j], I["bbar"][j]) if j else (I["etaI"], I["cy"], "-")
        add(f"{j or 'ICU'!s:<6} {I['K0'][j]:10.5g} {occ:19.6g} {inc:16g} {price:11.6g} {str(cap):>16}")
    add(f"Budget {I['B']:.8g} | ward expansions 0/1 each | ICU units 0..{I['ybar']}"
        f" | OR units 0..{I['zbar']} (+{I['etaR']:g} hours each, cost {I['cz']:.6g})")
    add(f"Conversion to ICU up to {I['bbar_tot']} beds total | cost/bed {I['cb']:.6g}")
    if fixed is not None:
        add(f"Effective beds by unit {K} (0 = ICU) | OR hours/period {R:g}")
    add(f"Surge duration L={I['L']} | Gamma={I['Gam']} | period caps {I['Gam_t']}")
    add(f"ICU eligible {I['S0']} | waiting eligible {I['SE']} | initial queue {I['ubar']} | initial boarding {I['beta0']}")
    add("Demand by period | constant values apply to every period")
    for s in S:
        base, extra = (series(I[k][s,t] for t in range(1,I['T']+1)) for k in ('lbar','lhat'))
        add(f"Type {s} | base {base} | surge increment {extra} | OR hours/admission {I['dz'][s]:.6g}")
    add(f"Boarding weights follower/leader {I['cB']:.6g}/{I['rhoB']:.6g} | ICU step-down {I['delta0']}")
    add(f"Ward order {W} | rejection and waiting weights shown as follower/leader")
    for s in S:
        discharge = series(I["delta"][s,j] for j in W)
        penalty = " ".join(f"{I['r'][s,j]:.5g}" for j in W)
        add(f"Type {s} | home {I['home'][s]} | reject {I['w'][s]:.5g}/{I['rho'][s]:.5g}"
            f" | wait {I['cW'].get(s,0):.5g}/{I['rhoW'].get(s,0):.5g}"
            f" | discharge {discharge} | placement {penalty}")
    progress("\n".join(lines + ["="*78]))


def live_solve(m):
    """Enable the native node table for the main optimization models only."""
    path = PROGRESS_LOG.with_name(PROGRESS_LOG.name.replace("progress_", "gurobi_"))
    progress(m.ModelName, "| Gurobi log", path.resolve())
    m.Params.LogToConsole = 1
    m.Params.DisplayInterval = 1
    m.Params.LogFile = str(path)
    m.Params.OutputFlag = 1
    m.optimize()


ATOL = 1e-5
CHECK = 2e-6


def need_gurobi():
    import gurobipy as gp

    return gp, gp.GRB


TIERS = {
    #          types wards T  ward beds  icu beds
    "tiny": dict(ns=3, nw=2, T=3, kw=10, ki=5, yb=1, zb=1, bb=1),
    "small": dict(ns=3, nw=3, T=5, kw=30, ki=10, yb=2, zb=2, bb=3),
    "medium": dict(ns=4, nw=4, T=7, kw=90, ki=30, yb=3, zb=3, bb=8),
}


for hospital, profile in PROFILES.items():
    # Five stylised categories and ward groups, not actual clinical departments.
    TIERS[hospital] = dict(ns=5, nw=5, T=10, kw=280, ki=profile["icu"], yb=1, zb=1, bb=20)


def apply_profile(I, tier, load, discharge, ready, conversion, hours, cost_scale):
    h = PROFILES[tier]
    if not (0 < WARD_FILL < 1 and 0 < ICU_FILL < 1 and ICU_TREATMENT_DAYS >= 1
            and MAJOR_HOURS > 0 and SURGE_EXTRA >= 0 and WARD_ADD_SHARE >= 0):
        raise ValueError("Invalid scenario assumptions")
    S,W,T = I["S"],I["W"],I["T"]
    daily = h["admissions"]/h["days"]
    ward_beds = h["beds"]-h["icu"]
    K = {j:ward_beds//len(W)+int(j<=ward_beds%len(W)) for j in W}
    K[0]=h["icu"]
    # Preserve the seed's synthetic case mix. Use the same mix across hospitals.
    weights = np.random.default_rng(int(I["name"].split("-s")[-1])).dirichlet(np.full(len(S),8.))
    n = {(s,j):WARD_FILL*K[j]*weights[s] for s in S for j in W}
    for s in I["S0"]:
        n[s,0]=ICU_FILL*K[0]/len(I["S0"])
    # In steady flow every admitted patient ultimately exits via a ward.
    # This is an effective turnover rate, not observed length of stay.
    turnover=daily/(WARD_FILL*ward_beds)
    if not 0<turnover*discharge<=1: raise ValueError("Incompatible daily discharge rate")
    base={(s,t):daily*load*weights[s] for s in S for t in range(1,T+1)}
    # AIIMS aggregates procedures and operations. Only a scenario proxy for major use.
    major_ratio=(h["major"]/h["admissions"] if h["major"] is not None else
                 sum(v["major"] for v in PROFILES.values() if v["major"] is not None) /
                 sum(v["admissions"] for v in PROFILES.values() if v["major"] is not None))
    rel=np.array([2.0 if s in I["SE"] else 1.0 for s in S])
    dz={s:MAJOR_HOURS*major_ratio*rel[s]/(rel@weights) for s in S}
    eta,ymax,zmax=EXPANSION[tier]
    bmax=math.floor(conversion*K[0])
    # Dimensionless planning-unit costs. Keep them fixed during load experiments.
    rho=float(np.mean(list(I["rho"].values())))
    unit=0.7*rho*T*turnover*cost_scale
    add={j:round(WARD_ADD_SHARE*K[j]) for j in W}
    cx={j:add[j]*unit for j in W}
    cb,cy,cz=.3*unit,eta*unit*2.5,hours*T/(MAJOR_HOURS*major_ratio)*rho*.7*cost_scale
    I.update(K0=K,nbar=n,beta0={s:ready*n[s,0] for s in I["S0"]},
        ubar={s:0. for s in I["SE"]},lbar=base,lhat={k:SURGE_EXTRA*v for k,v in base.items()},
        delta={(s,j):turnover*discharge for s in S for j in W},
        delta0={s:1/ICU_TREATMENT_DAYS for s in I["S0"]},dz=dz,
        kappa=add,etaI=eta,ybar=ymax,zbar=zmax,R0=h["ot"]*hours,etaR=hours,
        bbar={j:math.floor(.5*(1-WARD_FILL)*K[j]+1e-10) for j in W},bbar_tot=bmax,
        cx=cx,cb=cb,cy=cy,cz=cz,B=.5*(sum(cx.values())+cb*bmax+cy*ymax+cz*zmax))
    I["report_inputs"]=dict(**h, daily_admissions=daily, nominal_per_day=sum(base.values())/T,
        discharge_fraction=turnover*discharge, theatre_hours=I["R0"],
        expected_major_hours_daily=major_ratio*daily*load*MAJOR_HOURS,
        major_ratio_basis="pooled RML and SJH assumption" if h["major"] is None else "reported major/admission",
        start_ward_fill=WARD_FILL,start_icu_fill=ICU_FILL,flex_limit=bmax)
    return I


def simple_hospital():
    """Step 8. Fixed four-day example. Unit 0 is ICU, units 1 and 2 are wards."""
    S, W = [0, 1], [1, 2]
    # Type 0 is acute and ICU eligible. Type 1 is elective and may wait.
    daily = [(3, 2), (3, 2), (3, 2), (3, 2)]
    arrivals = {(s, t): counts[s] for t, counts in enumerate(daily, 1) for s in S}
    return dict(
        name=f"simple-hospital-{len(daily)}day", T=len(daily), S=S, SE=[1], S0=[0], W=W, J=[0, 1, 2],
        A=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)], home={0: 1, 1: 2},
        K0={0: 2, 1: 5, 2: 5}, R0=6,
        nbar={(0, 0): 1, (0, 1): 3, (0, 2): 0, (1, 1): 0, (1, 2): 3},
        beta0={0: 0}, ubar={1: 0}, delta0={0: 0.5},
        delta={(s, j): 0.5 for s in S for j in W}, dz={0: 1, 1: 1},
        lbar=arrivals, lhat=dict.fromkeys(arrivals, 2), L=1, Gam=2, Gam_t=[1]*len(daily),
        kappa={1: 2, 2: 2}, etaI=1, etaR=2, ybar=1, zbar=1,
        bbar={1: 1, 2: 1}, bbar_tot=1, B=5,
        cx={1: 3, 2: 3}, cy=4, cz=2, cb=1,
        w={0: 10, 1: 6}, cW={1: 2}, cB=3,
        rho={0: 15, 1: 9}, rhoW={1: 3}, rhoB=4,
        r={(0, 0): 0, (0, 1): 0, (0, 2): 2, (1, 1): 3, (1, 2): 0},
    )


def make_instance(
    seed,
    tier,
    pen_ratio,
    r_off,
    Lsurge,
    Gam_t=None,
    Gam=None,
    hat_frac=0.5,
    load=None,
    cost_scale=1.0,
    hours=8.0,
    ready=0.0,
    discharge=1.0,
    conversion=0.1,
):
    if load is None:
        load = 1.0 if tier in PROFILES else 0.9
    if not (
        0 <= ready <= 1
        and 0 < discharge <= 1
        and hours > 0
        and pen_ratio >= 1
        and min(cost_scale, conversion, load, r_off, hat_frac) >= 0
        and Lsurge >= 1
        and int(Lsurge) == Lsurge
    ):
        raise ValueError("Invalid generator parameters")
    cfg = TIERS[tier]
    rng = np.random.default_rng(seed)
    ns, nw, T = cfg["ns"], cfg["nw"], cfg["T"]
    S = list(range(ns))
    W = list(range(1, nw + 1))
    S0 = [s for s in S if s % 3 == 0]  # types that may use the ICU
    SE = [s for s in S if s % 3 == 2]  # types that can wait (waiting list)
    A = []
    for s in S:
        if s in S0:
            A.append((s, 0))
        for j in W:
            A.append((s, j))
    home = {s: 1 + (s % nw) for s in S}
    r = {}
    for s, j in A:
        if j == 0:
            r[(s, j)] = 0.0
        elif j == home[s]:
            r[(s, j)] = 0.0
        else:
            r[(s, j)] = r_off * rng.uniform(0.5, 1.5) * (0.6 if s in S0 else 1.0)
    K0 = {j: cfg["kw"] * rng.uniform(0.9, 1.1) for j in W}
    K0[0] = float(cfg["ki"])
    delta = {(s, j): rng.uniform(0.15, 0.35) for s in S for j in W}
    delta0 = {s: rng.uniform(0.2, 0.4) for s in S0}
    bbar = {}
    nbar = {}
    for j in W:
        occ = 0.70 * K0[j]
        shares = rng.dirichlet(np.ones(ns))
        for s in S:
            nbar[(s, j)] = occ * shares[s]
        bbar[j] = int(max(0, math.floor(0.5 * (K0[j] - occ))))
        bbar[j] = min(bbar[j], cfg["bb"])
    for s in S0:
        nbar[(s, 0)] = 0.6 * K0[0] / len(S0)
    ubar = {s: rng.uniform(0, 0.05) * K0[W[0]] for s in SE}
    dbar = float(np.mean(list(delta.values())))
    kw_tot = sum(K0[j] for j in W)
    shares = rng.dirichlet(np.ones(ns) * 3)
    lbar = {}
    lhat = {}
    for s in S:
        base = load * kw_tot * dbar * shares[s]
        for t in range(1, T + 1):
            lbar[(s, t)] = base * (1 + 0.1 * math.sin(t))
            lhat[(s, t)] = hat_frac * rng.uniform(0.6, 1.0) * base
    w = {s: rng.uniform(8, 12) for s in S}
    cW = {s: rng.uniform(1, 2) for s in SE}
    cB = rng.uniform(1, 2)
    rho = {s: w[s] * rng.uniform(1, pen_ratio) for s in S}
    rhoW = {s: cW[s] * rng.uniform(1, pen_ratio) for s in SE}
    rhoB = cB * rng.uniform(1, pen_ratio)
    zeta = {s: (0.8 if s in SE else 0.2) for s in S}
    dur = {s: (2.0 if s in SE else 2.5) for s in S}
    dz = {s: zeta[s] * dur[s] for s in S}
    nominal_or = np.mean(
        [sum(lbar[(s, t)] * dz[s] for s in S) for t in range(1, T + 1)]
    )
    R0 = 0.95 * nominal_or
    etaR = 0.10 * R0
    rhobar = float(np.mean(list(rho.values())))
    c_unit = 0.7 * rhobar * T * dbar
    kappa = {j: max(1.0, round(0.25 * K0[j])) for j in W}
    cx = {j: kappa[j] * c_unit * rng.uniform(0.9, 1.1) for j in W}
    cb = 0.3 * c_unit
    etaI = float(max(1, round(0.1 * K0[0])))
    cy = etaI * c_unit * 2.5
    cz = (etaR * T / np.mean(list(dz.values()))) * rhobar * 0.7
    cx = {j: v * cost_scale for j, v in cx.items()}
    cb, cy, cz = [v * cost_scale for v in (cb, cy, cz)]
    delta = {k: v * discharge for k, v in delta.items()}
    beta0 = {s: ready * nbar[s, 0] for s in S0}
    ybar, zbar = cfg["yb"], cfg["zb"]
    bbar_tot = int(min(sum(bbar.values()), 0.1 * K0[0] + cfg["bb"]))
    max_cost = sum(cx.values()) + cb * bbar_tot + cy * ybar + cz * zbar
    B = 0.5 * max_cost
    Gt = Gam_t if Gam_t is not None else max(1, ns // 2)
    Gm = Gam if Gam is not None else max(Lsurge, T // 2 + 1)
    if min(Gt, Gm) < 0:
        raise ValueError("Negative surge budget")
    instance = dict(
        home=home,
        beta0=beta0,
        name="%s-s%d" % (tier, seed),
        S=S,
        SE=SE,
        S0=S0,
        W=W,
        J=[0] + W,
        T=T,
        A=A,
        delta=delta,
        delta0=delta0,
        nbar=nbar,
        ubar=ubar,
        lbar=lbar,
        lhat=lhat,
        Gam_t=[Gt] * T,
        Gam=Gm,
        L=Lsurge,
        w=w,
        cW=cW,
        cB=cB,
        rho=rho,
        rhoW=rhoW,
        rhoB=rhoB,
        r=r,
        dz=dz,
        K0=K0,
        kappa=kappa,
        etaI=etaI,
        etaR=etaR,
        R0=R0,
        cx=cx,
        cb=cb,
        cy=cy,
        cz=cz,
        B=B,
        bbar=bbar,
        bbar_tot=bbar_tot,
        ybar=ybar,
        zbar=zbar,
    )


    if tier in PROFILES:
        return apply_profile(instance,tier,load,discharge,ready,conversion,hours,cost_scale)
    return instance


def plan_cost(I, p):
    return (
        sum(I["cx"][j] * p["x"][j] + I["cb"] * p["b"][j] for j in I["W"])
        + I["cy"] * p["y"]
        + I["cz"] * p["z"]
    )


def capacities(I, p):
    K = {j: I["K0"][j] + I["kappa"][j] * p["x"][j] - p["b"][j] for j in I["W"]}
    K[0] = I["K0"][0] + I["etaI"] * p["y"] + sum(p["b"].values())
    R = I["R0"] + I["etaR"] * p["z"]
    return K, R


def arrivals(I, g):
    return {
        (s, t): I["lbar"][(s, t)] + I["lhat"][(s, t)] * g.get((s, t), 0)
        for s in I["S"]
        for t in range(1, I["T"] + 1)
    }


def in_omega(I, g):
    """Is surge pattern g allowed?  (per-period limit, total limit, surge lasts at least L periods or until horizon)"""
    T = I["T"]
    for t in range(1, T + 1):
        if sum(g[(s, t)] for s in I["S"]) > I["Gam_t"][t - 1]:
            return False
    if sum(g.values()) > I["Gam"]:
        return False
    for s in I["S"]:
        for t in range(1, T + 1):
            prev = g[(s, t - 1)] if t > 1 else 0
            for tau in range(t + 1, min(t + I["L"] - 1, T) + 1):
                if g[(s, t)] - prev > g[(s, tau)]:
                    return False
    return True


def all_scenarios(I):
    keys = [(s, t) for s in I["S"] for t in range(1, I["T"] + 1)]
    if len(keys) > 18:
        raise ValueError(
            "too many binary variables to list every scenario (use a tiny instance)"
        )
    out = []
    for bits in itertools.product([0, 1], repeat=len(keys)):
        g = dict(zip(keys, bits))
        if in_omega(I, g):
            out.append(g)
    return out


def all_plans(I):
    out = []
    ranges_b = [range(0, I["bbar"][j] + 1) for j in I["W"]]
    for x in itertools.product([0, 1], repeat=len(I["W"])):
        for y in range(I["ybar"] + 1):
            for z in range(I["zbar"] + 1):
                for b in itertools.product(*ranges_b):
                    if sum(b) > I["bbar_tot"]:
                        continue
                    p = dict(x=dict(zip(I["W"], x)), y=y, z=z, b=dict(zip(I["W"], b)))
                    if plan_cost(I, p) <= I["B"] + 1e-9:
                        out.append(p)
    return out


# ============================================================================
# THE FOLLOWER MODEL  (one description, used by both Gurobi and the brute-force check)
# ============================================================================
def follower_structure(I):
    """Lists every variable and every constraint of the follower's patient-flow problem."""
    J, T, A = I["J"], I["T"], set(I["A"])
    names = []
    for t in range(1, T + 1):
        for s, j in I["A"]:
            names.append(("q", s, j, t))
            names.append(("n", s, j, t))
        for s in I["S"]:
            names.append(("th", s, t))
        for s in I["SE"]:
            names.append(("u", s, t))
        for s in I["S0"]:
            for j in I["W"]:
                if (s, j) in A:
                    names.append(("m", s, j, t))
            names.append(("b", s, t))
    cons = []  # (label, coefficients, '=' or '<=', constant, kind, index)
    for t in range(1, T + 1):
        for s in I["S"]:  # patients: placed + not placed = arrivals
            co = {}
            const = 0.0
            for j in J:
                if (s, j) in A:
                    co[("q", s, j, t)] = 1.0
            co[("th", s, t)] = 1.0
            if s in I["SE"]:
                co[("u", s, t)] = 1.0
                if t > 1:
                    co[("u", s, t - 1)] = co.get(("u", s, t - 1), 0.0) - 1.0
                else:
                    const += I["ubar"][s]
            cons.append(("p1", co, "=", const, "lam", (s, t)))
        for s, j in I["A"]:  # beds occupied carry over
            co = {("n", s, j, t): 1.0}
            const = 0.0
            if j in I["W"]:
                c1 = 1.0 - I["delta"][(s, j)]
                if t > 1:
                    co[("n", s, j, t - 1)] = -c1
                else:
                    const += c1 * I["nbar"][(s, j)]
                co[("q", s, j, t)] = -1.0
                if s in I["S0"]:
                    co[("m", s, j, t)] = -1.0
            else:
                if t > 1:
                    co[("n", s, 0, t - 1)] = -1.0
                else:
                    const += I["nbar"][(s, 0)]
                co[("q", s, 0, t)] = -1.0
                for jj in I["W"]:
                    if (s, jj) in A:
                        co[("m", s, jj, t)] = 1.0
            cons.append(("p23", co, "=", const, None, None))
        for s in I["S0"]:  # step-down ready / blocked in ICU
            co = {("b", s, t): 1.0}
            const = 0.0
            for j in I["W"]:
                if (s, j) in A:
                    co[("m", s, j, t)] = 1.0
            dl = I["delta0"][s]
            if t > 1:
                co[("n", s, 0, t - 1)] = -dl
                co[("b", s, t - 1)] = -(1 - dl)
            else:
                initial = I["beta0"][s]
                if not 0 <= initial <= I["nbar"][s, 0]:
                    raise ValueError("Initial boarding")
                const += dl * I["nbar"][s, 0] + (1 - dl) * initial
            cons.append(("p4", co, "=", const, None, None))
        for j in J:  # bed capacity
            co = {("n", s, j, t): 1.0 for s in I["S"] if (s, j) in A}
            cons.append(("p5", co, "<=", 0.0, "K", j))
        co = {("q", s, j, t): I["dz"][s] for (s, j) in I["A"]}  # operating-room hours
        cons.append(("p6", co, "<=", 0.0, "R", None))
    colmap = {k: [] for k in names}
    for ci, c in enumerate(cons):
        for k, v in c[1].items():
            colmap[k].append((ci, v))
    cF, cM, cPA = {}, {}, {}
    for k in names:
        cF[k] = 0.0
        cM[k] = 0.0
        cPA[k] = 0.0
        if k[0] == "th":
            cF[k] = I["w"][k[1]]
            cPA[k] = I["rho"][k[1]]
        elif k[0] == "u":
            cF[k] = I["cW"][k[1]]
            cPA[k] = I["rhoW"][k[1]]
        elif k[0] == "b":
            cF[k] = I["cB"]
            cPA[k] = I["rhoB"]
        elif k[0] == "q":
            cM[k] = I["r"][(k[1], k[2])]
    return dict(vars=names, cons=cons, colmap=colmap, cF=cF, cM=cM, cPA=cPA)


def brute_prepare(I):

    st = follower_structure(I)
    idx = {k: i for i, k in enumerate(st["vars"])}
    n = len(st["vars"])
    eq = [c for c in st["cons"] if c[2] == "="]
    ub = [c for c in st["cons"] if c[2] == "<="]
    Aeq = np.zeros((len(eq), n))
    Aub = np.zeros((len(ub), n))
    for i, c in enumerate(eq):
        for k, v in c[1].items():
            Aeq[i, idx[k]] = v
    for i, c in enumerate(ub):
        for k, v in c[1].items():
            Aub[i, idx[k]] = v
    vec = lambda d: np.array([d[k] for k in st["vars"]])
    cM = vec(st["cM"])
    cPA = vec(st["cPA"])
    return dict(
        names=st["vars"],
        Aeq=Aeq,
        Aub=Aub,
        cF=vec(st["cF"]),
        cM=cM,
        cPA=cPA,
        P=cM + cPA,
        eq_spec=[(c[3], c[4], c[5]) for c in eq],
        ub_spec=[(c[3], c[4], c[5]) for c in ub],
    )


def rhs_values(specs, K, R, lam):
    def value(v, kind, j):
        if kind == "lam":
            return v + lam[j]
        if kind == "K":
            return v + K[j]
        if kind == "R":
            return v + R
        return v
    return np.array([value(*spec) for spec in specs])


def add_scenario_rules(m, I, g):
    gp, GRB = need_gurobi()
    for t in range(1, I["T"] + 1):
        m.addConstr(gp.quicksum(g[(s, t)] for s in I["S"]) <= I["Gam_t"][t - 1])
    m.addConstr(gp.quicksum(g.values()) <= I["Gam"])
    for s in I["S"]:
        for t in range(1, I["T"] + 1):
            prev = g[(s, t - 1)] if t > 1 else 0
            for tau in range(t + 1, min(t + I["L"] - 1, I["T"]) + 1):
                m.addConstr(g[(s, t)] - prev <= g[(s, tau)])


def lex(F, K, R, lam, charge=0.0, mode="pes"):
    if charge < 0 or mode not in ("pes", "opt", "ts"):
        raise ValueError("Follower policy")
    d = F["P"]
    c = F["cF"] + charge * F["cM"]
    gp, G = need_gurobi()
    with model("direct_follower_LP", THREADS) as lp:
        variables = [lp.addVar(lb=0.0) for _ in F["names"]]

        def expression(row):
            indices = np.flatnonzero(row)
            return gp.LinExpr(row[indices].tolist(), [variables[i] for i in indices])

        for key, sense in (("eq", G.EQUAL), ("ub", G.LESS_EQUAL)):
            rhs = rhs_values(F[key + "_spec"], K, R, lam)
            for row, bound in zip(F["A" + key], rhs):
                lp.addLConstr(expression(row), sense, float(bound))

        def solve(obj):
            lp.setObjective(obj, G.MINIMIZE)
            lp.optimize()
            if lp.Status != G.OPTIMAL:
                raise RuntimeError(f"Follower LP status {lp.Status}")
            return lp.ObjVal

        if mode == "ts":
            solve(expression(d))
        else:
            primary = expression(c)
            optimum = solve(primary)
            # Restrict the second solve to primary-optimal flows.
            lp.addLConstr(primary, G.EQUAL, optimum)
            solve(expression(-d if mode == "pes" else d))
        x = np.array(lp.getAttr("X", variables))
        if mode != "ts":
            close(c @ x, optimum)
        return float(d @ x), x


def close(x, y):
    if not math.isclose(x, y, abs_tol=CHECK, rel_tol=1e-8):
        raise ArithmeticError(f"Objective mismatch {x} vs {y}")


def validate_plan(I, p):
    if not (
        0 <= p["y"] <= I["ybar"]
        and 0 <= p["z"] <= I["zbar"]
        and all(p["x"][j] in (0, 1) and 0 <= p["b"][j] <= I["bbar"][j] for j in I["W"])
        and sum(p["b"].values()) <= I["bbar_tot"]
        and plan_cost(I, p) <= I["B"] + CHECK
    ):
        raise ArithmeticError("Infeasible leader")


def metrics(I, p, F, x):
    v = dict(zip(F["names"], x))
    K, R = capacities(I, p)

    def total(kind, idx=None):
        return sum(
            val
            for key, val in v.items()
            if key[0] == kind and (idx is None or key[2] in idx)
        )

    return dict(
        investment=plan_cost(I, p),
        rejected=total("th"),
        waiting=total("u"),
        boarding=total("b"),
        off_service_cost=F["cM"] @ x,
        off_service=sum(
            val
            for k, val in v.items()
            if k[0] == "q" and k[2] != 0 and k[2] != I["home"][k[1]]
        ),
        icu_use=total("n", [0]) / max(1e-12, K[0] * I["T"]),
        ward_use=total("n", I["W"]) / max(1e-12, sum(K[j] for j in I["W"]) * I["T"]),
        or_use=sum(I["dz"][k[1]] * val for k, val in v.items() if k[0] == "q")
        / max(1e-12, R * I["T"]),
    )


def block(m, I, st, K, R, lam, charge, mode, master):
    """One primal and shared capacity slacks. Dual systems are independent."""
    gp, G = need_gurobi()
    keys = st["vars"]
    X = {k: m.addVar() for k in keys}
    slack = {}
    for i, (_, row, sense, rhs, kind, j) in enumerate(st["cons"]):
        if kind == "K":
            rhs = rhs + K[j]
        if kind == "R":
            rhs = rhs + R
        if kind == "lam":
            rhs = rhs + lam[j]
        lhs = gp.quicksum(a * X[k] for k, a in row.items())
        if sense != "=":
            slack[i] = m.addVar()
            lhs += slack[i]
        m.addConstr(lhs == rhs)
    d = {k: st["cPA"][k] + st["cM"][k] for k in keys}
    c = {k: st["cF"][k] + charge * st["cM"][k] for k in keys}
    systems = []

    def dual(h):
        pi = [
            m.addVar(lb=0 if i in slack else -G.INFINITY)
            for i in range(len(st["cons"]))
        ]
        pairs = [(pi[i], s) for i, s in slack.items()]
        for k in keys:
            rc = m.addVar()
            m.addConstr(
                rc
                == h[k]
                + gp.quicksum(
                    (a if i in slack else -a) * pi[i] for i, a in st["colmap"][k]
                )
            )
            pairs.append((rc, X[k]))
        for a, b in pairs:
            m.addSOS(G.SOS_TYPE1, [a, b], [1, 2])
        systems.append(pairs)

    if mode == "ts":
        if not master:
            dual(d)
    else:
        dual(c)
        if master:
            xi = m.addVar(lb=-G.INFINITY)
            dual({k: -d[k] + xi * c[k] for k in keys})
    return gp.quicksum(d[k] * X[k] for k in keys), X, systems


def audit(m, I, F, p, g, B, charge, mode, master):
    validate_plan(I, p)
    if not in_omega(I, g):
        raise ArithmeticError("Bad scenario")
    expr, X, systems = B
    x = np.array([X[k].X for k in F["names"]])
    K, R = capacities(I, p)
    lam = arrivals(I, g)

    def rhs(spec):
        return rhs_values(spec, K, R, lam)

    err = max(
        -x.min(),
        np.abs(F["Aeq"] @ x - rhs(F["eq_spec"])).max(),
        (F["Aub"] @ x - rhs(F["ub_spec"])).max(),
        m.ConstrVio,
        m.BoundVio,
        m.IntVio,
    )
    sos = [max(min(abs(a.X), abs(b.X)) for a, b in pairs) for pairs in systems]
    if max([err] + sos) > CHECK:
        raise ArithmeticError(f"Residual {err}, SOS {sos}")
    val, z = lex(F, K, R, lam, charge, mode)
    if mode != "ts":
        c = F["cF"] + charge * F["cM"]
        close(c @ x, c @ z)
    # A TS master need only furnish a feasible flow under eta.
    # An interrupted adversary may have a suboptimal secondary value.
    if (master and mode != "ts") or (not master and m.Status == 2):
        close(expr.getValue(), val)
    return val, z, dict(primal=err, sos=sos)


def model(name, threads):
    gp, G = need_gurobi()
    m = gp.Model(name)
    m.Params.OutputFlag = 0
    # Gurobi uses CPU threads; its optimizer does not support GPU execution.
    m.Params.Threads = threads
    m.Params.MIPGap = m.Params.MIPGapAbs = 0
    m.Params.IntFeasTol = m.Params.FeasibilityTol = m.Params.OptimalityTol = 1e-9
    m.Params.PreSOS1BigM = 0
    return m


def seed_model(m, I, F, p, scenarios, blocks, decisions, charge, mode, end):
    """Complete a feasible LP response with KKT multipliers for a MIP start."""
    _, G = need_gurobi()
    m.update()
    with m.relax() as lp:
        variables = lp.getVars()
        def fix(var, value):
            variables[var.index].LB = variables[var.index].UB = float(value)
        for var, value in decisions:
            fix(var, value)
        K, R = capacities(I, p)
        for g, (_, X, systems) in zip(scenarios, blocks):
            lam = arrivals(I, g)
            _, flow = lex(F, K, R, lam, charge, mode)
            for key, value in zip(F["names"], flow):
                fix(X[key], max(0, value))
            slack = rhs_values(F["ub_spec"], K, R, lam) - F["Aub"] @ flow
            for pairs in systems:
                for (dual, _), value in zip(pairs, np.concatenate((slack, flow))):
                    if value > 1e-8:
                        fix(dual, 0)
        if clock() >= end:
            return
        if math.isfinite(end):
            lp.Params.TimeLimit = max(0, end - clock())
        lp.optimize()
        if lp.Status == G.OPTIMAL:
            m.setAttr("Start", m.getVars(), lp.getAttr("X", variables))
        else:
            print("Warm start unavailable", lp.Status, flush=True)


def optimize(m, end, cap):
    _, G = need_gurobi()
    start = clock()
    m.update()
    print(m.ModelName, "variables", m.NumVars, "rows", m.NumConstrs,
          "SOS1", m.NumSOS, "limit", round(min(cap, end-start), 2) if math.isfinite(end) else "none", flush=True)
    while True:
        left = end - clock()
        if left <= 0:
            return None
        if math.isfinite(min(cap, left)):
            m.Params.TimeLimit = min(cap, left)
        live_solve(m)
        if m.Status != G.TIME_LIMIT or m.SolCount or clock() >= end:
            break
    if m.Status not in (G.OPTIMAL, G.TIME_LIMIT, G.INTERRUPTED):
        raise ArithmeticError(f"{m.ModelName} status {m.Status}")
    b = m.ObjBound
    progress(m.ModelName, {G.OPTIMAL:"optimal", G.TIME_LIMIT:"time limit",
             G.INTERRUPTED:"interrupted"}[m.Status], "solutions", m.SolCount,
             "bound", b, "seconds", round(clock()-start, 3))
    return dict(
        variables=m.NumVars, integers=m.NumIntVars, binaries=m.NumBinVars,
        rows=m.NumConstrs, sos1=m.NumSOS, nodes=m.NodeCount,
        objective=m.ObjVal if m.SolCount else None,
        code=m.Status,
        seconds=clock() - start,
        bound=b if abs(b) < G.INFINITY else None,
        incumbents=m.SolCount,
    )


def solve_mp(I, F, st, D, charge, mode, end, threads, cap):
    gp, G = need_gurobi()
    with model("MP", threads) as m:
        x = {j: m.addVar(vtype=G.BINARY) for j in I["W"]}
        y = m.addVar(lb=0, ub=I["ybar"], vtype=G.INTEGER)
        z = m.addVar(lb=0, ub=I["zbar"], vtype=G.INTEGER)
        b = {j: m.addVar(lb=0, ub=I["bbar"][j], vtype=G.INTEGER) for j in I["W"]}
        C = (
            gp.quicksum(I["cx"][j] * x[j] + I["cb"] * b[j] for j in I["W"])
            + I["cy"] * y
            + I["cz"] * z
        )
        m.addConstr(C <= I["B"])
        m.addConstr(gp.quicksum(b.values()) <= I["bbar_tot"])
        Kx = {j: I["K0"][j] + I["kappa"][j] * x[j] - b[j] for j in I["W"]}
        Kx[0] = I["K0"][0] + I["etaI"] * y + gp.quicksum(b.values())
        Rx = I["R0"] + I["etaR"] * z
        eta = m.addVar(lb=0.0)
        blocks = [
            block(m, I, st, Kx, Rx, arrivals(I, g), charge, mode, True) for g in D
        ]
        for B in blocks:
            m.addConstr(eta >= B[0])
        m.setObjective(C + eta)
        if mode == "pes":
            zero = dict.fromkeys(I["W"], 0)
            p0 = dict(x=zero, b=zero, y=0, z=0)
            seed_model(m, I, F, p0, D, blocks,
                       [(a, 0) for a in [*x.values(), *b.values(), y, z]],
                       charge, mode, end)
        info = optimize(m, end, cap)
        if not info or not m.SolCount:
            return info, None
        p = dict(
            x={j: round(v.X) for j, v in x.items()},
            b={j: round(v.X) for j, v in b.items()},
            y=round(y.X),
            z=round(z.X),
        )
        checks = [
            audit(m, I, F, p, g, B, charge, mode, True) for g, B in zip(D, blocks)
        ]
        info["checks"] = [a[2] for a in checks]
        value = plan_cost(I, p) + max(a[0] for a in checks)
        if m.Status == G.OPTIMAL:
            close(value, m.ObjVal)
        if info["bound"] is not None and info["bound"] > value + CHECK:
            raise ArithmeticError("MP bound")
        return info, p


def solve_sp(I, F, st, p, charge, mode, end, threads, cap):
    gp, G = need_gurobi()
    with model("SP", threads) as m:
        v = {
            (s, t): m.addVar(vtype=G.BINARY)
            for s in I["S"]
            for t in range(1, I["T"] + 1)
        }
        add_scenario_rules(m, I, v)
        B = block(m, I, st, *capacities(I, p), arrivals(I, v), charge, mode, False)
        m.setObjective(B[0], G.MAXIMIZE)
        seed_model(m, I, F, p, [dict.fromkeys(v, 0)], [B],
                   [(a, 0) for a in v.values()], charge, mode, end)
        info = optimize(m, end, cap)
        if not info:
            return None, None, None, None
        g = z = val = None
        if m.SolCount:
            g = {k: round(a.X) for k, a in v.items()}
            val, z, info["checks"] = audit(m, I, F, p, g, B, charge, mode, False)
            if info["bound"] is not None and val > info["bound"] + CHECK:
                raise ArithmeticError("SP bound")
        return info, g, val, z


def gap(lo, hi):
    if lo is None or hi is None:
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ArithmeticError("Nonfinite bounds")
    if lo > hi + CHECK:
        raise ArithmeticError(f"Crossed bounds {lo} > {hi}")
    return max(0.0, hi - lo)


def result(start, status, lo, hi, p, history, detail=None):
    width = gap(lo, hi)
    if width == 0 and lo > hi:
        lo, hi = hi, lo
        width = hi - lo
    return dict(
        status=status,
        LB=lo,
        UB=hi,
        gap_absolute=width,
        gap_relative=None if width is None else width / max(1, abs(hi)),
        plan=p,
        seconds=clock() - start,
        iterations=len(history),
        history=history,
        detail=detail,
    )


def run_ccg(I, charge=0.0, mode="pes", limit=3600, threads=THREADS, delta=ATOL, fixed=None):
    if mode not in ("pes", "ts") or charge < 0 or delta < 0:
        raise ValueError("CCG settings")
    duration = "no time limit" if limit is None else f"{limit}s"
    thread_label = "automatic (Gurobi-selected)" if threads == 0 else f"{threads} threads"
    print_instance(I, f"KKT/CCG | {thread_label} | {duration} | absolute tolerance {delta:g} | MIPGap 0", mode, charge, fixed)
    if limit is None:
        limit = math.inf
    start = clock()
    end = start + limit
    F = brute_prepare(I)
    st = follower_structure(I)
    D = [dict.fromkeys(I["lbar"], 0)]
    lo = hi = best = detail = None
    history = []
    status = "time_limit"
    while clock() < end:
        progress("CCG iteration", len(history)+1, "| scenarios", len(D),
                 "| elapsed", round(clock()-start, 1), "s")
        if fixed is None:
            mp, p = solve_mp(I, F, st, D, charge, mode, end, threads,
                             max(0.001, (end-clock()) / 2))
            if not mp:
                break
            if mp["bound"] is not None:
                lo = mp["bound"] if lo is None else max(lo, mp["bound"])
        else:
            mp, p = None, fixed
            validate_plan(I, p)
        row = dict(master=mp, scenarios=len(D), plan=p, LB=lo, UB=hi)
        history.append(row)
        if p is None:
            status = "no_master_incumbent"
            break
        sp, g, val, z = solve_sp(I, F, st, p, charge, mode, end, threads, limit)
        if not sp:
            break
        C = plan_cost(I, p)
        if fixed is not None and val is not None:
            lo = C + val
        if sp["bound"] is not None and (hi is None or C + sp["bound"] < hi):
            best, hi = p, C + sp["bound"]
            detail = (
                None
                if g is None
                else dict(
                    surge=[k for k in g if g[k]],
                    scenario_value=C + val,
                    scenario_metrics=metrics(I, p, F, z),
                    sp_status=sp["code"],
                )
            )
        row.update(
            adversary=sp,
            LB=lo,
            UB=hi,
            surge=None if g is None else [k for k in g if g[k]],
        )
        width = gap(lo, hi)
        relative = "pending" if width is None else f"{width / max(1, abs(hi)):.6%}"
        progress("CCG", len(history), "LB", lo, "UB", hi,
                 "| absolute gap", width, "| relative gap", relative)
        if width is not None and width <= delta:
            status = "within_tolerance"
            break
        if fixed is not None or g is None or g in D:
            if sp["code"] == 2 and (not mp or mp["code"] == 2):
                raise ArithmeticError(
                    "Repeated scenario with unresolved gap after optimal solves"
                )
            status = "unfinished"
            break
        D.append(g)
    return result(start, status, lo, hi, best, history, detail)


def enumerate_lp(I, charge=0.0, mode="pes", limit=3600, fixed=None, paths=None):
    """Small reference. Ties between plans keep the first enumerated minimizer."""
    thread_label = "automatic (Gurobi-selected)" if THREADS == 0 else f"{THREADS} threads"
    print_instance(I, f"LP enumeration | {thread_label} | {limit}s", mode, charge, fixed)
    start = clock()
    if fixed is None and len(I["W"]) > 3:
        raise ValueError("Use KKT for larger tiers")
    F = brute_prepare(I)
    paths = all_scenarios(I) if paths is None else paths
    plans = all_plans(I) if fixed is None else [fixed]
    best = hi = detail = None
    next_update = start
    for i, p in enumerate(plans):
        validate_plan(I, p)
        K, R = capacities(I, p)
        worst = -math.inf
        for j, g in enumerate(paths):
            if clock() >= next_update:
                progress("Enumeration | plan", i+1, "of", len(plans),
                         "| scenario", j+1, "of", len(paths))
                next_update = clock() + PROGRESS_SECONDS
            if clock() - start >= limit:
                return result(start, "time_limit", 0.0, hi, best, [], detail)
            val, z = lex(F, K, R, arrivals(I, g), charge, mode)
            if val > worst:
                worst, gs, x = val, g, z
        value = plan_cost(I, p) + worst
        if hi is None or value < hi:
            best, hi = p, value
            detail = dict(
                surge=[k for k in gs if gs[k]],
                scenario_value=value,
                scenario_metrics=metrics(I, p, F, x),
            )
    r = result(start, "enumerated", hi, hi, best, [], detail)
    r.update(plans=len(plans), scenarios=len(paths))
    return r


def mini(near=False):
    I = make_instance(0, "tiny", 1.0, 0.0, 1)
    I.update(
        name="tiny-s0 near-tie test" if near else "tiny-s0 tie test",
        T=1,
        ubar={2: 0.0},
        w={0: 10.0001, 1: 10.0, 2: 10.0},
        rho={0: 20.0, 1: 10.0, 2: 10.0},
        R0=0.5,
        B=0.0,
        lbar={(0, 1): 1.0, (1, 1): float(near), (2, 1): 0.0},
        lhat={(i, 1): 0.0 for i in range(3)},
        Gam_t=[1],
        Gam=0,
    )
    if not near:
        I["r"][0, 2] = 4.0
    return I


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def verify(n, threads, with_solver=True):
    progress("Step 1 verification only | RML calibration check and synthetic solver tests")
    try:
        gap(20.0, 10.0)
    except ArithmeticError:
        pass
    else:
        raise AssertionError("Negative gap accepted")
    R = make_instance(0, "rml", 2, 3, 2)
    require(
        (
            sum(R["K0"].values()),
            R["bbar_tot"],
            R["etaI"] * R["ybar"],
            R["R0"],
            R["etaR"] * R["zbar"],
        )
        == (1538, 13, 99, 168, 144),
        "Calibration",
    )
    I = make_instance(0, "tiny", 2.0, 3.0, 3, Gam=1, ready=1.0)
    require(len(all_scenarios(I)) == 4, "Horizon truncation")
    K = {0: 5, 1: 0, 2: 0}
    I["nbar"].update({k: 0.0 for k in I["nbar"] if k[1]})
    F = brute_prepare(I)
    print_instance(dict(I, name="tiny-s0 boarding test", K0=K, R0=0,
                        lbar=dict.fromkeys(I["lbar"], 0), lhat=dict.fromkeys(I["lhat"], 0)),
                   "Direct follower LP | fixed beds, no investments or surges", "pes")
    _, x = lex(F, K, 0.0, dict.fromkeys(I["lbar"], 0.0))
    for k, a in zip(F["names"], x):
        if k[0] == "b":
            close(a, 3.0)
    rows = []
    # Test actual CCG scenario generation with an investment option.
    J = mini(False)
    J["name"] = "tiny-s0 expansion test"
    J["Gam"] = 1
    J["lhat"][0, 1] = 1.0
    J.update(zbar=1, etaR=0.5, B=1.0, cz=1.0, cb=2.0, cy=2.0, cx={1: 2.0, 2: 2.0})
    for mode in ["pes", "ts"]:
        v = enumerate_lp(J, mode=mode)
        close(v["UB"], 9.0 if mode == "pes" else 1.0)
        require(v["plan"]["z"] == 1, "Capacity decision")
        if with_solver:
            cc = run_ccg(J, mode=mode, threads=threads, limit=30)
            require(
                cc["status"] == "within_tolerance" and cc["iterations"] == 2,
                "CCG scenario test",
            )
            close(cc["UB"], v["UB"])
        rows.append(
            dict(
                case="expansion",
                mode=mode,
                reference=v["UB"],
                ccg=cc["UB"] if with_solver else None,
            )
        )
    for near, charge, expected in [
        (True, 0.0, 10.0),
        (False, 0.0, 4.0),
        (False, 0.5, 0.0),
    ]:
        I = mini(near)
        ref = enumerate_lp(I, charge)
        close(ref["UB"], expected)
        if with_solver:
            sol = run_ccg(I, charge, threads=threads, limit=30)
            require(sol["status"] == "within_tolerance", str(sol))
            close(sol["UB"], expected)
        rows.append(
            dict(case="near" if near else "tie", charge=charge, objective=expected)
        )
    for seed in range(n):
        I = make_instance(seed, "tiny", 2, 3, 2, ready=0.25 if seed % 2 else 0.0)
        ref = enumerate_lp(I)
        if with_solver:
            test = run_ccg(I, fixed=ref["plan"], threads=threads, limit=30)
            require(test["status"] == "within_tolerance", str(test))
            close(ref["UB"], test["UB"])
        rows.append(
            dict(
                case="tiny",
                seed=seed,
                plans=ref["plans"],
                scenarios=ref["scenarios"],
                reference=ref["UB"],
                fixed_sp=test["UB"] if with_solver else None,
            )
        )
    return rows


def alignment(I):
    ratios = [I["rho"][s] / I["w"][s] for s in I["S"]]
    ratios += [I["rhoW"][s] / I["cW"][s] for s in I["SE"]]
    ratios.append(I["rhoB"] / I["cB"])
    a, b = max(ratios), 1 / min(ratios)
    # Relax persistence and period caps for a safe upper bound on Lambda.
    deviations = sorted(I["lhat"].values(), reverse=True)
    upper = (
        sum(I["ubar"].values())
        + sum(I["lbar"].values())
        + sum(deviations[: int(I["Gam"])])
    )
    return a * b, math.sqrt(b / a), upper


def compare(ts, bil, evaluation, kappa, additive):
    if any(r["UB"] is None or r["LB"] is None for r in [ts, bil, evaluation]):
        return dict(label="insufficient_bounds")
    lower = max(0.0, evaluation["LB"] - bil["UB"])
    upper = evaluation["UB"] - bil["LB"]
    gap(lower, upper)
    info = dict(label="incumbent_loss", lower=lower, upper=max(upper, lower))
    if ts["gap_absolute"] <= 1e-9 and ts["status"] in (
        "within_tolerance",
        "enumerated",
    ):
        theory = (kappa - 1) * ts["UB"] + additive
        gap(lower, theory)
        info.update(label="PoM", theory_upper=theory)
    return info


def record(path, name, data):
    path.mkdir(parents=True, exist_ok=True)
    target = path / (name + ".json")
    target.write_text(
        json.dumps(data, indent=2, default=lambda v: v.item(), allow_nan=False)
    )
    fields = [
        "case",
        "policy",
        "charge",
        "status",
        "LB",
        "UB",
        "gap_absolute",
        "gap_relative",
        "seconds",
        "wall_seconds",
        "engine",
        "iterations",
        "plan",
        "surge",
        "scenario_value",
        "investment",
        "rejected",
        "waiting",
        "boarding",
        "off_service",
        "off_service_cost",
        "icu_use",
        "ward_use",
        "or_use",
    ]
    with (path / "summary.csv").open("a", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        detail = data.get("detail") or {}
        row = {
            **data,
            **detail,
            **detail.get("scenario_metrics", {}),
            "plan": json.dumps(data.get("plan")),
        }
        w.writerow(row)


def study(I, step, path, case, settings):
    engine = "kkt" if step == 8 else ENGINE
    limit = None if step == 8 else TIME_LIMIT
    if engine == "auto":
        engine = "enum" if settings["tier"] == "tiny" else "kkt"
    kappa, charge, Lam = alignment(I)

    def solve(label, c=0.0, mode="pes", fixed=None, instance=I):
        progress(case, label, "starting | generation parameters", settings)
        t = clock()
        if engine == "enum" or mode == "opt":
            r = enumerate_lp(instance, c, mode, limit, fixed)
        else:
            r = run_ccg(instance, c, mode, limit, THREADS, TOL, fixed)
        r.update(
            case=case,
            policy=label,
            charge=c,
            settings=settings,
            report_inputs=instance.get("report_inputs"),
            mode=mode,
            calibration=dict(
                K0=instance["K0"],
                R0=instance["R0"],
                etaR=instance["etaR"],
                etaI=instance["etaI"],
                B=instance["B"],
                bbar=instance["bbar"],
                bbar_tot=instance["bbar_tot"],
                Gam=instance["Gam"],
                Gam_t=instance["Gam_t"],
                zbar=instance["zbar"],
                ybar=instance["ybar"],
            ),
            engine="enum" if mode == "opt" else engine,
            wall_seconds=clock() - t,
        )
        record(path, case + "_" + label, r)
        progress(case, label, r["status"], "LB", r["LB"], "UB", r["UB"])
        return r

    base = solve("baseline")
    if step in (2, 6, 8):
        return
    ts = solve("central", mode="ts")
    if step == 3:
        if ts["plan"] is not None:
            evaluated = solve("central_under_baseline", fixed=ts["plan"])
            loss = compare(ts, base, evaluated, kappa, max(I["r"].values()) * Lam)
        else:
            loss = {"label": "no_central_plan"}
        print("Loss comparison", loss)
        (path / (case + "_loss.json")).write_text(json.dumps(dict(kappa=kappa, baseline=loss), indent=2, default=float))
        return
    charged = solve("charge", charge)
    summary = dict(kappa=kappa, lambda_fixed=charge, Lambda_upper=Lam)
    if ts["plan"] is not None:
        for tag, c, r, term in [
            ("baseline", 0.0, base, max(I["r"].values()) * Lam),
            ("charge", charge, charged, 0.0),
        ]:
            e = solve("central_under_" + tag, c, fixed=ts["plan"])
            summary[tag] = compare(ts, r, e, kappa, term)
    if base["plan"] is not None:
        solve("baseline_under_charge", charge, fixed=base["plan"])
    if charged["plan"] is not None:
        solve("charge_removed", fixed=charged["plan"])
    (path / (case + "_loss.json")).write_text(
        json.dumps(summary, indent=2, default=float)
    )
    if step != 7:
        return
    if settings["tier"] == "tiny":
        solve("optimistic", mode="opt")
    nominal = solve("nominal", instance=dict(I, Gam=0))
    if nominal["plan"] is not None:
        solve("nominal_under_surges", fixed=nominal["plan"])
    # Restricted benchmark where the hospital can invest only in beds.
    beds = solve("beds_only", instance=dict(I, zbar=0))
    if DRAWS:
        rng = np.random.default_rng(1000000 + settings["seed"])
        F = brute_prepare(I)
        samples = []
        for draw in range(DRAWS):
            # Synthetic independent continuous deviations, outside binary training set.
            lam = {k: v + I["lhat"][k] * rng.random() for k, v in I["lbar"].items()}
            for name, r, c in [
                ("baseline", base, 0.0),
                ("charged", charged, charge),
                ("central_delegated", ts, 0.0),
                ("nominal", nominal, 0.0),
                ("beds_only", beds, 0.0),
            ]:
                p = r["plan"]
                if p is None:
                    continue
                val, z = lex(F, *capacities(I, p), lam, c)
                samples.append(
                    dict(
                        draw=draw,
                        policy=name,
                        value=plan_cost(I, p) + val,
                        **metrics(I, p, F, z),
                    )
                )
        if samples:
            with (path / (case + "_stress.csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, list(samples[0]))
                w.writeheader()
                w.writerows(samples)



# ===================== EXPERIMENTS =====================
def run_step(step):
    progress("Step", step, "| live log", PROGRESS_LOG.resolve())
    if ENGINE not in ("auto", "enum", "kkt"):
        raise ValueError("Choose auto, enum or kkt for ENGINE.")
    if min(VERIFY_SEEDS, SEEDS) <= 0 or THREADS < 0 or (step != 8 and TIME_LIMIT <= 0) or min(TOL, DRAWS) < 0:
        raise ValueError("Check seed counts, threads, time limit, tolerance and draws.")
    path = Path(RESULTS_DIR) / (time.strftime("%Y%m%d_%H%M%S") + f"_step{step}_{time.time_ns()}")
    path.mkdir(parents=True)
    print(f"Step {step} output", path.resolve(), flush=True)
    start = clock()
    meta = dict(step=step, python=platform.python_version(), numpy=np.__version__,
                platform=platform.platform(),
                settings={k:v for k,v in globals().items() if k.isupper() and k != "TIERS"})
    try:
        meta["gurobi"] = need_gurobi()[0].gurobi.version()
        if step == 1:
            checks = verify(VERIFY_SEEDS, THREADS)
            (path / "verification.json").write_text(json.dumps(checks, indent=2, default=float))
            print("Verification passed", len(checks), "cases.")
        elif step == 8:
            meta["settings"] = dict(TIER="simple", ENGINE="kkt", TIME_LIMIT=None,
                                    THREADS=THREADS, TOL=TOL)
            study(simple_hospital(), step, path, "simple", dict(tier="simple", dataset="fixed"))
        else:
            changes = [{}]
            if step == 5:
                changes += [{key:v} for key, grid in SENSITIVITY.items() for v in grid]
            tiers = BIG_TIERS if step == 6 else [TIER]
            for tier in tiers:
                if tier not in TIERS or (ENGINE == "enum" and tier not in ("tiny","small")):
                    raise ValueError("Check tier. Medium and RML require auto or kkt.")
                for seed in range(SEEDS):
                    opts = dict(seed=seed, tier=tier, pen_ratio=PEN_RATIO, r_off=R_OFF,
                                Lsurge=L, load=LOAD, cost_scale=COST_SCALE, hours=OR_HOURS,
                                ready=READY, Gam=GAMMA if GAMMA is not None else max(L, TIERS[tier]["T"]//2+1))
                    for i, change in enumerate(changes):
                        settings = {**opts, **change}
                        I = make_instance(**settings)
                        if "load" in change or "pen_ratio" in change:
                            ref = make_instance(**opts)
                            for field in ("R0", "etaR", "cx", "cy", "cz", "cb", "B"):
                                I[field] = ref[field]
                        study(I, step, path, f"{tier}_{seed}_{i}", settings)
        meta["status"] = "finished_check_individual_statuses"
    except Exception as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["total_seconds"] = clock() - start
        path.mkdir(parents=True, exist_ok=True)
        (path / "run.json").write_text(json.dumps(meta, indent=2, default=str))


def step1_check_model():
    run_step(1)


def step2_solve_instances():
    run_step(2)


def step3_bilevel_vs_twostage():
    run_step(3)


def step4_placement_charge():
    run_step(4)


def step5_sensitivity():
    run_step(5)


def step6_bigger_instances():
    run_step(6)


def step7_full_study():
    run_step(7)


def step8_small_test():
    run_step(8)


def preview_hospitals():
    print("Hospital profile preview only | actual solver instances are listed separately", flush=True)
    # Check all inputs before a large solve. No solver licence needed for preview.
    rows=[]
    for tier,h in PROFILES.items():
        I=make_instance(0,tier,PEN_RATIO,R_OFF,L,load=LOAD,hours=OR_HOURS,ready=READY,cost_scale=COST_SCALE)
        row=dict(hospital=tier,**I["report_inputs"])
        require(sum(I["K0"].values())==h["beds"],"Total bed mismatch")
        close(row["nominal_per_day"],LOAD*h["admissions"]/h["days"])
        close(sum(I["lbar"][s,1]*I["dz"][s] for s in I["S"]),row["expected_major_hours_daily"])
        rows.append(row)
        print(tier, h["beds"],"beds,",h["icu"],"ICU,",h["ot"],"OTs,",round(row["nominal_per_day"],2),"nominal arrivals/day")
    folder=Path(RESULTS_DIR)/("preview_"+str(time.time_ns()))
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"calibration.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder/"sources.json").write_text(json.dumps(SOURCES,indent=2))
    print(folder.resolve())


def step9_paper_policy_comparison():
    import paper_experiments as experiments
    return experiments.sensitivity(globals(), step=9)


def step10_paper_sensitivity_analysis():
    import paper_experiments as experiments
    path = experiments.sensitivity(globals())
    experiments.figures(path, 10)
    return path



def step11_paper_scalability_analysis():
    import paper_experiments as experiments
    path = experiments.scalability(globals())
    experiments.figures(path, 11)
    experiments.sos_controls(globals(), path)
    return path


# ===================== CHOOSE WHAT TO RUN HERE =====================
# Remove # from any step to run it. Comment it again to skip it.
# Leave Step 1 on to stop later experiments if a check fails.
def main():
    # preview_hospitals()           # Inspect all three profile inputs
    #step1_check_model()             # Check the maths and solver
    # step2_solve_instances()       # Solve baseline instances
    #step3_bilevel_vs_twostage()   # Compare plans and calculate PoM
    # step4_placement_charge()      # Compare with and without incentives
    # step5_sensitivity()           # Change one input at a time
    # step6_bigger_instances()      # Run sizes listed in BIG_TIERS
    # step7_full_study()            # Steps 2 to 4 plus benchmarks and stress tests
    # step8_small_test()            # Original SOS1 master and adversary
    # step9_paper_policy_comparison()      # Four policies on the fixed hospital
    # step10_paper_sensitivity_analysis()  # Six one-factor sweeps
    # step11_paper_scalability_analysis()  # Finite-plan CCG and LP enumeration

     # PHASE 1 — Mathematical verification
    # step1_check_model()

    # # PHASE 2 — Original SOS1 algorithm
    # step8_small_test()

    # # PHASE 3 — Main research experiments
    # step9_paper_policy_comparison()

    # # PHASE 4 — Sensitivity analysis
    # step10_paper_sensitivity_analysis()

    # PHASE 5 — Computational scalability
    step11_paper_scalability_analysis()

    # PHASE 6 — Hospital-scale study
    preview_hospitals()
    step2_solve_instances()
    step3_bilevel_vs_twostage()
    step4_placement_charge()
    step5_sensitivity()
    step6_bigger_instances()
    step7_full_study()
    return


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        progress("Stopped", type(exc).__name__, str(exc))
        raise
    progress("Run ended. Check each policy status for convergence.")
