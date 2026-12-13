#!/usr/bin/env python3
"""The sieve procedure of the application as a Monte Carlo design: its cells, seeds, data
generating processes, the procedure on one series, its inner null and the row of a
(cell, hypothesis); and the user function sieve_test. mlb/sieve_size_mc_pt.py runs the
nested Monte Carlo of Section 5 and Section S3.6 of the supplement on these functions
(Table 3).

THE PROCEDURE (the application's own functions). For one series y of length T
with known break dates bp (the kernel's convention: DU_j = 1{t > bp_j}, 1-based; equal to
ppp_sieve.lb_design's 1{t0 >= bp_j}):
  1. MZ_t at cbar = -7: ppp_application.kernels() -> build_z(T, bp) and
     mstats(y, Z, -7, maic, KMAX = 12) (GLS detrending, s2_AR, MAIC lag on the
     OLS-detrended series); NaN when the kernel's ok flag is 0. The MAIC lag is
     recorded by the same two kernel functions mstats calls (kernel_numba.ols_detrend_nb,
     maic_select_k_nb). Decision (I): MZ_t < CV_ASY = -1.98.
  2. Sieve: ppp_sieve.null_residual(y, bp), bic_order (p = 0..10 on the common sample,
     smallest p on a tie), sieve_fit at p_hat on its own sample (phi_hat, stationary =
     companion max root < 1).
  3. A non-stationary phi_hat: no verdict (NV).
  4. Otherwise B inner draws from the sieve with Gaussian innovations at T and bp, burn-in
     BURN = 100 on the AR nuisance, u_0 = 0: make_gen_arp's generator gen(T, BURN, 0,
     phi_hat, eps) and mstats as in 1 (the application's sieve arm); inner p-value
     (1 + #{MZ_t* <= MZ_t}) / (B + 1) (an inner draw the kernel flags, NaN, counts as not
     <= MZ_t; their number is reported). Decision (II): p < 0.05. Also recorded, the
     application's own rule (mlb/ppp_application.py: cv = 5% percentile of the finite
     inner draws, verdict MZ_t < cv): rej_II_app.
The application's wrappers hold its sample size, T = 52, as a module constant; the
procedure therefore calls the kernel functions those wrappers call, with the cell's T.

THE DGP. y_t = Z_t' theta + u_t with theta = 0: every statistic of the procedure is
invariant to theta (the GLS and OLS detrending and the LB residual project Z out; the
kernel's 1e-10 ridge in glsd_nb is the only departure, a rounding-level one, and theta =
0 avoids it). u_t = (1 + c/T) u_{t-1} + v_t, u_0 = 0, c = 0 (null) or c = -10 (power).
Errors v_t, with e_t i.i.d. N(0, 1) and a stationary start:
  iid    v_t = e_t;
  ar1    v_t = 0.5 v_{t-1} + e_t, v_0 = z / sqrt(1 - 0.25);
  ma1    v_t = e_t - 0.5 e_{t-1}, e_0 = z;
  sieve  the currency's own AR(p_hat) with phi_hat (reference/application/main/
         ppp_sets.csv, set E), (v_0, ..., v_{1-p}) = chol(Gamma) z with Gamma the exact
         stationary covariance (ppp_application.stationary_cov); p_hat = 0 is i.i.d.
Outer replication r of a (cell, hypothesis): e = rng.standard_normal(T), then the
start's normals z (1 for ar1 and ma1, p_hat for sieve), rng = default_rng(seed0 + r).
Inner draw b of outer replication r: eps = default_rng(seed0_in + 1000 r + b)
.standard_normal(T + BURN).

THE CELLS (36), in this order. Generic (18): T in {50, 100} x m in {0; 1 at lambda = 1/2;
2 at (1/3, 2/3), dates mlb/break_dates.break_dates} x errors {iid, ar1, ma1}, keys
T<T>_m<m>_<errors>. Application (18): the nine E designs at T = 52 (mlb/app_seeds.E_CELLS)
x {iid, the currency's own sieve}. Each cell at c = 0 and c = -10.

SEEDS. Two positions per (cell, hypothesis), outer and inner, seed0 = BASE + STRIDE *
position (mlb/app_seeds' rule). The cells at T = 100 and of design E draw the items
sieve|<cell>|<hypothesis>|outer and ...|inner of mlb/app_seeds.REGISTRY (positions
1829-1936 of mlb/app_seeds_extra.csv); the registry's items 1793-1828 (generic cells at
T = 52) are no longer drawn and keep their positions. The cells at T = 50 draw the
positions of mlb/general_seeds (producer sieve_size_mc, general_items(): 36 items,
positions 14000-14035). Every interval is disjoint from the others (asserted). Common
random numbers: the decisions of a replication read the same draws; the cells and the two
hypotheses have independent streams.

USER FUNCTION. sieve_test(y, break_dates, B, seed): the procedure on one series of the
user's, MZ_t and P_T at -7 with their sieve critical values and p-values under both rules
(the p-value rule and the application's percentile rule), p_hat and phi_hat; the inner
draw b reads default_rng(seed + b).

NOT HERE: the Monte Carlo of Table 3, which mlb/sieve_size_mc_pt.py runs with this module's
cells, seed0, assert_seeds, draw_outer, row, jobs_for and fingerprint.

    python mlb/sieve_size_mc.py [--cell KEY] [--hypothesis null|power] [--replication r]
        [--B 999] [--out-dir D] [--quick]

runs sieve_test on outer replication r of one (cell, hypothesis) with that replication's
inner seeds (the numbers the Monte Carlo records for it) and writes sieve_test_example.json
(default output/replicate/steps/sieve_size_mc/, with --quick .../sieve_size_mc_quick/).
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_pp = os.environ.get("PYTHONPATH", "")
if ROOT not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = ROOT + (os.pathsep + _pp if _pp else "")

import numpy as np  # noqa: E402

from mlb import app_seeds as A  # noqa: E402
from mlb import general_seeds as GS  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402
from mlb import ppp_application as P  # noqa: E402
from mlb import ppp_sieve as SV  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

SETS = os.path.join(ROOT, "reference", "application", "main", "ppp_sets.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_mc")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_mc_quick")
EXAMPLE_NAME = "sieve_test_example.json"
T_GENERIC = (50, 100)
M_GENERIC = {0: (), 1: (0.5,), 2: (1 / 3, 2 / 3)}
LAWS_GENERIC = ("iid", "ar1", "ma1")
AR_RHO, MA_THETA = 0.5, -0.5
HYPOTHESES = (("null", 0.0), ("power", -10.0))
R_DEFAULT, B_DEFAULT = 5000, 999
BLOCK = 1000
INNER_STRIDE = 1000           # inner seed = seed0_in + INNER_STRIDE r + b, b < B <= 999
ALPHA = 0.05
# the first registry position of this Monte Carlo's items (1793-1936), the first after
# mlb/app_seeds.ITEMS (the application's 1,793 items); asserted
POSITION0 = 1793
assert A.FIRST_FREE == 2790, "mlb/app_seeds.REGISTRY changed: its sieve items are 1793-1936"
PRODUCER = "sieve_size_mc"      # the block of mlb/general_seeds of the cells at T = 50
HEADER = ("cell", "T", "m", "break_pos", "error_law", "param", "hypothesis", "c", "R", "B",
          "rej_I", "rej_I_se", "rej_II", "rej_II_se", "rej_II_given_verdict", "no_verdict",
          "no_verdict_se", "share_p0", "share_p1", "share_p2plus", "mean_maic_lag", "seed",
          "rej_II_given_verdict_se", "rej_II_app", "rej_II_app_se", "n_nan_outer",
          "n_nan_inner", "seed_inner")
COMPUTE_FUNCTIONS = ("e_designs", "cells", "general_items", "seed_items", "seed0", "draw_outer",
                     "procedure", "inner_null", "run_block")
COMPUTE_PARAMETERS = ("T_GENERIC", "M_GENERIC", "LAWS_GENERIC", "AR_RHO", "MA_THETA",
                      "HYPOTHESES", "BLOCK", "INNER_STRIDE", "ALPHA", "PRODUCER")
SOURCE_FILES = tuple(os.path.join(ROOT, "mlb", f) for f in (
    "ppp_application.py", "ppp_sieve.py", "ppp_ar_null.py", "kernel_numba.py",
    "app_seeds.py", "general_seeds.py", "break_dates.py")) + (SETS,)


# ---------------------------------------------------------------- the cells
def e_designs():
    """{currency: (break_pos, p_hat, phi_hat)} of set E (ppp_sets.csv)."""
    out = {}
    with open(SETS, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["set"] == "E":
                bp = tuple(int(x) for x in r["break_pos"].split("|"))
                phi = tuple(float(x) for x in r["phi"].split("|")) if r["phi"] else ()
                assert len(phi) == int(r["p_hat"]), r["currency"]
                out[r["currency"]] = (bp, int(r["p_hat"]), phi)
    assert {c: bp for c, (bp, _, _) in out.items()} == dict(A.E_CELLS)
    return out


def cells():
    """[(key, T, bp, law, param)]: the 18 generic cells and the 18 cells of design E."""
    out = []
    for T in T_GENERIC:
        for m, lam in M_GENERIC.items():
            bp = tuple(break_dates(T, lam))
            for law in LAWS_GENERIC:
                param = {"iid": (), "ar1": (AR_RHO,), "ma1": (MA_THETA,)}[law]
                out.append((f"T{T}_m{m}_{law}", T, bp, law, param))
    for cur, (bp, p, phi) in e_designs().items():
        out.append((f"E_{cur}_iid", 52, bp, "iid", ()))
        out.append((f"E_{cur}_sieve", 52, bp, "sieve", tuple(phi)))
    return out


def general_items():
    """The (cell, hypothesis, side) streams of the cells without an item in
    mlb/app_seeds.REGISTRY, in the order of cells(), HYPOTHESES and (outer, inner), named
    sieve|<cell>|<hypothesis>|outer and ...|inner; item i draws position
    mlb/general_seeds.position('sieve_size_mc', i)."""
    reg = {it for it in A.REGISTRY if it.startswith("sieve|")}
    out = []
    for key, *_ in cells():
        for hyp, _c in HYPOTHESES:
            for side in ("outer", "inner"):
                it = f"sieve|{key}|{hyp}|{side}"
                if it not in reg:
                    out.append(it)
    return out


def seed_items():
    """{(cell, hypothesis, 'out' | 'in'): position}: the items sieve|... of
    mlb/app_seeds.REGISTRY (positions POSITION0 = 1793 to 1936; those of the cells at T = 52
    are no longer drawn), then the general items at their mlb/general_seeds positions."""
    side = {"outer": "out", "inner": "in"}
    pos = {}
    for p, it in enumerate(A.REGISTRY):
        f = it.split("|")
        if f[0] == "sieve":
            pos[(f[1], f[2], side[f[3]])] = p
    assert min(pos.values()) == POSITION0 == len(A.ITEMS), (
        f"mlb/app_seeds.ITEMS has {len(A.ITEMS)} items, not {POSITION0}: the registry items of "
        "this Monte Carlo moved")
    for it, p in GS.positions(PRODUCER, general_items()).items():
        f = it.split("|")
        pos[(f[1], f[2], side[f[3]])] = p
    assert len(set(pos.values())) == len(pos)
    return pos


def seed0(key, hyp, side):
    return A.BASE + A.STRIDE * seed_items()[(key, hyp, side)]


def assert_seeds(R, B):
    """Every (cell, hypothesis, side) stream has its own position, the outer stream draws
    seed0 + r (r < R) and the inner one seed0 + INNER_STRIDE r + b (b < B), both inside the
    position's STRIDE; the positions lie above the application's items."""
    assert B < INNER_STRIDE and R * INNER_STRIDE <= A.STRIDE and R <= A.STRIDE
    pos = seed_items()
    assert all((key, hyp, s) in pos for key, *_ in cells() for hyp, _c in HYPOTHESES for s in ("out", "in"))
    last = A.seed0(A.ITEMS[-1]) + max(A.R_FAMILY.values())
    starts = sorted(A.BASE + A.STRIDE * p for p in pos.values())
    assert starts[0] >= last and starts[0] == A.BASE + A.STRIDE * len(A.ITEMS)
    assert all(b - a >= A.STRIDE for a, b in zip(starts, starts[1:]))
    assert starts[-1] + A.STRIDE < 2 ** 63 - 1


# ---------------------------------------------------------------- the procedure
def draw_outer(T, law, param, c, rng):
    """One series under the cell's DGP (theta = 0)."""
    e = rng.standard_normal(T)
    if law == "iid" or (law == "sieve" and len(param) == 0):
        v = e
    elif law == "ar1":
        v = np.empty(T)
        prev = rng.standard_normal() / np.sqrt(1.0 - param[0] ** 2)
        for t in range(T):
            prev = param[0] * prev + e[t]
            v[t] = prev
    elif law == "ma1":
        e0 = rng.standard_normal()
        v = e + param[0] * np.concatenate(([e0], e[:-1]))
    elif law == "sieve":
        phi = np.asarray(param, dtype=float)
        p = len(phi)
        s = np.linalg.cholesky(P.stationary_cov(phi)) @ rng.standard_normal(p)
        buf = list(s[::-1])                      # v_{1-p}, ..., v_0
        v = np.empty(T)
        for t in range(T):
            val = e[t] + sum(phi[j] * buf[-1 - j] for j in range(p))
            buf.append(val)
            v[t] = val
    else:
        raise ValueError(law)
    rho = 1.0 + c / T
    y = np.empty(T)
    u = 0.0
    for t in range(T):
        u = rho * u + v[t]
        y[t] = u
    return y


def procedure(y, bp):
    """Steps 1-3 on one series: (MZ_t or NaN, MAIC lag, p_hat, phi_hat, stationary)."""
    K, _ = P.kernels()
    T = len(y)
    Z = K["build_z"](T, np.asarray(bp, dtype=np.int64))
    out = K["mstats"](np.asarray(y, dtype=np.float64), Z, float(P.CBAR),
                      K["method_code"]["maic"], P.KMAX)
    mz = float(out[2]) if out[5] > 0.5 else float("nan")
    k = int(KN.maic_select_k_nb(KN.ols_detrend_nb(np.asarray(y, dtype=np.float64), Z),
                                P.KMAX))
    u = SV.null_residual(y, bp)                   # m = 0: the design is the constant
    p, _ = SV.bic_order(u)
    fit = SV.sieve_fit(u, p, P.START_YEAR)
    return mz, k, p, np.asarray(fit["phi"], dtype=float), bool(fit["stationary"])


def inner_null(T, bp, phi, seeds):
    """MZ_t of the inner draws (the application's _chunk, sieve arm, at T)."""
    K, gen = P.kernels()
    Z = K["build_z"](T, np.asarray(bp, dtype=np.int64))
    mc = K["method_code"]["maic"]
    phi = np.asarray(phi, dtype=np.float64)
    out = np.full(len(seeds), np.nan)
    for i, s in enumerate(seeds):
        eps = np.random.default_rng(int(s)).standard_normal(T + P.BURN)
        y = gen(T, P.BURN, 0.0, phi, eps)
        o = K["mstats"](y, Z, float(P.CBAR), mc, P.KMAX)
        if o[5] > 0.5:
            out[i] = o[2]
    return out


def run_block(cell, hyp, c, r0, r1, B):
    """Outer replications r0..r1-1 of one (cell, hypothesis): per replication MZ_t, the
    MAIC lag, p_hat, NV, the inner p-value, B_valid and the application-rule verdict."""
    key, T, bp, law, param = cell
    s_out, s_in = seed0(key, hyp, "out"), seed0(key, hyp, "in")
    n = r1 - r0
    res = {k: np.full(n, np.nan) for k in ("mz", "maic", "p_hat", "nv", "p_II", "b_valid",
                                          "rej_app")}
    for i, r in enumerate(range(r0, r1)):
        y = draw_outer(T, law, param, c, np.random.default_rng(s_out + r))
        mz, k, p, phi, stat = procedure(y, bp)
        res["mz"][i], res["maic"][i], res["p_hat"][i] = mz, k, p
        res["nv"][i] = 0.0 if stat else 1.0
        if not stat:
            continue
        null = inner_null(T, bp, phi, s_in + INNER_STRIDE * r + np.arange(B))
        fin = null[np.isfinite(null)]
        res["b_valid"][i] = len(fin)
        if np.isfinite(mz) and len(fin):
            res["p_II"][i] = (1.0 + np.sum(fin <= mz)) / (B + 1.0)
            res["rej_app"][i] = 1.0 if mz < np.percentile(fin, 5) else 0.0
    return res


# ---------------------------------------------------------------- checkpoints
def fingerprint():
    import numba
    import scipy
    mod = sys.modules[__name__]
    h = hashlib.sha256()
    for path in SOURCE_FILES:
        with open(path, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    for f in COMPUTE_FUNCTIONS:
        h.update(inspect.getsource(getattr(mod, f)).encode())
    h.update(json.dumps({k: repr(getattr(mod, k)) for k in COMPUTE_PARAMETERS},
                        sort_keys=True).encode())
    h.update(f"numpy {np.__version__} scipy {scipy.__version__} numba {numba.__version__}"
             .encode())
    return h.hexdigest()[:16]


def _sync_write(path, write):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- aggregation
def _share(x, n):
    p = float(x) / n if n else float("nan")
    return p, (float(np.sqrt(p * (1 - p) / n)) if n else float("nan"))


def row(cell, hyp, c, R, B, res):
    key, T, bp, law, param = cell
    mz, nv = res["mz"], res["nv"] > 0.5
    rej_I = np.isfinite(mz) & (mz < P.CV_ASY)
    rej_II = np.nan_to_num(res["p_II"], nan=1.0) < ALPHA      # NV or NaN: no rejection
    verdict = ~nv & np.isfinite(res["p_II"])
    rej_app = np.nan_to_num(res["rej_app"], nan=0.0) > 0.5
    p_hat = res["p_hat"]
    out = dict(cell=key, T=T, m=len(bp), break_pos="|".join(map(str, bp)), error_law=law,
               param="|".join(repr(float(x)) for x in param), hypothesis=hyp, c=repr(c), R=R,
               B=B, seed=seed0(key, hyp, "out"), seed_inner=seed0(key, hyp, "in"))
    out["rej_I"], out["rej_I_se"] = _share(rej_I.sum(), R)
    out["rej_II"], out["rej_II_se"] = _share(rej_II.sum(), R)
    out["rej_II_given_verdict"], out["rej_II_given_verdict_se"] = _share(
        rej_II[verdict].sum(), int(verdict.sum()))
    out["no_verdict"], out["no_verdict_se"] = _share(nv.sum(), R)
    out["rej_II_app"], out["rej_II_app_se"] = _share(rej_app.sum(), R)
    out["share_p0"] = float(np.mean(p_hat == 0))
    out["share_p1"] = float(np.mean(p_hat == 1))
    out["share_p2plus"] = float(np.mean(p_hat >= 2))
    out["mean_maic_lag"] = float(np.mean(res["maic"]))
    out["n_nan_outer"] = int(np.sum(~np.isfinite(mz)))
    bv = res["b_valid"][~nv]
    out["n_nan_inner"] = int(np.sum(B - bv[np.isfinite(bv)]))
    return {k: (repr(v) if isinstance(v, float) else v) for k, v in out.items()}


def jobs_for(cell_list, R, B):
    out = []
    for cell in cell_list:
        for hyp, c in HYPOTHESES:
            for r0 in range(0, R, BLOCK):
                out.append((cell, hyp, c, r0, min(R, r0 + BLOCK), B))
    return out


# ---------------------------------------------------------------- the user function
def _check_series(y, bdates, min_T=20):
    """(y as a float array, break dates as a tuple of ints): the argument checks of the
    user functions."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) < min_T:
        raise ValueError(f"y must be a one-dimensional series of length >= {min_T}")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must be finite")
    bl = list(bdates)
    if any(int(b) != b for b in bl):
        raise ValueError("the break dates must be integers")
    bp = tuple(int(b) for b in bl)
    if any(not (1 <= b <= len(y) - 1) for b in bp) or any(
            b2 <= b1 for b1, b2 in zip(bp, bp[1:])):
        raise ValueError("the break dates must be strictly increasing in 1, ..., T - 1 "
                         "(the kernel's convention: DU_j = 1{t > bp_j}, t = 1, ..., T)")
    return y, bp


def sieve_test(y, break_dates, B, seed):
    """The sieve procedure on one series: MZ_t and P_T at cbar = -7 with their sieve
    critical values and p-values.

    y            the series (length T >= 20), in levels;
    break_dates  the break dates bp_1 < ... < bp_m in 1, ..., T - 1, with DU_j = 1{t >
                 bp_j}, t = 1, ..., T (() for no break);
    B            the number of inner draws (1 <= B <= 999);
    seed         an integer >= 0: inner draw b reads np.random.default_rng(seed + b).

    The computation is mlb/sieve_size_mc_pt.procedure3 and inner_null3 with cbar_h = -7
    (mstats at -7, s2_AR with the MAIC lag, k <= 12; their second call's P_T is not
    returned): the sieve AR(p_hat) is fitted to the series detrended under the null
    (ppp_sieve.null_residual; BIC, p = 0..10), the
    inner draws come from it at T and the break dates. Returns a dict:
      T, break_dates, B, seed, maic_lag, p_hat, phi_hat, stationary;
      verdict       'no verdict' when phi_hat is not stationary (no p-value, no
                    critical value), else 'ok';
      n_inner_valid the inner draws the kernel did not flag (MZ_t finite);
      for S in (mzt, pt):
        S              the statistic (NaN when the kernel flags the series);
        S_cv_asy       the asymptotic 5% critical value (MZ_t -1.98, P_T 3.26);
        S_p_value      (1 + #{S* <= S}) / (B + 1), an inner NaN counting as not <= S;
        S_reject_p     S_p_value < 0.05 (rule II);
        S_cv_sieve     the 5% percentile of the finite inner S* (the application's rule);
        S_reject_cv    S < S_cv_sieve.
    With seed = seed_in + 1000 r and y the outer replication r of a (cell, hypothesis) of
    the Monte Carlo, the p-values and verdicts are those mlb/sieve_size_mc_pt.py records
    for that replication."""
    from mlb import sieve_size_mc_pt as L1
    y, bp = _check_series(y, break_dates)
    if int(B) != B or not (1 <= int(B) < INNER_STRIDE):
        raise ValueError(f"B must be an integer in 1, ..., {INNER_STRIDE - 1}")
    if int(seed) != seed or int(seed) < 0 or int(seed) + int(B) >= 2 ** 63 - 1:
        raise ValueError("seed must be an integer >= 0 (seed + B < 2**63 - 1)")
    B, seed, T = int(B), int(seed), len(y)
    st, k, p, phi, stat = L1.procedure3(y, bp, float(P.CBAR))
    out = dict(T=T, break_dates=list(bp), B=B, seed=seed, maic_lag=k, p_hat=p,
               phi_hat=[float(x) for x in phi], stationary=stat,
               verdict="ok" if stat else "no verdict", n_inner_valid=None)
    for s in ("mzt", "pt"):
        out[s] = st[s]
        out[f"{s}_cv_asy"] = L1.cv_I(s)
        for f in ("p_value", "reject_p", "cv_sieve", "reject_cv"):
            out[f"{s}_{f}"] = None
    if not stat:
        return out
    null = L1.inner_null3(T, bp, phi, seed + np.arange(B), float(P.CBAR))
    out["n_inner_valid"] = int(np.sum(np.isfinite(null["mzt"])))
    for s in ("mzt", "pt"):
        fin = null[s][np.isfinite(null[s])]
        if np.isfinite(st[s]) and len(fin):
            pv = (1.0 + np.sum(fin <= st[s])) / (B + 1.0)
            cv = float(np.percentile(fin, 5))
            out[f"{s}_p_value"] = float(pv)
            out[f"{s}_reject_p"] = bool(pv < ALPHA)
            out[f"{s}_cv_sieve"] = cv
            out[f"{s}_reject_cv"] = bool(st[s] < cv)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="T50_m1_iid", help="a cell key (default T50_m1_iid)")
    ap.add_argument("--hypothesis", default="null", choices=[h for h, _ in HYPOTHESES])
    ap.add_argument("--replication", type=int, default=0, help="the outer replication r")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="the same computation (it takes seconds), written to "
                         "output/replicate/steps/sieve_size_mc_quick/")
    a = ap.parse_args(argv)
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    cl = {x[0]: x for x in cells()}
    if a.cell not in cl:
        ap.error(f"--cell: one of {', '.join(cl)}")
    if not (0 <= a.replication < R_DEFAULT):
        ap.error(f"--replication: 0, ..., {R_DEFAULT - 1}")
    assert_seeds(R_DEFAULT, a.B)
    t0 = time.time()
    key, T, bp, law, param = cl[a.cell]
    c = dict(HYPOTHESES)[a.hypothesis]
    y = draw_outer(T, law, param, c, np.random.default_rng(seed0(key, a.hypothesis, "out")
                                                           + a.replication))
    res = sieve_test(y, bp, a.B, seed0(key, a.hypothesis, "in") + INNER_STRIDE * a.replication)
    rec = dict(cell=key, hypothesis=a.hypothesis, c=c, replication=a.replication,
               error_law=law, param=list(param), result=res)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, EXAMPLE_NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[sieve_size_mc] {key} {a.hypothesis} r = {a.replication}: MZ_t {res['mzt']!r} "
          f"(p {res['mzt_p_value']!r}), P_T {res['pt']!r} (p {res['pt_p_value']!r}), "
          f"p_hat {res['p_hat']}; wrote {out_dir} ({time.time() - t0:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
