#!/usr/bin/env python3
"""The five unit-root statistics in finite samples (Section 4.3; Table S2 and Section S3.4 of
the supplement), by simulation from the kernel
(kernel_numba.mstats_nb returns MZ_a, MSB, MZ_t, P_T and MPT on the same draw), at
cbar = -7, and P_T and MPT a second time at the design's tangency point (pt_h, mpt_h: a
second mstats_nb call on the same series at that cbar).

TANGENCY POINT of a design: at T = 50, the design's own exact tangency point (cbar_half
of reference/theory/designs/general_designs.csv, mlb/general_designs.py); at T = 100, the
cell mean of the exact surface of tangency points of Panel A of Table 1 (mlb/pt_rule.configurations,
i.e. rule_comparison's cbarbar) at the design's m. The source of each tangency point is
recorded in five_stats_mc.json (tangency_points) and in the column cbar_source of
five_stats_mc_cv.csv.

DESIGNS (64). At T = 50 the 58 designs of mlb/general_designs.designs(50): the constant, the
53 break configurations m = 1, ..., 5 of the calibration lattice and the equispaced designs
m = 2, ..., 5 (lambda_j = j/(m+1); the equispaced m = 0 and m = 1 are the lattice's constant
and lambda = 1/2), keys T50_<key> (T50_const, T50_m1_0.500, ..., T50_eq5), dates
break_dates(50, lambda). At T = 100 the equispaced designs m = 0, ..., 5, keys T100_m<m>,
dates mlb/break_dates.break_dates(100, lambda). Variance:
s2_Delta (mstats_nb code 0) and s2_AR with the MAIC lag, k <= 12 (code 1), both on the same
draw. Errors v_t (e_t i.i.d. N(0, 1), stationary start), with the generator of the sieve
Monte Carlo (mlb/sieve_size_mc.draw_outer): iid; ar1 0.5 (v_0 = z / sqrt(1 - 0.25)); ma1
-0.5 and ma1 -0.8 (v_t = e_t + psi e_{t-1}, e_0 = z). u_t = (1 + c/T) u_{t-1} + v_t,
u_0 = 0, y_t = Z_t' theta + u_t with theta = 0 (the statistics are invariant to theta),
c in {0, -7, -10}: 64 designs x 4 error laws x 3 values of c = 768 cells.

CRITICAL VALUES. Each statistic at its own 5% critical value under i.i.d. innovations at the
same design and estimator (c = 0): with s2_Delta, P_T, MPT, MZ_a and MSB at -7 and P_T, MPT
at the tangency point take the exact value (mlb/pt_exact.py: pt_exact.quantile on
pt_exact.forms at the arm's cbar, computed here for these designs), MZ_t a simulated one;
with s2_AR all seven are simulated. A simulated value is the 5% point (numpy percentile,
linear) of R_CV draws of an independent stream (i.i.d., c = 0, the design), both estimators
on the same draws. The column source of five_stats_mc_cv.csv reads "simulated",
"exact (pt_exact)" (at -7) or "exact (pt_exact at the tangency point)". Decision:
statistic < critical value (all five reject for small values).

PER CELL (design x errors x c x estimator; R replications): the seven rejection rates
with binomial standard errors; for each of the 21 pairs of the seven columns the frequency
with which A rejects and B does not, and B rejects and A does not (the seven columns
mza, msb, mzt, pt, mpt, pt_h, mpt_h); the Spearman correlation of MZ_t with MZ_a, of P_T
with MPT and of pt with pt_h; draws the kernel flags (ok = 0 in either call) are counted
(n_nan) and excluded. No size adjustment.

SEEDS. One position per (design, errors, c) draw stream and one per design for its
critical-value stream; seed0 = BASE + STRIDE * position; replication r: default_rng(seed0 +
r), the normals of draw_outer. The designs T100_m0, T100_m1 and T100_m2 draw the items
k|cell|<design>|<errors>|<c> and k|cv|<design> of mlb/app_seeds.REGISTRY (positions
1977-2012 and 2196-2198 of mlb/app_seeds_extra.csv), which this simulation drew before at
these designs; the registry's other k|... items (positions 1941-1976, 2013-2195 and
2199-2213: designs at T = 52) are no longer drawn and keep their positions. Every other
design draws the positions of mlb/general_seeds (producer five_stats_mc, positions 10000 on):
its work items, general_items(), are the cells of each such design in the order of cells()
followed by its critical-value stream, design by design in the order of designs(): 793
items, positions 10000-10792.

RESUMABLE (mlb/_resume.py): one checkpoint per critical-value stream and per (design,
errors, c) cell, named by its R (a quick run and a full run share a work folder without
mixing), in --work (default output/replicate/steps/five_stats_mc_work/<fingerprint>); at
most 8 processes. --designs K,... runs a subset of the designs into the same work folder
(the outputs then hold the subset only; a later run of all designs reads its checkpoints).

COST. About 3e-4 s (T = 50) to 4.5e-4 s (T = 100) per replication, both estimators and both
calls (--measure-cost prints the measured values and an estimate): 256 million replications
(64 critical-value streams of R_cv = 1,000,000 and 768 cells of R = 250,000), about 25-30
CPU hours, about 3.5 hours at 8 processes; --quick about 3 minutes at 8 processes.

QUICK (--quick): a head run of the whole pipeline (draws, critical values, aggregation, the
three files): the same seeds, R = QUICK_R = 2,000 replications per cell and R_cv =
QUICK_R_CV = 4,000 per critical-value stream (the first draws of each stream of the full
run), written to output/replicate/steps/five_stats_mc_quick/ (or --out-dir).

Outputs (output/replicate/steps/five_stats_mc/, or --out-dir): five_stats_mc.csv (one row
per cell and estimator), five_stats_mc_cv.csv (the critical values and their source),
five_stats_mc.json (the run record).

    python mlb/five_stats_mc.py [--R N] [--R-cv N] [--jobs 8] [--measure-cost]
    python mlb/five_stats_mc.py --quick [--jobs 8]
"""
import argparse
import csv
import io
import itertools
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
from scipy import stats as sstats  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import pt_exact as PE  # noqa: E402
from mlb import sieve_size_mc as SM  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import general_designs as GD  # noqa: E402
from mlb import general_seeds as GS  # noqa: E402
from mlb import envelope_exact as EX  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

# the registry items of this simulation (positions()) lie between the application's 1,793
# items and the registry's first free position, 2790
assert A.FIRST_FREE == 2790, "mlb/app_seeds_extra.csv changed: check these positions first"

CBAR = -7.0
KMAX = 12
# T = 50: the designs of mlb/general_designs.designs(50); T = 100: the equispaced designs
# M_GENERIC (lambda_j = j/(m+1), m = 0, ..., 5)
T_LIST = (50, 100)
M_GENERIC = {m: GD.equispaced(m) for m in range(GD.M_MAX + 1)}
LAWS = (("iid", ()), ("ar1", (0.5,)), ("ma1", (-0.5,)), ("ma1", (-0.8,)))
CS = (0.0, -7.0, -10.0)
ESTIMATORS = (("s2_delta", 0), ("s2_ar", 1))
# STATS: the five of mstats_nb at -7, then P_T and MPT at the tangency point (pt_h, mpt_h);
# EXACT: the columns whose 5% critical value is exact with s2_Delta
STATS = ("mza", "msb", "mzt", "pt", "mpt", "pt_h", "mpt_h")
EXACT = ("pt", "mpt", "mza", "msb", "pt_h", "mpt_h")
ALPHA = 0.05
PRODUCER = "five_stats_mc"      # the block of mlb/general_seeds
R_DEFAULT, R_CV_DEFAULT = 250_000, 1_000_000
OUT = os.path.join(ROOT, "output", "replicate", "steps", "five_stats_mc")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "five_stats_mc_quick")
QUICK_R, QUICK_R_CV = 2000, 4000
COMPUTE_FUNCTIONS = ("designs", "cells", "_label", "_registry_positions", "general_items",
                     "positions", "tangency_points", "draw_stats", "cv_unit", "cell_unit", "_law_key",
                     "_unit_name", "_worker", "_ranges", "main")
COMPUTE_PARAMETERS = ("CBAR", "KMAX", "T_LIST", "M_GENERIC", "LAWS", "CS", "ESTIMATORS",
                      "STATS", "EXACT", "ALPHA", "PRODUCER")


def designs():
    """[(key, T, dates)]: the 58 designs at T = 50 (mlb/general_designs.designs(50), key
    T50_<key>), then the equispaced designs m = 0, ..., 5 at T = 100 (key T100_m<m>)."""
    out = []
    for T in T_LIST:
        if T == GD.T_DESIGN:
            out += [(f"T{T}_{k}", T, tuple(d)) for k, _kind, _m, _lam, d in GD.designs(T)]
        else:
            out += [(f"T{T}_m{m}", T, tuple(break_dates(T, lam))) for m, lam in M_GENERIC.items()]
    return out


def tangency_points():
    """{design key: (cbar_half used, source)}: see the module docstring."""
    from mlb import pt_rule as PR
    out = {}
    eq = {(c["m"], c["T"]): c["rules"]["cell_mean"] for c in PR.configurations() if c["kind"] == "equispaced"}
    own = GD.read()
    for key, T, bp in designs():
        if T == GD.T_DESIGN:
            r = own[key[len(f"T{T}_"):]]
            assert r["T"] == T and r["break_pos"] == tuple(bp), key
            out[key] = (r["cbar_half"], "own cbar_half (general_designs.csv)")
        else:
            out[key] = (eq[(len(bp), T)], "cell mean of Table 1 (rule_comparison)")
    return out


def cells():
    """[(design key, T, dates, law, param, c)]."""
    return [(k, T, bp, law, prm, c) for k, T, bp in designs() for law, prm in LAWS for c in CS]


def _law_key(law, prm):
    return law if not prm else f"{law}{prm[0]!r}"


def _label(key):
    """The item name of a positions() key: k|cell|<design>|<errors>|<c> or k|cv|<design>."""
    return f"k|cell|{key[1]}|{key[2]}|{key[3]!r}" if key[0] == "cell" else f"k|cv|{key[1]}"


def _registry_positions():
    """{key: position} of the items k|... of mlb/app_seeds.REGISTRY (drawn by this simulation
    before: the designs T100_m0, T100_m1, T100_m2 and the designs at T = 52)."""
    out = {}
    for p, it in enumerate(A.REGISTRY):
        f = it.split("|")
        if f[0] == "k":
            key = ("cell", f[2], f[3], float(f[4])) if f[1] == "cell" else ("cv", f[2])
            assert _label(key) == it, it
            out[key] = p
    assert A.N_APPLICATION <= min(out.values()) and max(out.values()) < A.FIRST_FREE
    return out


def general_items():
    """The work items of the designs without a registry item, in their fixed order: design by
    design (the order of designs()), its cells in the order of cells(), then its
    critical-value stream (item names as _label writes them); item i draws position
    mlb/general_seeds.position('five_stats_mc', i)."""
    reg = _registry_positions()
    out = []
    for k, _T, _bp in designs():
        keys = [("cell", k, _law_key(law, prm), c) for law, prm in LAWS for c in CS] + [("cv", k)]
        new = [key for key in keys if key not in reg]
        assert len(new) in (0, len(keys)), k
        out += [_label(key) for key in new]
    return out


def positions():
    """{('cell', design, law key, c) | ('cv', design): position}: the registry's items
    (_registry_positions; the designs at T = 52 among them, no longer drawn), then the
    general items at their mlb/general_seeds positions."""
    pos = _registry_positions()
    for it, p in GS.positions(PRODUCER, general_items()).items():
        f = it.split("|")
        pos[("cell", f[2], f[3], float(f[4])) if f[1] == "cell" else ("cv", f[2])] = p
    assert len(set(pos.values())) == len(pos)
    need = [("cell", k, _law_key(law, prm), c) for k, _T, _bp, law, prm, c in cells()]
    assert all(key in pos for key in need + [("cv", k) for k, _T, _bp in designs()])
    return pos


def draw_stats(T, bp, law, prm, c, seed0, n, cbar_h):
    """(n, 2, 7): the five statistics at -7 and P_T, MPT at cbar_h, both estimators, on
    replications seed0 + r (NaN in the row of an estimator if either call flags ok = 0)."""
    Z = KN.build_z_nb(T, np.asarray(bp, dtype=np.int64))
    out = np.full((n, 2, 7), np.nan)
    for r in range(n):
        y = SM.draw_outer(T, law, prm, c, np.random.default_rng(seed0 + r))
        for j, (_e, code) in enumerate(ESTIMATORS):
            o = KN.mstats_nb(y, Z, CBAR, code, KMAX)
            h = KN.mstats_nb(y, Z, float(cbar_h), code, KMAX)
            if o[5] > 0.5 and h[5] > 0.5:
                out[r, j, :5] = o[:5]
                out[r, j, 5], out[r, j, 6] = h[3], h[4]
    return out


def cv_unit(job):
    """The critical values of one design: exact (mlb/pt_exact.py) and simulated."""
    key, T, bp, R_cv, cbar_h = job[:5]
    seed0 = A.BASE + A.STRIDE * positions()[("cv", key)]
    X = draw_stats(T, bp, "iid", (), 0.0, seed0, R_cv, cbar_h)
    Fs = {False: PE.forms(T, bp), True: PE.forms(T, bp, cbar=cbar_h)}
    L0 = EX._Lc(0.0, T)
    out = {}
    for j, (est, _code) in enumerate(ESTIMATORS):
        for s, st in enumerate(STATS):
            x = X[:, j, s]
            sim = float(np.percentile(x[np.isfinite(x)], 5))
            ex = (PE.quantile(Fs[st.endswith("_h")], L0, st.replace("_h", ""), "s2_delta", ALPHA, T)
                  if est == "s2_delta" and st in EXACT else None)
            out[f"{est}|{st}"] = dict(cv=ex if ex is not None else sim,
                                      source=("exact (pt_exact at the tangency point)" if st.endswith("_h") else
                                              "exact (pt_exact)") if ex is not None else "simulated",
                                      simulated=sim, exact=ex,
                                      n_nan=int(np.sum(~np.isfinite(x))))
    return out


def cell_unit(job):
    key, T, bp, law, prm, c, R, cvs, cbar_h = job[:9]
    seed0 = A.BASE + A.STRIDE * positions()[("cell", key, _law_key(law, prm), c)]
    X = draw_stats(T, bp, law, prm, c, seed0, R, cbar_h)
    out = {}
    for j, (est, _code) in enumerate(ESTIMATORS):
        ok = np.all(np.isfinite(X[:, j]), axis=1)
        n = int(ok.sum())
        Y = X[ok, j]
        rej = {st: Y[:, s] < cvs[f"{est}|{st}"] for s, st in enumerate(STATS)}
        d = dict(n=n, n_nan=R - n)
        for st in STATS:
            p = float(rej[st].mean())
            d[f"rej_{st}"], d[f"rej_{st}_se"] = p, float(np.sqrt(p * (1 - p) / n))
        for a, b in itertools.combinations(STATS, 2):
            d[f"{a}_not_{b}"] = float(np.mean(rej[a] & ~rej[b]))
            d[f"{b}_not_{a}"] = float(np.mean(rej[b] & ~rej[a]))
        i = {st: s for s, st in enumerate(STATS)}
        d["spearman_mzt_mza"] = float(sstats.spearmanr(Y[:, i["mzt"]], Y[:, i["mza"]])[0])
        d["spearman_pt_mpt"] = float(sstats.spearmanr(Y[:, i["pt"]], Y[:, i["mpt"]])[0])
        d["spearman_pt_pt_h"] = float(sstats.spearmanr(Y[:, i["pt"]], Y[:, i["pt_h"]])[0])
        out[est] = d
    return out


def _unit_name(kind, args):
    """A checkpoint name that encodes every argument of the unit: the critical values and
    the tangency point a cell is computed against included (hashed)."""
    import hashlib
    if kind == "cv":
        return f"cv__{args[0]}__R{args[3]}__h{args[4]!r}"
    tag = hashlib.sha256(json.dumps([args[7], args[8]], sort_keys=True).encode()).hexdigest()[:16]
    return f"cell__{args[0]}__{_law_key(args[3], args[4])}__c{args[5]!r}__R{args[6]}__{tag}"


def _worker(job):
    kind, args, work, fp = job
    W = _resume.Work(work, fp)
    name = _unit_name(kind, args)
    got = W.load(name)
    if got is not None:
        return kind, args, got, True
    KN.warm_up_numba(kmax=KMAX)
    res = PE._plain(cv_unit(args) if kind == "cv" else cell_unit(args))
    W.save(name, res)
    return kind, args, res, False


def measure_cost(n=2000):
    """Seconds per replication (both estimators) at T = 50 and 100, iid, ar1 and ma1."""
    KN.warm_up_numba(kmax=KMAX)
    out = {}
    for T, law, prm in ((50, "iid", ()), (100, "ar1", (0.5,)), (100, "ma1", (-0.8,))):
        bp = tuple(break_dates(T, (1 / 3, 2 / 3)))
        t0 = time.perf_counter()
        draw_stats(T, bp, law, prm, 0.0, 12345, n, -9.0)
        out[f"T{T}_{_law_key(law, prm)}"] = (time.perf_counter() - t0) / n
    return out


def _ranges(ps):
    """[[first, last], ...]: the runs of consecutive positions of a sorted list."""
    out = []
    for p in ps:
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return out


def _csv(path, rows):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=R_DEFAULT)
    ap.add_argument("--R-cv", type=int, default=R_CV_DEFAULT)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/five_stats_mc (with --quick: "
                         "output/replicate/steps/five_stats_mc_quick)")
    ap.add_argument("--work", default=None)
    ap.add_argument("--designs", default=None, help="comma-separated design keys (tests)")
    ap.add_argument("--measure-cost", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help=f"head run: the same seeds, R = {QUICK_R}, R_cv = {QUICK_R_CV} "
                         "(sets --R and --R-cv)")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick:
        a.R, a.R_cv = QUICK_R, QUICK_R_CV
    if a.out_dir is None:
        a.out_dir = OUT_QUICK if a.quick else OUT
    if a.measure_cost:
        c = measure_cost()
        per_T = {50: c["T50_iid"], 100: (c["T100_ar10.5"] + c["T100_ma1-0.8"]) / 2}
        est = (sum(per_T[T] * a.R for _k, T, *_r in cells())
               + sum(per_T[T] * a.R_cv for _k, T, _bp in designs()))
        print(json.dumps(dict(seconds_per_replication=c, n_cells=len(cells()),
                              n_designs=len(designs()), estimate_cpu_seconds=est,
                              estimate_wall_seconds_at_jobs=est / a.jobs, jobs=a.jobs), indent=1))
        return 0
    assert a.R <= A.STRIDE and a.R_cv <= A.STRIDE
    mod = sys.modules[__name__]
    files = PE.FILES + tuple(os.path.join(ROOT, p) for p in (
        "mlb/pt_exact.py", "mlb/sieve_size_mc.py", "mlb/app_seeds.py", "mlb/general_seeds.py",
        "mlb/general_designs.py", "mlb/pt_rule.py", "mlb/rule_comparison.py")) + (
        GD.FILE, PE.SURFACE)
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, files)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "five_stats_mc_work", fp)
    W = _resume.Work(work, fp)
    t0 = time.time()
    HP = W.load("tangency_points")
    if HP is None:
        HP = {k: list(v) for k, v in tangency_points().items()}
        W.save("tangency_points", HP)
    keep = set(a.designs.split(",")) if a.designs else None
    D = [d for d in designs() if keep is None or d[0] in keep]
    C = [c for c in cells() if keep is None or c[0] in keep]
    print(f"[five_stats_mc] {len(D)} designs, {len(C)} cells, R = {a.R}, R_cv = {a.R_cv}, "
          f"{a.jobs} processes; checkpoints in {work}", flush=True)
    got = PE._pool_map(_worker, [("cv", (k, T, bp, a.R_cv, HP[k][0]), work, fp) for k, T, bp in D],
                       a.jobs, "five_stats_mc cv")
    CV = {args[0]: res for _k, args, res, _ in got}
    t_cv = time.time() - t0
    jobs = [("cell", (k, T, bp, law, prm, c, a.R, {e: v["cv"] for e, v in CV[k].items()}, HP[k][0]),
             work, fp)
            for k, T, bp, law, prm, c in C]
    got2 = PE._pool_map(_worker, sorted(jobs, key=lambda j: -j[1][1]), a.jobs, "five_stats_mc")
    res = {(args[0], _law_key(args[3], args[4]), args[5]): r for _k, args, r, _ in got2}
    pos = positions()
    rows = []
    for k, T, bp, law, prm, c in C:
        for est, _code in ESTIMATORS:
            r = res[(k, _law_key(law, prm), c)][est]
            rows.append(dict(design=k, T=T, m=len(bp), break_pos="|".join(map(str, bp)), cbar_h=HP[k][0],
                             errors=_law_key(law, prm), c=c, estimator=est, R=a.R,
                             seed0=A.BASE + A.STRIDE * pos[("cell", k, _law_key(law, prm), c)],
                             **{f"cv_{st}": CV[k][f"{est}|{st}"]["cv"] for st in STATS},
                             **r))
    cvrows = [dict(design=k, T=T, break_pos="|".join(map(str, bp)), estimator=est, statistic=st,
                   cbar=HP[k][0] if st.endswith("_h") else CBAR,
                   cbar_source=HP[k][1] if st.endswith("_h") else "-7",
                   cv=CV[k][f"{est}|{st}"]["cv"], source=CV[k][f"{est}|{st}"]["source"],
                   simulated=CV[k][f"{est}|{st}"]["simulated"],
                   exact=CV[k][f"{est}|{st}"]["exact"] if CV[k][f"{est}|{st}"]["exact"] is not None else "",
                   n_nan=CV[k][f"{est}|{st}"]["n_nan"], R_cv=a.R_cv,
                   seed0=A.BASE + A.STRIDE * pos[("cv", k)])
              for k, T, bp in D for est, _c in ESTIMATORS for st in STATS]
    os.makedirs(a.out_dir, exist_ok=True)
    _csv(os.path.join(a.out_dir, "five_stats_mc.csv"), rows)
    _csv(os.path.join(a.out_dir, "five_stats_mc_cv.csv"), cvrows)
    drawn = sorted({pos[("cell", k, _law_key(law, prm), c)] for k, _T, _bp, law, prm, c in C}
                   | {pos[("cv", k)] for k, _T, _bp in D})
    rec = dict(fingerprint=fp, R=a.R, R_cv=a.R_cv, n_designs=len(D), n_cells=len(C), tangency_points=HP,
               positions=dict(app_seeds=_ranges([p for p in drawn if p < GS.FIRST]),
                              general_seeds=_ranges([p for p in drawn if p >= GS.FIRST])),
               seconds_cv=t_cv, wall_seconds=time.time() - t0,
               read_from_checkpoints=sum(1 for g in got + got2 if g[3]))
    with open(os.path.join(a.out_dir, "five_stats_mc.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[five_stats_mc] wrote {a.out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
