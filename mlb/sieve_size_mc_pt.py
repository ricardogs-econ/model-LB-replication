#!/usr/bin/env python3
"""The nested Monte Carlo of the sieve procedure (Section 5, Table 3): MZ_t, P_T and
MZ_alpha at cbar = -7, and P_T at the cell's tangency point, under the asymptotic
critical values (rule I) and the sieve bootstrap (rule II), on the same outer and inner
draws. The design, the procedure and the seeds are mlb/sieve_size_mc.py's (the 36 cells:
generic at T = 50 and 100, then design E; the hypotheses; the seed positions of
sieve_size_mc.seed_items; R, B and the blocks), and so are the kernel calls.

THE TANGENCY-POINT ARM (pt_h). A second mstats call on the same series (outer and every inner
one) at cbar_h, the cell's tangency point: for the generic cells, the cbar_half of the
cell's own configuration, envelope_exact.tangency_point(T, lambda) with its defaults
(the exact surface's); for the design E cells, cbar_half of the design in
reference/application/main/cbar_half_configs.csv (matched on the break dates). The MAIC
lag order and the sieve do not depend on cbar (the lag comes from the OLS-detrended
series; the sieve from the LB residual); s2_AR at that lag is estimated, as mstats does,
on the series GLS-detrended at the call's cbar.

ONE CALL, THREE STATISTICS. The procedure calls ppp_application.kernels()['mstats'] once
per series (outer and inner), exactly as sieve_size_mc.procedure and inner_null do, and
keeps MZ_t (out[2]), P_T (out[3]) and MZ_alpha (out[0]) of that call (s2_AR with the MAIC
lag, cbar = -7; NaN when the kernel's ok flag is 0), and P_T of the call at cbar_h. Everything else (the MAIC lag, the
sieve, the no-verdict event, the inner generator and its seeds) is sieve_size_mc's code,
called, not copied: draw_outer, seed0, assert_seeds, cells, row.

DECISIONS per outer replication, for S in {MZ_t, P_T, MZ_alpha, P_T at cbar_h} (all reject
for small values): (I_S) S < CV_I[S] (MZ_t -1.98, the application's CV_ASY; P_T 3.26, ERS
1996 Table I, T = infinity; MZ_alpha -8.1, Ng and Perron 2001 Table 1; none for pt_h, which
has no asymptotic critical value); (II_S) inner p-value
(1 + #{S* <= S}) / (B + 1) < 0.05, an inner NaN counting as not <= S; a no-verdict
(non-stationary phi_hat) is no rejection; (II_app_S) S below the 5% percentile of the
finite inner S* (the application's rule). The MZ_t columns are written by sieve_size_mc.row
from the same arrays.

Outputs (--out-dir, default output/replicate/steps/sieve_size_mc_pt/; with --quick
output/replicate/steps/sieve_size_mc_pt_quick/): sieve_size_mc_pt.csv (one row per
(cell, hypothesis): the MZ_t columns, in the order sieve_size_mc.row returns them, then the
P_T and MZ_alpha columns, the paired differences II - I with their se, and the
disagreements of P_T and MZ_t under rules I and II in each direction), sieve_size_mc_pt.json
(the run record).

RESUMABLE: blocks of sieve_size_mc.BLOCK = 1,000 outer replications (the last block of a
smaller R is short), npz, fsync'd and renamed, under --work (default
output/replicate/steps/sieve_size_mc_pt_work/<fingerprint>); at most 8 processes. The
inputs of cbar_h (mlb/envelope_exact.py, cbar_half_configs.csv) and the half points
themselves are recorded in the work folder (INPUTS.json) on the first launch and must be
equal on a relaunch (a resume never mixes two values of cbar_h). The full grid (R = 5,000,
B = 999, 36 cells x 2 hypotheses) takes about 33 CPU hours, about 4.1 hours at 8 processes;
the generic cells at T = 50 alone (--cells, 9 cells) about 7 CPU hours, under 1 hour at 8
processes. --cells K,... runs a subset of the cells (the rows of those cells, in the order of
sieve_size_mc.cells; the run record holds the half points of every cell).

    python mlb/sieve_size_mc_pt.py [--R 5000] [--B 999] [--jobs 8] [--cells K,...]
    python mlb/sieve_size_mc_pt.py --quick [--jobs 8]   # the head run: R = 20 outer
                                     # replications (the first 20 of every stream), B = 999
"""
import argparse
import csv
import hashlib
import inspect
import io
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

from mlb import sieve_size_mc as SM  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402
from mlb import ppp_application as P  # noqa: E402
from mlb import ppp_sieve as SV  # noqa: E402

STATS = {"mzt": 2, "pt": 3, "mza": 0}               # index in the kernel's output (cbar -7)
CV_I = {"mzt": None, "pt": 3.26, "mza": -8.1}       # None: P.CV_ASY (-1.98)
ALL = ("mzt", "pt", "mza", "pt_h")                  # pt_h: P_T of the call at cbar_h
SUF = {"mzt": "", "pt": "_pt", "mza": "_mza", "pt_h": "_pth"}
# cbar_half of the application's break configurations at T = 52, among them the break dates
# of the design E cells (the only rows read here)
CONFIGS = os.path.join(ROOT, "reference", "application", "main", "cbar_half_configs.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_mc_pt")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_mc_pt_quick")
QUICK_R = 20                                        # --quick: outer replications
CSV_NAME, JSON_NAME = "sieve_size_mc_pt.csv", "sieve_size_mc_pt.json"
WORK_ENV = "SIEVE_SIZE_MC_PT_WORK"
COMPUTE_FUNCTIONS = ("tangency_points", "procedure3", "inner_null3", "run_block3")
COMPUTE_PARAMETERS = ("STATS", "CV_I", "ALL", "SUF")


def tangency_points():
    """{cell key: cbar_h}: see the module docstring."""
    from mlb import envelope_exact as EXm
    byb = {}
    with open(CONFIGS, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            byb[tuple(int(x) for x in r["break_pos"].split("|"))] = float(r["cbar_half"])
    out, cache = {}, {}
    for key, T, bp, law, _prm in SM.cells():
        if key.startswith("E_"):
            out[key] = byb[tuple(bp)]
        else:
            m = len(bp)
            if (T, m) not in cache:
                lam = SM.M_GENERIC[m]
                assert tuple(SM.break_dates(T, lam)) == tuple(bp)
                cache[(T, m)] = float(EXm.tangency_point(T, lam)[0])
            out[key] = cache[(T, m)]
    return out


def cv_I(s):
    return P.CV_ASY if CV_I[s] is None else CV_I[s]


def procedure3(y, bp, cbar_h):
    """sieve_size_mc.procedure with the three statistics of its mstats call and P_T of a
    second call at cbar_h."""
    K, _ = P.kernels()
    T = len(y)
    Z = K["build_z"](T, np.asarray(bp, dtype=np.int64))
    out = K["mstats"](np.asarray(y, dtype=np.float64), Z, float(P.CBAR),
                      K["method_code"]["maic"], P.KMAX)
    st = {s: (float(out[i]) if out[5] > 0.5 else float("nan")) for s, i in STATS.items()}
    oh = K["mstats"](np.asarray(y, dtype=np.float64), Z, float(cbar_h),
                     K["method_code"]["maic"], P.KMAX)
    st["pt_h"] = float(oh[3]) if oh[5] > 0.5 else float("nan")
    k = int(KN.maic_select_k_nb(KN.ols_detrend_nb(np.asarray(y, dtype=np.float64), Z),
                                P.KMAX))
    u = SV.null_residual(y, bp)
    p, _ = SV.bic_order(u)
    fit = SV.sieve_fit(u, p, P.START_YEAR)
    return st, k, p, np.asarray(fit["phi"], dtype=float), bool(fit["stationary"])


def inner_null3(T, bp, phi, seeds, cbar_h):
    """sieve_size_mc.inner_null with the three statistics of each mstats call, and P_T of
    a second call at cbar_h on the same inner series."""
    K, gen = P.kernels()
    Z = K["build_z"](T, np.asarray(bp, dtype=np.int64))
    mc = K["method_code"]["maic"]
    phi = np.asarray(phi, dtype=np.float64)
    out = {s: np.full(len(seeds), np.nan) for s in ALL}
    for i, s in enumerate(seeds):
        eps = np.random.default_rng(int(s)).standard_normal(T + P.BURN)
        y = gen(T, P.BURN, 0.0, phi, eps)
        o = K["mstats"](y, Z, float(P.CBAR), mc, P.KMAX)
        if o[5] > 0.5:
            for st, j in STATS.items():
                out[st][i] = o[j]
        oh = K["mstats"](y, Z, float(cbar_h), mc, P.KMAX)
        if oh[5] > 0.5:
            out["pt_h"][i] = oh[3]
    return out


def run_block3(cell, hyp, c, r0, r1, B, cbar_h):
    """sieve_size_mc.run_block's arrays (mz, maic, p_hat, nv, p_II, b_valid, rej_app) and
    the same for P_T, MZ_alpha and P_T at cbar_h (suffixes _pt, _mza, _pth)."""
    key, T, bp, law, param = cell
    s_out, s_in = SM.seed0(key, hyp, "out"), SM.seed0(key, hyp, "in")
    n = r1 - r0
    names = ["maic", "p_hat", "nv", "b_valid"] + [f"{a}{s}" for s in SUF.values()
                                                 for a in ("mz", "p_II", "rej_app")]
    res = {k: np.full(n, np.nan) for k in names}
    suf = SUF
    for i, r in enumerate(range(r0, r1)):
        y = SM.draw_outer(T, law, param, c, np.random.default_rng(s_out + r))
        st, k, p, phi, stat = procedure3(y, bp, cbar_h)
        res["maic"][i], res["p_hat"][i] = k, p
        for s in ALL:
            res["mz" + suf[s]][i] = st[s]
        res["nv"][i] = 0.0 if stat else 1.0
        if not stat:
            continue
        null = inner_null3(T, bp, phi, s_in + SM.INNER_STRIDE * r + np.arange(B), cbar_h)
        res["b_valid"][i] = int(np.sum(np.isfinite(null["mzt"])))
        for s in ALL:
            fin = null[s][np.isfinite(null[s])]
            if np.isfinite(st[s]) and len(fin):
                res["p_II" + suf[s]][i] = (1.0 + np.sum(fin <= st[s])) / (B + 1.0)
                res["rej_app" + suf[s]][i] = 1.0 if st[s] < np.percentile(fin, 5) else 0.0
    return res


def fingerprint():
    import numba
    import scipy
    mod = sys.modules[__name__]
    h = hashlib.sha256(SM.fingerprint().encode())
    with open(os.path.abspath(SM.__file__), "rb") as fh:
        h.update(hashlib.sha256(fh.read()).digest())
    for f in COMPUTE_FUNCTIONS:
        h.update(inspect.getsource(getattr(mod, f)).encode())
    h.update(json.dumps({k: repr(getattr(mod, k)) for k in COMPUTE_PARAMETERS},
                        sort_keys=True).encode())
    h.update(f"numpy {np.__version__} scipy {scipy.__version__} numba {numba.__version__}"
             .encode())
    return h.hexdigest()[:16]


def _unit_path(key, hyp, r0, r1, B):
    return os.path.join(os.environ[WORK_ENV], f"{key}__{hyp}__r{r0}-{r1}__B{B}.npz")


def unit(job):
    cell, hyp, c, r0, r1, B, cbar_h = job
    path = _unit_path(cell[0], hyp, r0, r1, B)
    fp = os.environ.get(WORK_ENV + "_FP")
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fingerprint"]) == fp:
                    return (cell[0], hyp, r0, r1, {k: z[k].copy() for k in z.files
                                                   if k not in ("fingerprint", "seconds")},
                            float(z["seconds"]), True)
        except Exception:  # a damaged or partial file is computed again
            pass
        print(f"[sieve_size_mc_pt] stored block unusable, computed again: {path}", flush=True)
    t0 = time.time()
    res = run_block3(cell, hyp, c, r0, r1, B, cbar_h)
    sec = time.time() - t0
    SM._sync_write(path, lambda fh: np.savez(fh, fingerprint=fp, seconds=sec, **res))
    return cell[0], hyp, r0, r1, res, sec, False


def _share(x, n):
    return SM._share(x, n)


def extra_columns(res, R):
    """The P_T and MZ_alpha columns, the paired differences and the disagreements."""
    nv = res["nv"] > 0.5
    out = {}
    dec = {}
    for s, suf in SUF.items():
        x = res["mz" + suf]
        I = (np.isfinite(x) & (x < cv_I(s))) if s in CV_I else None
        II = np.nan_to_num(res["p_II" + suf], nan=1.0) < SM.ALPHA
        app = np.nan_to_num(res["rej_app" + suf], nan=0.0) > 0.5
        verdict = ~nv & np.isfinite(res["p_II" + suf])
        dec[s] = (I, II)
        if s == "mzt":
            continue
        if I is not None:
            out[f"rej_I_{s}"], out[f"rej_I_{s}_se"] = _share(I.sum(), R)
        out[f"rej_II_{s}"], out[f"rej_II_{s}_se"] = _share(II.sum(), R)
        out[f"rej_II_{s}_given_verdict"], out[f"rej_II_{s}_given_verdict_se"] = _share(
            II[verdict].sum(), int(verdict.sum()))
        out[f"rej_II_app_{s}"], out[f"rej_II_app_{s}_se"] = _share(app.sum(), R)
        out[f"n_nan_outer_{s}"] = int(np.sum(~np.isfinite(x)))
    for s in ("mzt", "pt", "mza"):
        I, II = dec[s]
        if I is None:
            continue
        d = II.astype(float) - I.astype(float)
        out[f"diff_II_minus_I_{s}"] = float(d.mean())
        out[f"diff_II_minus_I_{s}_se"] = float(d.std(ddof=1) / np.sqrt(R))
        out[f"n_I_not_II_{s}"] = int(np.sum(I & ~II))
        out[f"n_II_not_I_{s}"] = int(np.sum(II & ~I))
    for s, rule, j in (("pt", "I", 0), ("pt", "II", 1), ("pt_h", "II", 1)):
        a, b = dec[s][j], dec["mzt"][j]
        out[f"{s}_not_mzt_{rule}"], _ = _share(np.sum(a & ~b), R)
        out[f"mzt_not_{s}_{rule}"], _ = _share(np.sum(b & ~a), R)
        out[f"n_{s}_not_mzt_{rule}"] = int(np.sum(a & ~b))
        out[f"n_mzt_not_{s}_{rule}"] = int(np.sum(b & ~a))
    a, b = dec["pt_h"][1], dec["pt"][1]
    out["n_pt_h_not_pt_II"], out["n_pt_not_pt_h_II"] = int(np.sum(a & ~b)), int(np.sum(b & ~a))
    return {k: (repr(v) if isinstance(v, float) else v) for k, v in out.items()}


def measure_cost(B=SM.B_DEFAULT, n=3):
    """Seconds per outer replication in three cells (warm), with the half arm."""
    cl = {x[0]: x for x in SM.cells()}
    hp = tangency_points()
    run_block3(cl["T50_m0_iid"], "null", 0.0, 0, 1, 5, hp["T50_m0_iid"])
    out = {}
    for key in ("T50_m0_iid", "T100_m2_ma1", "E_SEK_sieve"):
        t0 = time.perf_counter()
        run_block3(cl[key], "null", 0.0, 0, n, B, hp[key])
        out[key] = (time.perf_counter() - t0) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=None,
                    help=f"outer replications (default {SM.R_DEFAULT}; --quick: {QUICK_R})")
    ap.add_argument("--B", type=int, default=SM.B_DEFAULT)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true",
                    help=f"the head run: R = {QUICK_R} (the first {QUICK_R} outer replications "
                         "of every (cell, hypothesis)), the whole pipeline")
    ap.add_argument("--measure-cost", action="store_true")
    a = ap.parse_args(argv)
    if a.quick and a.R is not None and a.R != QUICK_R:
        ap.error(f"--quick runs R = {QUICK_R}; leave out --R")
    R = QUICK_R if a.quick else (a.R if a.R is not None else SM.R_DEFAULT)
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    a.jobs = min(a.jobs, 8)
    SM.assert_seeds(R, a.B)
    if a.measure_cost:
        cost = measure_cost(a.B)
        n_cells = len(SM.cells()) * len(SM.HYPOTHESES)
        t50 = sum(1 for _, T, *_ in SM.cells() if T == 50) * len(SM.HYPOTHESES)
        est = (t50 * cost["T50_m0_iid"] + (n_cells - t50) * cost["T100_m2_ma1"]) * R
        print(json.dumps({"seconds_per_outer": cost, "estimate_cpu_seconds": est,
                          "estimate_wall_seconds_at_jobs": est / a.jobs, "jobs": a.jobs}, indent=1))
        return 0
    cl = SM.cells()
    if a.cells:
        want = set(a.cells.split(","))
        cl = [x for x in cl if x[0] in want]
        assert {x[0] for x in cl} == want, want - {x[0] for x in cl}
    fp = fingerprint()
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_mc_pt_work", fp)
    os.makedirs(work, exist_ok=True)
    marker = os.path.join(work, "FINGERPRINT")
    if os.path.exists(marker):
        have = open(marker, encoding="utf-8").read().strip()
        if have != fp:
            raise SystemExit(f"{work} holds fingerprint {have}, not {fp}")
    else:
        SM._sync_write(marker, lambda fh: fh.write((fp + "\n").encode()))
    os.environ[WORK_ENV], os.environ[WORK_ENV + "_FP"] = work, fp
    inputs = dict(envelope_exact=hashlib.sha256(open(os.path.join(ROOT, "mlb", "envelope_exact.py"), "rb")
                                                .read()).hexdigest(),
                  cbar_half_configs=hashlib.sha256(open(CONFIGS, "rb").read()).hexdigest(),
                  tangency_points={k: repr(v) for k, v in tangency_points().items()})
    ipath = os.path.join(work, "INPUTS.json")
    if os.path.exists(ipath):
        if json.load(open(ipath, encoding="utf-8")) != inputs:
            raise SystemExit(f"{ipath}: the inputs of cbar_h changed since the blocks were computed")
    else:
        SM._sync_write(ipath, lambda fh: fh.write(json.dumps(inputs, indent=1).encode()))
    hp = tangency_points()
    jobs = [j + (hp[j[0][0]],) for j in SM.jobs_for(cl, R, a.B)]
    print(f"[sieve_size_mc_pt] {len(cl)} cells x {len(SM.HYPOTHESES)} hypotheses, R = {R}, "
          f"B = {a.B}, {a.jobs} processes, {len(jobs)} blocks; checkpoints in {work} "
          f"(fingerprint {fp})", flush=True)
    t0 = time.time()
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, u in enumerate(pool.imap_unordered(unit, jobs, chunksize=1), 1):
                got.append(u)
                if i % 8 == 0 or i == len(jobs):
                    print(f"[sieve_size_mc_pt] {i}/{len(jobs)} blocks, {time.time() - t0:.0f} s",
                          flush=True)
    else:
        got = [unit(j) for j in jobs]
    by, secs = {}, {}
    for key, hyp, r0, r1, res, sec, _ in got:
        by.setdefault((key, hyp), []).append((r0, res))
        secs[(key, hyp)] = secs.get((key, hyp), 0.0) + sec
    rows = []
    for cell in cl:
        for hyp, c in SM.HYPOTHESES:
            parts = sorted(by[(cell[0], hyp)], key=lambda x: x[0])
            res = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
            assert len(res["mz"]) == R
            r = SM.row(cell, hyp, c, R, a.B, res)
            r.update(extra_columns(res, R))
            rows.append(r)
    os.makedirs(out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(os.path.join(out_dir, CSV_NAME), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(fingerprint=fp, R=R, B=a.B, jobs=a.jobs, block=SM.BLOCK, tangency_points=hp,
               cv_I={s: cv_I(s) for s in STATS},
               cpu_seconds_per_cell={f"{k}|{h}": v for (k, h), v in secs.items()},
               wall_seconds=time.time() - t0, resumed_blocks=sum(1 for g in got if g[6]))
    with open(os.path.join(out_dir, JSON_NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[sieve_size_mc_pt] wrote {out_dir}; {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
