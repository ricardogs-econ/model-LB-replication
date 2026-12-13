#!/usr/bin/env python3
"""An autoregressive root of 0.8 in four computations of the package, parts (i)-(iv) below
(part (iv): Section 5, Table 3): the same computations as at the roots 0 and 0.5, nothing
else changed.

Only part (iv) is printed and shipped: the rows with an autoregressive root of 0.8 of
Table 3, referred to also in Sections 1, 5 and 7 of the article and Section S3.6 of the
supplement (reference files in reference/serial_dependence/ar1_rho08/). The texts do not
print parts (i)-(iii), and they have no reference files; --part i, ii and iii run and write
their outputs to --out-dir.

(i)   mlb/ar1_size_power.py: MZ_t at -7, arms const (difference-based s^2, against the i.i.d.
      critical value of reference/calibration/tabcv_full_percentiles.csv) and maic (MAIC
      sieve, against its own i.i.d.
      cv at -7, R_CV = 10^6 per cell), T in {60, 100}, m in {0, 1, 2}, c in {0, -7, -10}, R =
      200,000, with rho = 0.8. The producer's own seeds (ar1_size_power.seeds(T, m)): eps_t =
      0.8 eps_{t-1} + e_t with e from default_rng(seed + r), the same e as its rho = 0 and 0.5
      columns (its common random numbers); the draws and the summaries are its _eval_chunk's
      and main's, for rho = 0.8. The maic arm's cv stream is its _cv_chunk, recomputed.
      Output ar1_size_power_rho08.csv. --quick: R_EVAL = 2,000 and R_CV = 10,000 (the first
      replications of both streams).
(ii)  mlb/ar1_recalibration.py (exact): its compute() at rho = 0.8 and rho = 0 on the same
      grid; Delta = cbar_AR - cbar_iid. The two routes to the spectrum must agree within
      ar1_recalibration.EIG_ROUTE_RTOL (as in ar1_recalibration.py), or the part stops.
      Output ar1_recalibration_rho08.csv. --quick runs it whole.
(iii) mlb/asy_size_maic.py: its block_unit, _worker, aggregate and _tables on the sub-grid T
      in {50, 100, 200}, m in {0, 1, 2} with AR(1) errors 0.8 (sieve_size_mc.draw_outer's
      AR(1), stationary start), 20 blocks of 10,000; one stream of its own per cell. Outputs
      asy_size_rho08_rates.csv, asy_size_rho08_quantiles.csv, asy_size_rho08_cells.csv.
      --quick: 20 blocks of 50 (--r-block 50, the first 1,000 replications of every stream).
(iv)  mlb/sieve_size_mc_pt.py (the nested sieve Monte Carlo): cells T in {50, 100}
      (sieve_size_mc.T_GENERIC) x m in {0, 1, 2} (lambda_j = j/(m+1),
      sieve_size_mc.M_GENERIC), keys T<T>_m<m>_ar1_0.8, AR(1) 0.8 errors with the
      stationary start of sieve_size_mc.draw_outer, the null and c = -10, R = 5,000 outer and
      B = 999 inner, MZ_t and P_T under rules I and II (and MZ_alpha and P_T at the cell's
      tangency point, which the procedure computes on the same calls):
      sieve_size_mc_pt.procedure3, inner_null3 and extra_columns, sieve_size_mc.draw_outer,
      the row of sieve_size_mc.row (rebuilt here with these seeds, row4). Its own seeds per
      (cell, hypothesis, outer | inner). Output sieve_size_mc_pt_rho08.csv (one row per cell
      and hypothesis, in the order of the cells). --cells K,... runs a subset of the cells
      (their rows only; the record holds the half points of every cell). --quick: R = 20,
      B = 999.
Each part also writes ar1_rho08_<part>.json, its run record.

SEEDS. (i) and (ii) take no position ((i) is ar1_size_power's own seed scheme, by design;
(ii) draws nothing). (iii) and (iv) (positions()): the items rho08|iii|<cell> (2695-2703)
and rho08|iv|<cell>|<hypothesis>|outer and ...|inner of mlb/app_seeds.REGISTRY
(mlb/app_seeds_extra.csv) for the streams of (iii) and the cells of (iv) at T = 100
(2716-2727); the registry's items 2704-2715 (cells at T = 52) are no longer drawn and keep
their positions. (iv)'s cells at T = 50 draw the positions of mlb/general_seeds (producer
ar1_rho08_iv, general_items(): 12 items, positions 14200-14211).

RESUMABLE: every part checkpoints its chunks or blocks under --work (default
output/replicate/steps/ar1_rho08_work/<part>/<fingerprint>); at most 8 processes. Outputs go
to --out-dir (default output/replicate/steps/ar1_rho08/; with --quick
output/replicate/steps/ar1_rho08_quick/).

    python mlb/ar1_rho08.py --part i   [--jobs 8]     # about 4 minutes at 8 processes
    python mlb/ar1_rho08.py --part ii  [--jobs 8]     # seconds
    python mlb/ar1_rho08.py --part iii [--jobs 8]     # about 2 minutes
    python mlb/ar1_rho08.py --part iv  [--jobs 8] [--cells K,...]   # about 45-75 minutes
    python mlb/ar1_rho08.py --part i|ii|iii|iv --quick [--jobs 8]
"""
import argparse
import csv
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

from mlb import _resume  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import general_seeds as GS  # noqa: E402

OUT = os.path.join(ROOT, "output", "replicate", "steps", "ar1_rho08")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "ar1_rho08_quick")
RHO = 0.8
FIRST_POSITION = 2695
IV_PRODUCER = "ar1_rho08_iv"    # the block of mlb/general_seeds of (iv)'s cells at T = 50
# --quick: (i) the first replications of the eval and cv streams; (iii) 20 blocks of 50;
# (iv) 20 outer replications (B unchanged)
QUICK_R_EVAL, QUICK_R_CV = 2_000, 10_000
QUICK_R_BLOCK = 50
QUICK_R = 20
R_DEFAULT, B_DEFAULT = 5000, 999
COMPUTE_FUNCTIONS = ("positions", "general_items", "eval_chunk", "_unit_i", "part_i", "part_ii", "streams_iii", "part_iii",
                     "cells_iv", "run_block4", "_unit_iv", "row4", "part_iv", "main")
COMPUTE_PARAMETERS = ("RHO", "FIRST_POSITION", "IV_PRODUCER")


def positions():
    """{key: position}: the items rho08|iii|<stream> and rho08|iv|<cell>|<hypothesis>|outer and
    ...|inner of mlb/app_seeds.REGISTRY (positions FIRST_POSITION = 2695 to 2727: (iii), then
    (iv) at T = 52 and 100; those at T = 52 are no longer drawn), then (iv)'s general items at
    their mlb/general_seeds positions."""
    from mlb import sieve_size_mc as SM
    side = {"outer": "out", "inner": "in"}
    pos = {}
    for p, it in enumerate(A.REGISTRY):
        f = it.split("|")
        if f[0] == "rho08":
            pos[("iii", f[2]) if f[1] == "iii" else ("iv", f[2], f[3], side[f[4]])] = p
    assert min(pos.values()) == FIRST_POSITION
    assert [k[1] for k in pos if k[0] == "iii"] == [s[0] for s in streams_iii()]
    for it, p in GS.positions(IV_PRODUCER, general_items()).items():
        f = it.split("|")
        pos[("iv", f[2], f[3], side[f[4]])] = p
    assert len(set(pos.values())) == len(pos)
    assert all(("iv", c[0], h, s) in pos for c in cells_iv() for h, _c in SM.HYPOTHESES for s in ("out", "in"))
    return pos


def general_items():
    """(iv)'s (cell, hypothesis, side) streams without an item in mlb/app_seeds.REGISTRY, in
    the order of cells_iv(), the hypotheses and (outer, inner), named
    rho08|iv|<cell>|<hypothesis>|outer and ...|inner; item i draws position
    mlb/general_seeds.position('ar1_rho08_iv', i)."""
    from mlb import sieve_size_mc as SM
    reg = set(A.REGISTRY)
    out = []
    for key, *_r in cells_iv():
        for hyp, _c in SM.HYPOTHESES:
            for s in ("outer", "inner"):
                if f"rho08|iv|{key}|{hyp}|{s}" not in reg:
                    out.append(f"rho08|iv|{key}|{hyp}|{s}")
    return out


def _seed(pos):
    return A.BASE + A.STRIDE * pos


def _npz_unit(path, spec, fp, fn):
    if os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return z["x"], True
        except Exception:  # a damaged checkpoint is computed again
            pass
    x = fn()
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return x, False


def _fp(part, files):
    return _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS,
                               [os.path.join(ROOT, *f.split("/")) for f in files])


def _pool(fn, jl, jobs, tag, t0, every=20):
    got = []
    if jobs > 1 and len(jl) > 1:
        from multiprocessing import Pool
        with Pool(min(jobs, len(jl))) as pool:
            for i, g in enumerate(pool.imap_unordered(fn, jl, chunksize=1), 1):
                got.append(g)
                if i % every == 0 or i == len(jl):
                    print(f"[ar1_rho08 {tag}] {i}/{len(jl)} units, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [fn(j) for j in jl]
    return got


def _wcsv(path, rows, cols=None):
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


# ===================================================================== (i)
def eval_chunk(T, m, r0, r1, rho=RHO):
    """ar1_size_power._eval_chunk's draws and calls at one rho: (n, c, arm) MZ_t at -7."""
    from mlb import ar1_size_power as AS
    from mlb import kernel_numba as kn
    bp = kn.break_pos_from_lambdas(T, AS.lambdas(m))
    Z = kn.build_z_nb(T, bp)
    seed, _ = AS.seeds(T, m)
    out = np.full((r1 - r0, len(AS.CS), len(AS.ARMS)), np.nan)
    for i, r in enumerate(range(r0, r1)):
        eps = AS.make_ar1_eps(np.random.default_rng((seed + r) % (2**63 - 1)), T, rho)
        for b, c in enumerate(AS.CS):
            y = kn.gen_dgp_nb(T, c, eps)
            for k in range(len(AS.ARMS)):
                _, _, mz, _, _, ok = kn.mstats_nb(y, Z, AS.CBAR, kn._METHOD_CODE[AS.ARMS[k]], AS.KMAX)
                if ok > 0.5:
                    out[i, b, k] = mz
    return out


def _unit_i(job):
    kind, T, m, r0, r1, work, fp = job
    from mlb import ar1_size_power as AS
    from mlb import kernel_numba as kn
    kn.warm_up_numba(AS.KMAX)
    path = os.path.join(work, f"T{T}_m{m}_{kind}_{r0:07d}_{r1:07d}.npz")
    fn = (lambda: eval_chunk(T, m, r0, r1)) if kind == "eval" else (lambda: AS._cv_chunk(T, m, r0, r1))
    x, res = _npz_unit(path, repr((kind, T, m, r0, r1, AS.seeds(T, m), RHO)), fp, fn)
    return (kind, T, m, r0), x, res


def part_i(jobs, work, fp, out_dir, t0, r_eval=None, r_cv=None):
    """The size and power at rho = 0.8 (ar1_size_power_rho08.csv); r_eval and r_cv (default
    ar1_size_power.R_EVAL and R_CV) take the first replications of the two streams."""
    from mlb import ar1_size_power as AS
    r_eval = AS.R_EVAL if r_eval is None else r_eval
    r_cv = AS.R_CV if r_cv is None else r_cv
    jl = []
    for m in AS.MS:
        for T in AS.TS:
            jl += [("eval", T, m, r, min(r + AS.CH_EVAL, r_eval), work, fp) for r in range(0, r_eval, AS.CH_EVAL)]
            jl += [("cv", T, m, r, min(r + AS.CH_CV, r_cv), work, fp) for r in range(0, r_cv, AS.CH_CV)]
    jl.sort(key=lambda j: -j[1])
    got = _pool(_unit_i, jl, jobs, "i", t0)
    res = {k: x for k, x, _r in got}
    reference = AS.tabcv()
    rows = []
    for m in AS.MS:
        for T in AS.TS:
            ev = np.concatenate([res[("eval", T, m, a)] for a in range(0, r_eval, AS.CH_EVAL)])
            cvn = np.concatenate([res[("cv", T, m, a)] for a in range(0, r_cv, AS.CH_CV)])
            cv_maic = float(np.nanpercentile(cvn, 5))
            for k, arm in enumerate(AS.ARMS):
                for j, c in enumerate(AS.CS):
                    x = ev[:, j, k]
                    cv = reference[(m, T)] if arm == "const" else cv_maic
                    s, n = AS.rate(x, cv)
                    se_bin = (s * (1 - s) / n) ** 0.5
                    if arm == "const":
                        se, se_block, kind = se_bin, "", "binomial (fixed cv)"
                    else:
                        se_b = []
                        for B in AS.BLOCKS:
                            e1 = np.linspace(0, r_eval, B + 1).astype(int)
                            e2 = np.linspace(0, r_cv, B + 1).astype(int)
                            v = [AS.rate(x[e1[b]:e1[b + 1]], float(np.nanpercentile(cvn[e2[b]:e2[b + 1]], 5)))[0]
                                 for b in range(B)]
                            se_b.append(float(np.std(v, ddof=1) / np.sqrt(B)))
                        se_block = max(se_b)
                        if se_block >= se_bin:
                            se, kind = se_block, "blocks (8, 20; cv re-estimated per block)"
                        else:
                            se, kind = se_bin, "binomial (above the block se)"
                    rows.append(dict(T=T, m=m, arm=arm, rho=RHO, c=c, quantity="size" if c == 0.0 else "power",
                                     rate=s, se=se, se_block=se_block, se_kind=kind, n_finite=n))
    rec = dict(part="i", fingerprint=fp,
               chunks_read_from_checkpoints=sum(1 for g in got if g[2]), wall_seconds=time.time() - t0)
    _wcsv(os.path.join(out_dir, "ar1_size_power_rho08.csv"), rows)
    return rec


# ===================================================================== (ii)
def part_ii(jobs, work, fp, out_dir, t0):
    """The tangency point at rho = 0.8 and Delta against rho = 0
    (ar1_recalibration_rho08.csv)."""
    from mlb import ar1_recalibration as AR
    res = AR.compute([(T, m, rho) for rho in (0.0, RHO) for m in AR.MS for T in AR.TS], jobs)
    rows = []
    for m in AR.MS:
        for T in AR.TS:
            r = dict(res[(T, m, RHO)])
            iid = res[(T, m, 0.0)]["cbar_half"]
            r.update(cbar_iid=iid, delta=r["cbar_half"] - iid)
            rows.append(r)
    worst = max(max(r["eig_route_null_rel"], r["eig_route_diag_rel"]) for r in rows)
    rec = dict(part="ii", fingerprint=fp,
               eig_route_max_rel=worst, eig_route_tol=AR.EIG_ROUTE_RTOL,
               max_abs_power_minus_half=max(abs(r["power_at_cbar_half"] - 0.5) for r in rows),
               wall_seconds=time.time() - t0)
    if worst > AR.EIG_ROUTE_RTOL:
        rec["stopped"] = "the two spectrum routes disagree"
        return rec
    _wcsv(os.path.join(out_dir, "ar1_recalibration_rho08.csv"), rows)
    return rec


# ===================================================================== (iii)
def streams_iii():
    from mlb import asy_size_maic as N
    return [(k, m, T, bp, "ar1", (RHO,)) for k, m, T, _lam, bp in N.cells() if T in N.SUB_T and m in N.SUB_M]


def part_iii(jobs, work, fp, out_dir, t0, rb=None):
    """The size of the asymptotic critical values under AR(1) 0.8 errors; rb (default
    asy_size_maic.R_BLOCK) replications per block."""
    from mlb import asy_size_maic as N
    rb = N.R_BLOCK if rb is None else rb
    pos = positions()
    _resume.Work(work, fp)                      # the marker, before the workers start
    sl = streams_iii()
    posmap = {(k, N._law_key(law, prm)): pos[("iii", k)] for k, _m, _T, _bp, law, prm in sl}
    jl = [(k, m, T, bp, law, prm, b, _seed(pos[("iii", k)]), rb, work, fp)
          for k, m, T, bp, law, prm in sl for b in range(N.N_BLOCKS)]
    rec = dict(part="iii", fingerprint=fp)
    got = _pool(N._worker, jl, jobs, "iii", t0)
    R_rows, Q_rows, C_rows, _r, _q = N._tables(sl, got, posmap)
    N._csv(os.path.join(out_dir, "asy_size_rho08_rates.csv"), R_rows)
    N._csv(os.path.join(out_dir, "asy_size_rho08_quantiles.csv"), Q_rows)
    N._csv(os.path.join(out_dir, "asy_size_rho08_cells.csv"), C_rows)
    rec.update(streams=len(sl), positions=[min(posmap.values()), max(posmap.values())],
               blocks_read_from_checkpoints=sum(1 for g in got if g[2]), wall_seconds=time.time() - t0)
    return rec


# ===================================================================== (iv)
def cells_iv():
    from mlb import sieve_size_mc as SM
    out = []
    for T in SM.T_GENERIC:
        for m, lam in SM.M_GENERIC.items():
            out.append((f"T{T}_m{m}_ar1_0.8", T, tuple(SM.break_dates(T, lam)), "ar1", (RHO,)))
    return out


def run_block4(cell, hyp, c, r0, r1, B, cbar_h, s_out, s_in):
    """sieve_size_mc_pt.run_block3 with this module's seeds (its body, the seeds as arguments)."""
    from mlb import sieve_size_mc as SM
    from mlb import sieve_size_mc_pt as L1
    key, T, bp, law, param = cell
    n = r1 - r0
    names = ["maic", "p_hat", "nv", "b_valid"] + [f"{a}{s}" for s in L1.SUF.values() for a in ("mz", "p_II", "rej_app")]
    res = {k: np.full(n, np.nan) for k in names}
    suf = L1.SUF
    for i, r in enumerate(range(r0, r1)):
        y = SM.draw_outer(T, law, param, c, np.random.default_rng(s_out + r))
        st, k, p, phi, stat = L1.procedure3(y, bp, cbar_h)
        res["maic"][i], res["p_hat"][i] = k, p
        for s in L1.ALL:
            res["mz" + suf[s]][i] = st[s]
        res["nv"][i] = 0.0 if stat else 1.0
        if not stat:
            continue
        null = L1.inner_null3(T, bp, phi, s_in + SM.INNER_STRIDE * r + np.arange(B), cbar_h)
        res["b_valid"][i] = int(np.sum(np.isfinite(null["mzt"])))
        for s in L1.ALL:
            fin = null[s][np.isfinite(null[s])]
            if np.isfinite(st[s]) and len(fin):
                res["p_II" + suf[s]][i] = (1.0 + np.sum(fin <= st[s])) / (B + 1.0)
                res["rej_app" + suf[s]][i] = 1.0 if st[s] < np.percentile(fin, 5) else 0.0
    return res


def _unit_iv(job):
    cell, hyp, c, r0, r1, B, cbar_h, s_out, s_in, work, fp = job
    path = os.path.join(work, f"{cell[0]}__{hyp}__r{r0}-{r1}__B{B}.npz")
    spec = repr((cell, hyp, c, B, cbar_h, s_out, s_in))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return cell[0], hyp, r0, {k: z[k].copy() for k in z.files if k not in ("fp", "spec")}, True
        except Exception:  # a damaged checkpoint is computed again
            pass
    res = run_block4(cell, hyp, c, r0, r1, B, cbar_h, s_out, s_in)
    buf = io.BytesIO()
    np.savez(buf, fp=fp, spec=spec, **res)
    _resume._sync_write(path, buf.getvalue())
    return cell[0], hyp, r0, res, False


def row4(cell, hyp, c, R, B, res, s_out, s_in):
    """sieve_size_mc.row with this module's seeds (its body, the seeds as arguments)."""
    from mlb import sieve_size_mc as SM
    from mlb import ppp_application as P
    key, T, bp, law, param = cell
    mz, nv = res["mz"], res["nv"] > 0.5
    rej_I = np.isfinite(mz) & (mz < P.CV_ASY)
    rej_II = np.nan_to_num(res["p_II"], nan=1.0) < SM.ALPHA
    verdict = ~nv & np.isfinite(res["p_II"])
    rej_app = np.nan_to_num(res["rej_app"], nan=0.0) > 0.5
    p_hat = res["p_hat"]
    out = dict(cell=key, T=T, m=len(bp), break_pos="|".join(map(str, bp)), error_law=law,
               param="|".join(repr(float(x)) for x in param), hypothesis=hyp, c=repr(c), R=R,
               B=B, seed=s_out, seed_inner=s_in)
    out["rej_I"], out["rej_I_se"] = SM._share(rej_I.sum(), R)
    out["rej_II"], out["rej_II_se"] = SM._share(rej_II.sum(), R)
    out["rej_II_given_verdict"], out["rej_II_given_verdict_se"] = SM._share(rej_II[verdict].sum(), int(verdict.sum()))
    out["no_verdict"], out["no_verdict_se"] = SM._share(nv.sum(), R)
    out["rej_II_app"], out["rej_II_app_se"] = SM._share(rej_app.sum(), R)
    out["share_p0"] = float(np.mean(p_hat == 0))
    out["share_p1"] = float(np.mean(p_hat == 1))
    out["share_p2plus"] = float(np.mean(p_hat >= 2))
    out["mean_maic_lag"] = float(np.mean(res["maic"]))
    out["n_nan_outer"] = int(np.sum(~np.isfinite(mz)))
    bv = res["b_valid"][~nv]
    out["n_nan_inner"] = int(np.sum(B - bv[np.isfinite(bv)]))
    return {k: (repr(v) if isinstance(v, float) else v) for k, v in out.items()}


def part_iv(jobs, work, fp, out_dir, t0, R, B, keep=None):
    from mlb import sieve_size_mc as SM
    from mlb import sieve_size_mc_pt as L1
    from mlb import envelope_exact as EX
    pos = positions()
    hp = {}
    for key, T, bp, _law, _prm in cells_iv():
        lam = SM.M_GENERIC[len(bp)]
        hp[key] = float(EX.tangency_point(T, lam)[0])
    cl = [c for c in cells_iv() if keep is None or c[0] in keep]
    assert keep is None or {c[0] for c in cl} == set(keep), keep
    jl = []
    for cell in cl:
        for hyp, c in SM.HYPOTHESES:
            so, si = _seed(pos[("iv", cell[0], hyp, "out")]), _seed(pos[("iv", cell[0], hyp, "in")])
            for r0 in range(0, R, SM.BLOCK):
                jl.append((cell, hyp, c, r0, min(R, r0 + SM.BLOCK), B, hp[cell[0]], so, si, work, fp))
    got = _pool(_unit_iv, jl, jobs, "iv", t0, every=4)
    by = {}
    for key, hyp, r0, res, _r in got:
        by.setdefault((key, hyp), []).append((r0, res))
    rows = []
    for cell in cl:
        for hyp, c in SM.HYPOTHESES:
            parts = sorted(by[(cell[0], hyp)], key=lambda x: x[0])
            res = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
            assert len(res["mz"]) == R
            so, si = _seed(pos[("iv", cell[0], hyp, "out")]), _seed(pos[("iv", cell[0], hyp, "in")])
            r = row4(cell, hyp, c, R, B, res, so, si)
            r.update(L1.extra_columns(res, R))
            r["cbar_h"] = repr(hp[cell[0]])
            rows.append(r)
    _wcsv(os.path.join(out_dir, "sieve_size_mc_pt_rho08.csv"), rows)
    return dict(part="iv", fingerprint=fp, R=R, B=B, cells=len(cl), tangency_points={k: repr(v) for k, v in hp.items()},
                blocks_read_from_checkpoints=sum(1 for g in got if g[4]), wall_seconds=time.time() - t0)


PART_FILES = {
    "i": ("mlb/ar1_size_power.py", "mlb/kernel_numba.py", "mlb/paths.py"),
    "ii": ("mlb/ar1_recalibration.py", "mlb/envelope_exact.py", "mlb/kernel_numba.py"),
    "iii": ("mlb/asy_size_maic.py", "mlb/sieve_size_mc.py", "mlb/kernel_numba.py", "mlb/app_seeds.py",
            "mlb/break_dates.py", "mlb/critical_values_blocks.py"),
    "iv": ("mlb/sieve_size_mc.py", "mlb/sieve_size_mc_pt.py", "mlb/general_seeds.py", "mlb/ppp_application.py",
           "mlb/ppp_sieve.py", "mlb/kernel_numba.py", "mlb/app_seeds.py", "mlb/envelope_exact.py", "mlb/break_dates.py"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("i", "ii", "iii", "iv"), required=True)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--R", type=int, default=None, help=f"(iv) outer replications (default {R_DEFAULT})")
    ap.add_argument("--B", type=int, default=B_DEFAULT, help="(iv) inner replications")
    ap.add_argument("--cells", default=None,
                    help="(iv) comma-separated cell keys (default all; the rows of these cells only)")
    ap.add_argument("--r-block", type=int, default=None,
                    help="(iii) replications per block (default 10,000): the first 20 r-block "
                         "replications of every stream")
    ap.add_argument("--quick", action="store_true",
                    help=f"the head run: (i) R_EVAL = {QUICK_R_EVAL}, R_CV = {QUICK_R_CV}; (ii) "
                         f"whole; (iii) --r-block {QUICK_R_BLOCK}; (iv) --R {QUICK_R}")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick and ((a.R is not None and a.R != QUICK_R)
                    or (a.r_block is not None and a.r_block != QUICK_R_BLOCK)):
        ap.error("--quick sets --R and --r-block; leave them out")
    if a.cells and a.part != "iv":
        ap.error("--cells is a part (iv) option")
    R = QUICK_R if a.quick else (a.R if a.R is not None else R_DEFAULT)
    rb = QUICK_R_BLOCK if a.quick else a.r_block
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    assert len(A.ITEMS) == 1793, len(A.ITEMS)
    assert A.FIRST_FREE == 2790, A.FIRST_FREE
    t0 = time.time()
    fp = _fp(a.part, PART_FILES[a.part])
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "ar1_rho08_work", a.part, fp)
    os.makedirs(work, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[ar1_rho08] part {a.part}{' (quick)' if a.quick else ''}; fingerprint {fp}; {a.jobs} processes; "
          f"checkpoints in {work}", flush=True)
    if a.part == "i":
        rec = (part_i(a.jobs, work, fp, out_dir, t0, QUICK_R_EVAL, QUICK_R_CV) if a.quick
               else part_i(a.jobs, work, fp, out_dir, t0))
    elif a.part == "ii":
        rec = part_ii(a.jobs, work, fp, out_dir, t0)
    elif a.part == "iii":
        rec = part_iii(a.jobs, work, fp, out_dir, t0, rb)
    else:
        rec = part_iv(a.jobs, work, fp, out_dir, t0, R, a.B, a.cells.split(",") if a.cells else None)
    rec.update(registry_items=len(A.ITEMS), jobs=a.jobs, rho=RHO)
    with open(os.path.join(out_dir, f"ar1_rho08_{a.part}.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1, default=str)
        fh.write("\n")
    print(f"[ar1_rho08] part {a.part}: {'STOPPED: ' + rec['stopped'] if 'stopped' in rec else 'wrote ' + out_dir}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return 2 if "stopped" in rec else 0


if __name__ == "__main__":
    sys.exit(main())
