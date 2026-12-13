#!/usr/bin/env python3
"""The size of the complete sieve procedure of Section 5 when the innovation variance changes at
the dates of the Australian dollar under design E (Section 6.3 of the article; Section S4.7 of
the supplement): rules I and II for MZ_t and P_T, the share of non-stationary sieves.

DESIGN. T = 52, the AUD E breaks bp = (11, 13) (1984 and 1986; DU_j = 1{t > bp_j}, t
1-based, the first observation 1973). Unit root (c = 0), u_0 = 0, theta = 0, as in
sieve_size_mc.draw_outer's sieve law: v_t = sum_j phi_j v_{t-j} + s_t e_t, phi the AUD E
sieve (reference/application/main/ppp_sets.csv), the stationary start (v_0, ..., v_{1-p}) =
chol(Gamma) z of the unit-variance AR, e_t i.i.d. N(0, 1), and the innovation sd
s_t = 1 before 1984, r1 from 1984 (t > 11), r1 r2 from 1986 (t > 13); (r1, r2) in {2, 1/2}^2.
Outer replication r: rng = default_rng(seed0_out + r), e = rng.standard_normal(T), then z
(p_hat normals), the draw order of sieve_size_mc.draw_outer.

PROCEDURE. That of Table 3, called, not copied: mlb/sieve_size_mc_pt.procedure3 and
inner_null3 (MZ_t, P_T and MZ_alpha at cbar = -7 and P_T at the cell's tangency point,
cbar_half of the AUD E design in reference/application/main/cbar_half_configs.csv; the BIC
sieve on the LB null residual; a non-stationary phi_hat is no verdict; B Gaussian
homoskedastic inner draws from phi_hat; inner draw b of outer replication r reads
default_rng(seed0_in + 1000 r + b)). Rule I: MZ_t < -1.98, P_T < 3.26; rule II: inner
p-value < 0.05 (no verdict: no rejection).

SEEDS. Positions 2782-2789 of mlb/app_seeds.REGISTRY (mlb/app_seeds_extra.csv), two per cell
(outer, inner) in the order of CELLS, items varbreak|<cell>|outer and varbreak|<cell>|inner
(positions()); seed0 = BASE + STRIDE * position.

RESUMABLE: blocks of 500 outer replications, npz written to a temporary file, fsync'd and
renamed, under --work (default output/replicate/steps/sieve_size_varbreak_work/<fingerprint>);
a block with another fingerprint is computed again. The fingerprint covers the code of the
procedure (sieve_size_mc's and sieve_size_mc_pt's), this module's computing functions and
parameters, the bytes of cbar_half_configs.csv (the source of cbar_h) and the value of cbar_h.
At most 8 processes. R = 5,000, B = 999: measured 6,282 CPU seconds, 792 s (13.2 minutes) at 8
processes.

Outputs (--out-dir, default output/replicate/steps/sieve_size_varbreak/; with --quick
output/replicate/steps/sieve_size_varbreak_quick/): sieve_size_varbreak.csv (one row per
cell: the columns of sieve_size_mc.row for MZ_t, then sieve_size_mc_pt.extra_columns for P_T,
MZ_alpha and P_T at cbar_h, the paired differences and the disagreements) and
sieve_size_varbreak.json (the run record).

    python mlb/sieve_size_varbreak.py [--R 5000] [--B 999] [--jobs 8]
    python mlb/sieve_size_varbreak.py --quick [--jobs 8]   # the head run: R = 20 outer
                                       # replications (the first 20 of every cell), B = 999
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

from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_application as P  # noqa: E402
from mlb import sieve_size_mc as SM  # noqa: E402
from mlb import sieve_size_mc_pt as SMP  # noqa: E402

CUR = "AUD"
T = 52
CELLS = ((2.0, 2.0), (2.0, 0.5), (0.5, 2.0), (0.5, 0.5))
POSITION0 = 2782
BLOCK = 500
OUT = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_varbreak")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_varbreak_quick")
QUICK_R = 20                                        # --quick: outer replications
R_DEFAULT, B_DEFAULT = 5000, 999
CSV_NAME, JSON_NAME = "sieve_size_varbreak.csv", "sieve_size_varbreak.json"
WORK_ENV = "SIEVE_VARBREAK_WORK"
COMPUTE_FUNCTIONS = ("design", "cell_key", "seed0", "sd_path", "draw_outer_vb", "run_block_vb")


def positions():
    """{registry item: position}: varbreak|<cell>|outer at POSITION0 + 2 i, ...|inner at
    POSITION0 + 2 i + 1, i the index of the cell in CELLS (the positions seed0 reads)."""
    out = {}
    for i, c in enumerate(CELLS):
        for k, side in enumerate(("outer", "inner")):
            out[f"varbreak|{cell_key(*c)}|{side}"] = POSITION0 + 2 * i + k
    return out


def assert_registry():
    """Every position of positions() is the registry item that names it, and seed0 reads it."""
    for it, pos in positions().items():
        assert A.REGISTRY[pos] == it, (pos, A.REGISTRY[pos], it)
        assert A.seed0(it) == A.BASE + A.STRIDE * pos
    for i in range(len(CELLS)):
        key = cell_key(*CELLS[i])
        assert seed0(i, "out") == A.seed0(f"varbreak|{key}|outer")
        assert seed0(i, "in") == A.seed0(f"varbreak|{key}|inner")


def design():
    bp, p, phi = SM.e_designs()[CUR]
    cbar_h = SMP.tangency_points()[f"E_{CUR}_sieve"]
    return tuple(bp), p, tuple(phi), cbar_h


def cell_key(r1, r2):
    return f"E_{CUR}_sieve_vb_r1_{r1:g}_r2_{r2:g}"


def seed0(i, side):
    pos = POSITION0 + 2 * i + (0 if side == "out" else 1)
    return A.BASE + A.STRIDE * pos


def sd_path(bp, r1, r2):
    t = np.arange(1, T + 1)
    s = np.ones(T)
    s[t > bp[0]] *= r1
    s[t > bp[1]] *= r2
    return s


def draw_outer_vb(phi, sd, rng):
    e = rng.standard_normal(T) * sd
    phi = np.asarray(phi, dtype=float)
    p = len(phi)
    if p == 0:
        v = e
    else:
        s = np.linalg.cholesky(P.stationary_cov(phi)) @ rng.standard_normal(p)
        buf = list(s[::-1])
        v = np.empty(T)
        for t in range(T):
            val = e[t] + sum(phi[j] * buf[-1 - j] for j in range(p))
            buf.append(val)
            v[t] = val
    return np.cumsum(v)                       # c = 0, u_0 = 0


def run_block_vb(i, r0, r1_, B):
    bp, _p, phi, cbar_h = design()
    rr1, rr2 = CELLS[i]
    sd = sd_path(bp, rr1, rr2)
    s_out, s_in = seed0(i, "out"), seed0(i, "in")
    n = r1_ - r0
    names = ["maic", "p_hat", "nv", "b_valid"] + [f"{a}{s}" for s in SMP.SUF.values()
                                                 for a in ("mz", "p_II", "rej_app")]
    res = {k: np.full(n, np.nan) for k in names}
    for j, r in enumerate(range(r0, r1_)):
        y = draw_outer_vb(phi, sd, np.random.default_rng(s_out + r))
        st, k, p, phi_hat, stat = SMP.procedure3(y, bp, cbar_h)
        res["maic"][j], res["p_hat"][j] = k, p
        for s in SMP.ALL:
            res["mz" + SMP.SUF[s]][j] = st[s]
        res["nv"][j] = 0.0 if stat else 1.0
        if not stat:
            continue
        null = SMP.inner_null3(T, bp, phi_hat, s_in + SM.INNER_STRIDE * r + np.arange(B), cbar_h)
        res["b_valid"][j] = int(np.sum(np.isfinite(null["mzt"])))
        for s in SMP.ALL:
            fin = null[s][np.isfinite(null[s])]
            if np.isfinite(st[s]) and len(fin):
                res["p_II" + SMP.SUF[s]][j] = (1.0 + np.sum(fin <= st[s])) / (B + 1.0)
                res["rej_app" + SMP.SUF[s]][j] = 1.0 if st[s] < np.percentile(fin, 5) else 0.0
    return res


def fingerprint():
    import numba
    import scipy
    mod = sys.modules[__name__]
    h = hashlib.sha256((SMP.fingerprint() + SM.fingerprint()).encode())
    for f in COMPUTE_FUNCTIONS:
        h.update(inspect.getsource(getattr(mod, f)).encode())
    h.update(repr((CUR, T, CELLS, POSITION0, BLOCK)).encode())
    with open(SMP.CONFIGS, "rb") as fh:                 # the source of cbar_h
        h.update(fh.read().replace(b"\r\n", b"\n"))
    h.update(repr(design()[3]).encode())
    h.update(f"numpy {np.__version__} scipy {scipy.__version__} numba {numba.__version__}".encode())
    return h.hexdigest()[:16]


def unit(job):
    i, r0, r1_, B = job
    path = os.path.join(os.environ[WORK_ENV], f"{cell_key(*CELLS[i])}__r{r0}-{r1_}__B{B}.npz")
    fp = os.environ[WORK_ENV + "_FP"]
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fingerprint"]) == fp:
                    return i, r0, {k: z[k].copy() for k in z.files
                                   if k not in ("fingerprint", "seconds")}, float(z["seconds"]), True
        except Exception:  # noqa: BLE001  a damaged or partial file is computed again
            pass
    t0 = time.time()
    res = run_block_vb(i, r0, r1_, B)
    sec = time.time() - t0
    SM._sync_write(path, lambda fh: np.savez(fh, fingerprint=fp, seconds=sec, **res))
    return i, r0, res, sec, False


def summary(i, R, B, res):
    rr1, rr2 = CELLS[i]
    nv = res["nv"] > 0.5
    out = dict(cell=cell_key(rr1, rr2), currency=CUR, T=T, break_pos="11|13", r1=rr1, r2=rr2,
               sd_after_1986=rr1 * rr2, R=R, B=B, seed=seed0(i, "out"), seed_inner=seed0(i, "in"))
    out["no_verdict"], out["no_verdict_se"] = SM._share(nv.sum(), R)
    mz = res["mz"]
    I = np.isfinite(mz) & (mz < P.CV_ASY)
    II = np.nan_to_num(res["p_II"], nan=1.0) < SM.ALPHA
    verdict = ~nv & np.isfinite(res["p_II"])
    out["rej_I_mzt"], out["rej_I_mzt_se"] = SM._share(I.sum(), R)
    out["rej_II_mzt"], out["rej_II_mzt_se"] = SM._share(II.sum(), R)
    out["rej_II_mzt_given_verdict"], out["rej_II_mzt_given_verdict_se"] = SM._share(
        II[verdict].sum(), int(verdict.sum()))
    out["rej_II_app_mzt"], out["rej_II_app_mzt_se"] = SM._share(
        (np.nan_to_num(res["rej_app"], nan=0.0) > 0.5).sum(), R)
    out["n_nan_outer_mzt"] = int(np.sum(~np.isfinite(mz)))
    out["share_p0"] = float(np.mean(res["p_hat"] == 0))
    out["share_p1"] = float(np.mean(res["p_hat"] == 1))
    out["share_p2plus"] = float(np.mean(res["p_hat"] >= 2))
    out["mean_maic_lag"] = float(np.mean(res["maic"]))
    out.update(SMP.extra_columns(res, R))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=None,
                    help=f"outer replications (default {R_DEFAULT}; --quick: {QUICK_R})")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true",
                    help=f"the head run: R = {QUICK_R} (the first {QUICK_R} outer replications "
                         "of every cell), the whole pipeline")
    a = ap.parse_args(argv)
    if a.quick and a.R is not None and a.R != QUICK_R:
        ap.error(f"--quick runs R = {QUICK_R}; leave out --R")
    R = QUICK_R if a.quick else (a.R if a.R is not None else R_DEFAULT)
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    a.jobs = min(a.jobs, 8)
    assert a.B < SM.INNER_STRIDE and R * SM.INNER_STRIDE <= A.STRIDE
    assert_registry()
    fp = fingerprint()
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "sieve_size_varbreak_work", fp)
    os.makedirs(work, exist_ok=True)
    os.environ[WORK_ENV], os.environ[WORK_ENV + "_FP"] = work, fp
    jobs = [(i, r0, min(r0 + BLOCK, R), a.B) for i in range(len(CELLS))
            for r0 in range(0, R, BLOCK)]
    print(f"[sieve_size_varbreak] {len(CELLS)} cells, R = {R}, B = {a.B}, {a.jobs} processes, "
          f"{len(jobs)} blocks; checkpoints in {work} (fingerprint {fp})", flush=True)
    t0 = time.time()
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(min(a.jobs, len(jobs))) as pool:
            for k, u in enumerate(pool.imap_unordered(unit, jobs, chunksize=1), 1):
                got.append(u)
                print(f"[sieve_size_varbreak] {k}/{len(jobs)} blocks, {time.time() - t0:.0f} s",
                      flush=True)
    else:
        got = [unit(j) for j in jobs]
    rows, secs = [], {}
    for i in range(len(CELLS)):
        parts = sorted([g for g in got if g[0] == i], key=lambda g: g[1])
        res = {k: np.concatenate([g[2][k] for g in parts]) for k in parts[0][2]}
        assert len(res["mz"]) == R
        rows.append(summary(i, R, a.B, res))
        secs[cell_key(*CELLS[i])] = sum(g[3] for g in parts)
    os.makedirs(out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(os.path.join(out_dir, CSV_NAME), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    bp, p, phi, cbar_h = design()
    rec = dict(fingerprint=fp, R=R, B=a.B, jobs=a.jobs, block=BLOCK, currency=CUR,
               break_pos=list(bp), p_hat=p, phi=list(phi), cbar_h=cbar_h, cells=[list(c) for c in CELLS],
               positions=list(range(POSITION0, POSITION0 + 2 * len(CELLS))),
               cpu_seconds_per_cell=secs, wall_seconds=time.time() - t0,
               resumed_blocks=sum(1 for g in got if g[4]))
    with open(os.path.join(out_dir, JSON_NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[sieve_size_varbreak] wrote {out_dir}; {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
