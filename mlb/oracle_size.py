#!/usr/bin/env python3
"""The size of -1.98 for MZ_t with the true long-run variance (the oracle arm of
mlb/oracle_sigma2_ladder.py) at the 18 cells (m, T) of mlb/size_figure.py (a size curve
that the texts do not print; its draws are reused here), next to the size with s2_Delta,
on the same draws: how much of the over-rejection the estimated long-run variance
accounts for. Section 4.2 of the article prints the cells (m, T) = (0, 50), (1, 50) and
(2, 50) and the number of draws; the run of the reference has N = 1,000,000 per cell (the
step full_oracle_size of mlb/steps.py).

The draws are those of mlb/size_figure.py: cell (m, T) for m = 0, 1, 2 and T in
{50, 60, 80, 100, 150, 200}, replication r from numpy default_rng(seed0 + r) with
seed0 = size_figure.cell_seeds(SEED, NREP), eps = standard_normal(T), y =
kernel_numba.gen_dgp_nb(T, 0, eps) (u_0 = 0, i.i.d. N(0, 1)), Z = build_z_nb(T,
break_pos_from_lambdas(T, j/(m+1))), N = 200,000 by default (size_figure.py's N). No new
seed: seed0 does not depend on N, so a run with a smaller N draws the first N
replications of every cell, and a larger one extends size_figure.py's draws. On each draw:
  s2_Delta   MZ_t = kernel_numba.mstats_nb(y, Z, -7, 0, 12)[2], size_figure.py's statistic
             (at N = 200,000 its rejection count must equal
             reference/figures/size_figure_data.csv n_reject: asserted);
  oracle     the GLS-detrended series of the same kernel (kernel_numba.glsd_nb(y, Z,
             -7), the one mstats_nb uses) and MZ_t with s^2 = 1, the true long-run
             variance of the innovations, by the oracle arm's function
             oracle_sigma2_ladder.mzt_given_s2.
Per cell: the size of -1.98 for each (share below -1.98, binomial se), the paired
difference size_delta - size_oracle with the se of the per-draw difference, the number
of draws on which the two disagree, by direction, and the 5% quantile of the oracle
MZ_t. A draw the kernel flags (ok = 0) is a non-rejection for both; counted.

Outputs (default output/replicate/steps/oracle_size/, or --out-dir):
oracle_size.csv (18 rows) and oracle_size.json (the design, seeds, the
check against size_figure.py's counts, the fingerprint). Reference:
reference/calibration/oracle_size/. Resumable per cell (mlb/_resume.py; --work,
default output/replicate/steps/oracle_size_work/<fingerprint>). About 5
CPU-minutes; at most 8 processes.

--quick is a head run: the same seeds with N = QUICK_NREP (2,000) replications per cell,
through the whole pipeline, written to output/replicate/steps/oracle_size_quick/
(the check against size_figure.py's counts applies at N = 200,000 only).

    python mlb/oracle_size.py [--jobs 8] [--nrep N] [--out-dir D] [--work DIR]
    python mlb/oracle_size.py --quick [--jobs 8]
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
from mlb import kernel_numba as KN  # noqa: E402
from mlb import oracle_sigma2_ladder as O  # noqa: E402
from mlb import size_figure as SF  # noqa: E402

NAME = "oracle_size"
OUT = os.path.join(ROOT, "output", "replicate", "steps", NAME)
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", NAME + "_quick")
FIG = os.path.join(ROOT, "reference", "figures", "size_figure_data.csv")
QUICK_NREP = 2000
CV = -1.98
BLOCK = 2000
COMPUTE_FUNCTIONS = ("cell",)
COMPUTE_PARAMETERS = ("CV", "BLOCK")
FILES = tuple(os.path.join(ROOT, "mlb", f) for f in (
    "kernel_numba.py", "oracle_sigma2_ladder.py", "size_figure.py", "break_dates.py")) + (FIG,)


def cell(m, T, nrep, seed0):
    """Per-draw rejections of -1.98 with s2_Delta and with the oracle, and the oracle
    MZ_t's 5% quantile."""
    lam = [j / (m + 1) for j in range(1, m + 1)]
    bp = KN.break_pos_from_lambdas(T, lam)
    Z = KN.build_z_nb(T, bp)
    rd = np.zeros(nrep, dtype=bool)
    ro = np.zeros(nrep, dtype=bool)
    mz_or = np.full(nrep, np.nan)
    n_bad = 0
    for b0 in range(0, nrep, BLOCK):
        b1 = min(nrep, b0 + BLOCK)
        Yt = np.empty((T, b1 - b0))
        ok = np.ones(b1 - b0, dtype=bool)
        for i, r in enumerate(range(b0, b1)):
            rng = np.random.default_rng((seed0 + r) % (2 ** 63 - 1))
            y = KN.gen_dgp_nb(T, 0.0, rng.standard_normal(T))
            out = KN.mstats_nb(y, Z, SF.CBAR, 0, SF.KMAX)
            if out[5] > 0.5:
                rd[r] = out[2] < CV
            else:
                ok[i] = False
            yt, ssr = KN.glsd_nb(y, Z, SF.CBAR)
            Yt[:, i] = yt
            if not np.isfinite(ssr):
                ok[i] = False
        mz = O.mzt_given_s2(Yt, np.ones(b1 - b0), T)
        mz[~ok] = np.nan
        mz_or[b0:b1] = mz
        ro[b0:b1] = np.nan_to_num(mz, nan=np.inf) < CV
        n_bad += int((~ok).sum())
    return dict(n=nrep, n_delta=int(rd.sum()), n_oracle=int(ro.sum()),
                n_delta_only=int((rd & ~ro).sum()), n_oracle_only=int((ro & ~rd).sum()),
                n_flagged=n_bad, q05_oracle=float(np.nanquantile(mz_or, 0.05)))


def _worker(job):
    m, T, nrep, seed0, work, fp = job
    W = _resume.Work(work, fp)
    name = f"m{m}_T{T}_n{nrep}"
    got = W.load(name)
    if got is None:
        got = cell(m, T, nrep, seed0)
        W.save(name, got)
    return m, T, got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--nrep", type=int, default=None,
                    help=f"replications per cell (default {SF.NREP:,}; {QUICK_NREP:,} with --quick)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--quick", action="store_true",
                    help=f"head run: the same seeds, {QUICK_NREP:,} replications per cell")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.nrep is None:
        a.nrep = QUICK_NREP if a.quick else SF.NREP
    if a.out_dir is None:
        a.out_dir = OUT_QUICK if a.quick else OUT
    mod = sys.modules[__name__]
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", NAME + "_work", fp)
    _resume.Work(work, fp)
    seeds = SF.cell_seeds(SF.SEED, a.nrep)
    jobs = [(m, T, a.nrep, seeds[(m, T)], work, fp) for m, T in SF.run_order()]
    KN.warm_up_numba(kmax=SF.KMAX)
    t0 = time.time()
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            got = pool.map(_worker, jobs, chunksize=1)
    else:
        got = [_worker(j) for j in jobs]
    fig = {}
    with open(FIG, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            fig[(int(r["m"]), int(r["T"]))] = r
    rows, checks = [], []
    for m, T, g in got:
        n = g["n"]
        sd, so = g["n_delta"] / n, g["n_oracle"] / n
        nd, no = g["n_delta_only"], g["n_oracle_only"]
        dmean = (nd - no) / n                   # the per-draw difference is -1, 0 or 1
        dvar = ((nd + no) / n - dmean ** 2) * n / (n - 1)
        f = fig[(m, T)]
        if n == int(f["n"]):
            checks.append(g["n_delta"] == int(f["n_reject"]))
            assert checks[-1], (m, T, g["n_delta"], f["n_reject"])
        rows.append(dict(m=m, T=T, n=n, seed0=seeds[(m, T)],
                         size_delta=float(sd), size_delta_se=float(np.sqrt(sd * (1 - sd) / n)),
                         size_oracle=float(so), size_oracle_se=float(np.sqrt(so * (1 - so) / n)),
                         diff=float(dmean), diff_se=float(np.sqrt(dvar / n)),
                         n_delta_only=nd, n_oracle_only=no,
                         q05_oracle=g["q05_oracle"], n_flagged=g["n_flagged"],
                         figure_size_pct=float(f["size_pct"])))
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(os.path.join(a.out_dir, "oracle_size.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(cv=CV, nrep=a.nrep, seed=SF.SEED, seeds={f"m{m}_T{T}": s for (m, T), s in seeds.items()},
               figure_counts_reproduced=f"{sum(checks)} of {len(checks)} cells",
               fingerprint=fp, seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "oracle_size.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[oracle_size] 18 cells, N = {a.nrep:,}; the figure's counts reproduced in "
          f"{sum(checks)} of {len(checks)}; wrote {a.out_dir}; {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
