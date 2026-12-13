#!/usr/bin/env python3
"""The size of the asymptotic critical values of the five M statistics with the estimator in
use, s2_AR with the MAIC (k <= 12), in Model LB at cbar = -7, u_0 = 0, theta = 0, on the grid
of Table 2 (Panels A and B, Section 4.2); the sizes under dependent errors quoted in
Section 5 at T = 200 come from the same run (Section S3.5 of the supplement).

GRID. The 48 cells (m, T) that Table 2 prints
(mlb/critical_values_blocks.cells(), T >= T_FROM[m]), breaks at lambda_j = j/(m+1), dates
mlb/break_dates.break_dates (the function kernel_numba.break_pos_from_lambdas calls, so the
dates are those of mlb/critical_values_blocks.py). Errors:
i.i.d. Gaussian on the full grid; AR(1) 0.5 and MA(1) -0.5 on the sub-grid T in {50, 100,
200}, m in {0, 1, 2}, with the stationary start of the sieve Monte Carlo
(mlb/sieve_size_mc.draw_outer: AR(1) v_0 drawn from its stationary law, MA(1) e_0 drawn).
c = 0 (the null): u_t = u_{t-1} + v_t, u_0 = 0.

STATISTICS. kernel_numba.mstats_nb(y, Z, -7, maic, kmax): MZ_alpha, MSB, MZ_t, P_T, MPT;
the MAIC lag of the draw is kernel_numba.maic_select_k_nb(ols_detrend_nb(y, Z), kmax), the
order mstats_nb uses. kmax = 12; on the i.i.d. cells with T <= 100 a second arm with kmax =
int(12 (T/100)^(1/4)) (Ng and Perron) on the same draws (at T = 100 it is 12, the same arm).

REPLICATIONS. One stream per (cell, law), the work item asy|<cell>|<law>: its position in
mlb/app_seeds.REGISTRY (positions 2467-2527, mlb/app_seeds_extra.csv) or, for the five
streams of general_items() (i.i.d., the cells (m, T) = (4, 45), (4, 50), (5, 45), (5, 50),
(5, 60)), its position in mlb/general_seeds (producer asy_size_maic, positions 14300-14304);
seed0 = BASE + STRIDE * position (the rule of both registries); replication r:
default_rng(seed0 + r); 20 blocks of 10,000 contiguous replications (block
b: r in [10,000 b, 10,000 (b + 1))), 200,000 per cell and law. --r-block n takes 20 blocks
of n: the first 20 n replications of every stream (--quick: n = 50, the first 1,000).

RECORDED per cell, law, arm and statistic: the rejection frequency at the asymptotic 1%, 5% and
10% critical values (ASY: P_T 1.99, 3.26, 4.48; MZ_alpha -13.8, -8.1, -5.7; MZ_t -2.58,
-1.98, -1.62; MSB 0.174, 0.233, 0.275; MPT 1.78, 3.17, 4.45; reject below), pooled over the
valid draws, with the standard error between blocks (std of the 20 block frequencies, ddof
1, over sqrt(20)); the 1%, 2.5%, 5% and 10% quantiles as the mean of the 20 block quantiles
(numpy percentile, linear, of the block's valid draws) with their standard error between
blocks; per cell, law and arm: the mean MAIC lag (valid draws), the number of invalid draws
(ok = 0); the paired difference of the indicators 1{P_T < 3.26} - 1{MZ_t < -1.98} (pooled
mean over the valid draws) with its standard error between blocks and the McNemar form
sqrt(((n_10 + n_01)/n - d^2)/n).

USER FUNCTIONS. quantile_table(m, T): the quantiles of the five statistics in one cell, read
from reference/serial_dependence/asy_size_maic/asy_size_quantiles.csv.
simulate_quantiles(T, break_dates, R, seed): the same quantities for any T and dates, from R
replications of this module's draws (replication r reads default_rng(seed + r)).

RESUMABLE (mlb/_resume.py): one checkpoint per (cell, law, block) in --work (default
output/replicate/steps/asy_size_maic_work/<fingerprint>); at most 8 processes.

Outputs (--out-dir, default output/replicate/steps/asy_size_maic/; with --quick
output/replicate/steps/asy_size_maic_quick/): asy_size_rates.csv, asy_size_quantiles.csv,
asy_size_cells.csv, asy_size_maic.json.

    python mlb/asy_size_maic.py [--jobs 8] [--measure-cost]
    python mlb/asy_size_maic.py --quick [--jobs 8]      # 20 blocks of 50 replications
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
from mlb import sieve_size_mc as SM  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import critical_values_blocks as CVB  # noqa: E402
from mlb import general_seeds as GS  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

CBAR = -7.0
KMAX = 12
STATS = ("mza", "msb", "mzt", "pt", "mpt")
ASY = {"pt": (1.99, 3.26, 4.48), "mza": (-13.8, -8.1, -5.7), "mzt": (-2.58, -1.98, -1.62),
       "msb": (0.174, 0.233, 0.275), "mpt": (1.78, 3.17, 4.45)}
LEVELS = (1, 5, 10)
QS = (1.0, 2.5, 5.0, 10.0)
SUB_T, SUB_M = (50, 100, 200), (0, 1, 2)
LAWS_SUB = (("ar1", (0.5,)), ("ma1", (-0.5,)))
N_BLOCKS, R_BLOCK = 20, 10_000
QUICK_R_BLOCK = 50              # --quick: 20 blocks of 50, the first 1,000 replications
POSITION0 = 2467
NP_T_MAX = 100
OUT = os.path.join(ROOT, "output", "replicate", "steps", "asy_size_maic")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "asy_size_maic_quick")
QUANTILES = os.path.join(ROOT, "reference", "serial_dependence", "asy_size_maic",
                         "asy_size_quantiles.csv")
assert A.FIRST_FREE == 2790, "mlb/app_seeds.REGISTRY changed: these positions are 2467-2527"
COMPUTE_FUNCTIONS = ("cells", "streams", "general_items", "positions", "kmax_np", "arms", "block_unit",
                     "_unit_name", "_worker", "aggregate", "_pool", "_tables", "main")
COMPUTE_PARAMETERS = ("CBAR", "KMAX", "STATS", "ASY", "LEVELS", "QS", "SUB_T", "SUB_M", "LAWS_SUB",
                      "N_BLOCKS", "R_BLOCK", "POSITION0", "NP_T_MAX")


def cells():
    """[(key, m, T, lambdas, dates)]: the 48 cells Table 2 prints, in its order."""
    out = []
    for m, T, lam in CVB.cells():
        if T >= CVB.T_FROM[m]:
            out.append((f"m{m}_T{T}", m, T, lam, tuple(break_dates(T, lam))))
    assert len(out) == 48
    return out


def _law_key(law, prm):
    return law if not prm else f"{law}{prm[0]!r}"


def streams():
    """[(cell key, m, T, dates, law, param)]: i.i.d. on every cell, then the sub-grid's laws."""
    C = cells()
    out = [(k, m, T, bp, "iid", ()) for k, m, T, _lam, bp in C]
    for law, prm in LAWS_SUB:
        out += [(k, m, T, bp, law, prm) for k, m, T, _lam, bp in C if T in SUB_T and m in SUB_M]
    return out


def general_items():
    """The streams drawn from mlb/general_seeds (producer asy_size_maic), in their order: the
    i.i.d. streams of the cells (m, T) = (4, 45), (4, 50), (5, 45), (5, 50) and (5, 60), which
    mlb/app_seeds.REGISTRY does not hold. A stream added later is appended to this list."""
    return ["asy|m4_T45|iid", "asy|m4_T50|iid", "asy|m5_T45|iid", "asy|m5_T50|iid",
            "asy|m5_T60|iid"]


def positions():
    """{(cell key, law key): position}: stream asy|<cell>|<law> at its position in
    mlb/app_seeds.REGISTRY (the 61 positions 2467-2527), or else at its position in
    mlb/general_seeds (producer asy_size_maic, the order of general_items()); both
    registries give seed0 = BASE + STRIDE * position with the same BASE and STRIDE."""
    assert (GS.BASE, GS.STRIDE) == (A.BASE, A.STRIDE)
    reg = {it: p for p, it in enumerate(A.REGISTRY) if it.startswith("asy|")}
    gen = GS.positions("asy_size_maic", general_items())
    assert sorted(reg.values()) == list(range(POSITION0, POSITION0 + 61)) and not set(reg) & set(gen)
    pos = {}
    for k, _m, _T, _bp, law, prm in streams():
        it = f"asy|{k}|{_law_key(law, prm)}"
        pos[(k, _law_key(law, prm))] = reg[it] if it in reg else gen[it]
    drawn = {f"asy|{k}|{lk}" for k, lk in pos}
    assert set(reg) | set(gen) == drawn and len(set(pos.values())) == len(pos)
    return pos


def kmax_np(T):
    return int(12 * (T / 100) ** 0.25)


def arms(T, law):
    """[(arm name, kmax)]: kmax = 12, and on i.i.d. cells with T <= 100 the Ng-Perron bound."""
    out = [("kmax12", KMAX)]
    if law == "iid" and T <= NP_T_MAX:
        out.append(("kmax_np", kmax_np(T)))
    return out


def block_unit(job):
    """One (cell, law, block): per arm, the (R_BLOCK, 5) statistics' summaries."""
    key, m, T, bp, law, prm, b, seed0, rb = job[:9]
    Z = KN.build_z_nb(T, np.asarray(bp, dtype=np.int64))
    AR = arms(T, law)
    X = np.full((rb, len(AR), 5), np.nan)
    LAG = np.full((rb, len(AR)), np.nan)
    for i in range(rb):
        r = b * rb + i
        y = SM.draw_outer(T, law, prm, 0.0, np.random.default_rng(seed0 + r))
        yo = KN.ols_detrend_nb(y, Z)
        for j, (_n, km) in enumerate(AR):
            o = KN.mstats_nb(y, Z, CBAR, 1, km)
            if o[5] > 0.5:
                X[i, j] = o[:5]
                LAG[i, j] = KN.maic_select_k_nb(yo, km)
    out = {}
    for j, (an, _km) in enumerate(AR):
        x = X[:, j]
        ok = np.all(np.isfinite(x), axis=1)
        xv = x[ok]
        d = dict(n=int(ok.sum()), n_invalid=int((~ok).sum()), lag_sum=float(np.sum(LAG[ok, j])))
        for s, st in enumerate(STATS):
            for lev, cv in zip(LEVELS, ASY[st]):
                d[f"nrej_{st}_{lev}"] = int(np.sum(xv[:, s] < cv))
            for q in QS:
                d[f"q_{st}_{q!r}"] = float(np.percentile(xv[:, s], q))
        i_pt, i_mz = STATS.index("pt"), STATS.index("mzt")
        a_, b_ = xv[:, i_pt] < ASY["pt"][1], xv[:, i_mz] < ASY["mzt"][1]
        d["n_pt_not_mzt"], d["n_mzt_not_pt"] = int(np.sum(a_ & ~b_)), int(np.sum(b_ & ~a_))
        out[an] = d
    return out


def _unit_name(job):
    key, m, T, bp, law, prm, b, seed0, rb = job[:9]
    return (f"{key}__bp{'-'.join(map(str, bp)) or 'none'}__{_law_key(law, prm)}__b{b}__R{rb}"
            f"__s{seed0}")


def _worker(job):
    work, fp = job[9], job[10]
    W = _resume.Work(work, fp)
    name = _unit_name(job)
    got = W.load(name)
    if got is not None:
        return job[:9], got, True
    KN.warm_up_numba(kmax=KMAX)
    res = block_unit(job)
    W.save(name, res)
    return job[:9], res, False


def aggregate(blocks, T, law):
    """{arm: (rates rows, quantile rows, cell row)} from the 20 block dicts of each arm."""
    out = {}
    for an, km in arms(T, law):
        bl = [blocks[b][an] for b in range(N_BLOCKS)]
        n = np.array([d["n"] for d in bl], dtype=float)
        N = float(n.sum())
        rates, quants = [], []
        for st in STATS:
            for lev, cv in zip(LEVELS, ASY[st]):
                k = np.array([d[f"nrej_{st}_{lev}"] for d in bl], dtype=float)
                fb = k / n
                rates.append(dict(statistic=st, level=lev, cv=cv, rate=float(k.sum() / N),
                                  se=float(np.std(fb, ddof=1) / np.sqrt(N_BLOCKS)),
                                  n_valid=int(N), n_rejections=int(k.sum())))
            for q in QS:
                v = np.array([d[f"q_{st}_{q!r}"] for d in bl])
                quants.append(dict(statistic=st, q=q, quantile=float(np.mean(v)),
                                   se=float(np.std(v, ddof=1) / np.sqrt(N_BLOCKS))))
        a = np.array([d["n_pt_not_mzt"] for d in bl], dtype=float)
        bb = np.array([d["n_mzt_not_pt"] for d in bl], dtype=float)
        dd = (a.sum() - bb.sum()) / N
        cell = dict(arm=an, kmax=km, n_valid=int(N), n_invalid=int(sum(d["n_invalid"] for d in bl)),
                    mean_maic_lag=float(sum(d["lag_sum"] for d in bl) / N),
                    paired_pt326_minus_mzt198=float(dd),
                    paired_se_blocks=float(np.std((a - bb) / n, ddof=1) / np.sqrt(N_BLOCKS)),
                    paired_se_mcnemar=float(np.sqrt(max((a.sum() + bb.sum()) / N - dd * dd, 0.0) / N)),
                    n_pt_not_mzt=int(a.sum()), n_mzt_not_pt=int(bb.sum()))
        out[an] = (rates, quants, cell)
    return out


def _pool(jobs, n, t0, tag):
    """_worker over the jobs, at most n processes."""
    if n <= 1:
        return [_worker(j) for j in jobs]
    from multiprocessing import Pool
    got = []
    with Pool(n) as pool:
        for i, g in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1), 1):
            got.append(g)
            if i % 40 == 0 or i == len(jobs):
                print(f"[{tag}] {i}/{len(jobs)} units, {time.time() - t0:.0f} s", flush=True)
    return got


def _tables(stream_list, got, posmap):
    """The rate, quantile and cell rows, and the keyed rates and quantiles, of the streams."""
    blocks = {}
    for job, res, _r in got:
        k, m, T, bp, law, prm, b, _s, _rb = job
        blocks.setdefault((k, _law_key(law, prm)), {})[b] = res
    R_rows, Q_rows, C_rows, rates, quants = [], [], [], {}, {}
    for k, m, T, bp, law, prm in stream_list:
        lk = _law_key(law, prm)
        agg = aggregate(blocks[(k, lk)], T, law)
        base = dict(cell=k, m=m, T=T, break_pos="|".join(map(str, bp)), errors=lk,
                    position=posmap[(k, lk)], seed0=A.BASE + A.STRIDE * posmap[(k, lk)])
        for an, (rr, qq, cc) in agg.items():
            for x in rr:
                R_rows.append(dict(base, arm=an, **x))
                rates[(k, lk, an, x["statistic"], x["level"])] = x
            for x in qq:
                Q_rows.append(dict(base, arm=an, **x))
                quants[(k, lk, an, x["statistic"], x["q"])] = x
            C_rows.append(dict(base, **cc))
    return R_rows, Q_rows, C_rows, rates, quants


def _csv(path, rows):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def measure_cost(n=1000):
    KN.warm_up_numba(kmax=KMAX)
    out = {}
    for T in (45, 100, 300):
        bp = tuple(break_dates(T, (1 / 3, 2 / 3)))
        Z = KN.build_z_nb(T, np.asarray(bp, dtype=np.int64))
        t0 = time.perf_counter()
        for r in range(n):
            y = SM.draw_outer(T, "iid", (), 0.0, np.random.default_rng(12345 + r))
            yo = KN.ols_detrend_nb(y, Z)
            KN.mstats_nb(y, Z, CBAR, 1, KMAX)
            KN.maic_select_k_nb(yo, KMAX)
        out[f"T{T}"] = (time.perf_counter() - t0) / n
    return out


# ---------------------------------------------------------------- the user functions
def quantile_table(m, T, errors="iid", arm="kmax12", path=None):
    """The 1%, 2.5%, 5% and 10% quantiles of the five statistics (MZ_alpha, MSB, MZ_t, P_T,
    MPT at cbar = -7, s2_AR with the MAIC) in the cell (m, T) of the grid (200,000
    replications; each quantile the mean of 20 block quantiles), read from path, by default
    reference/serial_dependence/asy_size_maic/asy_size_quantiles.csv. The shipped file holds
    the rows of i.i.d. innovations and arm 'kmax12' for every cell (48 cells, five statistics,
    four quantiles); Table 2, Panel B prints the 5% quantiles of P_T and MZ_t. The whole
    table (every law and arm) is written by a full run, python mlb/asy_size_maic.py (the
    step full_asy_size_maic, about 15 minutes at 8 processes), to
    output/replicate/steps/asy_size_maic/asy_size_quantiles.csv: pass that file as path.

    m       the number of breaks (0, 1, ...), at lambda_j = j / (m + 1);
    T       the sample size of a cell of the grid (T >= its first T for m);
    errors  'iid' (every cell), 'ar10.5' or 'ma1-0.5' (T in {50, 100, 200}, m <= 2; whole
            table only);
    arm     'kmax12', or 'kmax_np' (the Ng-Perron kmax; i.i.d. cells with T <= 100; whole
            table only);
    path    the quantile file (default: the shipped one).

    Returns {statistic: {q: (quantile, se)}}, statistics 'mza', 'msb', 'mzt', 'pt', 'mpt',
    q in (1.0, 2.5, 5.0, 10.0). Raises ValueError for a cell, law or arm not on the grid."""
    if int(m) != m or int(T) != T or m < 0 or T < 1:
        raise ValueError("m and T must be integers, m >= 0 and T >= 1")
    key = f"m{int(m)}_T{int(T)}"
    out, have = {}, set()
    src = QUANTILES if path is None else path
    with open(src, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            have.add((r["cell"], r["errors"], r["arm"]))
            if (r["cell"], r["errors"], r["arm"]) == (key, errors, arm):
                out.setdefault(r["statistic"], {})[float(r["q"])] = (float(r["quantile"]),
                                                                     float(r["se"]))
    if not out:
        cellsets = sorted({c for c, _e, _a in have}, key=lambda c: (int(c[1:].split("_T")[0]),
                                                                   int(c.split("_T")[1])))
        raise ValueError(f"no row for cell {key}, errors {errors!r}, arm {arm!r}; the cells: "
                         f"{', '.join(cellsets)}; errors and arms per cell: see "
                         f"{os.path.relpath(src, ROOT)}")
    return out


def simulate_quantiles(T, break_dates, R, seed, law="iid", param=()):
    """The quantiles and rejection frequencies of the five statistics (MZ_alpha, MSB, MZ_t,
    P_T, MPT at cbar = -7, s2_AR with the MAIC) for any T and break dates, simulated by this
    module's block_unit: R replications y_t = u_t, u_t = u_{t-1} + v_t, u_0 = 0, replication
    r reading np.random.default_rng(seed + r) (mlb/sieve_size_mc.draw_outer).

    T            the sample size (T >= 20);
    break_dates  the break dates bp_1 < ... < bp_m in 1, ..., T - 1 (DU_j = 1{t > bp_j});
    R            the replications (2 <= R <= 10**9);
    seed         an integer >= 0 (seed + R < 2**63 - 1);
    law, param   the errors: 'iid' (), 'ar1' (rho,) or 'ma1' (theta,), as draw_outer.

    Returns {arm: dict(kmax, n_valid, n_invalid, mean_maic_lag, quantiles={statistic: {q:
    value}}, rejections={statistic: {level: frequency}})}; arm 'kmax12', and 'kmax_np' (kmax =
    int(12 (T/100)^(1/4))) on i.i.d. errors with T <= 100. A quantile is the numpy
    percentile (linear) of the valid draws; a frequency, the share of the valid draws below
    the asymptotic critical value of that level (ASY). With the cell's dates and the seed of
    one block of a stream of the grid (seed0 + b * r_block, R = r_block), it returns that
    block's numbers."""
    if int(T) != T or int(T) < 20:
        raise ValueError("T must be an integer >= 20")
    T = int(T)
    _y, bp = SM._check_series(np.zeros(T), break_dates)
    if int(R) != R or not (2 <= int(R) <= A.STRIDE):
        raise ValueError("R must be an integer in 2, ..., 10**9")
    if int(seed) != seed or int(seed) < 0 or int(seed) + int(R) >= 2 ** 63 - 1:
        raise ValueError("seed must be an integer >= 0 (seed + R < 2**63 - 1)")
    if law not in ("iid", "ar1", "ma1") or len(param) != (0 if law == "iid" else 1):
        raise ValueError("law, param: 'iid' with (), 'ar1' with (rho,) or 'ma1' with (theta,)")
    if law == "ar1" and not abs(param[0]) < 1:
        raise ValueError("the AR(1) root must be inside (-1, 1)")
    got = block_unit(("user", len(bp), T, bp, law, tuple(float(x) for x in param), 0,
                      int(seed), int(R)))
    out = {}
    for an, km in arms(T, law):
        d = got[an]
        n = d["n"]
        out[an] = dict(kmax=km, n_valid=n, n_invalid=d["n_invalid"],
                       mean_maic_lag=d["lag_sum"] / n if n else float("nan"),
                       quantiles={st: {q: d[f"q_{st}_{q!r}"] for q in QS} for st in STATS},
                       rejections={st: {lev: d[f"nrej_{st}_{lev}"] / n if n else float("nan")
                                        for lev in LEVELS} for st in STATS})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--measure-cost", action="store_true")
    ap.add_argument("--r-block", type=int, default=None,
                    help=f"replications per block (default {R_BLOCK}): the first 20 r-block "
                         "replications of every stream")
    ap.add_argument("--quick", action="store_true",
                    help=f"the head run: --r-block {QUICK_R_BLOCK} (the first "
                         f"{N_BLOCKS * QUICK_R_BLOCK} replications of every stream)")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick and a.r_block is not None and a.r_block != QUICK_R_BLOCK:
        ap.error(f"--quick runs --r-block {QUICK_R_BLOCK}; leave out --r-block")
    rb = QUICK_R_BLOCK if a.quick else (a.r_block if a.r_block is not None else R_BLOCK)
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    if a.measure_cost:
        c = measure_cost()
        print(json.dumps(dict(seconds_per_replication_and_arm=c,
                              n_streams=len(streams()),
                              replication_arms=sum(N_BLOCKS * R_BLOCK * len(arms(T, law))
                                                   for _k, _m, T, _bp, law, _p in streams()),
                              by_T={T: sum(N_BLOCKS * R_BLOCK * len(arms(T2, law))
                                           for _k, _m, T2, _bp, law, _p in streams() if T2 == T)
                                    for T in sorted({s[2] for s in streams()})}), indent=1))
        return 0
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS,
                             [os.path.join(ROOT, *p.split("/")) for p in (
                                 "mlb/kernel_numba.py", "mlb/break_dates.py", "mlb/critical_values_blocks.py",
                                 "mlb/sieve_size_mc.py", "mlb/app_seeds.py",
                                 "mlb/general_seeds.py")])
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "asy_size_maic_work", fp)
    _resume.Work(work, fp)       # the folder and its FINGERPRINT, once, before the workers start
    pos = positions()
    assert rb <= A.STRIDE // N_BLOCKS
    jobs = [(k, m, T, bp, law, prm, b, A.BASE + A.STRIDE * pos[(k, _law_key(law, prm))], rb, work, fp)
            for k, m, T, bp, law, prm in streams() for b in range(N_BLOCKS)]
    jobs.sort(key=lambda j: -j[2])
    reg = sorted(p for p in pos.values() if p < GS.FIRST)
    gen = sorted(p for p in pos.values() if p >= GS.FIRST)
    print(f"[asy_size_maic] {len(streams())} streams x {N_BLOCKS} blocks of {rb} = {len(jobs)} units, "
          f"{a.jobs} processes; positions {reg[0]}-{reg[-1]} and {gen[0]}-{gen[-1]}; checkpoints in {work}",
          flush=True)
    got = _pool(jobs, a.jobs, t0, "asy_size_maic")
    R_rows, Q_rows, C_rows, rates, quants = _tables(streams(), got, pos)
    os.makedirs(out_dir, exist_ok=True)
    _csv(os.path.join(out_dir, "asy_size_rates.csv"), R_rows)
    _csv(os.path.join(out_dir, "asy_size_quantiles.csv"), Q_rows)
    _csv(os.path.join(out_dir, "asy_size_cells.csv"), C_rows)
    rec = dict(fingerprint=fp, n_streams=len(streams()), n_units=len(jobs), R=N_BLOCKS * rb, r_block=rb,
               positions=dict(first=reg[0], last=reg[-1], general_first=gen[0], general_last=gen[-1]),
               read_from_checkpoints=sum(1 for g in got if g[2]), wall_seconds=time.time() - t0)
    with open(os.path.join(out_dir, "asy_size_maic.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[asy_size_maic] wrote {out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
