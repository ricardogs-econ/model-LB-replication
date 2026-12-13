#!/usr/bin/env python3
"""The median bias of the least-squares autoregressive estimate by the number of level dummies,
at T = 52 (the median-bias numbers of Section 6.5 of the article and Section S4.6 of the
supplement).

DGP. The residual series u follows an AR(p + 1) in levels with sum of coefficients alpha, in the
ADF form Delta u_t = (alpha - 1) u_{t-1} + sum_{j<=p} c_j Delta u_{t-j} + e_t (level coefficients
ppp_sieve.adf_to_levels(alpha, c)); p = 0, and p = 1 with c_1 = C1 = 0.4; e Gaussian with unit
variance (every statistic here is scale invariant); alpha in ALPHAS: 1, 0.95 and the half-lives 5,
4 and 3 years, alpha_h = ppp_sieve.alpha_h(h) = 0.5^(1/h) exactly (0.871, 0.841 and 0.794 to three
decimals). For alpha < 1 the pre-sample state (u_0, ..., u_{-p}) is drawn from the exact
stationary law of the AR(p + 1) (ppp_application.stationary_cov, a Cholesky factor); for alpha = 1
the pre-sample state is zero (u_0 = 0, and for p = 1 also u_{-1} = 0). Replication r of a cell:
g = default_rng(seed0 + r); e = g.standard_normal(T), then, for alpha < 1,
z = g.standard_normal(p + 1) and the state L z; u_1..u_T = ppp_application.gen_levels_nb(T, 0, a,
state, e). A level shift at the design's dates would not change anything below (the residual on
the design removes it exactly), so q = u.

DESIGNS. No break (the constant), one break at position 13, two at (13, 20), the Australian
(11, 13) (break_pos as in mlb/ppp_sieve: DU_t = 1{t0 >= b}).

ESTIMATOR. Exactly that of the half-lives (mlb/ppp_half_lives.py): u_hat = residual(q, bp) (the
OLS residual on the design; the demeaned series for no break), then alpha_hat, the sum of the
level coefficients of the AR(p + 1) with a constant by least squares, = 1 + the coefficient on
y_{t-1} of the ADF regression with a constant (adf_const_nb(u_hat, p)[0], the half-lives'
alpha_ols); the fitted order is the true p.

RECORDED per cell (R = R_DEFAULT = 100,000): the mean of alpha_hat - alpha with its se
(sd / sqrt R); the median of alpha_hat - alpha with its se (blocks of 8 and 20 contiguous in r,
the larger, as ppp_application.block_se); the half-life HL(x) = ln 0.5 / ln x (0 for x <= 0, inf
for x >= 1; ppp_half_lives.half_life): HL(alpha) (true), the median over r of HL(alpha_hat) (for
an even R the mean of the two middle values, inf if either is inf: ppp_application.median_inf's
rule) and HL(median alpha_hat); the share of alpha_hat >= 1 with its binomial se.

SEEDS. One position per cell, FIRST_POSITION = 2619 on, in the order of cells() (positions()):
the items lsbias|<design>|p<p>|<alpha label> of mlb/app_seeds.REGISTRY (listed in
mlb/app_seeds_extra.csv), after the application's 1,793 items (asserted, with the registry's
first free position 2790); seed0 = BASE + STRIDE * position.

RESUMABLE: one checkpoint per (cell, chunk of CHUNK replications) under --work (default
output/replicate/steps/ls_median_bias_work/<fingerprint>); a chunk is read back only if its
fingerprint and specification match; at most 8 processes. The first 5 replications of every cell
are recomputed from their seeds and must equal the stored ones.

OUTPUTS (--out-dir, default output/replicate/steps/ls_median_bias): ls_median_bias.csv (one row
per cell, 40 rows, columns COLS) and ls_median_bias.json (the fingerprint, the registry size, the
positions, R, the number of cells, and the run's processes, checkpoints read and wall time). The
reference results are reference/serial_dependence/ls_median_bias/.

--quick: a head run, R = QUICK_R = 2,000 (replications 0-1,999 of every cell, the same seeds),
through the whole pipeline (draws, summaries, the written files), into
output/replicate/steps/ls_median_bias_quick unless --out-dir is given.

    python mlb/ls_median_bias.py [--jobs 8]          # R = 100,000: about 85 s at 8 processes
    python mlb/ls_median_bias.py --quick [--jobs 8]
    python mlb/ls_median_bias.py --measure-cost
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

import numpy as np  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402
from mlb import ppp_half_lives as HL  # noqa: E402
from mlb import ppp_sieve as S  # noqa: E402

OUT = os.path.join(ROOT, "output", "replicate", "steps", "ls_median_bias")
QUICK_OUT = os.path.join(ROOT, "output", "replicate", "steps", "ls_median_bias_quick")
T = 52
FIRST_POSITION = 2619
R_DEFAULT = 100_000
QUICK_R = 2_000                 # --quick: the head run's R (used only with --quick)
CHUNK = 25_000
C1 = 0.4
ALPHAS = (("1", 1.0), ("0.95", 0.95), ("hl5", S.alpha_h(5)), ("hl4", S.alpha_h(4)), ("hl3", S.alpha_h(3)))
PS = (0, 1)
DESIGNS = (("none", ()), ("b13", (13,)), ("b13-20", (13, 20)), ("AUD_b11-13", (11, 13)))
COMPUTE_FUNCTIONS = ("cells", "positions", "dgp", "chunk", "_unit", "summarize", "main")
COMPUTE_PARAMETERS = ("T", "FIRST_POSITION", "R_DEFAULT", "CHUNK", "C1", "ALPHAS", "PS", "DESIGNS")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_half_lives.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py")]
COLS = ["design", "break_pos", "m", "p", "c1", "alpha_label", "alpha", "R", "position", "seed0", "mean_bias",
        "mean_bias_se", "median_alpha_hat", "median_bias", "median_bias_se8", "median_bias_se20", "median_bias_se",
        "hl_true", "hl_median", "hl_at_median_alpha", "share_ge1", "share_ge1_se", "n_nonfinite"]


def cells():
    """[(design label, bp, p, alpha label, alpha)] in the order the positions are taken."""
    return [(dl, bp, p, al, a) for dl, bp in DESIGNS for p in PS for al, a in ALPHAS]


def positions():
    return {f"lsbias|{dl}|p{p}|{al}": FIRST_POSITION + i for i, (dl, _bp, p, al, _a) in enumerate(cells())}


def dgp(alpha, p):
    """(level coefficients a, Cholesky factor of the stationary state or None for alpha = 1)."""
    a = S.adf_to_levels(alpha, [C1] * p)
    return a, (np.linalg.cholesky(PA.stationary_cov(a)) if alpha < 1.0 else None)


def chunk(bp, p, alpha, seed0, r0, r1):
    a, L = dgp(alpha, p)
    out = np.empty(r1 - r0)
    for i, r in enumerate(range(r0, r1)):
        g = np.random.default_rng(seed0 + r)
        e = g.standard_normal(T)
        s0 = L @ g.standard_normal(p + 1) if L is not None else np.zeros(p + 1)
        u = PA.gen_levels_nb(T, 0, a, s0, e)
        out[i] = HL.adf_const_nb(np.ascontiguousarray(HL.residual(u, bp)), p)[0]
    return out


def _unit(job):
    key, bp, p, alpha, R, r0, r1, seed0, work, fp = job
    name = f"{key.replace('|', '__')}__R{R}__r{r0}-{r1}"
    path = os.path.join(work, name + ".npz")
    spec = repr((tuple(bp), p, alpha, seed0))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return key, r0, z["x"], True
        except Exception:  # a damaged checkpoint is computed again
            pass
    x = chunk(bp, p, alpha, seed0, r0, r1)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return key, r0, x, False


def _median_inf(v):
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    if n % 2:
        return float(v[n // 2])
    a, b = v[n // 2 - 1], v[n // 2]
    return float("inf") if (np.isinf(a) or np.isinf(b)) else float((a + b) / 2)


def summarize(ah, alpha):
    R = len(ah)
    d = ah - alpha
    nonfin = int(np.sum(~np.isfinite(ah)))
    assert nonfin == 0, nonfin
    blocks = {B: np.array([np.median(d[a:b]) for a, b in zip(PA.block_edges(R, B)[:-1], PA.block_edges(R, B)[1:])])
              for B in PA.BLOCKS}
    s8, s20, se = PA.block_se(blocks)
    share = float(np.mean(ah >= 1.0))
    hls = np.array([HL.half_life(float(x)) for x in ah])
    med = float(np.median(ah))
    return dict(R=R, mean_bias=float(np.mean(d)), mean_bias_se=float(np.std(d, ddof=1) / np.sqrt(R)),
                median_alpha_hat=med, median_bias=float(np.median(d)), median_bias_se8=s8, median_bias_se20=s20,
                median_bias_se=se, hl_true=HL.half_life(alpha), hl_median=_median_inf(hls),
                hl_at_median_alpha=HL.half_life(med), share_ge1=share,
                share_ge1_se=float(np.sqrt(share * (1 - share) / R)), n_nonfinite=nonfin)


def measure_cost(n=4000):
    out = {}
    for dl, bp in DESIGNS:
        for p in PS:
            chunk(bp, p, 0.95, 12345, 0, 20)
            t0 = time.perf_counter()
            chunk(bp, p, 0.95, 12345, 0, n)
            out[f"{dl}|p{p}"] = (time.perf_counter() - t0) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--R", type=int, default=R_DEFAULT)
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None, help="default: output/replicate/steps/ls_median_bias "
                    "(output/replicate/steps/ls_median_bias_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help=f"a head run: R = {QUICK_R}, the same seeds, the whole pipeline")
    ap.add_argument("--measure-cost", action="store_true")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick:
        if a.R != R_DEFAULT:
            ap.error("--quick sets R; give --quick or --R, not both")
        a.R = QUICK_R
    a.out_dir = a.out_dir or (QUICK_OUT if a.quick else OUT)
    if a.R != R_DEFAULT and os.path.normcase(os.path.realpath(a.out_dir)) == os.path.normcase(os.path.realpath(OUT)):
        ap.error("a run with another R needs an --out-dir other than the default")
    if a.measure_cost:
        print(json.dumps(measure_cost(), indent=1))
        return 0
    assert len(A.ITEMS) == 1793, len(A.ITEMS)
    assert A.FIRST_FREE == 2790, A.FIRST_FREE
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "ls_median_bias_work", fp)
    os.makedirs(work, exist_ok=True)
    pos = positions()
    jl = []
    for dl, bp, p, al, alpha in cells():
        key = f"lsbias|{dl}|p{p}|{al}"
        s0 = A.BASE + A.STRIDE * pos[key]
        jl += [(key, bp, p, alpha, a.R, r0, min(r0 + CHUNK, a.R), s0, work, fp) for r0 in range(0, a.R, CHUNK)]
    print(f"[ls_median_bias] fingerprint {fp}; {len(cells())} cells, R = {a.R}; positions "
          f"{min(pos.values())}-{max(pos.values())}; {a.jobs} processes; checkpoints in {work}", flush=True)
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_unit, jl, chunksize=1), 1):
                got.append(g)
                if i % 20 == 0 or i == len(jl):
                    print(f"[ls_median_bias] {i}/{len(jl)} chunks, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_unit(j) for j in jl]
    parts = {}
    for key, r0, x, _res in got:
        parts.setdefault(key, []).append((r0, x))
    rows = []
    for dl, bp, p, al, alpha in cells():
        key = f"lsbias|{dl}|p{p}|{al}"
        ah = np.concatenate([x for _r0, x in sorted(parts[key], key=lambda t: t[0])])
        s0 = A.BASE + A.STRIDE * pos[key]
        assert len(ah) == a.R and PA.same(ah[:5], chunk(bp, p, alpha, s0, 0, 5))   # the head, recomputed
        rows.append(dict(design=dl, break_pos="|".join(map(str, bp)), m=len(bp), p=p, c1=C1 if p else 0.0,
                         alpha_label=al, alpha=alpha, position=pos[key], seed0=s0, **summarize(ah, alpha)))
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in rows:
        w.writerow([PA.fmt(r[c]) for c in COLS])
    with open(os.path.join(a.out_dir, "ls_median_bias.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(fingerprint=fp, registry_items=len(A.ITEMS), positions=[min(pos.values()), max(pos.values())],
               first_free_position=max(pos.values()) + 1, R=a.R, cells=len(rows), jobs=a.jobs,
               chunks_read_from_checkpoints=sum(1 for g in got if g[3]), wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "ls_median_bias.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[ls_median_bias] wrote {a.out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
