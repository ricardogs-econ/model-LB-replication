#!/usr/bin/env python3
"""Exact finite-sample critical values, sizes and powers of the feasible statistics P_T,
MPT, MZ_alpha and MSB at cbar = -7, with two variance estimators that are quadratic forms
in y.

Printed in Section 4.2 of the article (Panel C of Table 2, the comparison with ERS
(1996), Table I, and the exact sizes and powers at T = 50) and in Sections S2.4 and S3.3
of the supplement (the error bounds and the design of the exact critical values).

THE REPRESENTATION. Model LB with theta = 0, Gaussian i.i.d. innovations, u_0 = 0:
y = L_c e (envelope_exact._Lc). With Z = [1, DU_1..DU_m] (DU_j = 1{t > tau_j}), D_a the
quasi-difference with the first row kept as a level (envelope_exact._D), Z_a = D_a Z and
R_a = I - Z_a (Z_a'Z_a)^{-1} Z_a' (kernel_numba.glsd_nb without its ridge):

    S(abar) = y' Q_abar y,  S(1) = y' Q_1 y,  Q_a = D_a' R_a' R_a D_a,
    ytilde  = M y,  M = I - Z (Z_abar'Z_abar)^{-1} Z_abar' D_abar      (glsd_nb's yt),
    N1      = ytilde_T^2 / T,
    Q2      = T^-2 sum_{t=1}^{T-1} ytilde_t^2                         (mstats_nb's sumyt2),
    s2_Delta = (T-1)^-1 sum_{t=2}^{T} (Delta ytilde_t)^2               (s2ar_diff_nb),
    omega2_ERS = S(1) / T                                     (ERS 1996, note to Table I).

With s2 = y'Cy one of the two estimators and x real (x > 0 for MSB):

    P_T  < x  <=>  e'L_c'[Q_abar - abar Q_1 - x C]L_c e < 0
    MPT  < x  <=>  e'L_c'[cbar^2 Q2 - cbar N1 - x C]L_c e < 0
    MZ_a < x  <=>  e'L_c'[N1 - C - 2x Q2]L_c e < 0
    MSB  < x  <=>  e'L_c'[Q2 - x^2 C]L_c e < 0

the statistics being those of kernel_numba.mstats_nb (P_T = [S(abar) - abar S(1)]/s2;
MPT = [cbar^2 Q2 - cbar N1]/s2; MZ_a = (N1 - s2)/(2 Q2); MSB = sqrt(Q2/s2)). Each
probability is P(sum_i lam_i chi2_1 < 0), lam the eigenvalues of the bracketed matrix
sandwiched by L_c (syevr; |lam| <= EIG_TOL dropped, as envelope_exact.eig_K), by Imhof's
integral with the kernel's integrand and tolerances (envelope_exact.imhof_cdf); a
critical value is the root of P(stat < x) = level (brentq, xtol XTOL, from a bracket that
is widened until it holds the root). No simulation enters, and there is no seed.

THE RIDGE AND THE FLOOR. glsd_nb adds 1e-10 to the diagonal of Z_a'Z_a; the exact object
here has no ridge (as envelope_exact). With the ridge every statistic is still a ratio of
quadratic forms in y (R_a becomes I - Z_a (Z_a'Z_a + 1e-10 I)^{-1} Z_a', no longer a
projection, and Q_a = D_a'R_a'R_a D_a), so every critical value is computed a second time
with the ridge (cv_ridge): the effect of the ridge is that difference, exactly.
s2ar_diff_nb floors s2_Delta at 1e-10; the floor changes a statistic only on the event
s2_Delta < 1e-10, whose probability is at most P(lam_min chi2_r < 1e-10) (lam_min the
smallest and r the number of nonzero eigenvalues of L_c'C L_c): floor_bound_log10, under
c = 0 and c = -20. omega2_ERS is not in the kernel and has no floor.

SETS (cbar = -7; levels 1, 2.5, 5, 10%):
  cvb      the 51 cells (m, T) of mlb/critical_values_blocks.py, its break placement
           (lambda_j = j/(m+1), kernel_numba.break_pos_from_lambdas);
  surface  the 432 configurations of cbar_surface_exact.csv (break_dates(T, lambda));
  designs  the 54 designs of the lattice at T = 50 (mlb/general_designs.py: the constant
           alone and the 53 break configurations of the calibration grid, m = 1, ..., 5;
           keys as in reference/theory/designs/general_designs.csv);
  figure1  the 18 cells (m, T) of mlb/size_figure.py (m = 0, 1, 2; T = 50, 60, 80, 100,
           150, 200), lambda_j = j/(m+1).
A design (T, break dates) shared by several sets is computed once. "figure1" is the set's
name in the output files; it is not a figure of the article (Figure 1 is the exact
envelope at T = 50, Figure 2 the nine series).

COMPUTED per design, estimator and statistic: the four critical values with the error
budget; the exact size of the asymptotic critical values ASY (P_T: ERS 1996, Table I,
panel A, T = infinity; MZ_a, MSB, MPT: Ng and Perron 2001, Table 1, p = 0, cbar = -7);
and on cvb and designs the exact power of the 5% test with its exact critical value at c
in POWER_C, beside the power of the infeasible statistic L_T(-7) = [S(abar) - S(1)]/sigma2
with its exact 5% critical value (power_LT_known_variance, envelope_exact; at c = -7 it is
power_exact of mlb/limit_cv_size.py) and the power envelope at c (the test L_T(c) at its
own exact 5% critical value, power_envelope).

ERROR BUDGET at each critical value x*: abs_err_P = max(quad's error estimate / pi,
|P - P with epsabs 1e-14, epsrel 1e-13, limit 20000|, |P - P with the eigenvalues from
syevd|, |P - P with no eigenvalue dropped|); density = (P(x* + h) - P(x* - h)) / 2h with
h = 1e-4 max(1, |x*|); cv_err = abs_err_P / density + XTOL (the root's own tolerance);
rounding_margin = the distance of x* to the nearest boundary of rounding to 4 decimals
(cv_err below it means the 4-decimal value is certain). Sizes and powers carry abs_err_P.

Outputs (default output/replicate/steps/pt_exact/, or --out-dir): pt_exact_cv.csv,
pt_exact_size.csv, pt_exact_power.csv, pt_exact_summary.json (counts, budgets, ridge and
floor, fingerprint). Reference: reference/calibration/pt_exact/ holds pt_exact_cv.csv with
the rows of the sets cvb and designs and of the three figure1 cells at T = 100, and
pt_exact_summary.json; pt_exact_size.csv and pt_exact_power.csv have no reference. Resumable
(mlb/_resume.py): one checkpoint per design in --work (default
output/replicate/steps/pt_exact_work/<fingerprint>); at most 8 processes. The whole run
takes about 20 minutes at 8 processes.

--quick computes a subset of the rows (QUICK_ROWS: the 54 designs at T = 50 and the
equispaced cells of critical_values_blocks and of size_figure at T = 100; 63 rows, 60
distinct designs; about two minutes at 8 processes), written to
output/replicate/steps/pt_exact_quick/; the step
pt_exact_quick of mlb/steps.py compares each row of its pt_exact_cv.csv with the row of
reference/calibration/pt_exact/pt_exact_cv.csv that has the same set, key, m, T, break
dates, estimator, statistic and level. --rows selects rows by "set:key"
("set:*" for a whole set); --limit keeps the first N rows.

--ers-table, a check against a published reference: the exact critical values of P_T
with omega2_ERS, no break, T = 50, 100 and 200, beside ERS (1996), Table I, panel A
(simulated values to two decimals: the differences are printed as information), and
against the cvb rows of reference/calibration/pt_exact/pt_exact_cv.csv, which decide
(within 1e-9 max(1, |x|)). It writes pt_exact_ers_table_I.json to --out-dir.

exact_critical_values(T, break_dates, cbar, estimator, levels) returns the exact critical
values of P_T (or of MPT, MZ_alpha, MSB) of one design at any cbar, with their error
budget.

--equispaced: the equispaced designs lambda_j = j/(m+1), m = 0, ..., 5 at T = 50 and 100,
and m = 0, 1, 2 at T = 52 (the sample size of the application), with s2_Delta: each
statistic's exact 5% critical value, the exact size of its asymptotic 5% critical value
and, at T = 50 and 52, its exact power at c = -7 against its exact 5% critical value. Beside them, at every row, the column envelope_LT_sigma2_known_power_c-7: the exact
power at c = cbar = -7 of the 5% point-optimal test L_T with sigma^2 known and u_0 = 0 at the
same break dates (envelope_power, the computation of Table 1, Panel B); it is the bound, not
a feasible statistic. Last, the column envelope_LT_sigma2_known_size_b_inf: the exact size
under the null of the same test against the 5% point b_inf of its limit law
(envelope_size_limit_cv, the column size_limit_cv of Table 1, Panel B). It writes pt_exact_equispaced.csv to --out-dir (reference:
reference/calibration/pt_exact/pt_exact_equispaced.csv).

    python mlb/pt_exact.py [--jobs 8] [--out-dir D] [--work DIR]
    python mlb/pt_exact.py --quick [--jobs 8]
    python mlb/pt_exact.py --ers-table [--out-dir D]
    python mlb/pt_exact.py --equispaced [--out-dir D]
"""
import argparse
import csv
import io
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_pp = os.environ.get("PYTHONPATH", "")
if ROOT not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = ROOT + (os.pathsep + _pp if _pp else "")

import numpy as np  # noqa: E402
from scipy import linalg, optimize, stats  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import kolmogorov_distance as A1  # noqa: E402
from mlb import envelope_exact as EX  # noqa: E402
from mlb import envelope_limit as EL  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

CBAR = -7.0
LEVELS = (0.01, 0.025, 0.05, 0.10)
LEVEL_LABEL = {0.01: "1", 0.025: "2.5", 0.05: "5", 0.10: "10"}
STATS = ("pt", "mpt", "mza", "msb")
ESTIMATORS = ("s2_delta", "omega2_ers")
ASY = {"pt": {0.01: 1.99, 0.025: 2.55, 0.05: 3.26, 0.10: 4.48},
       "mza": {0.01: -13.8, 0.05: -8.1, 0.10: -5.7},
       "msb": {0.01: 0.174, 0.05: 0.233, 0.10: 0.275},
       "mpt": {0.01: 1.78, 0.05: 3.17, 0.10: 4.45}}
ASY_SOURCE = {"pt": "ERS (1996), Table I",
              "mza": "Ng and Perron (2001), Table 1, p = 0, cbar = -7 (working paper)",
              "msb": "Ng and Perron (2001), Table 1, p = 0, cbar = -7 (working paper)",
              "mpt": "Ng and Perron (2001), Table 1, p = 0, cbar = -7 (working paper)"}
POWER_C = (-7.0, -5.0, -10.0, -15.0, -20.0)
POWER_SETS = ("cvb", "designs")
RIDGE = 1e-10
FLOOR = 1e-10
EIG_TOL = EX._EIG_TOL
XTOL = 1e-12
TIGHT = dict(epsabs=1e-14, epsrel=1e-13, limit=20000)
FLOOR_C = (0.0, -20.0)
SURFACE = os.path.join(ROOT, "reference", "calibration", "cbar_surface_exact",
                       "cbar_surface_exact.csv")
NAME = "pt_exact"
OUT = os.path.join(ROOT, "output", "replicate", "steps", NAME)
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", NAME + "_quick")
REFERENCE_CV = os.path.join(ROOT, "reference", "calibration", "pt_exact", "pt_exact_cv.csv")
# --quick: the 54 designs at T = 50 and the equispaced cells at T = 100
QUICK_ROWS = (("designs:*",) + tuple(f"cvb:m{m}_T100_const" for m in range(6))
              + tuple(f"figure1:m{m}_T100" for m in range(3)))
# --equispaced: (T, the numbers of breaks), in the order of the file; the power at c = -7
# at the T of EQUISPACED_POWER_T
EQUISPACED = ((50, (0, 1, 2, 3, 4, 5)), (52, (0, 1, 2)), (100, (0, 1, 2, 3, 4, 5)))
EQUISPACED_POWER_T = (50, 52)
COMPUTE_FUNCTIONS = ("zmat", "forms", "kmat", "_eig", "probability", "probability_budget", "quantile",
                     "guess", "envelope_power", "floor_bound", "design")
COMPUTE_PARAMETERS = ("CBAR", "LEVELS", "STATS", "ESTIMATORS", "ASY", "POWER_C", "RIDGE",
                      "FLOOR", "EIG_TOL", "XTOL", "TIGHT", "FLOOR_C")
FILES = (os.path.join(ROOT, "mlb", "envelope_exact.py"),
         os.path.join(ROOT, "mlb", "break_dates.py"),
         os.path.join(ROOT, "mlb", "kernel_numba.py"))


# ------------------------------------------------------------------ the quadratic forms
def zmat(T, bp):
    """kernel_numba.build_z_nb: Z = [1, DU_1..DU_m], DU_j[t] = 1{t_1based > tau_j}."""
    t1 = np.arange(1, T + 1)
    return np.column_stack([np.ones(T)] + [(t1 > b).astype(float) for b in bp])


def forms(T, bp, cbar=CBAR, ridge=0.0):
    """The T x T matrices of S(abar), S(1), N1, Q2, s2_Delta and omega2_ERS in y (and M,
    the detrender, and cbar)."""
    Z = zmat(T, bp)
    k = Z.shape[1]
    out = {}
    M = None
    for name, a in (("Sa", 1.0 + cbar / T), ("S1", 1.0)):
        D = EX._D(a, T)
        Za = D @ Z
        G = Za.T @ Za + ridge * np.eye(k)
        R = np.eye(T) - Za @ np.linalg.solve(G, Za.T)
        out[name] = D.T @ R.T @ R @ D
        if name == "Sa":
            M = np.eye(T) - Z @ np.linalg.solve(G, Za.T @ D)
    e = M[T - 1]
    out["N1"] = np.outer(e, e) / T
    J = np.eye(T)
    J[T - 1, T - 1] = 0.0
    out["Q2"] = M.T @ J @ M / T ** 2
    Dl = np.diff(np.eye(T), axis=0)
    out["s2_delta"] = M.T @ Dl.T @ Dl @ M / (T - 1)
    out["omega2_ers"] = out["S1"] / T
    out["M"] = M
    out["cbar"] = cbar
    return out


def kmat(F, stat, est, x, T):
    """The matrix of the event {stat < x} in y, at the detrending cbar of F."""
    cbar, C = F["cbar"], F[est]
    if stat == "pt":
        return F["Sa"] - (1.0 + cbar / T) * F["S1"] - x * C
    if stat == "mpt":
        return cbar * cbar * F["Q2"] - cbar * F["N1"] - x * C
    if stat == "mza":
        return F["N1"] - C - 2.0 * x * F["Q2"]
    if stat == "msb":
        if x <= 0:
            raise ValueError("MSB > 0: P(MSB < x) = 0 for x <= 0")
        return F["Q2"] - x * x * C
    raise ValueError(stat)


def _eig(K, driver="evr", drop=True):
    w = linalg.eigh(0.5 * (K + K.T), eigvals_only=True, driver=driver)
    return w[np.abs(w) > EIG_TOL] if drop else w


def probability(F, L, stat, est, x, T):
    """P(stat < x) under y = L e: Imhof at 0 (envelope_exact.imhof_cdf)."""
    return EX.imhof_cdf(0.0, _eig(L.T @ kmat(F, stat, est, x, T) @ L))


def probability_budget(F, L, stat, est, x, T):
    """(P, abs_err_P): the four error sources of the module docstring."""
    K = L.T @ kmat(F, stat, est, x, T) @ L
    w = _eig(K)
    p, qerr = A1.imhof_with_error(0.0, w)
    p_tight, _ = A1.imhof_with_error(0.0, w, **TIGHT)
    p_evd, _ = A1.imhof_with_error(0.0, _eig(K, driver="evd"))
    p_all, _ = A1.imhof_with_error(0.0, _eig(K, drop=False))
    return p, max(qerr, abs(p - p_tight), abs(p - p_evd), abs(p - p_all))


def guess(stat, level):
    g = {"pt": 3.0, "mpt": 3.0, "mza": -8.0, "msb": 0.23}[stat]
    return ASY.get(stat, {}).get(level, g)


def quantile(F, L, stat, est, level, T):
    """The root of P(stat < x) = level; the bracket is widened until it holds it."""
    def f(x):
        return probability(F, L, stat, est, x, T) - level
    g = guess(stat, level)
    lo, hi = g - 0.5 * abs(g) - 0.05, g + 0.5 * abs(g) + 0.05
    if stat == "msb":
        lo = max(lo, 1e-3)
    for _ in range(200):
        if f(lo) <= 0:
            break
        lo = lo / 2.0 if stat == "msb" else lo - max(1.0, abs(lo))
    else:
        raise RuntimeError("no lower bracket")
    for _ in range(200):
        if f(hi) >= 0:
            break
        hi = hi + max(1.0, abs(hi))
    else:
        raise RuntimeError("no upper bracket")
    return optimize.brentq(f, lo, hi, xtol=XTOL)


def envelope_power(T, bp, c, cbar=CBAR):
    """Power at c of [S(1 + cbar/T) - S(1)] / sigma2 with its exact 5% value."""
    Z = zmat(T, bp)
    A = EX._Q(1.0 + cbar / T, T, Z) - EX._Q(1.0, T, Z)
    b = EX.quantile(EX.eig_K(0.0, cbar, T, Z, A), 0.05)
    return EX.imhof_cdf(b, EX.eig_K(c, cbar, T, Z, A))


def envelope_size_limit_cv(T, bp, cbar=CBAR):
    """Exact size under the null of the same test against the 5% point of its limit law,
    P_null(L_T - cbar <= b_inf) with b_inf = envelope_limit.b_inf(cbar): the computation of
    the column size_limit_cv of mlb/limit_cv_size.py (Table 1, Panel B), here at the break
    dates bp."""
    Z = zmat(T, bp)
    A = EX._Q(1.0 + cbar / T, T, Z) - EX._Q(1.0, T, Z)
    return EX.imhof_cdf(EL.b_inf(cbar) + cbar, EX.eig_K(0.0, cbar, T, Z, A))


def floor_bound(F, L):
    """log10 of P(lam_min chi2_r < FLOOR) >= P(s2_Delta < FLOOR) under y = L e."""
    w = _eig(L.T @ F["s2_delta"] @ L)
    w = w[w > 0]
    return float(stats.chi2.logcdf(FLOOR / w.min(), w.size) / np.log(10)), int(w.size)


def design(T, bp, need_power):
    """Everything computed on one design (T, break dates)."""
    F = forms(T, bp)
    Fr = forms(T, bp, ridge=RIDGE)
    L0 = EX._Lc(0.0, T)
    out = {"cv": {}, "size": {}, "power": {}, "env": {}, "floor": {}}
    for est in ESTIMATORS:
        for stat in STATS:
            key = f"{est}|{stat}"
            cvs = {}
            for lev in LEVELS:
                x = quantile(F, L0, stat, est, lev, T)
                p, err = probability_budget(F, L0, stat, est, x, T)
                h = 1e-4 * max(1.0, abs(x))
                dens = (probability(F, L0, stat, est, x + h, T)
                        - probability(F, L0, stat, est, x - h, T)) / (2 * h)
                xr = quantile(Fr, L0, stat, est, lev, T)
                q4 = x * 1e4
                margin = abs(q4 - (np.floor(q4) + 0.5)) * 1e-4
                cvs[LEVEL_LABEL[lev]] = dict(cv=x, p_at_cv=p, abs_err_P=err, density=dens,
                                             cv_err=err / dens + XTOL, rounding_margin=margin,
                                             cv_ridge=xr, ridge_shift=xr - x)
            out["cv"][key] = cvs
            out["size"][key] = {LEVEL_LABEL[lev]: dict(zip(("asy_cv", "size", "abs_err_P"),
                                                           (a,) + probability_budget(F, L0, stat, est, a, T)))
                                for lev, a in ASY[stat].items()}
            if need_power:
                x5 = cvs["5"]["cv"]
                pw = {}
                for c in POWER_C:
                    p, err = probability_budget(F, EX._Lc(c, T), stat, est, x5, T)
                    pw[repr(c)] = dict(power=p, abs_err_P=err)
                out["power"][key] = pw
    if need_power:
        for c in POWER_C:
            out["env"][repr(c)] = dict(power_LT_known_variance=envelope_power(T, bp, c),
                                       power_envelope=envelope_power(T, bp, c, cbar=c))
    for c in FLOOR_C:
        b, r = floor_bound(F, EX._Lc(c, T))
        out["floor"][repr(c)] = dict(log10_bound=b, rank=r)
    return out


# ------------------------------------------------------------------------- the sets
def sets():
    """[(set, key, m, T, break dates)] in the order of the outputs."""
    from mlb import critical_values_blocks as CVB
    from mlb import general_designs as GD
    from mlb import kernel_numba as kn
    from mlb import size_figure as SF
    out = []
    for m, T, lam in CVB.cells():
        out.append(("cvb", CVB.cell_key(m, T), m, T,
                    tuple(int(b) for b in kn.break_pos_from_lambdas(T, list(lam)))))
    with open(SURFACE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            m, T = int(r["m"]), int(r["T"])
            lam = tuple(float(r[f"lambda{j}"]) for j in range(1, m + 1))
            out.append(("surface", r["config_key"], m, T, tuple(break_dates(T, lam))))
    for cfg, m, pos, _lam, _ in GD.configs("lattice"):
        out.append(("designs", cfg, m, GD.T_DESIGN, tuple(pos)))
    for m, T in SF.FIGURE_CELLS:
        lam = [j / (m + 1) for j in range(1, m + 1)]
        out.append(("figure1", f"m{m}_T{T}", m, T,
                    tuple(int(b) for b in kn.break_pos_from_lambdas(T, lam))))
    return out


def _dkey(T, bp):
    return f"T{T}_bp{'-'.join(map(str, bp)) or 'none'}"


def _plain(o):
    """numpy scalars to Python numbers, recursively (JSON keeps every float exactly)."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def _worker(job):
    T, bp, need_power, work, fp = job
    W = _resume.Work(work, fp)
    name = _dkey(T, bp) + ("_p" if need_power else "")
    got = W.load(name)
    if got is not None:
        return (T, bp), got, True
    res = _plain(design(T, bp, need_power))
    W.save(name, res)
    return (T, bp), res, False


def _csv(path, rows):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def _pool_map(fn, jobs, n, tag):
    t0 = time.time()
    got = []
    if n > 1:
        from multiprocessing import Pool
        with Pool(n) as pool:
            for i, g in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
                got.append(g)
                if i % 25 == 0 or i == len(jobs):
                    print(f"[{tag}] {i}/{len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [fn(j) for j in jobs]
    return got


def select_rows(S, tokens):
    """The rows of S named by "set:key" (or "set:*"), in the order of S; every token must
    name at least one row."""
    want = [tuple(t.split(":", 1)) for t in tokens]
    for w in want:
        if len(w) != 2 or not any(s == w[0] and w[1] in ("*", k) for s, k, *_ in S):
            raise SystemExit(f"--rows: {':'.join(w)!r} names no row (set:key or set:*)")
    return [x for x in S if any(x[0] == s and k in ("*", x[1]) for s, k in want)]


def run(a):
    mod = sys.modules[__name__]
    from mlb import general_designs as GD
    files = FILES + (SURFACE, GD.FILE, os.path.join(ROOT, "mlb", "general_designs.py"),
                     os.path.abspath(A1.__file__),
                     os.path.join(ROOT, "mlb", "critical_values_blocks.py"),
                     os.path.join(ROOT, "mlb", "size_figure.py"))
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS + ("sets",), COMPUTE_PARAMETERS, files)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", NAME + "_work", fp)
    _resume.Work(work, fp)
    t0 = time.time()
    S = sets()
    if a.rows:
        S = select_rows(S, a.rows)
    if a.limit:
        S = S[: a.limit]
    need = {}
    for s, _k, _m, T, bp in S:
        need[(T, bp)] = need.get((T, bp), False) or s in POWER_SETS
    jobs = sorted(((T, bp, p, work, fp) for (T, bp), p in need.items()), key=lambda j: -j[0])
    print(f"[pt_exact] {len(S)} rows, {len(jobs)} distinct designs, {a.jobs} processes; "
          f"checkpoints in {work}", flush=True)
    got = _pool_map(_worker, jobs, a.jobs, "pt_exact")
    res = {k: r for k, r, _ in got}
    cv_rows, size_rows, power_rows = [], [], []
    for s, key, m, T, bp in S:
        r = res[(T, bp)]
        base = dict(set=s, key=key, m=m, T=T, break_pos="|".join(map(str, bp)))
        for est in ESTIMATORS:
            for stat in STATS:
                k = f"{est}|{stat}"
                for lev, v in r["cv"][k].items():
                    cv_rows.append(dict(base, estimator=est, statistic=stat, level=lev, **v))
                for lev, v in r["size"][k].items():
                    size_rows.append(dict(base, estimator=est, statistic=stat, level=lev, **v))
                if s in POWER_SETS:
                    for c, v in r["power"][k].items():
                        power_rows.append(dict(base, estimator=est, statistic=stat, c=float(c),
                                               cv5=r["cv"][k]["5"]["cv"], **v, **r["env"][c]))
    os.makedirs(a.out_dir, exist_ok=True)
    _csv(os.path.join(a.out_dir, "pt_exact_cv.csv"), cv_rows)
    _csv(os.path.join(a.out_dir, "pt_exact_size.csv"), size_rows)
    if power_rows:
        _csv(os.path.join(a.out_dir, "pt_exact_power.csv"), power_rows)
    floors = [v["log10_bound"] for r in res.values() for v in r["floor"].values()]
    summ = dict(
        fingerprint=fp, cbar=CBAR, n_rows=len(S), n_designs=len(jobs),
        sets={s: sum(1 for x in S if x[0] == s) for s in ("cvb", "surface", "designs", "figure1")},
        asy=dict({s: {LEVEL_LABEL[k]: v for k, v in d.items()} for s, d in ASY.items()},
                 sources=ASY_SOURCE),
        imhof=dict(epsabs=EX.IMHOF_EPSABS, epsrel=EX.IMHOF_EPSREL, limit=EX.IMHOF_LIMIT,
                   tight=TIGHT, eig_tol=EIG_TOL, xtol=XTOL),
        error_budget=dict(
            max_abs_err_P_at_cv=max(r["abs_err_P"] for r in cv_rows),
            max_cv_err=max(r["cv_err"] for r in cv_rows),
            max_cv_err_over_rounding_margin=max(r["cv_err"] / r["rounding_margin"] for r in cv_rows),
            n_cv_err_not_below_rounding_margin=sum(r["cv_err"] >= r["rounding_margin"] for r in cv_rows),
            max_abs_level_error=max(abs(r["p_at_cv"] - float(r["level"]) / 100) for r in cv_rows),
            max_abs_err_P_size=max(r["abs_err_P"] for r in size_rows),
            max_abs_err_P_power=max((r["abs_err_P"] for r in power_rows), default=None)),
        ridge=dict(ridge=RIDGE,
                   max_abs_shift=max(abs(r["ridge_shift"]) for r in cv_rows),
                   max_rel_shift=max(abs(r["ridge_shift"]) / abs(r["cv"]) for r in cv_rows)),
        floor=dict(floor=FLOOR, c=list(FLOOR_C), max_log10_bound=max(floors)),
        wall_seconds=time.time() - t0,
        read_from_checkpoints=sum(1 for g in got if g[2]))
    with open(os.path.join(a.out_dir, "pt_exact_summary.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(summ, fh, indent=1)
        fh.write("\n")
    print(f"[pt_exact] wrote {a.out_dir}; {summ['read_from_checkpoints']} designs read from "
          f"checkpoints; {summ['wall_seconds']:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------- the user function
def exact_critical_values(T, break_dates, cbar=CBAR, estimator="s2_delta", levels=LEVELS,
                          statistic="pt"):
    """The exact critical values of a feasible statistic of one design, with their error
    budget.

    T            the sample size (an integer, at least 10);
    break_dates  the level-shift dates tau_1 < ... < tau_m, integers with
                 1 <= tau_j < T (DU_j = 1{t > tau_j}, t = 1..T); () for the constant
                 alone;
    cbar         the noncentrality parameter (abar = 1 + cbar/T), a negative number;
    estimator    the variance estimator: "s2_delta" (the kernel's) or "omega2_ers";
    levels       the levels, each strictly between 0 and 1 (e.g. (0.01, 0.05, 0.10));
    statistic    "pt" (P_T, the default), "mpt", "mza" (MZ_alpha) or "msb".

    Model LB with Gaussian i.i.d. innovations and u_0 = 0 under the null c = 0, the
    statistics of kernel_numba.mstats_nb without its ridge (see the module docstring).
    Returns {level: dict(cv, p_at_cv, abs_err_P, density, cv_err, rounding_margin)}: the
    root cv of P(statistic < cv) = level (quantile), the probability at it and its error
    budget (probability_budget), the density there, the error of cv (abs_err_P / density
    + XTOL) and the distance of cv to the nearest boundary of rounding to 4 decimals, as
    in pt_exact_cv.csv. The tables of this module call the same functions at cbar = -7.
    """
    T = int(T)
    if T < 10:
        raise ValueError(f"T = {T}: at least 10")
    bp = tuple(int(b) for b in break_dates)
    if any(not 1 <= b < T for b in bp) or any(b1 >= b2 for b1, b2 in zip(bp, bp[1:])):
        raise ValueError(f"break dates {bp}: strictly increasing integers in [1, T)")
    cbar = float(cbar)
    if not (np.isfinite(cbar) and cbar < 0):
        raise ValueError(f"cbar = {cbar}: a negative number")
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator {estimator!r}: one of {ESTIMATORS}")
    if statistic not in STATS:
        raise ValueError(f"statistic {statistic!r}: one of {STATS}")
    levels = tuple(float(v) for v in levels)
    if not levels or any(not 0.0 < v < 1.0 for v in levels):
        raise ValueError(f"levels {levels}: each strictly between 0 and 1")
    F = forms(T, bp, cbar=cbar)
    L0 = EX._Lc(0.0, T)
    out = {}
    for lev in levels:
        x = quantile(F, L0, statistic, estimator, lev, T)
        p, err = probability_budget(F, L0, statistic, estimator, x, T)
        h = 1e-4 * max(1.0, abs(x))
        dens = (probability(F, L0, statistic, estimator, x + h, T)
                - probability(F, L0, statistic, estimator, x - h, T)) / (2 * h)
        q4 = x * 1e4
        out[lev] = dict(cv=x, p_at_cv=p, abs_err_P=err, density=dens, cv_err=err / dens + XTOL,
                        rounding_margin=abs(q4 - (np.floor(q4) + 0.5)) * 1e-4)
    return out


# --------------------------------------------------- the check against ERS (1996), Table I
ERS_PRINTED = {50: (1.87, 2.39, 2.97, 3.91), 100: (1.95, 2.47, 3.11, 4.17),
               200: (1.91, 2.47, 3.17, 4.33)}
ERS_SOURCE = "Elliott, Rothenberg and Stock (1996), Table I, panel A (constant), T = 50, 100, 200"
ERS_TOL = 1e-9


def ers_table(a):
    """P_T with omega2_ERS, no break, T = 50, 100, 200 at the four levels: beside ERS's
    printed (simulated) values, and against the cvb rows of the reference table."""
    from mlb import critical_values_blocks as CVB
    t0 = time.time()
    ref = {}
    with open(REFERENCE_CV, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["set"] == "cvb" and r["estimator"] == "omega2_ers" and r["statistic"] == "pt":
                ref[(r["key"], r["level"])] = float(r["cv"])
    rows, bad = [], 0
    for T in (50, 100, 200):
        F = forms(T, ())
        L0 = EX._Lc(0.0, T)
        for i, lev in enumerate(LEVELS):
            x = quantile(F, L0, "pt", "omega2_ers", lev, T)
            r = ref.get((CVB.cell_key(0, T), LEVEL_LABEL[lev]))
            ok = r is not None and abs(x - r) <= ERS_TOL * max(1.0, abs(r))
            bad += not ok
            rows.append(dict(T=T, level=LEVEL_LABEL[lev], ers_printed=ERS_PRINTED[T][i], exact=x,
                             exact_minus_printed=x - ERS_PRINTED[T][i], reference_cvb_row=r,
                             equals_reference=ok))
            print(f"[pt_exact] ERS Table I  T = {T:3d}  {LEVEL_LABEL[lev]:>3}%  printed "
                  f"{ERS_PRINTED[T][i]:.2f}  exact {x:.4f}  difference {x - ERS_PRINTED[T][i]:+.4f}  "
                  f"reference row {'equal' if ok else 'DIFFERENT'}", flush=True)
    out = dict(source=ERS_SOURCE, statistic="P_T", estimator="omega2_ers", cbar=CBAR, rows=rows,
               largest_abs_difference_from_printed=max(abs(r["exact_minus_printed"]) for r in rows),
               rows_equal_to_reference=f"{len(rows) - bad} of {len(rows)}", tolerance=ERS_TOL,
               wall_seconds=time.time() - t0)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "pt_exact_ers_table_I.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(f"[pt_exact] ERS (1996) Table I: largest |exact - printed| "
          f"{out['largest_abs_difference_from_printed']:.4f} (their values are simulated, two "
          f"decimals); the reference table's rows equal in {out['rows_equal_to_reference']}",
          flush=True)
    return 0 if bad == 0 else 1


def equispaced(a):
    """The equispaced designs lambda_j = j/(m+1) (EQUISPACED: m = 0, ..., 5 at T = 50 and
    100, m = 0, 1, 2 at T = 52), with s2_Delta: each statistic's exact 5% critical value, the
    exact size of its asymptotic 5% critical value, and (T in EQUISPACED_POWER_T) its exact
    power at c = -7 against its own 5% critical value; last, at every row, the exact power
    at c = -7 of the 5% envelope test (L_T, sigma^2 known, u_0 = 0) at the same break
    dates, and the exact size of that test against the 5% point b_inf of its limit law."""
    t0 = time.time()
    rows = []
    for T, ms in EQUISPACED:
        for m in ms:
            bp = tuple(break_dates(T, [j / (m + 1) for j in range(1, m + 1)]))
            F = forms(T, bp)
            L0 = EX._Lc(0.0, T)
            row = dict(T=T, m=m, break_pos="|".join(map(str, bp)))
            for stat in STATS:
                row[f"{stat}_cv5"] = quantile(F, L0, stat, "s2_delta", 0.05, T)
                row[f"{stat}_size_asy5"] = probability(F, L0, stat, "s2_delta", ASY[stat][0.05], T)
                row[f"{stat}_power_c-7"] = (probability(F, EX._Lc(-7.0, T), stat, "s2_delta",
                                                        row[f"{stat}_cv5"], T)
                                            if T in EQUISPACED_POWER_T else "")
            row["envelope_LT_sigma2_known_power_c-7"] = envelope_power(T, bp, -7.0)
            row["envelope_LT_sigma2_known_size_b_inf"] = envelope_size_limit_cv(T, bp)
            rows.append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    _csv(os.path.join(a.out_dir, "pt_exact_equispaced.csv"), rows)
    print(f"[pt_exact] equispaced designs at T = 50, 52 and 100: {len(rows)} rows; wrote {a.out_dir}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (tests)")
    ap.add_argument("--rows", nargs="+", default=None, metavar="SET:KEY",
                    help='only these rows, "set:key" or "set:*" (the sets: cvb, surface, designs, figure1)')
    ap.add_argument("--quick", action="store_true",
                    help="the rows of QUICK_ROWS (the designs at T = 50, the equispaced cells at T = 100)")
    ap.add_argument("--ers-table", action="store_true",
                    help="the check against ERS (1996), Table I (and the reference table's cvb rows)")
    ap.add_argument("--equispaced", action="store_true",
                    help="the equispaced designs at T = 50, 52 and 100 (s2_Delta): cv, size, power")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick and a.rows is None and a.limit is None:
        a.rows = list(QUICK_ROWS)
    if a.out_dir is None:
        a.out_dir = OUT_QUICK if a.quick else OUT
    if a.equispaced:
        return equispaced(a)
    return ers_table(a) if a.ers_table else run(a)


if __name__ == "__main__":
    sys.exit(main())
