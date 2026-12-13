#!/usr/bin/env python3
"""The distance between the finite-sample law of the statistic and its limit law,
computed exactly at the 54 designs of the lattice at T = 50 (mlb/general_designs.py: the
constant alone and the 53 break configurations of the calibration grid with m = 1, ..., 5)
and at their break fractions at T = 100, 200 and 400 (the Kolmogorov distances of Section
4.1 of the article and of Section S3.2 of the supplement):

    d_T(lambda, cbar; law) = sup_t | F_T(t) - G(t) |,

F_T the distribution function of L_T(cbar) - cbar under Model LB with i.i.d. Gaussian
innovations and u_0 = 0, under the null (c = 0) or on the diagonal (c = cbar); G that
of its limit L = cbar^2 int J_c^2 - cbar J_c(1)^2 under the same c (Section S1 of the
supplement, (N3); ERS 1996, Theorem 1).

CENTERING. Both laws come from the kernel with no rescaling: F_T(t) =
envelope_exact.imhof_cdf(t + cbar, eig_K(c, cbar, T, Z, A)), the statistic being
L_T = [S(abar) - S(1)] / sigma^2 (envelope_exact.py), and G(t) =
envelope_limit.cdf(t, cbar, c), the statistic being L (envelope_limit.py, whose
docstring states L_T => L + cbar). Without regressors S(abar) - S(1) = cbar^2 T^-2
||y_-1||^2 - 2 cbar T^-1 y_-1' Delta y -> cbar^2 int J^2 - cbar (J(1)^2 - 1), which is
L + cbar; the map applied is therefore t -> t + cbar on the finite-sample side only.

DESIGNS. The 54 lattice designs of reference/theory/designs/general_designs.csv
(mlb/general_designs.configs("lattice")): the constant-only design (m = 0, cfg "const")
and the 53 configurations of the calibration grid with m = 1, ..., 5 at T = 50 (cfg the
fractions to three decimals, e.g. "m2_0.150_0.500"). At every T in {50, 100, 200, 400}
the dates are mlb/break_dates.break_dates(T, lam) (the exact floor rule). cbar: -7, and
the design's own tangency point at T = 50 (the file's cbar_half, exact to xtol 1e-9),
the same value at every T.

THE SUPREMUM. L >= 0 (cbar < 0), so G(t) = 0 for t <= 0 and sup_{t <= 0} |F - G| =
F(0): the grid starts at t = 0. The body: step 0.1 on [0, 40] and 0.5 on (40, 100];
the three largest local maxima of |F - G| there (those within 5% of the largest) are
refined by bounded Brent (scipy.optimize.minimize_scalar, xatol = XATOL) on [t_{i-1},
t_{i+1}], every value from the kernel's functions; the largest is d_T and its point
t_argmax. The tail (t >= 100), where the null law of L has a slowly decaying
exponential tail, is certified instead of scanned: F and G increase, so on [a, b]
|F(t) - G(t)| <= max(F(b) - G(a), G(b) - F(a)), and beyond the last point t_hi
|F - G| <= max(1 - F(t_hi), 1 - G(t_hi)). Tail points: step 5 on [100, 200], 10
beyond, until 1 - G <= TAIL_TARGET (null) or 1e-12 (diagonal), computed for G once per
(cbar, law) and shared by the configurations; in each cell an interval whose bound is
not below TAIL_RULE times the largest |F - G| found is halved (new F and G values),
and the grid is extended by steps of 10 while the bound beyond t_hi is not (cap T_CAP).
tail_bound is the largest of these bounds; every reported row has tail_bound <
TAIL_RULE d_T, so the supremum is not in the tail. (In the body, a local maximum of
|F - G| between grid points is found by the refinement; the grid steps are small
against the scale of the two distribution functions.)

ERROR BUDGET at t_argmax:
  abs_err_F = max( quad's error estimate of Imhof's integral / pi (the kernel's
              tolerances epsabs 1e-12, epsrel 1e-10, limit 2000),
              |F - F with epsabs 1e-14, epsrel 1e-13, limit 20000|,
              |F - F with the eigenvalues from LAPACK syevd instead of syevr| );
  abs_err_G = max over scale in {2, 4} of |G - envelope_limit.cdf(..., scale)| (the
              quadrature range widened and the panels narrowed by that factor).
A cell is reported as a number only if d_T exceeds 100 (abs_err_F + abs_err_G);
err_factor = d_T / (abs_err_F + abs_err_G) is written with it.

Outputs (output/replicate/steps/kolmogorov_distance/, or --out-dir):
  kolmogorov_distance.csv           one row per (cfg, T, cbar label, law): 54 designs x 4 T x
                              2 cbar x 2 laws = 864 rows;
  kolmogorov_distance_summary.json  T d_T by m, law and T (min, max, over the configurations
                              and over both cbar labels, and per cbar label); the break
                              dates used at each T; the grid and the tolerances.
  located_points.csv          for every row written that the reference file
                              reference/theory/kolmogorov_distance/kolmogorov_distance.csv
                              has: |F_T - G| evaluated at the reference's t_argmax,
                              against the recomputed d_T (THE LOCATED POINT below).
Exact: no simulation and no seeds. About 1.7 hours at 8 processes: 110 limit curves (-7
and the 54 own tangency points, two laws) of about 2 CPU-minutes each, then 864 cells of
about 40 CPU-seconds on average (more at T = 400).

THE LOCATED POINT. Bounded Brent stops when |x_f - x_m| <= tol2 - (b - a) / 2, with
tol1 = sqrt(eps) |x_f| + xatol / 3 and tol2 = 2 tol1 (sqrt(eps) = 1.48e-8): t_argmax is
located to 2 sqrt(eps) |t| + (2/3) XATOL, which is 1.5e-6 at t = 49, and where
|F_T - G| is flat to machine precision over a wider interval it is not determined
inside that interval. d_T does not depend on it at the precision of this file. The
comparison with the reference file is therefore made on d_T (to 1e-9) and, for the
point, on the value of |F_T - G| there (mlb/located.py).

ROWS. --rows KEY [KEY ...] computes only the rows named, KEY = cfg:T:cbar_label:law
(cbar_label "-7" or "cbar_half_50", law "null" or "diagonal"), and only the limit curves
they need; each row is the same as in the whole run (a row depends only on its own
design, cbar, law and limit curve). The summary is then that of the rows computed.
--quick computes the extreme rows of the reference file
reference/theory/kolmogorov_distance/kolmogorov_distance.csv (quick_rows; unless --rows is
given), into output/replicate/steps/kolmogorov_distance_quick/: for each law, the row with
the smallest T d_T of the 864, the row with the largest and the largest at T = 50 (at most
six rows, and at most six limit curves); they are compared with the rows of the same keys
of that file.

RESUMABLE. Every limit curve and every cell is stored as soon as it is finished, in
--work (default output/replicate/steps/kolmogorov_distance_work/<fingerprint>, and
output/replicate/steps/kolmogorov_distance_quick_work/<fingerprint> with --quick). The
fingerprint is the sha256 of what computes: mlb/envelope_exact.py,
mlb/envelope_limit.py, mlb/break_dates.py, mlb/general_designs.py, the design file, the
source of the computing functions of this file (COMPUTE_FUNCTIONS), its parameters
(COMPUTE_PARAMETERS) and the
numpy and scipy versions; it is written in the folder (FINGERPRINT) and in every
checkpoint, and a checkpoint is read only if both equal the current one (a folder
holding another fingerprint is refused). Each file is written to a temporary file of
its own (process id), flushed and synced to disk, then renamed; a checkpoint that
cannot be read is computed again. A relaunch after an interruption reads what is stored
and computes only the rest; the stored values are the computed ones (JSON keeps every
float exactly), so a resumed run writes the same outputs as an uninterrupted one. BLAS
threads are set to 1.

    python mlb/kolmogorov_distance.py [--jobs N] [--out-dir D] [--work DIR]
    python mlb/kolmogorov_distance.py --quick [--jobs N]
    python mlb/kolmogorov_distance.py --rows const:50:-7:null m2_0.150_0.500:400:cbar_half_50:diagonal
    python mlb/kolmogorov_distance.py --table-from-reference --out-dir D

THE TABLE. --table-from-reference renders stab_dist.tex (Table S1 of the supplement,
Section S3.2: T d_T at cbar = -7 under the null and on the diagonal c = cbar) from the
rows of cbar label -7 of reference/theory/kolmogorov_distance/kolmogorov_distance.csv
into --out-dir (dist_table), and computes nothing. Each entry is the range of T d_T
over the designs with m breaks at that T and law: both ends rounded half up (away
from zero) to two decimals from the value in the file (decimal arithmetic), one
number when both ends print alike.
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
from decimal import ROUND_HALF_UP, Decimal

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
from scipy import integrate, linalg, optimize  # noqa: E402

from mlb import envelope_exact as EX  # noqa: E402
from mlb import envelope_limit as EL  # noqa: E402
from mlb import located  # noqa: E402
from mlb import general_designs as GD  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

# the 54 designs of the lattice at T = 50 and their own tangency points
# (mlb/general_designs.py)
CONFIGS = GD.FILE
STEPS = os.path.join(ROOT, "output", "replicate", "steps")
OUT = os.path.join(STEPS, "kolmogorov_distance")
QUICK_OUT = os.path.join(STEPS, "kolmogorov_distance_quick")
CSV_NAME, SUMMARY_NAME = "kolmogorov_distance.csv", "kolmogorov_distance_summary.json"
REFERENCE = os.path.join(ROOT, "reference", "theory", "kolmogorov_distance", CSV_NAME)
TABLE_NAME = "stab_dist.tex"
T_LIST = (50, 100, 200, 400)
CBAR_FIXED = -7.0
LAWS = ("null", "diagonal")
GRID_SEGMENTS = ((40.0, 0.1), (100.0, 0.5))   # (upper end, step); then TAIL_STEPS
TAIL_STEPS = ((200.0, 5.0), (None, 10.0))  # step 5 to 200, then 10
T_CAP = 800.0
TAIL_TARGET = 5e-3
TAIL_RULE = 0.9
MIN_WIDTH = 0.05
XATOL = 1e-7
N_REFINE = 3
REFINE_SHARE = 0.95
TIGHT = dict(epsabs=1e-14, epsrel=1e-13, limit=20000)
MIN_FACTOR = 100.0
HEADER = ("cfg", "m", "T", "break_pos", "lam", "cbar", "law", "d_T", "T_times_d_T",
          "t_argmax", "abs_err_F", "abs_err_G",
          "cbar_label", "sign", "t_grid_hi", "n_grid", "tail_bound", "err_factor")
WORK_ENV = "KD_FILE_DISTANCE_WORK"
COMPUTE_FUNCTIONS = ("configs", "body_grid", "tail_step", "c_of", "F_value", "G_value",
                     "imhof_with_error", "eig_pair", "g_curve", "certify_tail", "cell")
COMPUTE_PARAMETERS = ("T_LIST", "CBAR_FIXED", "LAWS", "GRID_SEGMENTS", "TAIL_STEPS", "T_CAP",
                      "TAIL_TARGET", "TAIL_RULE", "MIN_WIDTH", "XATOL", "N_REFINE",
                      "REFINE_SHARE", "TIGHT", "MIN_FACTOR", "HEADER")
KERNEL_FILES = tuple(os.path.join(ROOT, "mlb", f) for f in
                     ("envelope_exact.py", "envelope_limit.py", "break_dates.py",
                      "general_designs.py"))


def configs():
    """[(cfg, m, break dates at T = 50, lam, cbar_half at T = 50)]: the 54 lattice designs
    of the design file (mlb/general_designs.configs), the constant first; the dates are
    checked against break_dates(50, lam) there."""
    return [(k, m, tuple(pos), tuple(float(x) for x in lam), float(ch))
            for k, m, pos, lam, ch in GD.configs("lattice", CONFIGS)]


def body_grid():
    pts, a = [], 0.0
    for end, step in GRID_SEGMENTS:
        n = int(round((end - a) / step))
        pts.extend(a + step * np.arange(n))
        a = end
    return [round(float(x), 10) for x in pts]


def tail_step(a):
    for end, step in TAIL_STEPS:
        if end is None or a < end - 1e-9:
            return step


def c_of(law, cbar):
    return 0.0 if law == "null" else cbar


# ---------------------------------------------------------------- the two laws
def F_value(t, cbar, lam):
    return EX.imhof_cdf(t + cbar, lam)


def G_value(t, cbar, c, scale=1.0):
    return EL.cdf(t, cbar, c, scale)


def imhof_with_error(x, lam, epsabs=EX.IMHOF_EPSABS, epsrel=EX.IMHOF_EPSREL,
                     limit=EX.IMHOF_LIMIT):
    """The kernel's Imhof integral (same integrand) with quad's error estimate."""
    lam = np.asarray(lam)

    def f(u):
        theta = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        logrho = 0.25 * np.sum(np.log1p((lam * u) ** 2))
        return np.sin(theta) * np.exp(-logrho) / u

    val, err = integrate.quad(f, 0.0, np.inf, limit=limit, epsabs=epsabs, epsrel=epsrel)
    return 0.5 - val / np.pi, err / np.pi


def eig_pair(c, cbar, T, lam_breaks):
    """Eigenvalues of K_c by the kernel (syevr) and by syevd (for the error budget)."""
    Z = EX.design_Z(T, lam_breaks)
    A = EX._Q(1.0 + cbar / T, T, Z) - EX._Q(1.0, T, Z)
    w = EX.eig_K(c, cbar, T, Z, A)
    L = EX._Lc(c, T)
    K = L.T @ A @ L
    w2 = linalg.eigh(0.5 * (K + K.T), eigvals_only=True, driver="evd")
    w2 = w2[np.abs(w2) > EX._EIG_TOL]
    return w, w2


# ---------------------------------------------------------------- the workers
def g_curve(job):
    """G on the body grid and the tail points for one (cbar, law): (key, grid, values)."""
    cbar, law = job
    c = c_of(law, cbar)
    target = TAIL_TARGET if law == "null" else 1e-12
    pts = body_grid()
    vals = [G_value(x, cbar, c) for x in pts]
    a = GRID_SEGMENTS[-1][0]
    while True:
        g = G_value(a, cbar, c)
        pts.append(a)
        vals.append(g)
        if 1.0 - g <= target or a >= T_CAP:
            break
        a = round(a + tail_step(a), 10)
    return (cbar, law), np.array(pts), np.array(vals)


def certify_tail(grid, fvals, gvals, fF, fG, dmax):
    """Halve tail intervals until each monotone bound is below TAIL_RULE dmax; extend
    beyond the last point likewise. Returns (grid, F, G, tail_bound) with the new
    points merged in."""
    pts = {float(x): (float(f), float(g)) for x, f, g in zip(grid, fvals, gvals)}
    t0 = GRID_SEGMENTS[-1][0]
    while True:
        xs = sorted(x for x in pts if x >= t0 - 1e-9)
        last = xs[-1]
        beyond = max(1.0 - pts[last][0], 1.0 - pts[last][1], 0.0)
        if beyond >= TAIL_RULE * dmax and last < T_CAP:
            x = round(last + tail_step(last), 10)
            pts[x] = (fF(x), fG(x))
            continue
        worst, split = beyond, None
        for a, b in zip(xs, xs[1:]):
            bound = max(pts[b][0] - pts[a][1], pts[b][1] - pts[a][0], 0.0)
            if bound >= TAIL_RULE * dmax and b - a > MIN_WIDTH:
                split = (a, b)
                break
            worst = max(worst, bound)
        if split is None:
            break
        x = round((split[0] + split[1]) / 2.0, 10)
        pts[x] = (fF(x), fG(x))
        dmax = max(dmax, abs(pts[x][0] - pts[x][1]))
    xs = sorted(pts)
    return (np.array(xs), np.array([pts[x][0] for x in xs]),
            np.array([pts[x][1] for x in xs]), float(worst))


def cell(job):
    """One row: (cfg, m, T, dates, lam, cbar, cbar_label, law, grid, G on grid)."""
    cfg, m, T, dates, lam, cbar, label, law, grid, gvals = job
    c = c_of(law, cbar)
    w, w2 = eig_pair(c, cbar, T, lam)
    fvals = np.array([F_value(t, cbar, w) for t in grid])
    grid, gvals = np.array(grid), np.array(gvals)
    grid, fvals, gvals, tail = certify_tail(
        grid, fvals, gvals, lambda x: F_value(x, cbar, w), lambda x: G_value(x, cbar, c),
        float(np.max(np.abs(fvals - gvals))))
    diff = np.abs(fvals - gvals)
    # the local maxima of |F - G| on the grid, largest first
    idx = [i for i in range(len(grid))
           if (i == 0 or diff[i] >= diff[i - 1]) and (i == len(grid) - 1 or diff[i] >= diff[i + 1])]
    idx = [i for i in sorted(idx, key=lambda i: -diff[i])[:N_REFINE]
           if diff[i] >= REFINE_SHARE * diff.max()]
    best = None
    for i in idx:
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        cands = [(diff[i], grid[i])]
        if hi > lo:
            res = optimize.minimize_scalar(
                lambda t: -abs(F_value(t, cbar, w) - G_value(t, cbar, c)),
                bounds=(lo, hi), method="bounded", options=dict(xatol=XATOL))
            cands.append((-res.fun, float(res.x)))
        for v, t in cands:
            if best is None or v > best[0]:
                best = (v, t)
    t_star = float(best[1])
    F = F_value(t_star, cbar, w)
    G = G_value(t_star, cbar, c)
    d = float(abs(F - G))
    F_chk, quad_err = imhof_with_error(t_star + cbar, w)
    assert abs(F_chk - F) <= 1e-15, (cfg, T, law, F_chk, F)
    F_tight, _ = imhof_with_error(t_star + cbar, w, **TIGHT)
    F_evd = F_value(t_star, cbar, w2)
    err_F = max(quad_err, abs(F_tight - F), abs(F_evd - F))
    err_G = max(abs(G_value(t_star, cbar, c, s) - G) for s in (2.0, 4.0))
    factor = float(d / (err_F + err_G)) if err_F + err_G > 0 else float("inf")
    ok = factor >= MIN_FACTOR and tail < TAIL_RULE * d
    return dict(cfg=cfg, m=m, T=T, break_pos="|".join(map(str, dates)),
                lam="|".join(repr(float(x)) for x in lam), cbar=repr(float(cbar)), law=law,
                d_T=repr(d) if ok else "", T_times_d_T=repr(T * d) if ok else "",
                t_argmax=repr(t_star), abs_err_F=repr(err_F), abs_err_G=repr(err_G),
                cbar_label=label, sign="F>G" if F > G else "F<G",
                t_grid_hi=repr(float(grid[-1])), n_grid=len(grid), tail_bound=repr(tail),
                err_factor=repr(factor), _d=d, _ok=ok)


# ---------------------------------------------------------------- checkpoints
def fingerprint():
    """sha256 (16 hex) of what computes; see RESUMABLE in the docstring."""
    import scipy
    mod = sys.modules[__name__]
    h = hashlib.sha256()
    for path in KERNEL_FILES + (CONFIGS,):
        with open(path, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    for f in COMPUTE_FUNCTIONS:
        h.update(inspect.getsource(getattr(mod, f)).encode())
    h.update(json.dumps({k: repr(getattr(mod, k)) for k in COMPUTE_PARAMETERS},
                        sort_keys=True).encode())
    h.update(f"numpy {np.__version__} scipy {scipy.__version__}".encode())
    return h.hexdigest()[:16]


def _stored(name):
    work = os.environ.get(WORK_ENV)
    return os.path.join(work, name) if work else None


def _load(path):
    """The stored data, or None if absent, unreadable or of another fingerprint."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        print(f"[kolmogorov_distance] unreadable checkpoint {path}: computed again", flush=True)
        return None
    if not isinstance(got, dict) or got.get("fingerprint") != os.environ.get(WORK_ENV + "_FP"):
        print(f"[kolmogorov_distance] checkpoint of another fingerprint {path}: computed again",
              flush=True)
        return None
    return got["data"]


def _save(path, obj):
    if path:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"fingerprint": os.environ.get(WORK_ENV + "_FP"), "data": obj}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


def open_work(work, fp):
    """Create or check the work folder; its FINGERPRINT file must equal fp."""
    os.makedirs(work, exist_ok=True)
    marker = os.path.join(work, "FINGERPRINT")
    if os.path.exists(marker):
        with open(marker, encoding="utf-8") as fh:
            have = fh.read().strip()
        if have != fp:
            raise SystemExit(f"[kolmogorov_distance] {work} holds checkpoints of fingerprint {have}, "
                             f"not {fp}: use another --work")
    else:
        _save_text(marker, fp + chr(10))
    os.environ[WORK_ENV] = work
    os.environ[WORK_ENV + "_FP"] = fp


def _save_text(path, text):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def g_curve_resumable(job):
    cbar, law = job
    path = _stored(f"curve_{law}_{cbar!r}.json")
    got = _load(path)
    if got is not None:
        return (cbar, law), np.array(got["grid"]), np.array(got["G"])
    key, grid, vals = g_curve(job)
    _save(path, {"grid": [float(x) for x in grid], "G": [float(x) for x in vals]})
    return key, grid, vals


def cell_resumable(job):
    cfg, T, label, law = job[0], job[2], job[6], job[7]
    path = _stored(f"cell_{cfg}_{T}_{label}_{law}.json")
    got = _load(path)
    if got is not None:
        got["_resumed"] = True
        return got
    row = cell(job)
    _save(path, row)
    return row


# ---------------------------------------------------------------- driver
def jobs_and_curves(pool_map):
    cf = configs()
    keys = sorted({(CBAR_FIXED, law) for law in LAWS}
                  | {(cb, law) for *_, cb in cf for law in LAWS})
    curves = {k: (g, v) for k, g, v in pool_map(g_curve_resumable, keys)}
    jobs = []
    for cfg, m, pos, lam, cb_half in cf:
        for T in T_LIST:
            dates = tuple(break_dates(T, lam))
            if T == 50:
                assert dates == pos
            for label, cbar in (("-7", CBAR_FIXED), ("cbar_half_50", cb_half)):
                for law in LAWS:
                    grid, gv = curves[(cbar, law)]
                    jobs.append((cfg, m, T, dates, lam, cbar, label, law, grid, gv))
    return cf, jobs


def row_key(job):
    """The key cfg:T:cbar_label:law of a cell job."""
    return f"{job[0]}:{job[2]}:{job[6]}:{job[7]}"


def selected_jobs_and_curves(pool_map, keys):
    """jobs_and_curves restricted to the rows `keys` (cfg:T:cbar_label:law), in the
    order of the whole run; only the limit curves those rows use are computed."""
    cf = configs()
    want = list(dict.fromkeys(keys))
    spec = []
    for cfg, m, pos, lam, cb_half in cf:
        for T in T_LIST:
            dates = tuple(break_dates(T, lam))
            if T == 50:
                assert dates == pos
            for label, cbar in (("-7", CBAR_FIXED), ("cbar_half_50", cb_half)):
                for law in LAWS:
                    job = (cfg, m, T, dates, lam, cbar, label, law)
                    if row_key(job) in want:
                        spec.append(job)
    unknown = sorted(set(want) - {row_key(j) for j in spec})
    if unknown:
        raise SystemExit(f"[kolmogorov_distance] unknown rows {unknown}: a row is cfg:T:cbar_label:law "
                         f"with T in {T_LIST}, cbar_label -7 or cbar_half_50, law null or diagonal")
    keys_c = sorted({(j[5], j[7]) for j in spec})
    curves = {k: (g, v) for k, g, v in pool_map(g_curve_resumable, keys_c)}
    return cf, [j + curves[(j[5], j[7])] for j in spec]


def summarize(rows, cf):
    out = {"by_m_law_T": [], "by_m_law_T_cbar": [], "dates": {}, "not_reported": []}
    for r in rows:
        if not r["_ok"]:
            out["not_reported"].append({k: r[k] for k in ("cfg", "T", "cbar_label", "law")})
    for cfg, m, pos, lam, _ in cf:
        out["dates"][cfg] = {str(T): break_dates(T, lam) for T in T_LIST}
    ms = sorted({r["m"] for r in rows})
    for m in ms:
        for law in LAWS:
            for T in T_LIST:
                sel = [r for r in rows if r["m"] == m and r["law"] == law and r["T"] == T and r["_ok"]]
                if sel:
                    v = [T * r["_d"] for r in sel]
                    lo, hi = min(range(len(v)), key=v.__getitem__), max(range(len(v)), key=v.__getitem__)
                    out["by_m_law_T"].append(dict(
                        m=m, law=law, T=T, n=len(v), min=v[lo], argmin=f"{sel[lo]['cfg']}@{sel[lo]['cbar_label']}",
                        max=v[hi], argmax=f"{sel[hi]['cfg']}@{sel[hi]['cbar_label']}"))
                for label in ("-7", "cbar_half_50"):
                    s2 = [r for r in sel if r["cbar_label"] == label]
                    if s2:
                        v = [T * r["_d"] for r in s2]
                        out["by_m_law_T_cbar"].append(dict(
                            m=m, law=law, T=T, cbar_label=label, n=len(v), min=min(v), max=max(v)))
    return out


def quick_rows(reference=REFERENCE):
    """The rows of --quick (cfg:T:cbar_label:law): for each law, the rows of the reference
    file with the smallest and the largest T d_T and the largest at T = 50."""
    if not os.path.exists(reference):
        raise SystemExit(f"[kolmogorov_distance] --quick reads its rows from {reference}, "
                         "which is missing: use --rows")
    with open(reference, encoding="utf-8", newline="") as fh:
        ref = [r for r in csv.DictReader(fh) if r["d_T"]]
    keys = []
    for law in LAWS:
        rows = [r for r in ref if r["law"] == law]
        lo = min(rows, key=lambda r: float(r["T_times_d_T"]))
        hi = max(rows, key=lambda r: float(r["T_times_d_T"]))
        hi50 = max((r for r in rows if r["T"] == str(T_LIST[0])), key=lambda r: float(r["T_times_d_T"]))
        keys += [f"{r['cfg']}:{r['T']}:{r['cbar_label']}:{law}" for r in (lo, hi, hi50)]
    return tuple(dict.fromkeys(keys))


def objective(T, lam, cbar, law, t):
    """|F_T(t) - G(t)| of one design, cbar and law: the function whose supremum is d_T."""
    c = c_of(law, cbar)
    Z = EX.design_Z(T, lam)
    A = EX._Q(1.0 + cbar / T, T, Z) - EX._Q(1.0, T, Z)
    w = EX.eig_K(c, cbar, T, Z, A)
    return float(abs(F_value(t, cbar, w) - G_value(t, cbar, c)))


def located_points(rows, reference=REFERENCE):
    """The check of t_argmax against the reference file (mlb/located.py): for every row
    of `rows` whose key (cfg, T, cbar_label, law) the reference has, |F_T - G| at the
    reference's t_argmax against the row's recomputed d_T. Returns the record's rows."""
    if not os.path.exists(reference):
        return []
    with open(reference, encoding="utf-8", newline="") as fh:
        ref = {(r["cfg"], r["T"], r["cbar_label"], r["law"]): r for r in csv.DictReader(fh)}
    name = os.path.relpath(reference, ROOT).replace(os.sep, "/")
    out = []
    for r in rows:
        key = (r["cfg"], str(r["T"]), r["cbar_label"], r["law"])
        if key not in ref or not ref[key]["t_argmax"]:
            continue
        d = r["_d"] if "_d" in r else float(r["d_T"])
        lam = tuple(float(x) for x in r["lam"].split("|")) if r["lam"] else ()
        t_ref = float(ref[key]["t_argmax"])
        out.append(located.entry(name, ":".join(key), "t_argmax", t_ref, float(r["t_argmax"]),
                                 objective(int(r["T"]), lam, float(r["cbar"]), r["law"], t_ref),
                                 d))
    return out


def half_up_2(s):
    """The decimal string s (a value of the file) rounded half up (away from zero) to
    two decimals, in decimal arithmetic."""
    return f"{Decimal(s).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"


def dist_cell(values):
    """The range of the decimal strings `values` (one per design): min--max, both ends
    at two decimals; one number when both ends print alike."""
    lo, hi = half_up_2(min(values, key=Decimal)), half_up_2(max(values, key=Decimal))
    return lo if lo == hi else f"{lo}--{hi}"


TABLE_HEAD = (r"\begin{table}[!htb]",
              r"\centering",
              r"\caption{$T$ times the Kolmogorov distance between the finite-sample and",
              r"limiting laws of the envelope statistic at $\cb=-7$, under the null and under",
              r"the alternative $c=\cb$: range over the designs of this section with $m$",
              r"breaks. Exact computation.}",
              r"\label{stab:dist}",
              r"\small",
              r"\begin{tabular}{llrrrr}",
              r"\toprule",
              r"$m$ & Hypothesis & $T=50$ & $100$ & $200$ & $400$ \\",
              r"\midrule")
TABLE_FOOT = (r"\bottomrule", r"\end{tabular}", r"\end{table}")
LAW_LABEL = {"null": "null", "diagonal": r"$c=\cb$"}


def dist_table(rows):
    """stab_dist.tex (the text, LF line ends) from the rows of kolmogorov_distance.csv
    (dicts of strings, as csv.DictReader gives them): the rows of cbar label -7, by m
    (0 to 5) and law (null, then c = cbar), the columns T = 50, 100, 200, 400; each
    entry dist_cell of T_times_d_T over the designs of that m, T and law."""
    cells = {}
    for r in rows:
        if r["cbar_label"] == "-7":
            cells.setdefault((int(r["m"]), r["law"], int(r["T"])), []).append(r["T_times_d_T"])
    ms = sorted({k[0] for k in cells})
    lines = list(TABLE_HEAD)
    for m in ms:
        for i, law in enumerate(LAWS):
            ents = [dist_cell(cells[(m, law, T)]) for T in T_LIST]
            lines.append(" & ".join([str(m) if i == 0 else "", LAW_LABEL[law]] + ents) + r" \\")
    lines += TABLE_FOOT
    return "\n".join(lines) + "\n"


def table_from_reference(out_dir, reference=REFERENCE):
    """stab_dist.tex rendered from reference/theory/kolmogorov_distance/
    kolmogorov_distance.csv into out_dir; nothing is computed."""
    with open(reference, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TABLE_NAME)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dist_table(rows))
    print(f"[kolmogorov_distance] Table {TABLE_NAME} rendered from "
          f"{os.path.relpath(reference, ROOT).replace(os.sep, '/')} -> {path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/kolmogorov_distance (_quick with --quick)")
    ap.add_argument("--work", default=None,
                    help="checkpoint folder (default output/replicate/steps/kolmogorov_distance_work/"
                         "<fingerprint>, kolmogorov_distance_quick_work with --quick)")
    ap.add_argument("--rows", nargs="+", default=None, metavar="CFG:T:CBAR_LABEL:LAW",
                    help="compute only these rows (see ROWS above)")
    ap.add_argument("--quick", action="store_true",
                    help="the extreme rows of the reference file (quick_rows; unless --rows is given)")
    ap.add_argument("--table-from-reference", action="store_true",
                    help="render stab_dist.tex from the reference kolmogorov_distance.csv into "
                         "--out-dir (see THE TABLE above); nothing is computed")
    a = ap.parse_args(argv)
    if a.table_from_reference:
        if not a.out_dir:
            ap.error("--table-from-reference needs --out-dir")
        if a.quick or a.rows is not None or a.work is not None:
            ap.error("--table-from-reference goes with --out-dir only")
        return table_from_reference(a.out_dir)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    rows_sel = a.rows if a.rows is not None else (list(quick_rows()) if a.quick else None)
    if rows_sel is None:
        build = jobs_and_curves
    else:
        def build(pool_map):
            return selected_jobs_and_curves(pool_map, rows_sel)
    fp = fingerprint()
    work = a.work or os.path.join(STEPS, "kolmogorov_distance_quick_work" if a.quick else "kolmogorov_distance_work", fp)
    open_work(work, fp)
    print(f"[kolmogorov_distance] checkpoints in {work} (fingerprint {fp})", flush=True)
    if rows_sel is not None:
        print(f"[kolmogorov_distance] {len(rows_sel)} rows: {' '.join(rows_sel)}", flush=True)
    t0 = time.time()
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            cf, jobs = build(lambda f, xs: pool.map(f, xs, chunksize=1))
            t1 = time.time()
            print(f"[kolmogorov_distance] {len({(j[5], j[7]) for j in jobs})} limit curves in {t1 - t0:.0f} s", flush=True)
            rows = []
            for i, r in enumerate(pool.imap_unordered(cell_resumable, jobs, chunksize=1), 1):
                rows.append(r)
                if i % 16 == 0 or i == len(jobs):
                    print(f"[kolmogorov_distance] {i}/{len(jobs)} cells, {time.time() - t1:.0f} s", flush=True)
            order = {(j[0], j[2], j[6], j[7]): k for k, j in enumerate(jobs)}
            rows.sort(key=lambda r: order[(r["cfg"], r["T"], r["cbar_label"], r["law"])])
    else:
        cf, jobs = build(lambda f, xs: list(map(f, xs)))
        t1 = time.time()
        rows = [cell_resumable(j) for j in jobs]
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n", extrasaction="ignore")
    wr.writeheader()
    wr.writerows(rows)
    with open(os.path.join(a.out_dir, CSV_NAME), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    summ = summarize(rows, cf)
    summ["method"] = dict(
        F="envelope_exact.imhof_cdf(t + cbar, eig_K(c, cbar, T, Z, A))",
        G="envelope_limit.cdf(t, cbar, c)", centering="L_T - cbar against L; map t -> t + cbar",
        grid=f"body: 0 to 40 step 0.1, to 100 step 0.5; tail: step 5 to 200, then 10, until "
             f"1 - G <= {TAIL_TARGET} (null) or 1e-12 (diagonal); per cell, tail intervals "
             f"halved (min width {MIN_WIDTH}) and the grid extended until every monotone "
             f"bound < {TAIL_RULE} max|F - G|, cap {T_CAP}",
        refine=f"bounded Brent around the {N_REFINE} largest grid maxima, xatol {XATOL}",
        imhof=dict(epsabs=EX.IMHOF_EPSABS, epsrel=EX.IMHOF_EPSREL, limit=EX.IMHOF_LIMIT),
        imhof_tight=TIGHT, limit_quadrature=f"Gauss-Legendre {EL.GL_NODES} nodes per panel; "
                                            "error = max |G(scale 2 or 4) - G|",
        report_rule=f"d_T >= {MIN_FACTOR} (abs_err_F + abs_err_G) and tail_bound < {TAIL_RULE} d_T",
        inputs={os.path.relpath(p, ROOT).replace(os.sep, "/"): hashlib.sha256(open(p, "rb").read()).hexdigest()
                for p in (CONFIGS,)},
        fingerprint=fp)
    with open(os.path.join(a.out_dir, SUMMARY_NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summ, fh, indent=1)
        fh.write("\n")
    located.write(a.out_dir, located_points(rows), "kolmogorov_distance")
    n_bad = len(summ["not_reported"])
    n_res = sum(1 for r in rows if r.get("_resumed"))
    print(f"[kolmogorov_distance] {len(rows)} rows ({n_res} read from checkpoints), {n_bad} not reported; limit curves {t1 - t0:.0f} s, "
          f"cells {time.time() - t1:.0f} s, total {time.time() - t0:.0f} s; wrote {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
