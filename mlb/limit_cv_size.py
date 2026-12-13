#!/usr/bin/env python3
"""The distance between the finite-sample law and its limit that matters for the test,
at cbar = -7, exactly (Imhof; no simulation).

Printed in Panel B of Table 1 and in Section 4.1 of the article (the size of the
limiting critical value and the power of the exact test), also in Sections 1, 4.2 and 7,
and in Section S3.2 of the supplement.

With b_inf the 5% quantile of the limit null law of L and Pi_inf the limit envelope at
-7 (mlb/envelope_limit.b_inf, pi_inf), and L_T the statistic of mlb/envelope_exact
(L_T - cbar => L; the centering t -> t + cbar of mlb/kolmogorov_distance.py):
  size_limit_cv   P_null(L_T - cbar <= b_inf) = imhof_cdf(b_inf + cbar, eig_K(0, ...)):
                  the size of the limiting critical value in the finite sample;
  b_T, power_exact
                  b_T the exact 5% null quantile of L_T (envelope_exact.quantile, xtol
                  1e-10) and power_exact = P_diag(L_T <= b_T) = imhof_cdf(b_T,
                  eig_K(cbar, ...)); pi_inf_minus_power = Pi_inf - power_exact;
  lt_sup_<law>    sup over 0 <= t <= 2 b_inf of |F_T - G| (null, diagonal); for t < 0,
                  G = 0 and |F_T - G| = F_T(t) <= F_T(0), so the grid starts at 0. Grid
                  step GRID_STEP, then bounded Brent (xatol XATOL) around the local
                  maxima within 5% of the grid maximum, clipped to [0, 2 b_inf];
                  lt_t_<law> its point (located to 2 sqrt(eps) |t| + (2/3) XATOL, the
                  stopping rule of bounded Brent: mlb/located.py). Beside the designs, the full d_T of
                  reference/theory/kolmogorov_distance/kolmogorov_distance.csv (cbar = -7).
Designs: the 54 designs of the lattice (mlb/general_designs.py: the constant alone and the
53 break configurations of the calibration grid with m = 1, ..., 5; keys as in
reference/theory/designs/general_designs.csv) at T = 50, 100, 200, 400 (dates
break_dates(T, lam)); the 432 configurations of
reference/calibration/cbar_surface_exact/cbar_surface_exact.csv at their own T. Panel B
of Table 1 prints the ranges of the design rows by m (0 to 5) at each T.

Outputs (output/replicate/steps/limit_cv_size/, or --out-dir): limit_cv_designs.csv
(216 rows), limit_cv_surface.csv (432 rows), limit_cv_summary.json (b_inf, Pi_inf, the
grid, and min-max of every column by m and by T for both sets), and located_points.csv:
for every lt_t_<law> that the reference files hold, |F_T - G| evaluated at the
reference's point against the recomputed lt_sup_<law> (the points are compared with the
reference by that value, not by their position: mlb/located.py). The reference results
are in reference/theory/limit_cv_size/: limit_cv_designs.csv and limit_cv_summary.json
(whose entry "surface" holds the min-max of the surface columns; limit_cv_surface.csv is
not in reference/). About 10 minutes at 8 processes.

--quick computes the 54 designs at T = 50 only (QUICK_T), into
output/replicate/steps/limit_cv_size_quick/: limit_cv_designs.csv with 54 rows, each
the same as the row of the whole run (a row depends only on its own configuration and
the limit constants), compared with the rows of the same keys of the reference; no
surface file; the summary is that of the rows computed. --limit N computes the first N
configurations.

Resumable (mlb/_resume.py): one checkpoint per configuration in --work (default
output/replicate/steps/limit_cv_size_work/<fingerprint>, and
output/replicate/steps/limit_cv_size_quick_work/<fingerprint> with --quick). At most 8
processes.

    python mlb/limit_cv_size.py [--jobs 8] [--out-dir D] [--work DIR]
    python mlb/limit_cv_size.py --quick [--jobs 8]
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
from scipy import optimize  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import envelope_exact as EX  # noqa: E402
from mlb import envelope_limit as EL  # noqa: E402
from mlb import located  # noqa: E402
from mlb import general_designs as GD  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

CBAR = -7.0
T_LIST = (50, 100, 200, 400)
GRID_STEP = 0.05
XATOL = 1e-7
REFINE_SHARE = 0.95
SURFACE = os.path.join(ROOT, "reference", "calibration", "cbar_surface_exact",
                       "cbar_surface_exact.csv")
KD_FILE = os.path.join(ROOT, "reference", "theory", "kolmogorov_distance", "kolmogorov_distance.csv")
STEPS = os.path.join(ROOT, "output", "replicate", "steps")
OUT = os.path.join(STEPS, "limit_cv_size")
QUICK_OUT = os.path.join(STEPS, "limit_cv_size_quick")
QUICK_T = 50
REFERENCE = os.path.join(ROOT, "reference", "theory", "limit_cv_size")
LAWS = ("null", "diagonal")
COMPUTE_FUNCTIONS = ("limit_constants", "lower_grid", "configurations", "one")
COMPUTE_PARAMETERS = ("CBAR", "T_LIST", "GRID_STEP", "XATOL", "REFINE_SHARE")
FILES = (os.path.join(ROOT, "mlb", "envelope_exact.py"),
         os.path.join(ROOT, "mlb", "envelope_limit.py"),
         os.path.join(ROOT, "mlb", "break_dates.py"), os.path.join(ROOT, "mlb", "general_designs.py"),
         GD.FILE, SURFACE)
COLS = ("size_limit_cv", "b_T", "power_exact", "pi_inf_minus_power", "lt_sup_null",
        "lt_t_null", "lt_sup_diagonal", "lt_t_diagonal")


def limit_constants():
    b = EL.b_inf(CBAR)
    return b, EL.pi_inf(CBAR)


def lower_grid(b_inf):
    n = int(np.floor(2 * b_inf / GRID_STEP))
    return [round(GRID_STEP * i, 10) for i in range(n + 1)] + [2 * b_inf]


def configurations():
    """[(set, key, m, T, lam)]: the 54 lattice designs x T_LIST, then the 432 rows of the
    surface."""
    out = []
    for cfg, m, pos, lam, _ in GD.configs("lattice"):
        for T in T_LIST:
            out.append(("designs", cfg, m, T, tuple(lam)))
    with open(SURFACE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            m = int(r["m"])
            out.append(("surface", r["config_key"], m, int(r["T"]),
                        tuple(float(r[f"lambda{j}"]) for j in range(1, m + 1))))
    return out


def one(job):
    """One configuration: the columns of COLS."""
    _set, key, m, T, lam, b_inf, pi_inf, grid, gcurves = job
    Z = EX.design_Z(T, lam)
    A = EX._Q(1.0 + CBAR / T, T, Z) - EX._Q(1.0, T, Z)
    w = {"null": EX.eig_K(0.0, CBAR, T, Z, A), "diagonal": EX.eig_K(CBAR, CBAR, T, Z, A)}
    out = {"size_limit_cv": EX.imhof_cdf(b_inf + CBAR, w["null"])}
    bT = EX.quantile(w["null"], 0.05)
    out["b_T"] = bT
    out["power_exact"] = EX.imhof_cdf(bT, w["diagonal"])
    out["pi_inf_minus_power"] = pi_inf - out["power_exact"]
    hi = grid[-1]
    for law in ("null", "diagonal"):
        c = 0.0 if law == "null" else CBAR
        g = np.array(gcurves[law])
        f = np.array([EX.imhof_cdf(t + CBAR, w[law]) for t in grid])
        d = np.abs(f - g)
        idx = [i for i in range(len(grid))
               if (i == 0 or d[i] >= d[i - 1]) and (i == len(grid) - 1 or d[i] >= d[i + 1])]
        idx = [i for i in idx if d[i] >= REFINE_SHARE * d.max()]
        best = (float(d.max()), float(grid[int(np.argmax(d))]))
        for i in idx:
            lo, up = grid[max(i - 1, 0)], min(grid[min(i + 1, len(grid) - 1)], hi)
            if up > lo:
                res = optimize.minimize_scalar(
                    lambda t: -abs(EX.imhof_cdf(t + CBAR, w[law]) - EL.cdf(t, CBAR, c)),
                    bounds=(lo, up), method="bounded", options=dict(xatol=XATOL))
                if -res.fun > best[0]:
                    best = (float(-res.fun), float(res.x))
        out[f"lt_sup_{law}"], out[f"lt_t_{law}"] = best
    return {k: float(v) for k, v in out.items()}


def objective(T, lam, law, t):
    """|F_T(t) - G(t)| of one configuration at cbar = -7: the function whose supremum
    over 0 <= t <= 2 b_inf is lt_sup_<law>."""
    c = 0.0 if law == "null" else CBAR
    Z = EX.design_Z(T, lam)
    A = EX._Q(1.0 + CBAR / T, T, Z) - EX._Q(1.0, T, Z)
    return float(abs(EX.imhof_cdf(t + CBAR, EX.eig_K(c, CBAR, T, Z, A)) - EL.cdf(t, CBAR, c)))


def located_points(cfgs, res, summary=True, reference=REFERENCE):
    """The check of lt_t_null and lt_t_diagonal against the reference files
    (mlb/located.py). cfgs: the configurations computed, (set, key, m, T, lam); res:
    {(set, key, m, T): the columns of COLS}. For every design row that the reference
    limit_cv_designs.csv has: |F_T - G| at the reference's lt_t_<law> against the row's
    recomputed lt_sup_<law>. With `summary`, for the smallest and the largest lt_t_<law>
    of each group (by m, by T; designs, surface) of the reference limit_cv_summary.json:
    the same evaluation in the configuration that attains the recomputed smallest (or
    largest) point of the group. Returns the record's rows."""
    out = []
    path = os.path.join(reference, "limit_cv_designs.csv")
    name = os.path.relpath(path, ROOT).replace(os.sep, "/")
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as fh:
            ref = {(r["key"], r["m"], r["T"]): r for r in csv.DictReader(fh)}
        for s, k, m, T, lam in cfgs:
            row = ref.get((k, str(m), str(T))) if s == "designs" else None
            if row is None:
                continue
            r = res[(s, k, m, T)]
            for law in LAWS:
                t_ref = float(row[f"lt_t_{law}"])
                out.append(located.entry(name, f"{k}:{m}:{T}", f"lt_t_{law}", t_ref,
                                         r[f"lt_t_{law}"], objective(T, lam, law, t_ref),
                                         r[f"lt_sup_{law}"]))
    path = os.path.join(reference, "limit_cv_summary.json")
    name = os.path.relpath(path, ROOT).replace(os.sep, "/")
    if summary and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            ref = json.load(fh)
        for s in ("designs", "surface"):
            mine = [c for c in cfgs if c[0] == s]
            for law in LAWS:
                for by, pos in (("m", 2), ("T", 3)):
                    field = f"lt_t_{law}_by_{by}"
                    for i, g in enumerate(ref.get(s, {}).get(field, [])):
                        grp = [c for c in mine if c[pos] == g[by]]
                        if not grp:
                            continue
                        for end, pick in (("min", min), ("max", max)):
                            c = pick(grp, key=lambda c: res[c[:4]][f"lt_t_{law}"])
                            r = res[c[:4]]
                            out.append(located.entry(
                                name, f"$.{s}.{field}[{i}].{end}", field, g[end],
                                r[f"lt_t_{law}"], objective(c[3], c[4], law, g[end]),
                                r[f"lt_sup_{law}"]))
    return out


def _worker(job):
    work_dir, fp, cfg = job[-3], job[-2], job[-1]
    W = _resume.Work(work_dir, fp)
    name = f"{cfg[0]}__{cfg[1]}__T{cfg[3]}"
    got = W.load(name)
    if got is not None:
        return cfg, got, True
    res = one(job[:-3])
    W.save(name, res)
    return cfg, res, False


def _minmax(rows, col, by):
    out = []
    for g in sorted({r[by] for r in rows}):
        v = [r[col] for r in rows if r[by] == g]
        out.append({by: g, "n": len(v), "min": min(v), "max": max(v)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/limit_cv_size (_quick with --quick)")
    ap.add_argument("--work", default=None,
                    help="checkpoint folder (default output/replicate/steps/limit_cv_size_work/"
                         "<fingerprint>, limit_cv_size_quick_work with --quick)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N configurations (tests)")
    ap.add_argument("--quick", action="store_true",
                    help="the 54 designs at T = 50 only (QUICK_T)")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    mod = sys.modules[__name__]
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(STEPS, "limit_cv_size_quick_work" if a.quick else "limit_cv_size_work", fp)
    W = _resume.Work(work, fp)
    t0 = time.time()
    lim = W.load("limit")
    if lim is None:
        b_inf, pi_inf = limit_constants()
        grid = lower_grid(b_inf)
        gc = {law: [EL.cdf(t, CBAR, 0.0 if law == "null" else CBAR) for t in grid]
              for law in ("null", "diagonal")}
        lim = dict(b_inf=b_inf, pi_inf=pi_inf, grid=grid, g=gc)
        W.save("limit", lim)
    cfgs = configurations()[: a.limit] if a.limit else configurations()
    if a.quick:
        cfgs = [c for c in cfgs if c[0] == "designs" and c[3] == QUICK_T]
    jobs = [(s, k, m, T, lam, lim["b_inf"], lim["pi_inf"], lim["grid"], lim["g"], work, fp,
             (s, k, m, T, lam)) for s, k, m, T, lam in cfgs]
    print(f"[limit_cv_size] {len(jobs)} configurations, {a.jobs} processes; checkpoints in "
          f"{work}", flush=True)
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1), 1):
                got.append(g)
                if i % 25 == 0 or i == len(jobs):
                    print(f"[limit_cv_size] {i}/{len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_worker(j) for j in jobs]
    res = {tuple(c[:4]): r for c, r, _ in got}
    d_T = {}
    if os.path.exists(KD_FILE):
        with open(KD_FILE, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["cbar_label"] == "-7":
                    d_T[(r["cfg"], int(r["T"]), r["law"])] = r["d_T"]
    rows = {"designs": [], "surface": []}
    for s, k, m, T, lam in cfgs:
        r = res[(s, k, m, T)]
        row = dict(key=k, m=m, T=T, break_pos="|".join(map(str, break_dates(T, lam))))
        row.update({c: r[c] for c in COLS})
        if s == "designs":
            row["d_T_null"] = d_T.get((k, T, "null"), "")
            row["d_T_diagonal"] = d_T.get((k, T, "diagonal"), "")
        rows[s].append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    summary = dict(cbar=CBAR, b_inf=lim["b_inf"], pi_inf=lim["pi_inf"],
                   lower_tail=f"0 <= t <= 2 b_inf = {2 * lim['b_inf']!r}, grid step {GRID_STEP}, "
                              f"bounded Brent xatol {XATOL}", fingerprint=fp)
    for s, name in (("designs", "limit_cv_designs.csv"), ("surface", "limit_cv_surface.csv")):
        if not rows[s]:
            continue
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=list(rows[s][0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows[s]])
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8", newline="") as fh:
            fh.write(buf.getvalue())
        summary[s] = {f"{c}_by_{by}": _minmax(rows[s], c, by) for c in COLS for by in ("m", "T")}
    with open(os.path.join(a.out_dir, "limit_cv_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=1)
        fh.write("\n")
    located.write(a.out_dir, located_points(cfgs, res, summary=not a.quick and not a.limit),
                  "limit_cv_size")
    print(f"[limit_cv_size] wrote {a.out_dir}; {sum(1 for g in got if g[2])} read from "
          f"checkpoints; {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
