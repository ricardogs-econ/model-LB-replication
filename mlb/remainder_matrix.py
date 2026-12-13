#!/usr/bin/env python3
"""The remainder R_T = A_T - A0_T of the quadratic form of L_T (Section 3.2 of the
article; Section S2.4 of the supplement: tr R_T is the change in the mean of L_T that the
breaks cause), on the null slice and on the diagonal. Section 3.2 prints the distribution,
over the 40 cells of the calibration grid that hold at least five break configurations, of
the Spearman rank correlation within the cell of the displacement of the tangency point
with -tr R_T at cbar = -7 (remainder_summary.json, spearman_surface_distribution.minus_tr_null:
at least 0.83, median 1.00).

THE OBJECT. L_T = e' K_c e with K_c = L_c' A_T L_c, A_T = Q_abar - Q_1,
Q_a = D_a' M_{D_a Z} D_a (mlb/envelope_exact.py: _Q, _Lc, eig_K), c = 0 (null slice)
or c = cbar (diagonal). R_T on a slice is K_c(design) - K_c(base): base = the constant
alone (the surface and the scale of the break designs) or no regressor at
all (the constant against none: the effect of GLS demeaning itself). Reported: tr R_T
and ||R_T||_HS^2 (the squared Frobenius norm).

THE COMPUTATION (no T x T matrix). With Z = [Z0, Z1] (Z0 the base's columns),
Q_a(Z) - Q_a(Z0) = -D_a' U_a U_a' D_a, U_a the orthonormal columns that the thin QR of
D_a [Z0, Z1] adds after those of D_a Z0. So R_T = -W_abar W_abar' + W_1 W_1', W_a =
L_c' D_a' U_a (T x m), and tr R_T = -||W_abar||^2 + ||W_1||^2, ||R_T||_HS^2 =
||W_abar'W_abar||^2 + ||W_1'W_1||^2 - 2 ||W_abar'W_1||^2 (Frobenius). On six designs,
both slices and both bases, the dense computation through envelope_exact._Q and _Lc
gives the same numbers to 1e-10 relative.

The surface (the function surface_part; cbar = -7, the key cbar_designs_part of the
summary): tr R_T and ||R_T||_HS^2 on both slices at the 432 configurations of reference/calibration/cbar_surface_exact/cbar_surface_exact.csv
(dates break_dates): within each (m, T) cell, the Spearman rank correlation of the
displacement -7 - cbar_half_exact with -tr R_T (null), ||R_T||_HS^2 (null and diagonal)
and ||G_T - I|| (reference/theory/lemma1_designs/lemma1_surface.csv, written by
mlb/lemma1_designs.py), and its distribution over the cells with at least five
configurations.
The scale (the function scale_part): T tr R_T and T ||R_T||_HS^2, both slices, T in {50, 100, 200, 400,
800, 1600, 3200}, cbar in {-7, -13.5, -20}, designs: lambda = (1/3, 2/3) (break_dates),
two adjacent dates in the middle (floor(T/2), floor(T/2) + 1), the first two admissible
dates (1, 2) and the last two (T - 2, T - 1), each against the constant alone; and the
constant alone against no regressor. The trend at the largest T: the relative change
from T = 1600 to 3200, "flat" if below FLAT_TOL in absolute value, else "rising" or
"falling", both in the signed value (trend) and in the absolute value
(trend_magnitude); "zero (rounding)" when both values are below ZERO_TOL (the trace of
the constant against no regressor on the diagonal is zero to rounding).

Outputs (output/replicate/steps/remainder_matrix/, or --out-dir; --quick, the same
computation, writes to output/replicate/steps/remainder_matrix_quick/):
remainder_surface.csv (432 rows), remainder_scale.csv (the scale, 105 rows), remainder_summary.json (the Spearman correlations and the trend
words). The reference results are in reference/theory/remainder/. A few seconds;
nothing to resume.

    python mlb/remainder_matrix.py [--out-dir D]
    python mlb/remainder_matrix.py --quick
"""
import argparse
import csv
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from mlb.break_dates import break_dates  # noqa: E402

CBAR = -7.0
SURFACE = os.path.join(ROOT, "reference", "calibration", "cbar_surface_exact",
                       "cbar_surface_exact.csv")
LEMMA1 = os.path.join(ROOT, "reference", "theory", "lemma1_designs", "lemma1_surface.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "remainder_matrix")
QUICK_OUT = os.path.join(ROOT, "output", "replicate", "steps", "remainder_matrix_quick")
H_T = (50, 100, 200, 400, 800, 1600, 3200)
H_CBARS = (-7.0, -13.5, -20.0)
FLAT_TOL = 1e-3
ZERO_TOL = 1e-9
MIN_CELL = 5


def design(T, taus, base):
    """(Z, k0): the columns (base first) and the number of base columns."""
    t1 = np.arange(1, T + 1)
    cols = ([] if base == "none" else [np.ones(T)])
    k0 = len(cols)
    cols += [np.ones(T)] if base == "none" else []
    cols += [(t1 > tau).astype(float) for tau in taus]
    return np.column_stack(cols), k0


def _W(Z, k0, a, ac):
    """L_c' D_a' U_a for the columns U_a that D_a Z adds to D_a Z0."""
    T = Z.shape[0]
    D = Z.copy()
    D[1:] = Z[1:] - a * Z[:-1]
    Q, _ = np.linalg.qr(D)
    U = Q[:, k0:]
    X = U.copy()
    X[:-1] = U[:-1] - a * U[1:]
    V = np.empty_like(X)
    acc = np.zeros(X.shape[1])
    for s in range(T - 1, -1, -1):
        acc = X[s] + ac * acc
        V[s] = acc
    return V


def remainder(T, taus, cbar, c, base="const"):
    """(tr R_T, ||R_T||_HS^2) on the slice c; base 'const' or 'none' (then taus are
    the breaks after the constant, usually none)."""
    Z, k0 = design(T, taus, base)
    Wa = _W(Z, k0, 1.0 + cbar / T, 1.0 + c / T)
    W1 = _W(Z, k0, 1.0, 1.0 + c / T)
    tr = -float(np.sum(Wa * Wa)) + float(np.sum(W1 * W1))
    hs = (float(np.sum((Wa.T @ Wa) ** 2)) + float(np.sum((W1.T @ W1) ** 2))
          - 2.0 * float(np.sum((Wa.T @ W1) ** 2)))
    return tr, hs


def _quad(T, taus, cbar, base):
    tn, hn = remainder(T, taus, cbar, 0.0, base)
    td, hd = remainder(T, taus, cbar, cbar, base)
    return dict(tr_null=tn, hs_null=hn, tr_diag=td, hs_diag=hd)


def surface_part():
    norm = {}
    with open(LEMMA1, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            norm[r["config_key"]] = float(r["norm_D"])
    surf = []
    with open(SURFACE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            m, T = int(r["m"]), int(r["T"])
            lam = [float(r[f"lambda{j}"]) for j in range(1, m + 1)]
            taus = tuple(break_dates(T, lam))
            row = dict(config_key=r["config_key"], m=m, T=T, taus="|".join(map(str, taus)),
                       displacement=-7.0 - float(r["cbar_half_exact"]),
                       norm_G_minus_I=norm[r["config_key"]])
            row.update(_quad(T, taus, CBAR, "const"))
            surf.append(row)
    cells = []
    for m, T in sorted({(r["m"], r["T"]) for r in surf}):
        sel = [r for r in surf if r["m"] == m and r["T"] == T]
        if len(sel) < MIN_CELL:
            continue
        e = dict(m=m, T=T, n=len(sel))
        disp = [r["displacement"] for r in sel]
        for name, f in (("minus_tr_null", lambda r: -r["tr_null"]), ("hs_null", lambda r: r["hs_null"]),
                        ("hs_diag", lambda r: r["hs_diag"]), ("norm_G_minus_I", lambda r: r["norm_G_minus_I"])):
            e[f"spearman_{name}"] = float(stats.spearmanr(disp, [f(r) for r in sel])[0])
        cells.append(e)
    dist = {}
    for name in ("minus_tr_null", "hs_null", "hs_diag", "norm_G_minus_I"):
        v = np.array([e[f"spearman_{name}"] for e in cells])
        dist[name] = dict(n_cells=len(v), min=float(v.min()), q25=float(np.quantile(v, 0.25)),
                          median=float(np.median(v)), q75=float(np.quantile(v, 0.75)),
                          max=float(v.max()), mean=float(v.mean()))
    return surf, cells, dist


def h_designs(T):
    return {"thirds": tuple(break_dates(T, (1 / 3, 2 / 3))),
            "adjacent_middle": (T // 2, T // 2 + 1),
            "first_two": (1, 2),
            "last_two": (T - 2, T - 1)}


def scale_part():
    rows = []
    for cbar in H_CBARS:
        for T in H_T:
            for name, taus in list(h_designs(T).items()) + [("constant_vs_none", ())]:
                base = "none" if name == "constant_vs_none" else "const"
                q = _quad(T, taus, cbar, base)
                rows.append(dict(design=name, cbar=cbar, T=T, taus="|".join(map(str, taus)),
                                 T_tr_null=T * q["tr_null"], T_hs_null=T * q["hs_null"],
                                 T_tr_diag=T * q["tr_diag"], T_hs_diag=T * q["hs_diag"]))
    trend = []
    for cbar in H_CBARS:
        for name in list(h_designs(50)) + ["constant_vs_none"]:
            for col in ("T_tr_null", "T_hs_null", "T_tr_diag", "T_hs_diag"):
                v = {r["T"]: r[col] for r in rows if r["cbar"] == cbar and r["design"] == name}
                a, b = v[H_T[-2]], v[H_T[-1]]
                word, mag, rel = trend_words(a, b)
                trend.append(dict(cbar=cbar, design=name, column=col, at_1600=a, at_3200=b,
                                  relative_change=rel, trend=word, trend_magnitude=mag))
    return rows, trend


def trend_words(a, b):
    """(signed trend, trend of |value|, relative change) from T = 1600 (a) to 3200 (b):
    'zero (rounding)' if both are below ZERO_TOL in absolute value; else 'flat' if the
    relative change is below FLAT_TOL in absolute value, otherwise rising or falling."""
    if abs(a) < ZERO_TOL and abs(b) < ZERO_TOL:
        return "zero (rounding)", "zero (rounding)", 0.0
    rel = (b - a) / abs(a)
    if abs(rel) < FLAT_TOL:
        return "flat", "flat", rel
    return ("rising" if b > a else "falling"), ("rising" if abs(b) > abs(a) else "falling"), rel


def _write(path, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/remainder_matrix (_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="the whole computation (exact, seconds) into the quick folder")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    t0 = time.time()
    surf, cells, dist = surface_part()
    hrows, trend = scale_part()
    os.makedirs(a.out_dir, exist_ok=True)
    _write(os.path.join(a.out_dir, "remainder_surface.csv"), surf)
    _write(os.path.join(a.out_dir, "remainder_scale.csv"), hrows)
    summ = dict(cbar_designs_part=CBAR,  # the cbar of surface_part (the key keeps its name)
                spearman_surface_cells=cells, spearman_surface_distribution=dist,
                min_cell=MIN_CELL, trend_scale_part=trend, flat_tol=FLAT_TOL)
    with open(os.path.join(a.out_dir, "remainder_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summ, fh, indent=1)
        fh.write("\n")
    print(f"[remainder_matrix] wrote {a.out_dir}; {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
