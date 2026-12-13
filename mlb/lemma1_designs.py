#!/usr/bin/env python3
"""The bound on the quasi-differenced Gram matrix (Lemma 1, on G_T - I) on the calibration
surface, and its dependence on m. Section 3.2 of the article prints the rank correlations
of the displacement with ||G_T - I|| (the norm does not order it).

D = G_T - I_{m+1}, G_T = Z^abar' Z^abar, built in exact rational arithmetic by
mlb/lemma1_bounds.gram_exact (constant and level dummies DU_t = 1{t > tau_j},
quasi-differenced at abar = 1 + cbar/T with the first row kept), at cbar = -7.

  tr D      exact (a Fraction; written as a float);
  v'Dv      v = (m + 1)^(-1/2) (1, ..., 1)': the sum of the entries of D over m + 1,
            exact;
  ||D||     the spectral norm: the largest |eigenvalue| of float(D) (numpy.eigvalsh),
            then certified exactly: with x_lo = (1 - 1e-12) ||D|| and x_hi = (1 + 1e-12)
            ||D|| as Fractions, lemma1_bounds.norm_below(D, x_hi) holds and
            norm_below(D, x_lo) does not (both decided by the signs of Gaussian
            elimination pivots in rational arithmetic), so the float is within a
            relative 1e-12 of the true norm.

The surface (lemma1_surface.csv, 432 rows): the configurations of
reference/calibration/cbar_surface_exact/cbar_surface_exact.csv, dates by
mlb/break_dates.break_dates(T, lambda): T ||D|| / (m + 1) and T tr D / (m + 1) (and T ||D||,
T tr D, T v'Dv, and the lower bound of the proof, max{m |cbar|, cbar^2 (1 - 1/T)}, for
comparison with T ||D||). mlb/remainder_matrix.py reads its column norm_D.
lemma1_designs_summary.json: the minima and maxima of the surface by m and by T with
the configurations attaining them; the sha256 of the input.

Outputs in output/replicate/steps/lemma1_designs/ (or --out-dir; --quick, the same
computation, writes to output/replicate/steps/lemma1_designs_quick/). The reference
results are in reference/theory/lemma1_designs/.

    python mlb/lemma1_designs.py [--out-dir D]
    python mlb/lemma1_designs.py --quick

Exact, no simulation and no seeds; a few seconds.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from mlb import lemma1_bounds as L1  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

SURFACE = os.path.join(ROOT, "reference", "calibration", "cbar_surface_exact",
                       "cbar_surface_exact.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "lemma1_designs")
QUICK_OUT = os.path.join(ROOT, "output", "replicate", "steps", "lemma1_designs_quick")
CBAR = Fraction(-7)
REL = Fraction(1, 10 ** 12)
SURFACE_CSV, SUMMARY = ("lemma1_surface.csv", "lemma1_designs_summary.json")
SURFACE_HEADER = ("config_key", "m", "T", "taus", "T_norm_D_over_m1", "T_tr_D_over_m1",
                  "T_norm_D", "T_tr_D", "T_vDv", "lower_bound_T_norm", "norm_D", "tr_D")


def d_matrix(T, taus, cbar=CBAR):
    G = L1.gram_exact(T, tuple(taus), cbar)
    n = len(G)
    return [[G[j][k] - (1 if j == k else 0) for k in range(n)] for j in range(n)]


def spectral_norm(D):
    """||D|| as a float, certified within a relative 1e-12 in exact arithmetic."""
    x = float(np.max(np.abs(np.linalg.eigvalsh(np.array(D, dtype=float)))))
    fx = Fraction(x)
    lo, hi = fx * (1 - REL), fx * (1 + REL)
    assert L1.norm_below(D, hi) and not L1.norm_below(D, lo), x
    return x


def quantities(T, taus, cbar=CBAR):
    D = d_matrix(T, taus, cbar)
    n = len(D)
    tr = sum(D[j][j] for j in range(n))
    vdv = sum(D[j][k] for j in range(n) for k in range(n)) / n
    m = n - 1
    lower = max(m * abs(cbar), cbar * cbar * (1 - Fraction(1, T)))
    return dict(D=D, tr=tr, vdv=vdv, norm=spectral_norm(D), lower=lower, m=m)


def surface():
    rows = []
    with open(SURFACE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            T, m = int(r["T"]), int(r["m"])
            lams = [float(r[f"lambda{j}"]) for j in range(1, m + 1)]
            taus = break_dates(T, lams)
            q = quantities(T, taus)
            assert q["m"] == m
            rows.append(dict(
                config_key=r["config_key"], m=m, T=T, taus="|".join(map(str, taus)),
                T_norm_D_over_m1=repr(T * q["norm"] / (m + 1)),
                T_tr_D_over_m1=repr(float(T * q["tr"] / (m + 1))),
                T_norm_D=repr(T * q["norm"]), T_tr_D=repr(float(T * q["tr"])),
                T_vDv=repr(float(T * q["vdv"])), lower_bound_T_norm=repr(float(q["lower"])),
                norm_D=repr(q["norm"]), tr_D=repr(float(q["tr"])),
                _a=T * q["norm"] / (m + 1), _b=float(T * q["tr"] / (m + 1)),
                _c=T * q["norm"]))
    return rows


def extremes(rows, key, by):
    out = []
    for g in sorted({r[by] for r in rows}):
        sel = [r for r in rows if r[by] == g]
        lo = min(sel, key=lambda r: r[key])
        hi = max(sel, key=lambda r: r[key])
        out.append({by: g, "n": len(sel), "min": lo[key], "argmin": f"{lo['config_key']} (taus {lo['taus']})",
                    "max": hi[key], "argmax": f"{hi['config_key']} (taus {hi['taus']})"})
    return out


def write_csv(path, header, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=header, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/lemma1_designs (_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="the whole computation (exact, seconds) into the quick folder")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    t0 = time.time()
    surf = surface()
    os.makedirs(a.out_dir, exist_ok=True)
    write_csv(os.path.join(a.out_dir, SURFACE_CSV), SURFACE_HEADER, surf)
    summ = {
        "cbar": str(CBAR),
        "norm_method": "max |eigvalsh(float D)|, certified within relative 1e-12 by exact pivots "
                       "(lemma1_bounds.norm_below)",
        "surface": {
            "T_norm_D_over_m1_by_m": extremes(surf, "_a", "m"),
            "T_norm_D_over_m1_by_T": extremes(surf, "_a", "T"),
            "T_tr_D_over_m1_by_m": extremes(surf, "_b", "m"),
            "T_tr_D_over_m1_by_T": extremes(surf, "_b", "T"),
            "T_norm_D_by_m": extremes(surf, "_c", "m"),
        },
        "inputs": {os.path.relpath(p, ROOT).replace(os.sep, "/"): hashlib.sha256(open(p, "rb").read()).hexdigest()
                   for p in (SURFACE,)},
    }
    with open(os.path.join(a.out_dir, SUMMARY), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summ, fh, indent=1)
        fh.write("\n")
    print(f"[lemma1_designs] {len(surf)} surface rows; {time.time() - t0:.1f} s; "
          f"wrote {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
