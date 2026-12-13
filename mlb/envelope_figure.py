#!/usr/bin/env python3
"""Figure 1 of the article: the exact Gaussian power envelope at T = 50 against its limit
(Section 4.1).

The exact power of the 5% point-optimal test on the diagonal c = c-bar, with sigma^2
known and u_0 = 0, under Model LB at T = 50 (mlb/envelope_exact.py: Imhof's formula on
the GLS-detrended quadratic form), for three equispaced designs lambda_j = j/(m + 1)
(mlb/general_designs.equispaced):

  m = 0   no break;
  m = 1   one break at lambda = 1/2 (tau = 25);
  m = 2   two breaks at lambda = (1/3, 2/3) (tau = (16, 33)),

with tau_j = floor(lambda_j T) (mlb/break_dates.py). The designs m = 0 and m = 1 are
lattice designs of mlb/general_designs.py (const and m1_0.500); m = 2 is not. The grid
is c = -30, -29.75, ..., -0.25
(120 points). The limit envelope Pi_inf(c) (mlb/envelope_limit.py: Gil-Pelaez
inversion of the limiting characteristic function) is the same for every number of
breaks. The tangency points: c-bar_1/2 of each design (envelope_exact.tangency_point)
and of the limit (envelope_limit.cbar_inf). Every number is exact: no simulation, no
seed.

The drawing: the three exact envelopes and the limit, with markers at the four
tangency points, a vertical line at c = -7 and a dotted line at power 0.5, in the
house style of mlb/_figstyle.py (the ordinal ramp: 0-2 for the designs, 3 for the
limit; Arial where it is installed), at the size the article prints it: 0.73 of the
text width of 6.27 inches, 4.58 x 2.99 inches, so that no text is below 7 pt in print.

The numbers it shows: the power at c = -7 (0.450, 0.407 and 0.373 for the designs, 0.499
for the limit; for m = 0 and m = 1 the values of Panel B of Table 1 at T = 50), the
tangency points -7.70, -8.53 and -9.33 of the designs and -7.01 of the limit
(Section 2).

Outputs (output/figures/envelope_figure/, or --out-dir):
  Figure_1_data.csv        one row per design and c: m, break_pos, c, power_exact,
                           power_limit (full precision);
  Figure_1_tangency.csv  the four tangency points: T, m, break_pos, cbar_half;
  Figure_1.pdf, Figure_1.eps  drawn from the two files (the PDF without a creation
                           date, the EPS with the date fixed at the epoch).
The step figure_envelope of replicate_sec_4.py compares the two CSV files with
reference/figures/ (numbers within 1e-9). About a minute at 8 worker processes.

    python mlb/envelope_figure.py [--jobs 8] [--out-dir DIR]
"""
import argparse
import csv
import io
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from mlb import envelope_exact as EX  # noqa: E402
from mlb import envelope_limit as EL  # noqa: E402
from mlb import general_designs as GD  # noqa: E402
from mlb import paths  # noqa: E402

T = 50
TAUS = {0: (), 1: (25,), 2: (16, 33)}          # floor(j T / (m + 1)), j = 1, ..., m
LAMBDAS = {m: GD.equispaced(m) for m in TAUS}
C_GRID = tuple(round(-30.0 + 0.25 * i, 2) for i in range(120))  # -30, ..., -0.25
LABELS = {0: "no break", 1: "one break (1/2)", 2: "two breaks (1/3, 2/3)",
          "limit": "limit (any number of breaks)"}
# drawn at its printed size: 0.73 of the text width (6.27 in), the aspect 5.75 : 3.75
PRINT_FRACTION = 0.73
FIGSIZE = (PRINT_FRACTION * 6.27, PRINT_FRACTION * 6.27 * 3.75 / 5.75)
DATA = "Figure_1_data.csv"
TANGENCY = "Figure_1_tangency.csv"
PDF = "Figure_1.pdf"


def _exact(m, c):
    Z = EX.design_Z(T, LAMBDAS[m])
    return float(EX.power_at(float(c), T, Z)[0])


def compute(jobs=1):
    """(rows, tangency): rows of the data file (m, break_pos, c, power_exact, power_limit)
    and the four tangency points [(T, m, break_pos, cbar_half)]."""
    for m, taus in TAUS.items():
        assert tuple(EX.break_positions(T, LAMBDAS[m])) == taus, (m, taus)
    tasks = [(m, c) for m in TAUS for c in C_GRID]
    if jobs > 1:
        from joblib import Parallel, delayed
        exact = Parallel(n_jobs=jobs, backend="loky")(delayed(_exact)(m, c)
                                                      for m, c in tasks)
        lim = Parallel(n_jobs=jobs, backend="loky")(delayed(EL.pi_inf)(float(c))
                                                    for c in C_GRID)
    else:
        exact = [_exact(m, c) for m, c in tasks]
        lim = [EL.pi_inf(float(c)) for c in C_GRID]
    lim = dict(zip(C_GRID, (float(v) for v in lim)))
    rows = [(m, "|".join(map(str, TAUS[m])), c, p, lim[c])
            for (m, c), p in zip(tasks, exact)]
    tangency = [(T, m, "|".join(map(str, TAUS[m])), EX.tangency_point(T, LAMBDAS[m])[0])
            for m in TAUS]
    tangency.append(("inf", "any", "", float(EL.cbar_inf())))
    return rows, tangency


def data_text(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["m", "break_pos", "c", "power_exact", "power_limit"])
    for m, bp, c, p, pl in rows:
        w.writerow([m, bp, repr(float(c)), repr(p), repr(pl)])
    return buf.getvalue()


def tangency_text(tangency):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["T", "m", "break_pos", "cbar_half"])
    for t, m, bp, v in tangency:
        w.writerow([t, m, bp, repr(float(v))])
    return buf.getvalue()


def draw(path, data_path, tangency_path):
    """Figure 1 of the article (Figure_1.pdf) from the two data files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mlb._figstyle import ORDINAL_RAMP as R, apply_house_rcparams, save_print

    with open(data_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with open(tangency_path, encoding="utf-8", newline="") as fh:
        tangency = {r["m"]: float(r["cbar_half"]) for r in csv.DictReader(fh)}
    apply_house_rcparams()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, a = plt.subplots(figsize=FIGSIZE)
    a.grid(True, color="#e4e4e4", lw=0.6)
    a.set_axisbelow(True)
    a.axvline(-7, color="#bdbdbd", lw=0.8, zorder=0)
    a.axhline(0.5, color="#9e9e9e", lw=0.6, ls=(0, (1, 2)))
    for k, m in enumerate(("0", "1", "2")):
        s = [r for r in rows if r["m"] == m]
        c = np.array([float(r["c"]) for r in s])
        p = np.array([float(r["power_exact"]) for r in s])
        pl = np.array([float(r["power_limit"]) for r in s])
        a.plot(c, p, color=R[k]["color"], ls=R[k]["ls"], lw=1.3, label=LABELS[int(m)],
               zorder=3)
        a.plot([tangency[m]], [0.5], marker=R[k]["marker"], ms=R[k]["ms"] + 0.5,
               color=R[k]["color"], mec="white", mew=0.8, ls="none", zorder=4)
    a.plot(c, pl, color=R[3]["color"], ls=R[3]["ls"], lw=1.6, label=LABELS["limit"],
           zorder=2)
    a.plot([tangency["any"]], [0.5], marker=R[3]["marker"], ms=R[3]["ms"] + 0.5,
           color=R[3]["color"], mec="white", mew=0.8, ls="none", zorder=4)
    a.set_xlim(-30, 0)
    a.set_ylim(0, 1.02)
    a.set_xticks([-30, -25, -20, -15, -10, -5, 0])
    a.set_xlabel("$c$")
    a.set_ylabel("Power")
    a.legend(loc="lower left", frameon=False, handlelength=2.6)
    fig.tight_layout()
    save_print(fig, path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=str(paths.OUTPUT / "figures" / "envelope_figure"),
                    help="output folder (default output/figures/envelope_figure/)")
    a = ap.parse_args(argv)
    a.jobs = max(1, min(a.jobs, 8))
    t0 = time.perf_counter()
    rows, tangency = compute(a.jobs)
    os.makedirs(a.out_dir, exist_ok=True)
    data_path, tangency_path = (os.path.join(a.out_dir, n) for n in (DATA, TANGENCY))
    with open(data_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(data_text(rows))
    with open(tangency_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(tangency_text(tangency))
    draw(os.path.join(a.out_dir, PDF), data_path, tangency_path)
    at7 = {m: p for m, _, c, p, _ in rows if c == -7.0}
    lim7 = [pl for m, _, c, _, pl in rows if c == -7.0][0]
    print(f"[envelope_figure] T = {T}, {len(rows)} rows; power at c = -7: "
          + ", ".join(f"m = {m}: {at7[m]:.3f}" for m in TAUS)
          + f", limit {lim7:.3f}; tangency points "
          + ", ".join(f"{v:.2f}" for *_, v in tangency)
          + f"; {time.perf_counter() - t0:.1f} s; wrote {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
