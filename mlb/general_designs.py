#!/usr/bin/env python3
"""The break designs of the general results (Sections 1-5 of the article, S1-S3 of the
supplement), and their exact tangency points at T = 50.

THE LATTICE. The constant-only design and the 53 break configurations of the calibration grid
with m = 1, ..., 5 breaks (mlb/kernel_numba.make_lambdas with kernel_numba.DEFAULTS: trim 0.15,
minimum spacing 0.15, n_grid 7; 7, 15, 20, 5 and 6 configurations for m = 1, ..., 5): 54
designs, the configurations of the grid at T = 50. A design is its break fractions lambda; at
a sample size T its break dates are break_dates(T, lambda) (mlb/break_dates.py). The same
fractions are used at T = 100, 200 and 400 where a result follows the lattice in T.

THE EQUISPACED DESIGNS. lambda_j = j / (m + 1), j = 1, ..., m, for m = 0, ..., 5. At T = 50
the dates are none; 25; 16, 33; 12, 25, 37; 10, 20, 30, 40; 8, 16, 25, 33, 41. The designs
m = 0 and m = 1 are lattice designs (the constant; lambda = 1/2); m = 2, ..., 5 are not.

THE FILE. reference/theory/designs/general_designs.csv: one row per distinct design at T = 50,
the lattice in its order (m, then the order of make_lambdas) and then the equispaced designs
m = 2, ..., 5: key, kind (lattice, equispaced, or lattice|equispaced), m, T, lam (repr, '|'),
break_pos ('|'), cbar_half (the exact tangency point: mlb/envelope_exact.tangency_point,
root in the bracket (-25, -1) to xtol 1e-9), b_T at it, displacement |cbar_half - (-7)|, the
bracket and xtol. Exact: no simulation, no seeds. About one CPU-minute.

    python mlb/general_designs.py [--jobs 8] [--out-dir DIR] [--quick]

--quick writes the nine rows m = 0, 1 of the lattice and the equispaced m = 5 (the head run
of the step general_designs); the full run writes all 58 rows. The output goes to
output/replicate/steps/general_designs(_quick)/ unless --out-dir is given.
"""
import argparse
import csv
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mlb import kernel_numba as KN  # noqa: E402
from mlb.break_dates import break_dates  # noqa: E402

T_DESIGN = 50
T_SCALE = (50, 100, 200, 400)
M_MAX = 5
CBAR = -7.0
BRACKET = (-25.0, -1.0)
XTOL = 1e-9
FILE = os.path.join(ROOT, "reference", "theory", "designs", "general_designs.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "general_designs")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "general_designs_quick")
COLS = ("key", "kind", "m", "T", "lam", "break_pos", "cbar_half", "b_T", "displacement",
        "bracket_lo", "bracket_hi", "xtol")


def lattice_key(lam):
    """'const' for no break, else 'm<m>_' and the fractions to three decimals: m2_0.150_0.500."""
    if not lam:
        return "const"
    return f"m{len(lam)}_" + "_".join(f"{float(x):.3f}" for x in lam)


def lattice():
    """[(key, m, lambda)]: the constant, then the configurations m = 1, ..., 5 of the grid."""
    P = KN.DEFAULTS
    out = []
    for m in range(M_MAX + 1):
        for lam in KN.make_lambdas(m, P["trim"], P["min_spacing"], P["n_grid"]):
            lam = tuple(float(x) for x in lam)
            out.append((lattice_key(lam), m, lam))
    assert [sum(1 for _k, m, _l in out if m == j) for j in range(M_MAX + 1)] == [1, 7, 15, 20, 5, 6]
    return out


def equispaced(m):
    """lambda_j = j / (m + 1), j = 1, ..., m."""
    return tuple(j / (m + 1) for j in range(1, m + 1))


def equispaced_designs():
    """[(key, m, lambda)] for m = 0, ..., 5; key eq<m>."""
    return [(f"eq{m}", m, equispaced(m)) for m in range(M_MAX + 1)]


def designs(T=T_DESIGN):
    """[(key, kind, m, lambda, dates)]: the distinct designs at T, the lattice first. An
    equispaced design whose dates at T are those of a lattice design is that design (kind
    'lattice|equispaced'); its key stays the lattice key."""
    out, by_dates = [], {}
    for key, m, lam in lattice():
        d = tuple(break_dates(T, lam))
        assert d not in by_dates, (key, d)
        by_dates[d] = len(out)
        out.append([key, "lattice", m, lam, d])
    for key, m, lam in equispaced_designs():
        d = tuple(break_dates(T, lam))
        if d in by_dates:
            out[by_dates[d]][1] = "lattice|equispaced"
        else:
            by_dates[d] = len(out)
            out.append([key, "equispaced", m, lam, d])
    return [tuple(r) for r in out]


def equispaced_key(m, T=T_DESIGN):
    """The key of the equispaced design with m breaks among designs(T)."""
    d = tuple(break_dates(T, equispaced(m)))
    hit = [k for k, _kind, _m, _lam, dd in designs(T) if dd == d]
    assert len(hit) == 1, (m, T, hit)
    return hit[0]


def _one(row):
    from mlb import envelope_exact as EX
    key, kind, m, lam, d = row
    assert tuple(EX.break_positions(T_DESIGN, lam)) == d, (key, d)
    cb, bT = EX.tangency_point(T_DESIGN, lam, bracket=BRACKET, xtol=XTOL)
    return dict(key=key, kind=kind, m=m, T=T_DESIGN, lam="|".join(repr(float(x)) for x in lam),
                break_pos="|".join(map(str, d)), cbar_half=repr(float(cb)), b_T=repr(float(bT)),
                displacement=repr(abs(float(cb) - CBAR)), bracket_lo=repr(BRACKET[0]),
                bracket_hi=repr(BRACKET[1]), xtol=repr(XTOL))


def compute(rows, jobs=1):
    if jobs > 1:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=min(jobs, len(rows)), backend="loky")(delayed(_one)(r) for r in rows)
    return [_one(r) for r in rows]


def quick_rows():
    return [r for r in designs() if r[2] <= 1 or r[0] == "eq5"]


def text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def read(path=FILE):
    """{key: row dict} of the file, in its order (cbar_half, b_T as floats; lam, dates tuples)."""
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            lam = tuple(float(x) for x in r["lam"].split("|")) if r["lam"] else ()
            pos = tuple(int(x) for x in r["break_pos"].split("|")) if r["break_pos"] else ()
            out[r["key"]] = dict(key=r["key"], kind=r["kind"], m=int(r["m"]), T=int(r["T"]),
                                 lam=lam, break_pos=pos, cbar_half=float(r["cbar_half"]),
                                 b_T=float(r["b_T"]))
    return out


def configs(kind="lattice", path=FILE):
    """[(key, m, break dates at T = 50, lambda, cbar_half)] read from the file: kind 'lattice'
    (the 54 lattice designs), 'equispaced' (m = 0, ..., 5, in m order) or 'all' (every row)."""
    rows = read(path)
    if kind == "equispaced":
        sel = [rows[equispaced_key(m)] for m in range(M_MAX + 1)]
    else:
        sel = [r for r in rows.values() if kind == "all" or "lattice" in r["kind"]]
    for r in sel:
        assert tuple(break_dates(T_DESIGN, r["lam"])) == r["break_pos"], r["key"]
    return [(r["key"], r["m"], r["break_pos"], r["lam"], r["cbar_half"]) for r in sel]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    rows = quick_rows() if a.quick else designs()
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    os.makedirs(out_dir, exist_ok=True)
    res = compute(rows, a.jobs)
    path = os.path.join(out_dir, "general_designs.csv")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text(res))
    print(f"[general_designs] {len(res)} designs at T = {T_DESIGN}; wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
