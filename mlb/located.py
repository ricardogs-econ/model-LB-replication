"""Points located numerically, and how a step compares them with reference/.

Two modules locate the point of a supremum by bounded Brent
(scipy.optimize.minimize_scalar, method="bounded"): mlb/kolmogorov_distance.py
(t_argmax, the point of d_T = sup_t |F_T - G|) and mlb/limit_cv_size.py (lt_t_null and
lt_t_diagonal, the points of the suprema on the lower tail).

HOW FAR A LOCATED POINT IS DETERMINED. scipy's bounded Brent stops when

    |x_f - x_m| <= tol2 - (b - a) / 2,   tol1 = sqrt(eps) |x_f| + xatol / 3,   tol2 = 2 tol1,

x_f the best point, [a, b] the bracket and x_m its middle, sqrt(eps) = sqrt(2.2e-16) =
1.48e-8. The point is therefore located to tol2 = 2 sqrt(eps) |x| + (2/3) xatol, not to
xatol: with xatol = 1e-7 the relative term is the larger one once |x| > 2.25, and two
runs can differ by 2 tol2 (about 1.7e-6 at |x| = 26, 3.0e-6 at |x| = 49). The value of
the objective there is determined much better, because the objective is flat at its
maximum: where its second derivative is small, the objective is constant to machine
precision over an interval wider than tol2, and no setting of xatol determines the
point inside that interval.

THE COMPARISON. A located point is therefore compared by the value of the objective at
it, not by its position. The value at the located point (d_T and T d_T; lt_sup_null
and lt_sup_diagonal) is compared
with reference/ like every other number, to |a - b| <= 1e-9 max(1, |b|). The point
itself passes if the objective, evaluated by the step at the point that reference/
holds, equals the value the step recomputed to the same 1e-9: the reference point is
then a maximizer at that precision. Each of the two modules makes this evaluation
after its computation and writes one row per located point to located_points.csv in its
output folder (HEADER below); the runner (mlb/runner.py) reads that file, requires one
row for every located point of the files it compares, and fails the step if a row is
not 'equal'.
"""
import csv
import io
import os

from mlb.steps import REL_TOL

RECORD = "located_points.csv"
HEADER = ("file", "where", "field", "reference_point", "recomputed_point",
          "objective_at_reference_point", "recomputed_value", "abs_difference", "result")
EQUAL, DIFFERENT = "equal", "DIFFERENT"


def close(a, b):
    """|a - b| <= REL_TOL max(1, |b|): the runner's rule for a floating-point number."""
    return abs(a - b) <= REL_TOL * max(1.0, abs(b))


def entry(file, where, field, reference_point, recomputed_point, objective, value):
    """One row of the record: the objective at the reference point against the
    recomputed value. file: the reference file, relative to the package root; where:
    the row (its key fields joined by ':') or the JSON path of the point."""
    return {"file": file, "where": where, "field": field,
            "reference_point": repr(float(reference_point)),
            "recomputed_point": repr(float(recomputed_point)),
            "objective_at_reference_point": repr(float(objective)),
            "recomputed_value": repr(float(value)),
            "abs_difference": repr(abs(float(objective) - float(value))),
            "result": EQUAL if close(float(objective), float(value)) else DIFFERENT}


def write(out_dir, entries, name=None):
    """Write the record; print and return (rows, rows not equal, largest difference)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
    w.writeheader()
    w.writerows(entries)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, RECORD), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    bad = [e for e in entries if e["result"] != EQUAL]
    worst = max((float(e["abs_difference"]) for e in entries), default=0.0)
    if name:
        print(f"[{name}] located points: {len(entries)} checked by the value of the "
              f"objective at the reference point, {len(bad)} not equal (largest "
              f"difference {worst:.1e}); wrote {RECORD}", flush=True)
        for e in bad:
            print(f"[{name}] located point DIFFERENT: {e['file']} {e['where']} "
                  f"{e['field']}: objective at the reference point "
                  f"{e['objective_at_reference_point']} != recomputed "
                  f"{e['recomputed_value']}", flush=True)
    return len(entries), len(bad), worst


def read(path):
    """The rows of a record."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
