#!/usr/bin/env python3
"""Table 4 of the article by model_lb: the command for a user's own series, run on the
nine real exchange rates of the application at their design-E break dates, with the
application's seeds, reproduces the rows of Table 4 (Section 6.2): on the platform
that wrote the reference, bit for bit; on another, every number within 1e-9 with the
same p-values, sizes, counts, verdicts, p_hat and printed row.

For each currency c of mlb/app_seeds.CANDIDATES, with cfg its design-E configuration
(reference/application/main/cbar_half_configs.csv, via ppp_application.Data):
model_lb.api.model_lb_test on the series q of inputs/ppp_panel.csv from 1973 and the
break positions of E, with seed = seed0 of the item null|<c>|<cfg> (column II) and
seed_iii = seed0 of null3|<c>|<cfg> (column III), R = 200,000 // scale. The fields
model_lb computes are written as the application writes them (ppp_application.fmt) and
compared as every step of the package compares numbers:

  exactly        the p-values, the size of I, the counts (R, m, the valid and the
                 degenerate draws), the verdicts (the flags of I, II and III), p_hat, the
                 configuration, the break positions and the status (EXACT, below);
  within 1e-9    every other field, all continuous (the statistics, the critical values,
                 the standard errors, cbar_half): |a - b| <= 1e-9 max(1, |b|), the rule
                 of mlb/runner.py. A statistic is a sum of floating-point products, whose
                 last bits depend on the platform's mathematical library; the p-values
                 and the verdicts are counts and comparisons, which those bits do not move;
  the printed row  exactly, cell for cell (below).

The fields:

  MZ_t   every field of reference/application/main/ppp_null.csv (row E of the currency)
         that model_lb computes: the statistic and its flag (I), the size of I and its
         se, the critical value of II with its three block se, p, its se, the valid and
         degenerate draws and the flag of II, cbar_half, and the same for III, with p_hat,
         m, the configuration and R. Not computed by model_lb: the i.i.d. arm of design
         E (cv_iid, cv_iid_se, n_nan_iid), which no column of Table 4 uses;
  P_T    every P_T field of reference/application/ppp_pt/ppp_pt_sets.csv (set E): the
         statistic and its flag (I), the critical value of II with its se, p, its se and
         the flag of II, and the same for III. Not computed by model_lb: p_BB_pt (the
         Berger-Boos p-value of Section S4.4), which is not a column of Table 4.

--quick: R // 100 = 2,000 per null (the first replications of the same seeds), compared
with reference/application/ppp_pt/quick/ppp_pt_cells.csv, whose design-E rows hold the
same fields of MZ_t and of P_T at that R (written by mlb/ppp_pt.py --quick). Both runs
also compare the row model_lb prints (model_lb.api.table4_row: the breaks, p_hat, MZ_t
I, the size of I, II, III, P_T I, II, III, at the article's rounding, with a star after a
rejection at 5%) with the row rendered from the reference's strings by the same rounding
(mlb/ppp_tables.rnd); at R = 200,000 that row is the row of Table 4.

Every difference is listed: up to 50 on the console, all of them in
model_lb_table4_differences.txt and model_lb_table4.json, with the largest relative
difference met among the fields compared within 1e-9.

Outputs (output/replicate/steps/model_lb_table4/, _quick with --quick, or --out-dir):
model_lb_table4.csv (one row per currency, every field at full precision),
model_lb_table4_rows.txt (the printed rows and the verdict sentences),
model_lb_table4_differences.txt (every difference, empty when none) and
model_lb_table4.json (the fields compared, the differences, the largest relative
difference, the time per series). Exit status 1 if a field or a printed cell differs. About 17 seconds with --quick; the full run took 84.8 s at 8
processes (8.3 to 10.4 s per series; model_lb_table4.json records the time of each).

    python mlb/model_lb_table4.py --quick [--jobs 8]
    python mlb/model_lb_table4.py [--jobs 8]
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
_pp = os.environ.get("PYTHONPATH", "")
if ROOT not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = ROOT + (os.pathsep + _pp if _pp else "")

from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402
from mlb.ppp_tables import rnd  # noqa: E402
from mlb.steps import REL_TOL  # noqa: E402
from model_lb import api  # noqa: E402

MAIN = os.path.join(ROOT, "reference", "application", "main")
PPT = os.path.join(ROOT, "reference", "application", "ppp_pt")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "model_lb_table4")
OUT_QUICK = OUT + "_quick"
QUICK_SCALE = 100
FIRST_YEAR = 1973
MZT_FIELDS = ("cfg", "break_pos", "m", "p_hat", "status", "R", "mzt_I", "reject_I",
              "size_I", "size_I_se", "cv_II", "cv_II_se8", "cv_II_se20", "cv_II_se",
              "p_II", "p_II_se", "n_valid_II", "n_nan_II", "reject_II", "cbar_half",
              "mzt_III", "cv_III", "cv_III_se8", "cv_III_se20", "cv_III_se", "p_III",
              "p_III_se", "n_valid_III", "n_nan_III", "reject_III")
PT_FIELDS = ("pt_I", "reject_pt_I", "cv_pt_II", "cv_pt_II_se", "p_pt_II", "p_pt_II_se",
             "reject_pt_II", "pt_III", "cv_pt_III", "cv_pt_III_se", "p_pt_III",
             "p_pt_III_se", "reject_pt_III")
# the extra fields of ppp_pt_cells.csv (the quick reference): the block se and the counts
PT_CELL_FIELDS = PT_FIELDS + ("cv_pt_II_se8", "cv_pt_II_se20", "n_valid_pt_II",
                              "n_nan_pt_II", "cv_pt_III_se8", "cv_pt_III_se20",
                              "n_valid_pt_III", "n_nan_pt_III")
# compared exactly: p-values, sizes, counts, verdicts, p_hat and the labels of the row;
# every other field of MZT_FIELDS and PT_CELL_FIELDS is continuous, compared to REL_TOL
EXACT = frozenset(("cfg", "break_pos", "m", "p_hat", "status", "R", "reject_I", "size_I",
                   "p_II", "n_valid_II", "n_nan_II", "reject_II", "p_III", "n_valid_III",
                   "n_nan_III", "reject_III", "reject_pt_I", "p_pt_II", "reject_pt_II",
                   "p_pt_III", "reject_pt_III", "n_valid_pt_II", "n_nan_pt_II",
                   "n_valid_pt_III", "n_nan_pt_III"))
SHOWN_DIFFERENCES = 50
NOT_COMPUTED = {"ppp_null.csv": ("cv_iid", "cv_iid_se", "n_nan_iid"),
                "ppp_pt_sets.csv": ("p_BB_pt",)}


def read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def panel():
    """{currency: q from FIRST_YEAR on} of inputs/ppp_panel.csv."""
    out = {}
    for r in read(os.path.join(ROOT, "inputs", "ppp_panel.csv")):
        if int(r["year"]) >= FIRST_YEAR:
            out.setdefault(r["currency"], []).append(float(r["q"]))
    return out


def fields(res):
    """{field: value} of a model_lb_test result, named as the application's files."""
    st, sv, c3 = res["statistic"], res["sieve"], res["iii"]
    s2, p2, s3, p3 = (res["simulated"], res["simulated_pt"], c3["simulated"],
                      c3["simulated_pt"])
    bp = st["break_pos"]
    out = dict(cfg=PA.cfg_label(bp), break_pos="|".join(map(str, bp)), m=len(bp),
               p_hat=sv["p"], status=res["status"], R=s2["R"], mzt_I=st["mzt"],
               reject_I=res["reject_I"], size_I=s2["size_asy"],
               size_I_se=s2["size_asy_se"], cbar_half=c3["cbar_half"],
               mzt_III=c3["statistic"]["mzt"], pt_I=st["pt"],
               reject_pt_I=res["reject_pt_I"], pt_III=c3["statistic"]["pt"])
    for tag, s, p in (("II", s2, p2), ("III", s3, p3)):
        out.update({f"cv_{tag}": s["cv"], f"cv_{tag}_se8": s["cv_se8"],
                    f"cv_{tag}_se20": s["cv_se20"], f"cv_{tag}_se": s["cv_se"],
                    f"p_{tag}": s["p"], f"p_{tag}_se": s["p_se"],
                    f"n_valid_{tag}": s["n_valid"], f"n_nan_{tag}": s["n_nan"],
                    f"reject_{tag}": s["reject"],
                    f"cv_pt_{tag}": p["cv"], f"cv_pt_{tag}_se8": p["cv_se8"],
                    f"cv_pt_{tag}_se20": p["cv_se20"], f"cv_pt_{tag}_se": p["cv_se"],
                    f"p_pt_{tag}": p["p"], f"p_pt_{tag}_se": p["p_se"],
                    f"n_valid_pt_{tag}": p["n_valid"], f"n_nan_pt_{tag}": p["n_nan"],
                    f"reject_pt_{tag}": p["reject"]})
    return {k: PA.fmt(v) for k, v in out.items()}


def compare_field(k, got, ref):
    """(equal, relative difference) of one field: EXACT fields as strings, the others as
    floats to REL_TOL, |a - b| <= REL_TOL max(1, |b|) (the relative difference is None
    for an exact field or a value that is not a number)."""
    if k in EXACT or got == ref:
        return got == ref, None
    try:
        a, b = float(got), float(ref)
    except (TypeError, ValueError):
        return False, None
    if a != a or b != b:          # NaN equals NaN only
        return a != a and b != b, None
    rel = abs(a - b) / max(1.0, abs(b))
    return rel <= REL_TOL, rel


def compare_fields(got, ref, names, file, currency):
    """The differences of one currency's fields, and the largest relative difference
    among the fields compared to REL_TOL (equal or not)."""
    diffs, largest = [], 0.0
    for k in names:
        ok, rel = compare_field(k, got.get(k), ref[k])
        if rel is not None:
            largest = max(largest, rel)
        if not ok:
            diffs.append(dict(file=file, currency=currency, field=k,
                              rule="exact" if k in EXACT else "within 1e-9",
                              reference=ref[k], model_lb=got.get(k),
                              relative_difference=rel))
    return diffs, largest


def compare_row(cells, want, currency, file):
    """The differences of a printed row, cell for cell, exactly."""
    return [dict(file=file, currency=currency, field=k, rule="exact", reference=want[k],
                 model_lb=cells[k], relative_difference=None)
            for k in api.TABLE4_COLUMNS if cells[k] != want[k]]


def compare_quick(rows):
    """A run's rows ({currency: {field: string}}, as model_lb_table4.csv) against the
    quick reference: (fields compared, differences, largest relative difference). The
    printed row is rendered from the run's strings as from the reference's."""
    ref = quick_reference()
    n, diffs, largest = 0, [], 0.0
    for c in A.CANDIDATES:
        names = MZT_FIELDS + PT_CELL_FIELDS
        d, big = compare_fields(rows[c], ref[c], names, "ppp_pt_cells.csv", c)
        years = [FIRST_YEAR + int(b) for b in ref[c]["break_pos"].split("|")]
        d += compare_row(reference_row(rows[c], rows[c], years),
                         reference_row(ref[c], ref[c], years), c,
                         "the printed row (quick reference)")
        n += len(names) + len(api.TABLE4_COLUMNS)
        diffs += d
        largest = max(largest, big)
    return n, diffs, largest


def quick_reference():
    return {r["currency"]: r for r in read(os.path.join(PPT, "quick", "ppp_pt_cells.csv"))
            if r["E"] == "1"}


def reference_row(null, pts, years):
    """The row of Table 4 rendered from the reference files' strings (the rounding of
    mlb/ppp_tables: rnd half up; the size in percent; a star after a set flag)."""
    def cell(v, d, flag=None, pct=False):
        if pct:
            from decimal import Decimal
            v = f"{Decimal(v) * 100:f}"
        return rnd(v, d) + (api.MARK if flag == "1" else "")

    return dict(breaks=", ".join(map(str, years)), p_hat=null["p_hat"],
                mzt_I=cell(null["mzt_I"], api.DIGITS_STAT, null["reject_I"]),
                size_I=cell(null["size_I"], api.DIGITS_SIZE_PCT, pct=True),
                p_II=cell(null["p_II"], api.DIGITS_P, null["reject_II"]),
                p_III=cell(null["p_III"], api.DIGITS_P, null["reject_III"]),
                pt_I=cell(pts["pt_I"], api.DIGITS_STAT, pts["reject_pt_I"]),
                p_pt_II=cell(pts["p_pt_II"], api.DIGITS_P, pts["reject_pt_II"]),
                p_pt_III=cell(pts["p_pt_III"], api.DIGITS_P, pts["reject_pt_III"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--quick", action="store_true",
                    help=f"R // {QUICK_SCALE} per null, against the quick reference")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    scale = QUICK_SCALE if a.quick else 1
    R = PA.R_NULL // scale
    D = PA.Data(MAIN)
    q = panel()
    if a.quick:
        refs = {"ppp_pt_cells.csv": quick_reference()}
        want = {"ppp_pt_cells.csv": MZT_FIELDS + PT_CELL_FIELDS}
    else:
        refs = {"ppp_null.csv": {r["currency"]: r for r in
                                 read(os.path.join(MAIN, "ppp_null.csv")) if r["E"] == "1"},
                "ppp_pt_sets.csv": {r["currency"]: r for r in
                                    read(os.path.join(PPT, "ppp_pt_sets.csv"))
                                    if r["set"] == "E"}}
        want = {"ppp_null.csv": MZT_FIELDS, "ppp_pt_sets.csv": PT_FIELDS}
    rows, printed, diffs, n_cmp, secs, largest = [], [], [], 0, {}, 0.0
    print(f"[model_lb_table4] {len(A.CANDIDATES)} series, R = {R:,} per null, "
          f"{a.jobs} worker(s)", flush=True)
    for c in A.CANDIDATES:
        bp = D.conf[("E", c)]
        lab = PA.cfg_label(bp)
        t0 = time.perf_counter()
        res = api.model_lb_test(q[c], bp, R=R, seed=A.seed0(f"null|{c}|{lab}"),
                                seed_iii=A.seed0(f"null3|{c}|{lab}"), jobs=a.jobs)
        secs[c] = round(time.perf_counter() - t0, 1)
        years = [FIRST_YEAR + b for b in bp]
        got = fields(res)
        rows.append(dict(currency=c, **got))
        for name, ref in refs.items():
            d, big = compare_fields(got, ref[c], want[name], name, c)
            n_cmp += len(want[name])
            diffs += d
            largest = max(largest, big)
        row = api.table4_row(res, years)
        printed.append((c, row))
        if a.quick:
            r0 = refs["ppp_pt_cells.csv"][c]
            want_row, where = reference_row(r0, r0, years), "the printed row (quick reference)"
        else:
            want_row = reference_row(refs["ppp_null.csv"][c], refs["ppp_pt_sets.csv"][c],
                                     years)
            where = "Table 4 (printed row)"
        n_cmp += len(api.TABLE4_COLUMNS)
        diffs += compare_row(row["cells"], want_row, c, where)
        print(f"[model_lb_table4] {c}: {secs[c]} s; "
              + " ".join(row["cells"][k] for k in api.TABLE4_COLUMNS if k != "breaks"),
              flush=True)
    os.makedirs(out_dir, exist_ok=True)
    head = ["currency"] + list(dict.fromkeys(MZT_FIELDS + PT_CELL_FIELDS))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=head, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    with open(os.path.join(out_dir, "model_lb_table4.csv"), "w", encoding="utf-8",
              newline="") as fh:
        fh.write(buf.getvalue())
    with open(os.path.join(out_dir, "model_lb_table4_rows.txt"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("currency | " + " | ".join(api.TABLE4_COLUMNS) + "\n")
        for c, row in printed:
            fh.write(c + " | " + " | ".join(row["cells"][k] for k in api.TABLE4_COLUMNS)
                     + (f"   ({row['sentence']})" if row["sentence"] else "") + "\n")
    with open(os.path.join(out_dir, "model_lb_table4_differences.txt"), "w",
              encoding="utf-8", newline="\n") as fh:
        for d in diffs:
            fh.write(json.dumps(d) + "\n")
    rec = dict(R=R, scale=scale, jobs=a.jobs, fields_compared=n_cmp,
               rule=dict(exact=sorted(EXACT), within=f"|a - b| <= {REL_TOL:g} max(1, |b|)",
                         printed_row="exact"),
               largest_relative_difference=largest,
               differences=len(diffs), list=diffs,
               reference=sorted(refs), not_computed_by_model_lb=NOT_COMPUTED,
               seconds_per_series=secs)
    with open(os.path.join(out_dir, "model_lb_table4.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[model_lb_table4] {n_cmp} fields and printed cells compared with "
          f"{', '.join(sorted(refs))} (continuous fields within {REL_TOL:g}, the largest "
          f"relative difference {largest:.2g}; the rest exactly): {len(diffs)} differ; "
          f"wrote {out_dir}", flush=True)
    for d in diffs[:SHOWN_DIFFERENCES]:
        print(f"[model_lb_table4] differs: {d['currency']} {d['field']} ({d['rule']}): "
              f"reference {d['reference']}, model_lb {d['model_lb']}", flush=True)
    if len(diffs) > SHOWN_DIFFERENCES:
        print(f"[model_lb_table4] ... {len(diffs) - SHOWN_DIFFERENCES} more in "
              "model_lb_table4_differences.txt", flush=True)
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
