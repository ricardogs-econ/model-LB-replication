#!/usr/bin/env python3
"""The rule for cbar, for the feasible P_T, exactly (no simulation, no seeds).

Printed in Section 4.3 of the article (the comparison of -7 with the tangency point
for P_T) and in Section S3.4 of the supplement ("P_T, exactly" and "Trend-calibrated
values": the powers at -7, -13.5 and -21.7 of the values of the noncentrality parameter).

On the 88 configurations of mlb/rule_comparison.py (configurations(load_surface()): the
equispaced design and lambda_ext of every (m, T) cell of Table 1), for both
quadratic-form estimators of mlb/pt_exact.py (s2_Delta, omega2_ERS), the exact power of
the 5% test based on P_T, each rule with its own exact 5% critical value (the null c = 0,
at its own detrending cbar), at c in ALTS, for three rules: cbar = -7; the cell mean of
the tangency point (rule_comparison's cbarbar, the cell means of Table 1); the
configuration's own cbar_half (rule_comparison's cbar_half). P(P_T(cbar) < x) is
pt_exact.probability on pt_exact.forms(T, dates, cbar); the critical value
pt_exact.quantile (brentq, xtol 1e-12).

Per configuration and alternative: the three powers and Delta_X(c) = Pi(-7; c) - Pi(X; c)
for X the two other rules; W4 the equal-weight average over the four alternatives, and
Delta_X(W4). Counts over the 88 configurations (per alternative and in W4): -7 ahead
(Delta > 0), behind (Delta < 0), the largest Delta in each direction, and the number with
|Delta| < 1e-4. There is no Monte Carlo error: the differences are as computed (each
power carries the Imhof error budget abs_err_P of pt_exact.probability_budget).

The values of the noncentrality parameter at (m, T) = (2, 60), lambda = (1/3, 2/3), c = -10: the exact power of P_T
for cbar on GRID (-12 to -2 by 0.5, and -13.5, -21.7), both estimators, each cbar with its
own exact 5% critical value, and the Imhof error abs_err_P of each power
(pt_rule_noncentrality_values.csv). In pt_rule_configs.csv, abs_err_P_max is the largest
Imhof error of the three powers of a row; a difference of two powers is in error by at most
twice it.

Outputs (default output/replicate/steps/pt_rule/, or --out-dir): pt_rule_configs.csv
(88 x 2 estimators x 4 alternatives + W4), pt_rule_noncentrality_values.csv, pt_rule_summary.json.
Reference: reference/calibration/pt_rule/. Resumable (mlb/_resume.py): one checkpoint per
configuration and per noncentrality-values point in --work (default
output/replicate/steps/pt_rule_work/<fingerprint>); at most 8 processes. The whole run
takes about a minute at 8 processes, so --quick runs everything (written to
output/replicate/steps/pt_rule_quick/).

    python mlb/pt_rule.py [--jobs 8] [--out-dir D] [--work DIR]
    python mlb/pt_rule.py --quick [--jobs 8]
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

from mlb import _resume  # noqa: E402
from mlb import pt_exact as PE  # noqa: E402
from mlb import envelope_exact as EX  # noqa: E402

ALTS = (-5.0, -10.0, -15.0, -20.0)
RULES = ("minus7", "cell_mean", "own_cbar_half")
SMALL = 1e-4
FIX_CELL = (2, 60)
FIX_C = -10.0
GRID = tuple(round(-12.0 + 0.5 * i, 2) for i in range(21)) + (-13.5, -21.7)
NAME = "pt_rule"
OUT = os.path.join(ROOT, "output", "replicate", "steps", NAME)
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", NAME + "_quick")
COMPUTE_FUNCTIONS = ("configurations", "power_at", "config_unit", "fixed_unit")
COMPUTE_PARAMETERS = ("ALTS", "RULES", "FIX_CELL", "FIX_C", "GRID")


def configurations():
    """rule_comparison's 88 configurations: (id, m, T, kind, key, dates, {rule: cbar})."""
    from mlb import rule_comparison as RC
    out = []
    for c in RC.configurations(RC.load_surface()):
        out.append(dict(id=c["id"], m=c["m"], T=c["T"], kind=c["kind"], key=c["key"],
                        bp=tuple(int(b) for b in c["bp"]), lam=tuple(c["lam"]),
                        rules=dict(minus7=-7.0, cell_mean=float(c["cbarbar"]),
                                   own_cbar_half=float(c["cbar_half"])),
                        cbar_half_source=c["cbar_half_source"]))
    return out


def power_at(T, bp, cbar, est, cs):
    """(exact 5% critical value of P_T(cbar), {c: (power, abs_err_P)})."""
    F = PE.forms(T, bp, cbar=cbar)
    x = PE.quantile(F, EX._Lc(0.0, T), "pt", est, 0.05, T)
    return x, {repr(c): PE.probability_budget(F, EX._Lc(c, T), "pt", est, x, T) for c in cs}


def config_unit(cfg):
    out = {}
    for est in PE.ESTIMATORS:
        for rule in RULES:
            x, pw = power_at(cfg["T"], cfg["bp"], cfg["rules"][rule], est, ALTS)
            out[f"{est}|{rule}"] = dict(cv5=x, power={k: v[0] for k, v in pw.items()},
                                        abs_err_P={k: v[1] for k, v in pw.items()})
    return out


def fixed_unit(T, bp, cbar, est):
    x, pw = power_at(T, bp, cbar, est, (FIX_C,))
    return dict(cv5=x, power=pw[repr(FIX_C)][0], abs_err_P=pw[repr(FIX_C)][1])


def _worker(job):
    kind, payload, work, fp = job
    W = _resume.Work(work, fp)
    if kind == "config":
        name = "cfg__" + payload["id"]
        got = W.load(name)
        if got is not None:
            return kind, payload["id"], got, True
        res = PE._plain(config_unit(payload))
        W.save(name, res)
        return kind, payload["id"], res, False
    T, bp, cbar, est = payload
    name = f"fix__{est}__{cbar!r}"
    got = W.load(name)
    if got is not None:
        return kind, (est, cbar), got, True
    res = PE._plain(fixed_unit(T, bp, cbar, est))
    W.save(name, res)
    return kind, (est, cbar), res, False


def _csv(path, rows):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N configurations (tests)")
    ap.add_argument("--quick", action="store_true",
                    help="everything (the whole run takes about a minute), written to the quick folder")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.out_dir is None:
        a.out_dir = OUT_QUICK if a.quick else OUT
    mod = sys.modules[__name__]
    files = PE.FILES + (os.path.join(ROOT, "mlb", "pt_exact.py"),
                        os.path.join(ROOT, "mlb", "kolmogorov_distance.py"),
                        os.path.join(ROOT, "mlb", "rule_comparison.py"),
                        os.path.join(ROOT, "reference", "calibration", "cbar_surface_exact",
                                     "cbar_surface_exact.csv"))
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, files)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", NAME + "_work", fp)
    _resume.Work(work, fp)
    t0 = time.time()
    allc = configurations()
    assert len(allc) == 88, len(allc)
    cfgs = allc[: a.limit] if a.limit else allc
    fix = next(c for c in allc if (c["m"], c["T"], c["kind"]) == FIX_CELL + ("equispaced",))
    jobs = [("config", c, work, fp) for c in sorted(cfgs, key=lambda c: -c["T"])]
    if not a.limit:
        jobs += [("fixed", (fix["T"], fix["bp"], cb, est), work, fp)
                 for est in PE.ESTIMATORS for cb in GRID]
    print(f"[pt_rule] {len(cfgs)} configurations + {len(jobs) - len(cfgs)} noncentrality-values points, "
          f"{a.jobs} processes; checkpoints in {work}", flush=True)
    got = PE._pool_map(_worker, jobs, a.jobs, "pt_rule")
    R = {k: r for kind, k, r, _ in got if kind == "config"}
    rows = []
    for c in cfgs:
        r = R[c["id"]]
        for est in PE.ESTIMATORS:
            pw = {rule: r[f"{est}|{rule}"]["power"] for rule in RULES}
            er = {rule: r[f"{est}|{rule}"]["abs_err_P"] for rule in RULES}
            for alt in [repr(x) for x in ALTS] + ["W4"]:
                def p(rule):
                    if alt == "W4":
                        return float(np.mean([pw[rule][repr(x)] for x in ALTS]))
                    return pw[rule][alt]

                def e(rule):
                    if alt == "W4":
                        return float(np.mean([er[rule][repr(x)] for x in ALTS]))
                    return er[rule][alt]
                row = dict(m=c["m"], T=c["T"], kind=c["kind"], config_key=c["key"],
                           break_pos="|".join(map(str, c["bp"])), estimator=est, c=alt,
                           cbar_minus7=-7.0, cbar_cell_mean=c["rules"]["cell_mean"],
                           cbar_own=c["rules"]["own_cbar_half"],
                           cv5_minus7=r[f"{est}|minus7"]["cv5"],
                           cv5_cell_mean=r[f"{est}|cell_mean"]["cv5"],
                           cv5_own=r[f"{est}|own_cbar_half"]["cv5"],
                           power_minus7=p("minus7"), power_cell_mean=p("cell_mean"),
                           power_own=p("own_cbar_half"),
                           delta_vs_cell_mean=p("minus7") - p("cell_mean"),
                           delta_vs_own=p("minus7") - p("own_cbar_half"),
                           abs_err_P_max=max(e(x) for x in RULES))
                rows.append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    _csv(os.path.join(a.out_dir, "pt_rule_configs.csv"), rows)
    counts = {}
    for est in PE.ESTIMATORS:
        for alt in [repr(x) for x in ALTS] + ["W4"]:
            for X in ("cell_mean", "own"):
                d = [r[f"delta_vs_{X}"] for r in rows if r["estimator"] == est and r["c"] == alt]
                ahead = [x for x in d if x > 0]
                behind = [x for x in d if x < 0]
                counts[f"{est}|{alt}|{X}"] = dict(
                    n=len(d), minus7_ahead=len(ahead), minus7_behind=len(behind),
                    equal=len(d) - len(ahead) - len(behind),
                    largest_minus7_ahead=max(ahead) if ahead else None,
                    largest_minus7_behind=min(behind) if behind else None,
                    n_abs_below_1e_4=sum(abs(x) < SMALL for x in d))
    summ = dict(n_configurations=len(cfgs), alts=list(ALTS), rules=dict(
        minus7="-7", cell_mean="cbarbar_half(m, T), rule_comparison (Table 1)",
        own_cbar_half="cbar_half(config), rule_comparison"), counts=counts,
        max_abs_err_P=max(r["abs_err_P_max"] for r in rows), fingerprint=fp)
    if not a.limit:
        F = {k: r for kind, k, r, _ in got if kind == "fixed"}
        frows = []
        for est in PE.ESTIMATORS:
            for cb in GRID:
                v = F[(est, cb)]
                frows.append(dict(m=FIX_CELL[0], T=FIX_CELL[1], break_pos="|".join(map(str, fix["bp"])),
                                  c=FIX_C, estimator=est, cbar=cb, cv5=v["cv5"], power=v["power"],
                                  abs_err_P=v["abs_err_P"]))
        _csv(os.path.join(a.out_dir, "pt_rule_noncentrality_values.csv"), frows)
    summ["wall_seconds"] = time.time() - t0
    summ["read_from_checkpoints"] = sum(1 for g in got if g[3])
    with open(os.path.join(a.out_dir, "pt_rule_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summ, fh, indent=1)
        fh.write("\n")
    print(f"[pt_rule] wrote {a.out_dir}; {summ['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
