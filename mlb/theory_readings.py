#!/usr/bin/env python3
"""Four sets of values read from result files of the package. No computation beyond
products, differences and medians of the stored values. The texts print values of the
first three: T times the largest power gap of set 1 (4.2, 6.3, 8.5 and 10.3 at T = 50, 100,
200 and 400; Section 4.1 of the article and Section S3.1 of the supplement, "The rate");
the constant-mean half-lives and their
medians over the eight of set 2 (Section 6.5 of the article; Section S4.6 of the
supplement); the range of the Berger-Boos p-values of set 3 (Section S4.2 of the
supplement). Set 4 holds the Holm-adjusted column-II P_T p-values over the eight, the
counterpart of the MZ_t values of readings.csv that Section 6.3 of the article prints.

1. reference/calibration/propflat_exact/propflat_exact.csv (+ _configs.csv): the
   distance of the envelope from the limit (the file labels these two summaries i and iii
   in its column part; output keys part_i_gap and part_iii_rate). Summary i, the power gap at
   cbar = c = -7 between the constant-only design (m = 0) and two breaks (m = 2, the 15
   lattices of the calibration grid): gap_max = p0 - min_lambda p(lambda) and gap_min =
   p0 - max_lambda p(lambda) (rows part = i), recomputed here from the configuration
   rows power_m7 and multiplied by T; and summary iii, T |cbar_half + 7| / (m + 1) at its
   largest over the configurations (rows scaled_from_m7, m = 1 and 2; not printed in the
   texts).
2. reference/application/main/hl_cells.csv: per currency and scheme, the constant-mean
   (CM) grid-bootstrap half-life hl_mu at the lag order of the break model (the row
   whose specs contain "CM@E", the value Table S4 prints) and at its own lag order
   (specs contain "CM_own@E"; recursive scheme only: no wild-bootstrap CM_own cell
   exists), with irf_hl_mu beside each; and the median over the eight admitted
   currencies (series_summary.json "admitted") by mlb/ppp_application.median_inf: the
   values are sorted with inf largest; with eight values the median is the mean of the
   4th and 5th, and it is inf if either of them is inf.
3. reference/application/main/ppp_berger_boos_summary.csv: the Berger-Boos p-values by
   currency (design E; the configuration of each currency in column cfg).
4. reference/application/ppp_pt/ppp_pt_sets.csv: the Holm-adjusted column-II P_T p-values
   of the eight admitted currencies under design E (set E, column p_pt_II; Holm's
   step-down adjustment by mlb/ppp_application.holm, the adjustment readings.csv applies
   to the MZ_t p-values, N8 p_II_holm).

Output: output/replicate/steps/theory_readings/theory_readings.json (or --out-dir;
--quick, the same computation, writes to output/replicate/steps/theory_readings_quick/).
The reference result is reference/theory/theory_readings/theory_readings.json.

    python mlb/theory_readings.py [--out-dir D]
    python mlb/theory_readings.py --quick
"""
import argparse
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mlb.ppp_application import holm, median_inf  # noqa: E402

REF = os.path.join(ROOT, "reference")
PROP = os.path.join(REF, "calibration", "propflat_exact", "propflat_exact.csv")
PROP_CFG = os.path.join(REF, "calibration", "propflat_exact", "propflat_exact_configs.csv")
HL = os.path.join(REF, "application", "main", "hl_cells.csv")
BB = os.path.join(REF, "application", "main", "ppp_berger_boos_summary.csv")
SERIES = os.path.join(REF, "application", "main", "series_summary.json")
PT = os.path.join(REF, "application", "ppp_pt", "ppp_pt_sets.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "theory_readings")
QUICK_OUT = os.path.join(ROOT, "output", "replicate", "steps", "theory_readings_quick")
NAME = "theory_readings.json"
CURRENCIES = ("AUD", "CAD", "CHF", "DKK", "GBP", "JPY", "NOK", "NZD", "SEK")


def rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def propflat():
    summ = {(r["part"], r["m"], r["T"], r["quantity"]): float(r["value"]) for r in rows(PROP)}
    cfg = rows(PROP_CFG)
    gap, rate = [], []
    for T in sorted({int(r["T"]) for r in cfg if r["part"] == "power_m7"}):
        p0 = [float(r["value"]) for r in cfg if r["part"] == "power_m7" and r["m"] == "0" and int(r["T"]) == T]
        p2 = [float(r["value"]) for r in cfg if r["part"] == "power_m7" and r["m"] == "2" and int(r["T"]) == T]
        assert len(p0) == 1 and len(p2) == 15
        gmax, gmin = p0[0] - min(p2), p0[0] - max(p2)
        assert gmax == summ[("i", "2", str(T), "gap_max")] and gmin == summ[("i", "2", str(T), "gap_min")]
        gap.append(dict(T=T, power_m0=p0[0], power_m2_min=min(p2), power_m2_max=max(p2),
                        gap_max=gmax, gap_min=gmin, T_gap_max=T * gmax, T_gap_min=T * gmin))
    for m in ("1", "2"):
        for T in (50, 100, 200, 400):
            rate.append(dict(m=int(m), T=T, T_abs_cbar_half_plus_7_over_m1=summ[("iii", m, str(T), "scaled_from_m7")],
                             max_cbar_half=summ[("iii", m, str(T), "max_cbar_half")]))
    return dict(
        part_i_gap=gap, part_iii_rate=rate,
        note="gap = power at cbar = c = -7 of the constant-only design minus that of two breaks; "
             "gap_max/gap_min = largest/smallest over the 15 two-break lattices (rows part=i of "
             "propflat_exact.csv, recomputed from the power_m7 rows of propflat_exact_configs.csv). "
             "part iii: rows scaled_from_m7 = T max_lambda |cbar_half + 7| / (m + 1).")


def half_lives():
    hl = rows(HL)
    with open(SERIES, encoding="utf-8") as fh:
        admitted = json.load(fh)["admitted"]

    def pick(scheme, cur, spec):
        sel = [r for r in hl if r["scheme"] == scheme and r["model"] == "CM" and r["currency"] == cur
               and spec in r["specs"].split("|")]
        assert len(sel) <= 1, (scheme, cur, spec)
        return sel[0] if sel else None

    table, medians = [], []
    for scheme in ("rec", "wild"):
        col_e, col_own = {}, {}
        for cur in CURRENCIES:
            e, own = pick(scheme, cur, "CM@E"), pick(scheme, cur, "CM_own@E")
            row = dict(scheme=scheme, currency=cur, admitted=cur in admitted,
                       p_break_model=int(e["p"]), hl_mu_at_break_model_order=float(e["hl_mu"]),
                       irf_hl_mu_at_break_model_order=float(e["irf_hl_mu"]))
            if own is not None:
                row.update(p_own=int(own["p"]), hl_mu_at_own_order=float(own["hl_mu"]),
                           irf_hl_mu_at_own_order=float(own["irf_hl_mu"]))
                col_own[cur] = float(own["hl_mu"])
            else:
                row.update(p_own=None, hl_mu_at_own_order=None, irf_hl_mu_at_own_order=None)
            col_e[cur] = float(e["hl_mu"])
            table.append(row)
        med = dict(scheme=scheme, n=len(admitted),
                   median_hl_mu_at_break_model_order=median_inf([col_e[c] for c in admitted]))
        if all(c in col_own for c in admitted):
            med["median_hl_mu_at_own_order"] = median_inf([col_own[c] for c in admitted])
        else:
            med["median_hl_mu_at_own_order"] = None
        medians.append(med)
    return dict(table=table, medians_admitted_eight=medians, admitted=admitted,
                median_rule="mlb/ppp_application.median_inf: sort (inf largest); n = 8 even: mean of "
                            "the 4th and 5th values, inf if either is inf",
                note="CM_own@E exists only in the recursive scheme (mlb/ppp_half_lives.py: "
                     "'E, recursive only: CM_own'); hl_mu is HL(alpha_GB), the grid-bootstrap "
                     "point; irf_hl_mu the impulse-response half-life at alpha_GB.")


def berger_boos():
    out = []
    for r in rows(BB):
        out.append({k: (r[k] if r[k] != "" else None) for k in r})
    return dict(rows=out, note="one row per currency, design E (cfg = the currency's E "
                               "configuration); mlb/ppp_application.py: p_hat = 0 not "
                               "applicable (empty); p_hat = 1, 9 points on phi_hat +- z_.995 se "
                               "(n_points), root bound max(0.995, max|root|); p_max = max_k "
                               "p(phi_k) (simulated, se p_max_se), p_BB = p_max + 0.01 (the "
                               "Berger-Boos p-value); the argmax point (argmax_k) re-simulated "
                               "on an independent stream: p_check (se p_check_se), p_BB_check = "
                               "p_check + 0.01; center_vs_II_z = (p at the center - p of column "
                               "II) / sqrt of the sum of their squared se (a consistency check).")


def holm_pt():
    with open(SERIES, encoding="utf-8") as fh:
        admitted = json.load(fh)["admitted"]
    e = {r["currency"]: r for r in rows(PT) if r["set"] == "E"}
    ok = [c for c in admitted if e[c]["status"] == "ok"]
    pv = {c: float(e[c]["p_pt_II"]) for c in ok}
    adj = holm(pv)
    return dict(design="E", universe="N8", n=len(ok), p_pt_II=pv,
                p_pt_II_holm={c: adj[c] for c in ok},
                note="column II P_T p-values of the admitted eight under design E "
                     "(ppp_pt_sets.csv, set E, p_pt_II) adjusted by Holm's step-down "
                     "procedure (mlb/ppp_application.holm), as readings.csv adjusts the "
                     "MZ_t p-values (N8, p_II_holm); no simulation.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/theory_readings (_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="the whole reading (under a second) into the quick folder")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    res = dict(
        propflat=propflat(), half_lives=half_lives(), berger_boos=berger_boos(), holm_pt=holm_pt(),
        inputs={os.path.relpath(p, ROOT).replace(os.sep, "/"): hashlib.sha256(open(p, "rb").read()).hexdigest()
                for p in (PROP, PROP_CFG, HL, BB, SERIES, PT)})
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(f"[theory_readings] wrote {os.path.join(a.out_dir, NAME)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
