#!/usr/bin/env python3
"""P_T in the crisis design S-JST, beside MZ_t, by mlb/ppp_pt.py's rule applied to the design that
ppp_pt.py does not cover (Section 6.4 of the article, Section S4.4 of the supplement).

THE DRAWS. No new seed: the S-JST null items of the seed list (mlb/app_seeds.REGISTRY: null|<cur>|<cfg>
and null3|<cur>|<cfg> of the SJ cells that are not E's), R = 200,000, by ppp_pt.chunk2 (the
null items' recipe, keeping MZ_t and P_T of the same kernel call; checkpoints per chunk). The
cells shared with E (CAD, NZD) take their P_T from reference/application/ppp_pt/ppp_pt_cells.csv.

MZ_t, REPRODUCED. ppp_application.null_row on these draws against
reference/application/crisis_design/sj_null.csv, every field as the application writes it; a
difference stops the run before any P_T row is written. The check needs the full R: with --quick
it is recorded as not applicable (every item's first draws are still compared with
ppp_application.simulate).

P_T. ppp_pt.pt_cell: P_T at -7 against 3.26 (I), the sieve 5% cv and p of the null draws (II),
P_T at cbar_half against the null3 draws (III).

OUTPUTS (output/replicate/steps/ppp_pt_sj/): ppp_pt_sj.csv (one row per currency: MZ_t's
columns as sj_null.csv, P_T's), ppp_pt_sj.json (the reproduction check, the run record).
--quick: R // QUICK_SCALE replications of every item (the same seeds), the shared cells from
reference/application/ppp_pt/quick/, written to output/replicate/steps/ppp_pt_sj_quick/.

    python mlb/ppp_pt_sj.py [--jobs 8]
    python mlb/ppp_pt_sj.py --quick [--jobs 8]
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_pp = os.environ.get("PYTHONPATH", "")
if ROOT not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = ROOT + (os.pathsep + _pp if _pp else "")

from mlb import _resume  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_pt as L2  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402
from mlb import ppp_sj as SJ  # noqa: E402

REFM = os.path.join(ROOT, "reference", "application", "main")
REFC = os.path.join(ROOT, "reference", "application", "crisis_design")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt_sj")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt_sj_quick")
QUICK_SCALE = 100
COMPUTE_FUNCTIONS = ("main",)
COMPUTE_PARAMETERS = ()
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sj.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/kernel_numba.py",
    "inputs/ppp_panel.csv", "inputs/sj_dates.csv", "reference/application/main/cbar_half_configs.csv",
    "reference/application/crisis_design/sj_cbar_half_configs.csv",
    "reference/application/crisis_design/sj_null.csv", "mlb/ppp_pt.py",
    "reference/application/ppp_pt/ppp_pt_cells.csv")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/ppp_pt_sj (ppp_pt_sj_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help=f"R // {QUICK_SCALE} replications of every item (the same seeds)")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    scale = QUICK_SCALE if a.quick else 1
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt_sj_work", fp)
    os.makedirs(work, exist_ok=True)
    tmp = os.path.join(work, "cbar")
    os.makedirs(tmp, exist_ok=True)
    for src, name in ((REFM, "cbar_half_configs.csv"), (REFC, "sj_cbar_half_configs.csv")):
        with open(os.path.join(src, name), "rb") as fi, open(os.path.join(tmp, name), "wb") as fo:
            fo.write(fi.read())
    D = SJ.SJData(tmp)
    todo = []
    for c, bp in D.sj_cells_not_in_e():
        if not D.cells[(c, bp)]["fit"]["stationary"]:
            continue
        arms2, names2, arms3 = PA.null_arms(D, c, bp)
        lab = PA.cfg_label(bp)
        todo.append((f"null|{c}|{lab}", bp, arms2, names2, PA.R_NULL // scale))
        todo.append((f"null3|{c}|{lab}", bp, arms3, ["sieve"], PA.R_NULL // scale))
    arr, n_res = L2.run_items(todo, a.jobs, work, fp, "sj")
    ref = {r["currency"]: r for r in PA.read_csv(os.path.join(REFC, "sj_null.csv"))}
    pdir = os.path.join(ROOT, "reference", "application", "ppp_pt", *(("quick",) if a.quick else ()))
    pcells = {(r["currency"], r["cfg"]): r for r in PA.read_csv(os.path.join(pdir, "ppp_pt_cells.csv"))}
    diffs, n_cmp, rows = [], 0, []
    for c in A.CANDIDATES:
        bp = D.sj_bp[c]
        lab = PA.cfg_label(bp)
        base = dict(currency=c, tau="|".join(map(str, D.sj_tau[c])), same_cell_as_E=int(D.shared(c)))
        if D.shared(c):
            rows.append(dict(base, **pcells[(c, lab)]))
            continue
        x = D.cells[(c, bp)]
        if not x["fit"]["stationary"]:
            mrow = PA.null_row(D, c, bp, None)
            prow = dict(pt_status="not simulated (non-stationary phi_hat)")
        else:
            _a2, names2, _a3 = PA.null_arms(D, c, bp)
            nul = {n: arr[f"null|{c}|{lab}"][:, i, 0] for i, n in enumerate(names2)}
            nul["III"] = arr[f"null3|{c}|{lab}"][:, 0, 0]
            mrow = PA.null_row(D, c, bp, nul)
            prow = L2.pt_cell(D, arr, c, bp)
        for k in PA.NULL_COLS:
            if a.quick:
                continue
            n_cmp += 1
            if PA.fmt(mrow.get(k, "")) != ref[c][k]:
                diffs.append(dict(currency=c, field=k, ref=ref[c][k], got=PA.fmt(mrow.get(k, ""))))
        rows.append(dict(base, **{k: PA.fmt(v) for k, v in mrow.items()}, **{k: PA.fmt(v) for k, v in prow.items()}))
    rec = dict(fingerprint=fp, items=len(todo), chunks_read_from_checkpoints=n_res,
               reproduction=dict(fields_compared=n_cmp, differences=len(diffs), list=diffs[:50],
                                 sj_null=PA.sha_lf(os.path.join(REFC, "sj_null.csv"))))
    if a.quick:
        rec.update(reproduction="not applicable (R // QUICK_SCALE: the check needs the full R)",
                   scale=QUICK_SCALE)
    os.makedirs(a.out_dir, exist_ok=True)
    if diffs:
        rec.update(stopped="MZ_t not reproduced: no P_T row written", wall_seconds=time.time() - t0)
        with open(os.path.join(a.out_dir, "ppp_pt_sj.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"[ppp_pt_sj] MZ_t NOT reproduced: {len(diffs)} differences; stopped", flush=True)
        return 2
    cols = ["currency", "tau", "same_cell_as_E"] + PA.NULL_COLS[1:] + L2.PT_COLS
    L2._write(os.path.join(a.out_dir, "ppp_pt_sj.csv"), cols, rows)
    rec["wall_seconds"] = time.time() - t0
    with open(os.path.join(a.out_dir, "ppp_pt_sj.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[ppp_pt_sj] MZ_t compared ({n_cmp} fields, 0 differences); wrote {a.out_dir}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
