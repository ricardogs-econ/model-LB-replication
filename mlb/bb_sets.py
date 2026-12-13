#!/usr/bin/env python3
"""The Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity
designs S1 (entries and switches) and S2 (realignments of at least 10%), quoted in Section S4.4
of the supplement.

The application computes Berger-Boos on the designs of E only (ppp_application.stage_bb). Three
rows of S1/S2 reject in column II with p_hat = 1:
    S2 AUD, design (2, 4, 10, 13): MZ_t and P_T reject;
    S1 NZD, design (6, 9, 12): P_T rejects (MZ_t does not);
    S1 AUD, design (2, 4, 11, 13): MZ_t and P_T reject (p_hat = 1 since the sieve of step 2
    is fitted to the series detrended under the null; the last of the three).
For each, this module runs stage_bb's procedure with the application's own functions and
nothing changed in them: the points ppp_application.bb_points(phi_hat, V_hat) (p_hat = 1:
9 equally spaced points on phi_hat +- z_.995 se, a point beyond the root bound moved back, one
equal to the center not simulated again), R_BB = 50,000 draws per point by the recipe of the
null items (eps = default_rng(seed0 + r).standard_normal(T + BURN), u_0 = 0, the AR nuisance
at the point, c = 0, cbar = -7; mlb/ppp_pt.chunk2 keeps MZ_t and P_T of the same
draws), p = ppp_application.pvalue (mean(null <= stat), no +1), p_BB = max over the points +
0.01. The maximizing point of each statistic is simulated again on its own check item (MZ_t's
on chk_mzt, P_T's on chk_pt), as stage_bb does for MZ_t. As in stage_bb, the center's p of
MZ_t must lie within 4 combined se of the cell's p (II) (here also P_T's).

SEEDS. Positions 2749-2781 of the seed list (mlb/app_seeds.REGISTRY, items bbset|...),
seed0 = app_seeds.BASE + app_seeds.STRIDE * position: per design, the
points k = 0..8 at FIRST + 11 j + k, chk_mzt at + 9, chk_pt at + 10 (j = 0 for S2 AUD, 1 for
S1 NZD, 2 for S1 AUD); 33 positions, 2749-2781. A point equal to the center keeps its position, not drawn.

OUTPUTS (output/replicate/steps/bb_sets/): bb_sets.csv (per design, statistic and point),
bb_sets_summary.csv (per design and statistic), bb_sets.json (the run record). Resumable
(mlb/_resume.py checkpoints per chunk under --work); at most 8 processes. --quick is a head
run: the same seeds, QUICK_R draws per point, written to output/replicate/steps/bb_sets_quick/.

    python mlb/bb_sets.py [--jobs 8]
    python mlb/bb_sets.py --quick [--jobs 8]
"""
import argparse
import csv
import io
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

import numpy as np  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_pt as L2  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402

REF = os.path.join(ROOT, "reference", "application", "main")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "bb_sets")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "bb_sets_quick")
QUICK_R = 500
SETS_FILE = os.path.join(ROOT, "reference", "application", "ppp_pt", "ppp_pt_sets.csv")
FIRST_POSITION = 2749
SLOTS = 11                        # 9 points, chk_mzt, chk_pt
DESIGNS = (("S2", "AUD", (2, 4, 10, 13)), ("S1", "NZD", (6, 9, 12)), ("S1", "AUD", (2, 4, 11, 13)))
CHUNK = 25_000
STATS = ("mzt", "pt")
COMPUTE_FUNCTIONS = ("positions", "_unit", "points", "summary", "main")
COMPUTE_PARAMETERS = ("FIRST_POSITION", "SLOTS", "DESIGNS", "CHUNK")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py",
    "mlb/kernel_numba.py", "mlb/regime_events.py", "inputs/ppp_panel.csv",
    "inputs/ppp_sweep/sweep_gates.csv", "inputs/regime_events.csv",
    "reference/application/main/cbar_half_configs.csv",
    "reference/application/main/ppp_sets.csv", "mlb/ppp_pt.py")]


def positions():
    """{item: position}: the 33 positions of the module, in order."""
    out = {}
    for j, (s, c, bp) in enumerate(DESIGNS):
        base = FIRST_POSITION + SLOTS * j
        lab = f"{s}|{c}|{PA.cfg_label(bp)}"
        for k in range(9):
            out[f"bbset|{lab}|k{k}"] = base + k
        out[f"bbset|{lab}|chk_mzt"] = base + 9
        out[f"bbset|{lab}|chk_pt"] = base + 10
    return out


def seed0(item):
    return A.BASE + A.STRIDE * positions()[item]


def _unit(job):
    item, bp, phi, r0, r1, work, fp = job
    name = f"{item.replace('|', '__')}__r{r0}-{r1}"
    path = os.path.join(work, name + ".npz")
    spec = repr((tuple(bp), tuple(phi)))
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["fp"]) == fp and str(z["spec"]) == spec:
                return item, r0, z["x"], True
    PA.kernels()
    x = L2.chunk2(bp, (("u0zero", 0.0, tuple(phi), PA.CBAR),), seed0(item), r0, r1)[:, 0, :]
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return item, r0, x, False


def run(jobs_list, jobs):
    got = []
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            got = list(pool.imap_unordered(_unit, jobs_list, chunksize=1))
    else:
        got = [_unit(j) for j in jobs_list]
    parts = {}
    for it, r0, x, _res in got:
        parts.setdefault(it, []).append((r0, x))
    arr = {it: np.concatenate([x for _r0, x in sorted(v, key=lambda t: t[0])]) for it, v in parts.items()}
    return arr, sum(1 for g in got if g[3])


def points(x):
    """bb_points of a cell: [(k, raw, shrink, point, simulated?)]."""
    return [(k, raw, s, pt, not (k > 0 and s == 0.0))
            for k, raw, s, pt in PA.bb_points(x["fit"]["phi"], x["fit"]["V"])]


def summary(rows, stat, obs, cell_p, cell_se):
    """stage_bb's summary of one statistic from its point rows (the check added later)."""
    sim = [r for r in rows if r["statistic"] == stat and r["simulated"]]
    best = max(sim, key=lambda r: r["p"])     # the first maximum in k order on a tie
    best = [r for r in sim if r["p"] == best["p"]][0]
    center = [r for r in sim if r["k"] == 0][0]
    z = (center["p"] - cell_p) / np.sqrt(center["p_se"] ** 2 + cell_se ** 2)
    if abs(z) > 4.0:
        raise SystemExit(f"Berger-Boos {stat}: the center is {z} se from p (II)")
    return dict(stat_obs=obs, n_points=len(sim), n_equal_center=sum(1 for r in rows
                if r["statistic"] == stat and not r["simulated"]),
                argmax_k=best["k"], argmax_phi=best["phi"], p_max=best["p"], p_max_se=best["p_se"],
                p_BB=best["p"] + 0.01, center_p=center["p"], cell_p_II=cell_p,
                center_vs_II_z=float(z))


def _write(path, cols, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/bb_sets (bb_sets_quick with --quick)")
    ap.add_argument("--quick", action="store_true", help=f"head run: the same seeds, {QUICK_R} draws per point")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    RB = QUICK_R if a.quick else PA.R_BB
    t0 = time.time()
    pos = positions()
    assert sorted(pos.values()) == list(range(FIRST_POSITION, FIRST_POSITION + SLOTS * len(DESIGNS)))
    assert all(A.seed0(it) == seed0(it) and A.item_R(it) == PA.R_BB for it in pos), "positions not in the registry"
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "bb_sets_work", fp)
    os.makedirs(work, exist_ok=True)
    D = PA.Data(REF)
    sets = {(r["set"], r["currency"]): r for r in PA.read_csv(SETS_FILE)}
    rows, summ, n_res = [], [], 0
    for s, c, bp in DESIGNS:
        assert D.conf[(s, c)] == bp, (s, c, D.conf[(s, c)])
        x = D.cells[(c, bp)]
        assert x["p"] == 1 and x["fit"]["stationary"], (s, c)
        lab = f"{s}|{c}|{PA.cfg_label(bp)}"
        mz7, pt7 = L2.observed2(D.q[c], bp, PA.CBAR)
        assert PA.same(mz7, x["mzt_m7"])
        obs = {"mzt": mz7, "pt": pt7}
        pts = points(x)
        jl = [(f"bbset|{lab}|k{k}", bp, pt, r0, min(r0 + CHUNK, RB), work, fp)
              for k, _raw, _s, pt, simd in pts if simd for r0 in range(0, RB, CHUNK)]
        arr, nr = run(jl, a.jobs)
        n_res += nr
        prow = []
        for k, raw, sh, pt, simd in pts:
            for j, st in enumerate(STATS):
                r = dict(set=s, currency=c, cfg=PA.cfg_label(bp), statistic=st, k=k, position=pos[f"bbset|{lab}|k{k}"],
                         phi="= center" if not simd else "|".join(repr(float(v)) for v in pt),
                         phi_raw="|".join(repr(float(v)) for v in raw), shrink=sh,
                         max_root=PA.S.companion_max_root(pt), simulated=simd)
                if simd:
                    p, se, n = PA.pvalue(arr[f"bbset|{lab}|k{k}"][:, j], obs[st])
                    r.update(p=p, p_se=se, n_valid=n)
                prow.append(r)
        rows += prow
        sr = sets[(s, c)]
        cell = {"mzt": (float(sr["p_II"]), float(sr["p_II_se"])), "pt": (float(sr["p_pt_II"]), float(sr["p_pt_II_se"]))}
        for j, st in enumerate(STATS):
            d = dict(set=s, currency=c, cfg=PA.cfg_label(bp), p_hat=x["p"], statistic=st,
                     reject_II=int(sr["reject_II"] if st == "mzt" else sr["reject_pt_II"]),
                     **summary(prow, st, obs[st], *cell[st]))
            it = f"bbset|{lab}|chk_{st}"
            phi = tuple(float(v) for v in d["argmax_phi"].split("|"))
            chk, nr = run([(it, bp, phi, r0, min(r0 + CHUNK, RB), work, fp)
                           for r0 in range(0, RB, CHUNK)], a.jobs)
            n_res += nr
            pc, sec, _ = PA.pvalue(chk[it][:, j], obs[st])
            d.update(check_position=pos[it], p_check=pc, p_check_se=sec, p_BB_check=pc + 0.01)
            summ.append(d)
    os.makedirs(a.out_dir, exist_ok=True)
    _write(os.path.join(a.out_dir, "bb_sets.csv"),
           ["set", "currency", "cfg", "statistic", "k", "position", "phi", "phi_raw", "shrink", "max_root",
            "simulated", "p", "p_se", "n_valid"], rows)
    _write(os.path.join(a.out_dir, "bb_sets_summary.csv"),
           ["set", "currency", "cfg", "p_hat", "statistic", "reject_II", "stat_obs", "n_points", "n_equal_center",
            "argmax_k", "argmax_phi", "p_max", "p_max_se", "p_BB", "center_p", "cell_p_II", "center_vs_II_z",
            "check_position", "p_check", "p_check_se", "p_BB_check"], summ)
    rec = dict(fingerprint=fp, positions=f"{FIRST_POSITION}-{FIRST_POSITION + SLOTS * len(DESIGNS) - 1}",
               R_per_point=RB, designs=[f"{s} {c} {PA.cfg_label(bp)}" for s, c, bp in DESIGNS],
               chunks_read_from_checkpoints=n_res, jobs=a.jobs, wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "bb_sets.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[bb_sets] wrote {a.out_dir}; {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
