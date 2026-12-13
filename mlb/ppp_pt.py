#!/usr/bin/env python3
"""P_T in the PPP application, beside MZ_t, through the functions the
application calls (mlb/ppp_application.py, mlb/ppp_sieve.py, mlb/app_seeds.py,
mlb/kernel_numba.mstats_nb). Its numbers are the P_T columns
of Table 4 (Section 6.2 of the article); Sections 1, 6.1, 6.3 and 6.4 of the article and
Sections S4.2, S4.4 (with the note to Table S3) and S4.8 of the supplement quote them.

THE RULE (Section 6.2 of the article): P_T is reported beside MZ_t for
the same currencies, designs and break dates, with s2_AR (the MAIC, k <= 12) and the same
sieve simulation; at cbar = -7 (as MZ_t) and at
the tangency point of each design (as column III does for MZ_t); the article detrends P_T
at -7, the second arm is an alternative; no verdict of either arm replaces the verdict of
MZ_t; where they disagree both verdicts are printed and neither is
selected.

THE DATA SIDE. ppp_application.Data on reference/application/main (its cbar_half_configs.csv,
the panel, the events): the cells, the sieve fits, the observed MZ_t. P_T of a series is
output 3 of the same mstats_nb call whose output 2 is the application's MZ_t
(ppp_application.observed calls mstats_nb(q, Z, cbar, maic, 12) and keeps output 2).

THE DRAWS. The application's own items and seeds (mlb/app_seeds.seed0): null|<cur>|<cfg>
(column II's sieve arm at -7 and, for E, the i.i.d. arm), null3|<cur>|<cfg> (column III:
the sieve at cbar_half), bb|<cur>|k<k> and bbchk|<cur> (Berger-Boos), R as the application
(200,000; 50,000). Replication r of an item: the recipe of ppp_application._chunk (eps =
default_rng(seed0 + r).standard_normal(T + BURN), y = gen(T, BURN, c, phi, eps) with gen the
generator built by mlb/ppp_ar_null.make_gen_arp, mstats_nb(y, Z, cbar, maic, 12)), keeping
outputs 2 (MZ_t) and 3 (P_T); NaN where ok = 0.
For every item the first HEAD_CHECK replications of MZ_t are compared bit for bit with
ppp_application.simulate (the application's own simulator).

MZ_t, REPRODUCED. The application's rows rebuilt with its functions from these draws:
ppp_application.null_row (columns I, II, III, the size of (I), the i.i.d. cv) against
reference/application/main/ppp_null.csv, and the Berger-Boos summary (stage_bb's
computation: bb_points, pvalue, p_BB = max + 0.01, the check item, the center's z)
against ppp_berger_boos_summary.csv, and the MZ_t columns of the set rows against
ppp_sets.csv; every field compared as the string the application writes
(ppp_application.fmt). A difference stops the run before any P_T row is written. The
comparison needs the full R: a run with R // scale (--scale, --quick) records it as
not applicable.

P_T. Arm -7: the statistic on the data at -7; I: P_T < 3.26 (ERS 1996, Table I, T = infinity,
5%); II: the sieve 5% critical value (ppp_application.cv5) and p-value
(ppp_application.pvalue: mean(null <= stat), no +1) of the null|<cur>|<cfg> sieve draws,
block se of the cv (ppp_application.block_se, cv_blocks), verdict stat < cv; Berger-Boos on
the application's points (P_T on the bb items; p_BB = max over the points + 0.01; P_T on the
bbchk item, which the application simulates at MZ_t's argmax point, and whether P_T's argmax
point is the same). Arm at the tangency point: the statistic at cbar_half; its sieve cv,
p-value and verdict from the null3 draws (column III's seeds). Nothing else is computed on
the data.

OUTPUTS (--out-dir, default output/replicate/steps/ppp_pt): ppp_pt_cells.csv (one row per
cell: MZ_t's columns as the application, P_T's two arms), ppp_pt_sets.csv (one row per (set,
currency), P_T beside MZ_t), ppp_pt_berger_boos.csv (per point, both statistics) and
ppp_pt_berger_boos_summary.csv, ppp_pt_disagreements.csv (every set row whose verdicts
differ: I, II and III of MZ_t against P_T at -7 (I, II) and at cbar_half (III)), ppp_pt.json
(the reproduction check, the run record). reference/application/ppp_pt/ ships four of them:
ppp_pt_cells.csv, ppp_pt_sets.csv, ppp_pt_berger_boos_summary.csv and ppp_pt.json.

QUICK (--quick): the same items and seeds with R // QUICK_SCALE (= 100) replications each
(the first replications of every item), through the whole pipeline, into
output/replicate/steps/ppp_pt_quick; the statistics on the data are computed whole. Its
outputs are compared with reference/application/ppp_pt/quick/. --scale k does the same with
R // k (an --out-dir other than the default).

RESUMABLE (mlb/_resume.py): one checkpoint per (item, chunk of CHUNK replications) under
--work (default output/replicate/steps/ppp_pt_work/<fingerprint>); at most 8 processes.

    python mlb/ppp_pt.py [--jobs 8]
    python mlb/ppp_pt.py --quick [--jobs 8]
    python mlb/ppp_pt.py --measure-cost      (seconds per replication on simulated series, for
                                              planning a run; no data, no output file)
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
from mlb import ppp_application as PA  # noqa: E402

REF = os.path.join(ROOT, "reference", "application", "main")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt_quick")
QUICK_SCALE = 100
CV_PT_ASY = 3.26
CHUNK = 25_000
COMPUTE_FUNCTIONS = ("observed2", "chunk2", "_unit", "items", "mzt_rows", "bb_rows", "pt_cell",
                     "set_rows", "main")
COMPUTE_PARAMETERS = ("CV_PT_ASY", "CHUNK")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py",
    "mlb/kernel_numba.py", "mlb/regime_events.py", "inputs/ppp_panel.csv",
    "inputs/ppp_sweep/sweep_gates.csv", "reference/application/main/cbar_half_configs.csv",
    "reference/application/main/ppp_null.csv", "reference/application/main/ppp_berger_boos_summary.csv",
    "reference/application/main/ppp_sets.csv")]


def observed2(q, bp, cbar):
    """(MZ_t, P_T) of a series: outputs 2 and 3 of ppp_application.observed's call."""
    K, _ = PA.kernels()
    Z = K["build_z"](PA.T, np.asarray(bp, dtype=np.int64))
    o = K["mstats"](np.asarray(q, dtype=np.float64), Z, float(cbar), K["method_code"]["maic"], PA.KMAX)
    return (float(o[2]), float(o[3])) if o[5] > 0.5 else (PA.NAN, PA.NAN)


def chunk2(bp, arms, seed0, r0, r1):
    """ppp_application._chunk for arms of kind u0zero, keeping MZ_t and P_T:
    (r1 - r0, arms, 2)."""
    K, gen = PA.kernels()
    Z = K["build_z"](PA.T, np.asarray(bp, dtype=np.int64))
    mc = K["method_code"]["maic"]
    prep = []
    for kind, c, phi, cbar in arms:
        assert kind == "u0zero", kind      # the null and Berger-Boos items (no stationary arm)
        prep.append((float(c), np.asarray(phi, dtype=np.float64), float(cbar)))
    out = np.full((r1 - r0, len(arms), 2), np.nan)
    for i, r in enumerate(range(r0, r1)):
        g = np.random.default_rng(seed0 + r)
        eps = g.standard_normal(PA.T + PA.BURN)
        for j, (c, phi, cbar) in enumerate(prep):
            y = gen(PA.T, PA.BURN, c, phi, eps)
            o = K["mstats"](y, Z, cbar, mc, PA.KMAX)
            if o[5] > 0.5:
                out[i, j, 0], out[i, j, 1] = o[2], o[3]
    return out


def _unit(job):
    item, bp, arms, R, r0, r1, work, fp = job
    name = f"{item.replace('|', '__')}__R{R}__r{r0}-{r1}"
    path = os.path.join(work, name + ".npz")
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["fp"]) == fp and str(z["spec"]) == repr((tuple(bp), arms)):
                return item, r0, z["x"], True
    PA.kernels()
    x = chunk2(bp, arms, A.seed0(item), r0, r1)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=repr((tuple(bp), arms)))
    _resume._sync_write(path, buf.getvalue())       # written, fsync'd, renamed
    return item, r0, x, False


def items(D, scale=1):
    """[(item, bp, arms, names, R)]: the application's null, null3, bb and bbchk items, in
    its order (A.CELLS, then the E currencies' Berger-Boos points). The bbchk point is
    MZ_t's argmax point, known only after the bb items: returned by bb_rows' first pass."""
    out = []
    for c, bp in A.CELLS:
        x = D.cells[(c, bp)]
        if not x["fit"]["stationary"]:
            continue
        arms2, names2, arms3 = PA.null_arms(D, c, bp)
        out.append((f"null|{c}|{PA.cfg_label(bp)}", bp, arms2, names2, PA.R_NULL // scale))
        out.append((f"null3|{c}|{PA.cfg_label(bp)}", bp, arms3, ["sieve"], PA.R_NULL // scale))
    for c in A.CANDIDATES:
        bp = D.conf[("E", c)]
        x = D.cells[(c, bp)]
        if x["p"] == 0 or not x["fit"]["stationary"]:
            continue
        for k, _raw, s, pt in PA.bb_points(x["fit"]["phi"], x["fit"]["V"]):
            if k > 0 and s == 0.0:
                continue
            out.append((f"bb|{c}|k{k}", bp, (("u0zero", 0.0, tuple(pt), PA.CBAR),), ["sieve"], PA.R_BB // scale))
    return out


def run_items(todo, jobs, work, fp, tag):
    """{item: (R, arms, 2)} for the items in todo, chunked and checkpointed."""
    jl = [(it, bp, arms, R, r0, min(r0 + CHUNK, R), work, fp)
          for it, bp, arms, _n, R in todo for r0 in range(0, R, CHUNK)]
    t0 = time.time()
    got = []
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_unit, jl, chunksize=1), 1):
                got.append(g)
                if i % 40 == 0 or i == len(jl):
                    print(f"[ppp_pt {tag}] {i}/{len(jl)} chunks, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_unit(j) for j in jl]
    parts = {}
    for it, r0, x, _res in got:
        parts.setdefault(it, []).append((r0, x))
    arr = {it: np.concatenate([x for _r0, x in sorted(v, key=lambda t: t[0])]) for it, v in parts.items()}
    n_res = sum(1 for g in got if g[3])
    for it, bp, arms, _n, R in todo:      # the application's own simulator, its first draws
        assert arr[it].shape[0] == R
        head = PA.simulate(bp, arms, A.seed0(it), PA.HEAD_CHECK, 1)
        if not PA.same(arr[it][:PA.HEAD_CHECK, :, 0], head):
            raise SystemExit(f"{it}: MZ_t of the first {PA.HEAD_CHECK} draws differs from ppp_application.simulate")
    return arr, n_res


def mzt_rows(D, arr):
    """The application's ppp_null rows, from these draws (MZ_t)."""
    rows = {}
    for c, bp in A.CELLS:
        lab = PA.cfg_label(bp)
        if not D.cells[(c, bp)]["fit"]["stationary"]:
            rows[(c, lab)] = PA.null_row(D, c, bp, None)
            continue
        _a2, names2, _a3 = PA.null_arms(D, c, bp)
        a2, a3 = arr[f"null|{c}|{lab}"], arr[f"null3|{c}|{lab}"]
        nul = {n: a2[:, i, 0] for i, n in enumerate(names2)}
        nul["III"] = a3[:, 0, 0]
        rows[(c, lab)] = PA.null_row(D, c, bp, nul)
    return rows


def bb_rows(D, arr, nulls_mzt, stat):
    """stage_bb's per-point rows and summary for MZ_t (stat 0) or P_T (stat 1), on the bb
    items; the summary's check uses the bbchk item where it is in arr."""
    rows, summ = [], []
    for c in A.CANDIDATES:
        bp = D.conf[("E", c)]
        x = D.cells[(c, bp)]
        # MZ_t: the application's own observed value (no P_T before the reproduction check)
        obs = x["mzt_m7"] if stat == 0 else observed2(D.q[c], bp, PA.CBAR)[1]
        base = dict(currency=c, cfg=PA.cfg_label(bp), p_hat=x["p"], stat_obs=obs)
        if x["p"] == 0:
            summ.append(dict(base, status="not applicable (p_hat = 0)"))
            continue
        if not x["fit"]["stationary"]:
            summ.append(dict(base, status="not simulated (non-stationary phi_hat)"))
            continue
        pts = PA.bb_points(x["fit"]["phi"], x["fit"]["V"])
        best, n_center = None, 0
        for k, raw, s, pt in pts:
            if k > 0 and s == 0.0:
                n_center += 1
                rows.append(dict(base, k=k, phi="= center", phi_raw="|".join(repr(float(v)) for v in raw),
                                 shrink=s, max_root=PA.S.companion_max_root(pt)))
                continue
            null = arr[f"bb|{c}|k{k}"][:, 0, stat]
            p, se, n = PA.pvalue(null, obs)
            rows.append(dict(base, k=k, phi="|".join(repr(float(v)) for v in pt),
                             phi_raw="|".join(repr(float(v)) for v in raw), shrink=s,
                             max_root=PA.S.companion_max_root(pt), p=p, p_se=se, n_valid=n))
            if best is None or p > best[1]:
                best = (k, p, se, pt)
        d = dict(base, status="ok", n_points=len(pts) - n_center, n_equal_center=n_center,
                 root_bound=max(PA.BB_ROOT_BOUND, x["fit"]["max_root"]), argmax_k=best[0], p_max=best[1],
                 p_max_se=best[2], p_BB=best[1] + 0.01, argmax_phi=tuple(best[3]))
        if f"bbchk|{c}" in arr:
            pc, sec, _ = PA.pvalue(arr[f"bbchk|{c}"][:, 0, stat], obs)
            d.update(p_check=pc, p_check_se=sec, p_BB_check=pc + 0.01)
        if stat == 0:
            center = [r for r in rows if r["currency"] == c and r["k"] == 0][0]
            d["center_vs_II_z"] = (center["p"] - nulls_mzt[c]["p_II"]) / np.sqrt(
                center["p_se"] ** 2 + nulls_mzt[c]["p_II_se"] ** 2)
        summ.append(d)
    return rows, summ


def pt_cell(D, arr, c, bp):
    """P_T's two arms on one cell."""
    lab = PA.cfg_label(bp)
    x = D.cells[(c, bp)]
    mz7, pt7 = observed2(D.q[c], bp, PA.CBAR)
    mzh, pth = observed2(D.q[c], bp, x["cbar_half"])
    assert PA.same(mz7, x["mzt_m7"]) and PA.same(mzh, x["mzt_half"]), (c, bp)
    if not (np.isfinite(pt7) and np.isfinite(pth)):
        raise SystemExit(f"{c} {lab}: degenerate P_T on the data")
    row = dict(pt_I=pt7, reject_pt_I=pt7 < CV_PT_ASY, pt_III=pth)
    if not x["fit"]["stationary"]:
        row["pt_status"] = "not simulated (non-stationary phi_hat)"
        return row
    row["pt_status"] = "ok"
    for tag, a, s_ in (("II", arr[f"null|{c}|{lab}"][:, 0, 1], pt7), ("III", arr[f"null3|{c}|{lab}"][:, 0, 1], pth)):
        cv = PA.cv5(a)
        s8, s20, se = PA.block_se(PA.cv_blocks(a))
        p, sep, n = PA.pvalue(a, s_)
        row.update({f"cv_pt_{tag}": cv, f"cv_pt_{tag}_se8": s8, f"cv_pt_{tag}_se20": s20, f"cv_pt_{tag}_se": se,
                    f"p_pt_{tag}": p, f"p_pt_{tag}_se": sep, f"n_valid_pt_{tag}": n,
                    f"n_nan_pt_{tag}": len(a) - n, f"reject_pt_{tag}": s_ < cv})
    return row


PT_COLS = ["pt_status", "pt_I", "reject_pt_I", "cv_pt_II", "cv_pt_II_se8", "cv_pt_II_se20", "cv_pt_II_se",
           "p_pt_II", "p_pt_II_se", "n_valid_pt_II", "n_nan_pt_II", "reject_pt_II", "pt_III", "cv_pt_III",
           "cv_pt_III_se8", "cv_pt_III_se20", "cv_pt_III_se", "p_pt_III", "p_pt_III_se", "n_valid_pt_III",
           "n_nan_pt_III", "reject_pt_III"]
PAIRS = (("reject_I", "reject_pt_I"), ("reject_II", "reject_pt_II"), ("reject_III", "reject_pt_III"))


def set_rows(D, mrows, prow, bbs):
    """One row per (set, currency), as stage_sets orders them: MZ_t's columns (I, II, III),
    P_T's, the Berger-Boos p of both on E."""
    out = []
    for c in A.CANDIDATES:
        for s in A.SETS:
            bp = D.conf[(s, c)]
            base = dict(set=s, currency=c, tau="|".join(map(str, D.taus[(s, c)])), break_pos="|".join(map(str, bp)))
            if not bp:
                out.append(dict(base, status=f"no event under {s}"))
                continue
            lab = PA.cfg_label(bp)
            m = mrows[(c, lab)]
            row = dict(base, status=m["status"], cfg=lab, p_hat=D.cells[(c, bp)]["p"])
            for k in ("mzt_I", "reject_I", "cv_II", "p_II", "p_II_se", "reject_II", "cbar_half", "mzt_III",
                      "cv_III", "p_III", "p_III_se", "reject_III"):
                row[k] = m.get(k, "")
            row.update(prow[(c, lab)])
            if s == "E":
                for tag, summ in (("mzt", bbs[0]), ("pt", bbs[1])):
                    b = next(x for x in summ if x["currency"] == c)
                    row[f"p_BB_{tag}"] = b.get("p_BB", "")
            row["verdicts_differ"] = "|".join(f"{a}/{b}" for a, b in PAIRS
                                              if a in row and b in row and bool(row[a]) != bool(row[b]))
            out.append(row)
    return out


def _write(path, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([PA.fmt(r.get(h, "")) for h in header])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def measure_cost(n=2000):
    """Seconds per replication and arm of chunk2 at T = 52 on simulated series (no data)."""
    PA.kernels()
    out = {}
    for phi in ((), (0.5,), (0.4, 0.3)):
        arms = (("u0zero", 0.0, phi, -7.0),)
        chunk2((13, 20), arms, 12345, 0, 50)
        t0 = time.perf_counter()
        chunk2((13, 20), arms, 12345, 0, n)
        out[f"p{len(phi)}"] = (time.perf_counter() - t0) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/ppp_pt (ppp_pt_quick with --quick)")
    ap.add_argument("--measure-cost", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help=f"R // {QUICK_SCALE} replications of every item (the same seeds), the statistics "
                         "on the data whole")
    ap.add_argument("--synthetic", action="store_true",
                    help="a dry run of the code on ppp_application.synthetic_panel (no data); needs --out-dir")
    ap.add_argument("--scale", type=int, default=1, help="R // scale; needs an --out-dir other than the default")
    a = ap.parse_args(argv)
    if a.quick:
        if a.scale not in (1, QUICK_SCALE):
            ap.error(f"--quick runs R // {QUICK_SCALE}; it takes no other --scale")
        a.scale = QUICK_SCALE
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    def _same_dir(x, y):
        return os.path.normcase(os.path.realpath(x)) == os.path.normcase(os.path.realpath(y))
    if (a.synthetic or a.scale != 1) and _same_dir(a.out_dir, OUT):
        ap.error("a dry run (--synthetic, --scale) needs an --out-dir other than the default")
    a.jobs = min(a.jobs, 8)
    if a.measure_cost:
        print(json.dumps(measure_cost(), indent=1))
        return 0
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "ppp_pt_work", fp)
    os.makedirs(work, exist_ok=True)
    D = PA.Data(REF, a.synthetic)
    todo = items(D, a.scale)
    print(f"[ppp_pt] {len(todo)} items, {sum(R * len(arms) for _i, _b, arms, _n, R in todo)} draws x arms; "
          f"{a.jobs} processes; checkpoints in {work}", flush=True)
    arr, n_res = run_items(todo, a.jobs, work, fp, "items")
    ref_null = {(r["currency"], r["cfg"]): r for r in PA.read_csv(os.path.join(REF, "ppp_null.csv"))}
    nulls_mzt = {r["currency"]: dict(p_II=float(r["p_II"]), p_II_se=float(r["p_II_se"]))
                 for r in ref_null.values() if r["E"] == "1" and r["status"] == "ok"}
    # the bbchk items: MZ_t's argmax point (the application's), then P_T on the same draws
    _r0, s0 = bb_rows(D, arr, nulls_mzt, 0)
    chk = []
    for d in s0:
        if d.get("status") == "ok":
            bp = D.conf[("E", d["currency"])]
            chk.append((f"bbchk|{d['currency']}", bp, (("u0zero", 0.0, d["argmax_phi"], PA.CBAR),), ["sieve"],
                        PA.R_BB // a.scale))
    arr2, n_res2 = run_items(chk, a.jobs, work, fp, "bbchk")
    arr.update(arr2)
    # MZ_t, reproduced: every field as the application writes it
    mrows = mzt_rows(D, arr)
    diffs, n_cmp = [], 0
    for key, ref in ref_null.items():
        for k in PA.NULL_COLS:
            n_cmp += 1
            if PA.fmt(mrows[key].get(k, "")) != ref[k]:
                diffs.append(dict(file="ppp_null.csv", key="|".join(key), field=k, ref=ref[k],
                                  got=PA.fmt(mrows[key].get(k, ""))))
    assert set(ref_null) == set(mrows)
    bb_m_rows, bb_m = bb_rows(D, arr, nulls_mzt, 0)
    bb_cols = ["currency", "cfg", "p_hat", "mzt_obs", "status", "n_points", "n_equal_center", "root_bound",
               "argmax_k", "p_max", "p_max_se", "p_BB", "p_check", "p_check_se", "p_BB_check", "center_vs_II_z"]
    ref_bb = {r["currency"]: r for r in PA.read_csv(os.path.join(REF, "ppp_berger_boos_summary.csv"))}
    for d in bb_m:
        d2 = dict(d, mzt_obs=d["stat_obs"])
        for k in bb_cols:
            n_cmp += 1
            if PA.fmt(d2.get(k, "")) != ref_bb[d["currency"]][k]:
                diffs.append(dict(file="ppp_berger_boos_summary.csv", key=d["currency"], field=k,
                                  ref=ref_bb[d["currency"]][k], got=PA.fmt(d2.get(k, ""))))
    rec = dict(fingerprint=fp, items=len(todo) + len(chk), chunks_read_from_checkpoints=n_res + n_res2,
               reproduction=dict(fields_compared=n_cmp, differences=len(diffs), list=diffs[:50],
                                 files=dict(ppp_null=PA.sha_lf(os.path.join(REF, "ppp_null.csv")),
                                            ppp_berger_boos_summary=PA.sha_lf(
                                                os.path.join(REF, "ppp_berger_boos_summary.csv")))))
    os.makedirs(a.out_dir, exist_ok=True)
    # the MZ_t columns of the set rows against the application's ppp_sets.csv (before any P_T)
    ref_sets = {(r["set"], r["currency"]): r for r in PA.read_csv(os.path.join(REF, "ppp_sets.csv"))}
    n_sets = 0
    for r in set_rows(D, mrows, {k: {} for k in mrows}, (bb_m, bb_m)):
        ref = ref_sets[(r["set"], r["currency"])]
        for k in ("tau", "break_pos", "status", "cfg", "p_hat", "mzt_I", "reject_I", "cv_II", "p_II", "p_II_se",
                  "reject_II", "cbar_half", "mzt_III", "cv_III", "p_III", "p_III_se", "reject_III"):
            n_sets += 1
            if PA.fmt(r.get(k, "")) != ref[k]:
                diffs.append(dict(file="ppp_sets.csv", key=f"{r['set']}|{r['currency']}", field=k, ref=ref[k],
                                  got=PA.fmt(r.get(k, ""))))
    assert n_sets and len(ref_sets) == len(A.SETS) * len(A.CANDIDATES)
    rec["reproduction"].update(fields_compared=n_cmp + n_sets, ppp_sets_fields_compared=n_sets,
                               differences=len(diffs), list=diffs[:50])
    rec["reproduction"]["files"]["ppp_sets"] = PA.sha_lf(os.path.join(REF, "ppp_sets.csv"))
    if a.synthetic:
        rec["reproduction"] = "not applicable (synthetic dry run)"
        diffs = []
    elif a.scale != 1:       # the stored values are those of the full R
        rec["reproduction"] = f"not applicable (R // {a.scale}: the printed values need the full R)"
        rec["scale"] = a.scale
        diffs = []
    if diffs:
        rec.update(stopped="MZ_t not reproduced: no P_T row written", wall_seconds=time.time() - t0)
        with open(os.path.join(a.out_dir, "ppp_pt.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"[ppp_pt] MZ_t NOT reproduced: {len(diffs)} differences; stopped", flush=True)
        return 2
    # P_T
    prow = {(c, PA.cfg_label(bp)): pt_cell(D, arr, c, bp) for c, bp in A.CELLS}
    bb_p_rows, bb_p = bb_rows(D, arr, nulls_mzt, 1)
    for dm, dp in zip(bb_m, bb_p):
        if dp.get("status") == "ok":
            dp["argmax_k_mzt"] = dm["argmax_k"]
            dp["argmax_same_as_mzt"] = int(dp["argmax_k"] == dm["argmax_k"])
    cells = []
    for c, bp in A.CELLS:
        lab = PA.cfg_label(bp)
        cells.append(dict(mrows[(c, lab)], **prow[(c, lab)]))
    _write(os.path.join(a.out_dir, "ppp_pt_cells.csv"), PA.NULL_COLS + PT_COLS, cells)
    srows = set_rows(D, mrows, prow, (bb_m, bb_p))
    scols = ["set", "currency", "tau", "break_pos", "status", "cfg", "p_hat", "mzt_I", "reject_I", "pt_I",
             "reject_pt_I", "cv_II", "p_II", "p_II_se", "reject_II", "cv_pt_II", "cv_pt_II_se", "p_pt_II",
             "p_pt_II_se", "reject_pt_II", "p_BB_mzt", "p_BB_pt", "cbar_half", "mzt_III", "cv_III", "p_III",
             "p_III_se", "reject_III", "pt_III", "cv_pt_III", "cv_pt_III_se", "p_pt_III", "p_pt_III_se",
             "reject_pt_III", "verdicts_differ"]
    _write(os.path.join(a.out_dir, "ppp_pt_sets.csv"), scols, srows)
    _write(os.path.join(a.out_dir, "ppp_pt_disagreements.csv"), scols,
           [r for r in srows if r.get("verdicts_differ")])
    bpc = ["statistic", "currency", "cfg", "p_hat", "stat_obs", "k", "phi", "phi_raw", "shrink", "max_root", "p",
           "p_se", "n_valid"]
    _write(os.path.join(a.out_dir, "ppp_pt_berger_boos.csv"), bpc,
           [dict(r, statistic="mzt") for r in bb_m_rows] + [dict(r, statistic="pt") for r in bb_p_rows])
    bsc = ["statistic", "currency", "cfg", "p_hat", "stat_obs", "status", "n_points", "n_equal_center",
           "root_bound", "argmax_k", "p_max", "p_max_se", "p_BB", "p_check", "p_check_se", "p_BB_check",
           "center_vs_II_z", "argmax_k_mzt", "argmax_same_as_mzt"]
    _write(os.path.join(a.out_dir, "ppp_pt_berger_boos_summary.csv"), bsc,
           [dict(d, statistic="mzt") for d in bb_m] + [dict(d, statistic="pt") for d in bb_p])
    rec.update(n_cells=len(cells), n_set_rows=len(srows), n_disagreements=sum(1 for r in srows if r.get("verdicts_differ")),
               cv_pt_asymptotic=CV_PT_ASY, wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "ppp_pt.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    rep = rec["reproduction"]
    print(f"[ppp_pt] MZ_t {'reproduced (' + json.dumps(rep) + ')' if isinstance(rep, dict) else rep}; "
          f"wrote {a.out_dir}; "
          f"{rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
