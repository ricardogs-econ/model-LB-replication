#!/usr/bin/env python3
"""Two further designs of the PPP application, outside the six designs of the paper (E, the
sensitivity designs S1 to S4, and S-JST; these labels name designs, not sections of the
supplement), computed with the application's own functions (mlb/ppp_application.py,
mlb/ppp_sieve.py, the kernel, and mlb/ppp_pt.py for P_T): design O, the constant only, and design
P, the Australian dollar with 1984 and 1985 as impulses. Section S4.4 of the supplement
("Two further designs") and Section 6.4 of the article quote them.

HOW THE TWO DESIGNS ARE READ: design O (the constant-only design) is printed beside design E and
selects nothing; Holm over the eight admitted currencies. Design P (the Australian dollar with
1984 and 1985 as impulses) is one more Australian row of the sensitivity analysis; the verdict of
design E and its Holm adjustment are unchanged.

THE DESIGNS.
  O  break_pos = () for the nine candidates: Z = (1).
  P  the Australian dollar with a constant, an impulse at 1984, an impulse at 1985 and a level
     shift at 1986. Under GLS (and OLS) detrending it spans the space of level dummies at
     break_pos = (11, 12, 13) (an impulse is the difference of two consecutive level dummies), so
     the design is break_pos = (11, 12, 13) and every function of the application applies. The
     identity is verified first (identity_check): on the data series and on IDENTITY_N simulated
     random walks, the OLS residual and the GLS-detrended series at -7 and at P's tangency point
     (exact least squares) from Z = (1, I_1984, I_1985, DU_1986) against build_z(52, (11, 12, 13));
     every difference at most IDENTITY_TOL, or the run stops before any statistic of O or P is
     computed.
     The same comparison through the kernel (glsd_nb and the five outputs of mstats_nb) is recorded,
     not asserted: glsd_nb adds 1e-10 to the diagonal of its normal equations, so its solution
     depends on the parametrization of the same space at the order of that ridge.

THE DATA SIDE, per cell: the LB residual (ppp_sieve.lb_residual on the design) and the series
detrended under the null (ppp_sieve.null_residual), the sieve order by BIC on the latter (p <= 10,
ppp_sieve.bic_order), the sieve fit (ppp_sieve.sieve_fit), MZ_t and P_T at -7 (output
2 and 3 of mstats_nb with s2_AR and the MAIC, k <= 12: ppp_pt.observed2, whose MZ_t equals
ppp_application.observed), MZ_t at the design's tangency point (ppp_application.observed). These
are ppp_application.cell_fit's calls (without its band, which these two designs do not use);
cell_fit itself asserts m >= 1, so they are called here one by one for both designs. A non-finite
statistic on a series stops the run (stage_data's and ppp_pt.pt_cell's rule).
  Tangency points: O, the constant alone at T = 52, read from
  reference/application/main/series_summary.json (constant_only.cbar_half) and checked against
  ppp_application._cbar_one(()) (envelope_exact.tangency_point, Imhof); P,
  ppp_application._cbar_one((11, 12, 13)).

THE DRAWS. As design E: column II, the sieve null at -7 (R = 200,000; ppp_application.null_arms'
sieve arm); column III, the sieve null at the tangency point (R = 200,000); Berger-Boos where
p_hat >= 1 on ppp_application.bb_points (R = 50,000 per point, p_BB = max + 0.01, the argmax
point re-simulated on a check item at MZ_t's argmax, the center within 4 se of p (II) or the run
stops, as stage_bb). Replication r: ppp_pt.chunk2 (the recipe of ppp_application._chunk, keeping
MZ_t and P_T); the first HEAD_CHECK replications of MZ_t of every item are compared bit for bit
with ppp_application.simulate. Columns I, II, III and the size of (I): ppp_application.null_row.
P_T: at -7 against 3.26 (I) and against its sieve cv and p-value from the column II draws (II),
and Berger-Boos on the same points (ppp_pt.bb_rows' computation). Holm (ppp_application.holm) over
the admitted currencies (ppp_application.N8) with a verdict, for p (II) of MZ_t and of P_T.

THE E CHECK. Before O and P: design E's column II for one currency (E_CHECK) recomputed bit for
bit from its own seeds with this module's path (the items null|<cur>|<cfg> and
null3|<cur>|<cfg>, ppp_application.null_row): every field of its ppp_null.csv row and its P_T
columns of reference/application/ppp_pt/ppp_pt_cells.csv compared as the strings written; a
difference stops the run. With R // scale (--quick, --scale) the stored strings cannot be
reached: the check is then made on the head (e_check_head): the first R // scale replications of
the two items, drawn by this path, equal ppp_application.simulate's bit for bit.

SEEDS. Positions FIRST_POSITION (2528) on of the seed list mlb/app_seeds.REGISTRY (the items
op|..., listed in mlb/app_seeds_extra.csv, which follow the application's 1,793 items, asserted),
by the list's rule seed0 = BASE + STRIDE * position: the identity check's random walks, then for
each cell (O in the candidates' order, then P) null, null3, the Berger-Boos points and the check
item; positions() lists them.

OUTPUTS (--out-dir, default output/replicate/steps/ppp_designs_op): ppp_op_cells.csv (one row per
cell), ppp_op_berger_boos.csv and ppp_op_berger_boos_summary.csv (both statistics),
ppp_op_holm.csv, ppp_op.json (the checks and the run record). The shipped results are
reference/application/ppp_designs_op/: the four files the runner compares; ppp_op_berger_boos.csv
(one row per Berger-Boos point) is written but not shipped.

QUICK (--quick): the same items and seeds with R // QUICK_SCALE (= 100) replications each, the
statistics on the data, the tangency points and the identity check computed whole, the E check
on the head; into output/replicate/steps/ppp_designs_op_quick, compared with
reference/application/ppp_designs_op/quick/. --scale k does the same with R // k (an --out-dir
other than the default). --synthetic runs the same items on ppp_application.synthetic_panel
instead of the data, without the E check (an --out-dir other than the default).

RESUMABLE: one checkpoint per (item, chunk of CHUNK replications) under --work (default
output/replicate/steps/ppp_designs_op_work/<fingerprint>); at most 8 processes.

    python mlb/ppp_designs_op.py [--jobs 8]
    python mlb/ppp_designs_op.py --quick [--jobs 8]
    python mlb/ppp_designs_op.py --plan        (the items, positions and cost; no draws)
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
from mlb import ppp_pt as L2  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402
from mlb import ppp_sieve as S  # noqa: E402

REF = os.path.join(ROOT, "reference", "application", "main")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "ppp_designs_op")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "ppp_designs_op_quick")
PT_CELLS = os.path.join(ROOT, "reference", "application", "ppp_pt", "ppp_pt_cells.csv")
QUICK_SCALE = 100
SUMMARY = os.path.join(REF, "series_summary.json")
FIRST_POSITION = 2528
NEXT_BLOCK_POSITION = 2619      # the first position of the next block of the registry (lsbias|...)
CV_PT_ASY = L2.CV_PT_ASY
CHUNK = 25_000
P_BP = (11, 12, 13)
P_IMPULSE_YEARS = (1984, 1985)
P_SHIFT_YEAR = 1986
E_CHECK = ("CAD", (13,))
IDENTITY_N = 100
IDENTITY_TOL = 1e-10
COMPUTE_FUNCTIONS = ("cells", "fit_cell", "cbar_const", "_z_impulse", "_qd", "_gls_exact", "identity_check", "plan", "positions", "_unit",
                     "run_items", "null_rows", "bb_summary", "pt_cols", "holm_rows", "e_check", "e_check_head", "main")
COMPUTE_PARAMETERS = ("FIRST_POSITION", "NEXT_BLOCK_POSITION", "CV_PT_ASY", "CHUNK", "P_BP", "P_IMPULSE_YEARS", "P_SHIFT_YEAR",
                      "E_CHECK", "IDENTITY_N", "IDENTITY_TOL")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py",
    "mlb/kernel_numba.py", "mlb/regime_events.py", "mlb/envelope_exact.py", "mlb/ppp_pt.py",
    "inputs/ppp_panel.csv", "inputs/ppp_sweep/sweep_gates.csv", "reference/application/main/cbar_half_configs.csv",
    "reference/application/main/ppp_null.csv", "reference/application/main/series_summary.json",
    "reference/application/ppp_pt/ppp_pt_cells.csv")]


class Shim:
    """The two members of ppp_application.Data that null_arms and null_row read."""

    def __init__(self, cells):
        self.cells = cells

    def is_E(self, c, bp):
        return False


def cbar_const():
    with open(SUMMARY, encoding="utf-8") as fh:
        return float(json.load(fh)["constant_only"]["cbar_half"])


def fit_cell(q, bp, cbar_half):
    """ppp_application.cell_fit's calls, without its m >= 1 assertion and without the band."""
    u = S.lb_residual(q, bp)
    ut = S.null_residual(q, bp)
    p, bics = S.bic_order(ut)
    fit = S.sieve_fit(ut, p, PA.START_YEAR)
    mz7, pt7 = L2.observed2(q, bp, PA.CBAR)
    assert PA.same(mz7, PA.observed(q, bp, PA.CBAR))
    mzh = PA.observed(q, bp, cbar_half)
    if not (np.isfinite(mz7) and np.isfinite(pt7) and np.isfinite(mzh)):     # stage_data's and pt_cell's rule
        raise SystemExit(f"break_pos {bp}: a degenerate statistic on the series")
    return dict(bp=tuple(bp), u=u, p=p, bics=bics, fit=fit, mzt_m7=mz7, pt_m7=pt7, mzt_half=mzh,
                cbar_half=cbar_half)


def cells(D, cbar_p):
    """[(design, currency, bp, fit)]: O for the nine candidates, then P for the Australian dollar."""
    out = [("O", c, (), fit_cell(D.q[c], (), cbar_const())) for c in A.CANDIDATES]
    out.append(("P", "AUD", P_BP, fit_cell(D.q["AUD"], P_BP, cbar_p)))
    return out


def _z_impulse():
    """Z = (1, I_1984, I_1985, DU_1986) on t0 = year - 1973 = 0..51."""
    t0 = np.arange(PA.T)
    cols = [np.ones(PA.T)] + [(t0 == y - PA.START_YEAR).astype(float) for y in P_IMPULSE_YEARS]
    cols.append((t0 >= P_SHIFT_YEAR - PA.START_YEAR).astype(float))
    return np.column_stack(cols)


def _qd(x, cbar):
    """The quasi-difference of glsd_nb: the first row kept, then x_t - (1 + cbar/T) x_{t-1}."""
    x = np.asarray(x, dtype=float)
    a = 1.0 + cbar / x.shape[0]
    return np.concatenate([x[:1], x[1:] - a * x[:-1]])


def _gls_exact(y, Z, cbar):
    """The GLS-detrended series y - Z b, b the least-squares solution (numpy lstsq, no ridge) of the
    quasi-differenced regression: glsd_nb's estimator without its 1e-10 ridge."""
    b, *_ = np.linalg.lstsq(_qd(Z, cbar), _qd(y, cbar), rcond=None)
    return y - Z @ b


def identity_check(q_aud, cbar_p):
    """The impulse design Z1 = (1, I_1984, I_1985, DU_1986) against the level dummies P_BP (Z2).

    The identity (asserted to IDENTITY_TOL): the two designs span the same space (rank), and the
    OLS residuals and the GLS-detrended series at -7 and at P's tangency point (exact least
    squares) agree. Recorded, not asserted: the same comparison through the kernel (glsd_nb's
    detrended series and the five outputs of mstats_nb), whose normal equations carry a ridge of
    1e-10 on the diagonal, so that its solution depends on the parametrization of the same space at
    the order of that ridge."""
    K, _ = PA.kernels()
    Z1 = _z_impulse()
    Z2 = K["build_z"](PA.T, np.asarray(P_BP, dtype=np.int64))
    assert np.linalg.matrix_rank(np.column_stack([Z1, Z2])) == 4 == np.linalg.matrix_rank(Z1)
    mc = K["method_code"]["maic"]
    seed0 = A.BASE + A.STRIDE * FIRST_POSITION
    series = [("data", np.asarray(q_aud, dtype=np.float64))]
    series += [(f"rw{r}", np.cumsum(np.random.default_rng(seed0 + r).standard_normal(PA.T)))
               for r in range(IDENTITY_N)]
    keys = ("ols_residual", "gls_detrended_m7", "gls_detrended_half")
    kkeys = ("kernel_glsd_m7", "kernel_glsd_half", "kernel_mstats_m7", "kernel_mstats_half")
    worst = dict.fromkeys(keys + kkeys, 0.0)
    worst_data = dict(worst)
    for name, y in series:
        b1, *_ = np.linalg.lstsq(Z1, y, rcond=None)
        d = dict(ols_residual=float(np.max(np.abs((y - Z1 @ b1) - S.lb_residual(y, P_BP)))))
        for tag, cb in (("m7", PA.CBAR), ("half", cbar_p)):
            d[f"gls_detrended_{tag}"] = float(np.max(np.abs(_gls_exact(y, Z1, cb) - _gls_exact(y, Z2, cb))))
            g1, g2 = KN.glsd_nb(y, Z1, cb), KN.glsd_nb(y, Z2, cb)
            d[f"kernel_glsd_{tag}"] = float(np.max(np.abs(g1[0] - g2[0])))
            o1, o2 = np.array(K["mstats"](y, Z1, cb, mc, PA.KMAX)), np.array(K["mstats"](y, Z2, cb, mc, PA.KMAX))
            assert o1[5] == o2[5] == 1.0, name
            d[f"kernel_mstats_{tag}"] = float(np.max(np.abs(o1 - o2)))
        for k, v in d.items():
            worst[k] = max(worst[k], v)
            if name == "data":
                worst_data[k] = v
    return dict(simulated_series=IDENTITY_N, seed_position=FIRST_POSITION,
                max_difference=max(worst[k] for k in keys), max_by_quantity=worst, data_series=worst_data,
                tolerance=IDENTITY_TOL, asserted=list(keys), recorded_kernel=list(kkeys),
                kernel_note="mstats_nb outputs (MZ_a, MSB, MZ_t, P_T, MPT, ok); glsd_nb adds 1e-10 to the "
                            "diagonal of its normal equations")


def plan(cs, scale=1):
    """[(item, design, currency, bp, arms, R, position)] in the order the positions are taken."""
    out, pos = [], FIRST_POSITION + 1
    for des, c, bp, x in cs:
        if not x["fit"]["stationary"]:
            continue
        sh = Shim({(c, bp): x})
        arms2, _names2, arms3 = PA.null_arms(sh, c, bp)
        out.append((f"op|{des}|{c}|null", des, c, bp, arms2, PA.R_NULL // scale, pos))
        out.append((f"op|{des}|{c}|null3", des, c, bp, arms3, PA.R_NULL // scale, pos + 1))
        pos += 2
        if x["p"] == 0:
            continue
        for k, _raw, s, pt in PA.bb_points(x["fit"]["phi"], x["fit"]["V"]):
            if k > 0 and s == 0.0:
                continue
            out.append((f"op|{des}|{c}|bb|k{k}", des, c, bp, (("u0zero", 0.0, tuple(pt), PA.CBAR),), PA.R_BB // scale, pos))
            pos += 1
        out.append((f"op|{des}|{c}|bbchk", des, c, bp, None, PA.R_BB // scale, pos))   # arms: MZ_t's argmax point
        pos += 1
    return out


def positions():
    """{item: position}, the identity check's included; computed from the data side (< 1 s)."""
    D = PA.Data(REF)
    cbar_p = PA._cbar_one(P_BP)["cbar"]
    got = {"op|P|identity|random_walks": FIRST_POSITION}
    got.update({it: pos for it, *_r, pos in plan(cells(D, cbar_p))})
    return got


def _unit(job):
    item, bp, arms, R, r0, r1, seed0, work, fp = job
    name = f"{item.replace('|', '__')}__R{R}__r{r0}-{r1}"
    path = os.path.join(work, name + ".npz")
    spec = repr((tuple(bp), arms, seed0))
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["fp"]) == fp and str(z["spec"]) == spec:
                return item, r0, z["x"], True
    PA.kernels()
    x = L2.chunk2(bp, arms, seed0, r0, r1)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return item, r0, x, False


def run_items(todo, jobs, work, fp, tag):
    """todo: [(item, bp, arms, R, seed0)] -> ({item: (R, arms, 2)}, chunks read back)."""
    jl = [(it, bp, arms, R, r0, min(r0 + CHUNK, R), s0, work, fp)
          for it, bp, arms, R, s0 in todo for r0 in range(0, R, CHUNK)]
    t0 = time.time()
    if jobs > 1 and len(jl) > 1:
        from multiprocessing import Pool
        got = []
        with Pool(min(jobs, len(jl))) as pool:
            for i, g in enumerate(pool.imap_unordered(_unit, jl, chunksize=1), 1):
                got.append(g)
                if i % 40 == 0 or i == len(jl):
                    print(f"[ppp_designs_op {tag}] {i}/{len(jl)} chunks, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_unit(j) for j in jl]
    parts = {}
    for it, r0, x, _res in got:
        parts.setdefault(it, []).append((r0, x))
    arr = {it: np.concatenate([x for _r0, x in sorted(v, key=lambda t: t[0])]) for it, v in parts.items()}
    for it, bp, arms, R, s0 in todo:      # the application's own simulator, its first draws
        assert arr[it].shape[0] == R
        if not PA.same(arr[it][:PA.HEAD_CHECK, :, 0], PA.simulate(bp, arms, s0, PA.HEAD_CHECK, 1)):
            raise SystemExit(f"{it}: MZ_t of the first {PA.HEAD_CHECK} draws differs from ppp_application.simulate")
    return arr, sum(1 for g in got if g[3])


def null_rows(sh, c, bp, a2, a3, names2):
    nul = {n: a2[:, i, 0] for i, n in enumerate(names2)}
    nul["III"] = a3[:, 0, 0]
    return PA.null_row(sh, c, bp, nul)


def pt_cols(x, a2):
    """P_T at -7: (I) against CV_PT_ASY, (II) against the sieve draws of column II."""
    pt7 = x["pt_m7"]
    row = dict(pt_I=pt7, reject_pt_I=pt7 < CV_PT_ASY)
    a = a2[:, 0, 1]
    cv = PA.cv5(a)
    s8, s20, se = PA.block_se(PA.cv_blocks(a))
    p, sep, n = PA.pvalue(a, pt7)
    row.update(cv_pt_II=cv, cv_pt_II_se8=s8, cv_pt_II_se20=s20, cv_pt_II_se=se, p_pt_II=p, p_pt_II_se=sep,
               n_valid_pt_II=n, n_nan_pt_II=len(a) - n, reject_pt_II=pt7 < cv)
    return row


def bb_summary(des, c, bp, x, arr, stat, p_ii=None, p_ii_se=None):
    """ppp_pt.bb_rows' computation for one cell and one statistic (0 MZ_t, 1 P_T)."""
    obs = x["mzt_m7"] if stat == 0 else x["pt_m7"]
    base = dict(design=des, currency=c, break_pos="|".join(map(str, bp)), p_hat=x["p"], stat_obs=obs)
    rows = []
    pts = PA.bb_points(x["fit"]["phi"], x["fit"]["V"])
    best, n_center = None, 0
    for k, raw, s, pt in pts:
        if k > 0 and s == 0.0:
            n_center += 1
            rows.append(dict(base, k=k, phi="= center", phi_raw="|".join(repr(float(v)) for v in raw), shrink=s,
                             max_root=S.companion_max_root(pt)))
            continue
        p, se, n = PA.pvalue(arr[f"op|{des}|{c}|bb|k{k}"][:, 0, stat], obs)
        rows.append(dict(base, k=k, phi="|".join(repr(float(v)) for v in pt),
                         phi_raw="|".join(repr(float(v)) for v in raw), shrink=s,
                         max_root=S.companion_max_root(pt), p=p, p_se=se, n_valid=n))
        if best is None or p > best[1]:
            best = (k, p, se, pt)
    d = dict(base, status="ok", n_points=len(pts) - n_center, n_equal_center=n_center,
             root_bound=max(PA.BB_ROOT_BOUND, x["fit"]["max_root"]), argmax_k=best[0], p_max=best[1],
             p_max_se=best[2], p_BB=best[1] + 0.01, argmax_phi=tuple(best[3]))
    ck = f"op|{des}|{c}|bbchk"
    if ck in arr:
        pc, sec, _ = PA.pvalue(arr[ck][:, 0, stat], obs)
        d.update(p_check=pc, p_check_se=sec, p_BB_check=pc + 0.01)
    if stat == 0:
        center = [r for r in rows if r["k"] == 0][0]
        d["center_vs_II_z"] = (center["p"] - p_ii) / np.sqrt(center["p_se"] ** 2 + p_ii_se ** 2)
    return rows, d


def holm_rows(crow):
    """Holm (ppp_application.holm) over the admitted currencies (N8) of design O with a verdict."""
    ok = [c for c in PA.N8 if crow[("O", c)]["status"] == "ok"]
    out = []
    for stat, key in (("mzt", "p_II"), ("pt", "p_pt_II")):
        pv = {c: float(crow[("O", c)][key]) for c in ok}
        hb = PA.holm(pv)
        for c in ok:
            out.append(dict(design="O", statistic=stat, currency=c, N=len(ok), p_II=pv[c], p_II_holm=hb[c],
                            reject_holm_5=int(hb[c] < 0.05)))
    return out, ok


def e_check(D, jobs, work, fp):
    """Design E's column II (and I, III) for E_CHECK, from its own seeds, against ppp_null.csv
    and the P_T columns of ppp_pt_cells.csv; every field as the string written."""
    c, bp = E_CHECK
    lab = PA.cfg_label(bp)
    assert D.conf[("E", c)] == bp
    arms2, names2, arms3 = PA.null_arms(D, c, bp)
    it2, it3 = f"null|{c}|{lab}", f"null3|{c}|{lab}"
    arr, _n = run_items([(it2, bp, arms2, PA.R_NULL, A.seed0(it2)), (it3, bp, arms3, PA.R_NULL, A.seed0(it3))],
                        jobs, work, fp, "E check")
    row = null_rows(D, c, bp, arr[it2], arr[it3], names2)
    ref = [r for r in PA.read_csv(os.path.join(REF, "ppp_null.csv")) if r["currency"] == c and r["cfg"] == lab][0]
    diffs = [dict(field=k, ref=ref[k], got=PA.fmt(row.get(k, ""))) for k in PA.NULL_COLS
             if PA.fmt(row.get(k, "")) != ref[k]]
    x = dict(D.cells[(c, bp)])
    x["pt_m7"] = L2.observed2(D.q[c], bp, PA.CBAR)[1]
    ptr = pt_cols(x, arr[it2])
    ref2 = [r for r in PA.read_csv(PT_CELLS)
            if r["currency"] == c and r["cfg"] == lab][0]
    diffs += [dict(field=k, ref=ref2[k], got=PA.fmt(ptr[k])) for k in ptr if PA.fmt(ptr[k]) != ref2[k]]
    return dict(currency=c, cfg=lab, items=[it2, it3], seed0=[A.seed0(it2), A.seed0(it3)],
                fields_compared=len(PA.NULL_COLS) + len(ptr), differences=len(diffs), list=diffs,
                cv_II=row["cv_II"], p_II=row["p_II"])


def e_check_head(D, jobs, work, fp, scale):
    """The E check of a run with R // scale (the stored strings need the full R): the first
    R_NULL // scale replications of E_CHECK's two items (null|<cur>|<cfg>,
    null3|<cur>|<cfg>), drawn by this module's path (run_items, ppp_pt.chunk2), against
    ppp_application.simulate's, bit for bit (MZ_t of every arm)."""
    c, bp = E_CHECK
    lab = PA.cfg_label(bp)
    assert D.conf[("E", c)] == bp
    arms2, _names2, arms3 = PA.null_arms(D, c, bp)
    it2, it3 = f"null|{c}|{lab}", f"null3|{c}|{lab}"
    R = PA.R_NULL // scale
    todo = [(it2, bp, arms2, R, A.seed0(it2)), (it3, bp, arms3, R, A.seed0(it3))]
    arr, _n = run_items(todo, jobs, work, fp, "E check (head)")
    diffs = [it for it, b, arms, R_, s0 in todo if not PA.same(arr[it][:, :, 0], PA.simulate(b, arms, s0, R_, 1))]
    return dict(currency=c, cfg=lab, items=[it2, it3], seed0=[A.seed0(it2), A.seed0(it3)],
                mode=f"head: the first {R} replications of each item against ppp_application.simulate",
                fields_compared=sum(R * len(arms) for _it, _b, arms, _R, _s in todo), differences=len(diffs),
                list=diffs)


def _write(path, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([PA.fmt(r.get(h, "")) for h in header])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


CELL_COLS = ["design", "currency", "break_pos", "admitted", "p_hat", "phi", "sum_phi", "max_root", "stationary"] + \
    [k for k in PA.NULL_COLS if k not in ("currency", "cfg", "break_pos", "p_hat", "E", "cv_iid", "cv_iid_se",
                                          "n_nan_iid")] + \
    ["pt_I", "reject_pt_I", "cv_pt_II", "cv_pt_II_se8", "cv_pt_II_se20", "cv_pt_II_se", "p_pt_II", "p_pt_II_se",
     "n_valid_pt_II", "n_nan_pt_II", "reject_pt_II", "p_BB_mzt", "p_BB_pt", "p_II_holm", "p_pt_II_holm"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/ppp_designs_op (ppp_designs_op_quick with --quick)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help=f"R // {QUICK_SCALE} replications of every item (the same seeds), the statistics "
                         "on the data whole, the E check on the head")
    ap.add_argument("--synthetic", action="store_true",
                    help="a dry run on ppp_application.synthetic_panel (no data, no E check); needs --out-dir")
    ap.add_argument("--scale", type=int, default=1, help="R // scale; needs an --out-dir other than the default")
    a = ap.parse_args(argv)
    if a.quick:
        if a.scale not in (1, QUICK_SCALE):
            ap.error(f"--quick runs R // {QUICK_SCALE}; it takes no other --scale")
        a.scale = QUICK_SCALE
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    if (a.synthetic or a.scale != 1) and os.path.normcase(os.path.realpath(a.out_dir)) == os.path.normcase(
            os.path.realpath(OUT)):
        ap.error("a dry run (--synthetic, --scale) needs an --out-dir other than the default")
    a.jobs = min(a.jobs, 8)
    t0 = time.time()
    assert len(A.ITEMS) == 1793, len(A.ITEMS)
    assert A.FIRST_FREE == 2790, A.FIRST_FREE
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    D = PA.Data(REF, a.synthetic)
    pc = PA._cbar_one(P_BP)
    cbar_p = pc["cbar"]
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "ppp_designs_op_work", fp)
    rec = dict(synthetic=a.synthetic, scale=a.scale, fingerprint=fp, registry_items=len(A.ITEMS))
    if not a.plan:
        os.makedirs(work, exist_ok=True)
        print(f"[ppp_designs_op] fingerprint {fp}; {a.jobs} processes; checkpoints in {work}", flush=True)
        # 1. the checks, before any statistic of O or P
        cc = PA._cbar_one(())
        rec["cbar_half_constant"] = dict(series_summary=cbar_const(), recomputed=cc["cbar"], b_T=cc["bT"],
                                         difference=abs(cc["cbar"] - cbar_const()))
        if abs(cc["cbar"] - cbar_const()) > 1e-9:
            raise SystemExit(f"the constant's tangency point: {cc['cbar']} against {cbar_const()}")
        rec["cbar_half_P"] = dict(break_pos=list(P_BP), lam=list(pc["lam"]), cbar_half=cbar_p, b_T=pc["bT"],
                                  bracket=[pc["lo"], pc["hi"]], xtol=PA.CBAR_XTOL)
        idc = identity_check(D.q["AUD"], cbar_p)
        rec["identity_P"] = idc
        if idc["max_difference"] > IDENTITY_TOL:
            raise SystemExit(f"the impulse design and the level dummies differ by {idc['max_difference']}")
        if a.synthetic:
            ec = dict(currency="(synthetic dry run)", fields_compared=0, differences=0)
        elif a.scale != 1:
            ec = e_check_head(D, a.jobs, work, fp, a.scale)
        else:
            ec = e_check(D, a.jobs, work, fp)
        rec["E_check"] = ec
        print(f"[ppp_designs_op] E check {ec['currency']}: {ec['fields_compared']} fields, {ec['differences']} "
              f"differences", flush=True)
        if ec["differences"]:
            os.makedirs(a.out_dir, exist_ok=True)
            with open(os.path.join(a.out_dir, "ppp_op.json"), "w", encoding="utf-8", newline="\n") as fh:
                json.dump(dict(rec, stopped="the E check failed"), fh, indent=1)
            return 2
    # 2. O and P
    cs = cells(D, cbar_p)
    pl = plan(cs, a.scale)
    if not a.synthetic and pl[-1][-1] >= NEXT_BLOCK_POSITION:
        raise SystemExit(f"the positions reach {pl[-1][-1]}; the next block starts at {NEXT_BLOCK_POSITION}")
    if not a.synthetic:      # every position is the registry's item of the same name
        reg = [("op|P|identity|random_walks", FIRST_POSITION)] + [(it, pos) for it, *_r, pos in pl]
        bad = [(it, pos) for it, pos in reg if A.REGISTRY[pos] != it]
        if bad:
            raise SystemExit(f"positions not in mlb/app_seeds.REGISTRY under these names: {bad[:5]}")
    rec.update(positions=[FIRST_POSITION, pl[-1][-1]], first_free_position=pl[-1][-1] + 1)
    if a.plan:
        n = sum(R * (len(arms) if arms else 1) for _i, _d, _c, _b, arms, R, _p in pl) + 3 * PA.R_NULL
        print(json.dumps(dict(fingerprint=fp, positions=[FIRST_POSITION, pl[-1][-1]], items=len(pl),
                              replications_x_arms=n, est_seconds_8_procs=n * 0.0004 / 8), indent=1))
        return 0
    print(f"[ppp_designs_op] {len(pl)} items at positions {FIRST_POSITION + 1}-{pl[-1][-1]}", flush=True)
    todo = [(it, bp, arms, R, A.BASE + A.STRIDE * pos) for it, _d, _c, bp, arms, R, pos in pl if arms is not None]
    arr, n_res = run_items(todo, a.jobs, work, fp, "items")
    chk = []
    for it, des, c, bp, arms, R, pos in pl:
        if arms is None:
            x = next(x for d, cc_, _b, x in cs if d == des and cc_ == c)
            _r, d0 = bb_summary(des, c, bp, x, arr, 0, 0.0, 1.0)
            chk.append((it, bp, (("u0zero", 0.0, d0["argmax_phi"], PA.CBAR),), R, A.BASE + A.STRIDE * pos))
    arr2, n_res2 = run_items(chk, a.jobs, work, fp, "bbchk") if chk else ({}, 0)
    arr.update(arr2)
    crow, bbr, bbs = {}, [], []
    for des, c, bp, x in cs:
        row = dict(design=des, currency=c, break_pos="|".join(map(str, bp)), admitted=int(c in PA.N8),
                   p_hat=x["p"], phi="|".join(repr(float(v)) for v in x["fit"]["phi"]), sum_phi=x["fit"]["sum_phi"],
                   max_root=x["fit"]["max_root"], stationary=x["fit"]["stationary"])
        sh = Shim({(c, bp): x})
        if not x["fit"]["stationary"]:
            row.update(PA.null_row(sh, c, bp, None), pt_I=x["pt_m7"], reject_pt_I=x["pt_m7"] < CV_PT_ASY)
            for tag in ("mzt", "pt"):
                bbs.append(dict(statistic=tag, design=des, currency=c, break_pos="|".join(map(str, bp)),
                                p_hat=x["p"], stat_obs=x["mzt_m7"] if tag == "mzt" else x["pt_m7"],
                                status="not simulated (non-stationary phi_hat)"))
        else:
            _a2, names2, _a3 = PA.null_arms(sh, c, bp)
            a2, a3 = arr[f"op|{des}|{c}|null"], arr[f"op|{des}|{c}|null3"]
            row.update(null_rows(sh, c, bp, a2, a3, names2))
            row.update(pt_cols(x, a2))
            if x["p"] >= 1:
                dm = None
                for stat, tag in ((0, "mzt"), (1, "pt")):
                    r_, d_ = bb_summary(des, c, bp, x, arr, stat, row["p_II"], row["p_II_se"])
                    if stat == 0:
                        dm = d_
                    else:                     # ppp_pt's record of P_T's argmax against MZ_t's
                        d_.update(argmax_k_mzt=dm["argmax_k"], argmax_same_as_mzt=int(d_["argmax_k"] == dm["argmax_k"]))
                    bbr += [dict(r, statistic=tag) for r in r_]
                    bbs.append(dict(d_, statistic=tag))
                    row[f"p_BB_{tag}"] = d_["p_BB"]
                    if stat == 0 and abs(d_["center_vs_II_z"]) > 4.0:
                        raise SystemExit(f"Berger-Boos {des} {c}: the center is {d_['center_vs_II_z']} se from p (II)")
            else:
                for tag in ("mzt", "pt"):
                    bbs.append(dict(statistic=tag, design=des, currency=c, break_pos="|".join(map(str, bp)), p_hat=0,
                                    stat_obs=x["mzt_m7"] if tag == "mzt" else x["pt_m7"],
                                    status="not applicable (p_hat = 0)"))
        row["design"], row["currency"] = des, c
        crow[(des, c)] = row
    hrows, ok = holm_rows(crow)
    for h in hrows:
        crow[("O", h["currency"])]["p_II_holm" if h["statistic"] == "mzt" else "p_pt_II_holm"] = h["p_II_holm"]
    os.makedirs(a.out_dir, exist_ok=True)
    _write(os.path.join(a.out_dir, "ppp_op_cells.csv"), CELL_COLS, [crow[(d, c)] for d, c, _b, _x in cs])
    _write(os.path.join(a.out_dir, "ppp_op_berger_boos.csv"),
           ["statistic", "design", "currency", "break_pos", "p_hat", "stat_obs", "k", "phi", "phi_raw", "shrink",
            "max_root", "p", "p_se", "n_valid"], bbr)
    _write(os.path.join(a.out_dir, "ppp_op_berger_boos_summary.csv"),
           ["statistic", "design", "currency", "break_pos", "p_hat", "stat_obs", "status", "n_points",
            "n_equal_center", "root_bound", "argmax_k", "p_max", "p_max_se", "p_BB", "p_check", "p_check_se",
            "p_BB_check", "center_vs_II_z", "argmax_k_mzt", "argmax_same_as_mzt"], bbs)
    _write(os.path.join(a.out_dir, "ppp_op_holm.csv"),
           ["design", "statistic", "currency", "N", "p_II", "p_II_holm", "reject_holm_5"], hrows)
    rec.update(items=len(todo) + len(chk), chunks_read_from_checkpoints=n_res + n_res2, holm_currencies=ok,
               holm_N=len(ok), holm_note=("the eight admitted currencies (N8), each with a column-II verdict"
                                          if len(ok) == 8 else "N8 less the currencies without a verdict"),
               cv_pt_asymptotic=CV_PT_ASY, cv_mzt_asymptotic=PA.CV_ASY, wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "ppp_op.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[ppp_designs_op] wrote {a.out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
