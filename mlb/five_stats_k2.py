#!/usr/bin/env python3
"""The five statistics at the distant alternatives c = -5, -15, -20 (Table S2 and Section S3.4
of the supplement; Section 4.3): the simulation of
mlb/five_stats_mc.py (imported) at these alternatives, its validation
against the exact power, and the paired table of P_T against its tangency-point arm and
against MZ_t over all six alternatives.

THE DESIGNS (57). five_stats_mc's designs at T = 50 with at least one break (designs()): the
53 break configurations m = 1, ..., 5 of the calibration lattice at T = 50 (the equispaced
design m = 1, lambda = 1/2, is one of them) and the equispaced designs m = 2, ..., 5
(lambda_j = j/(m+1)), mlb/general_designs.designs(50); 57 designs x 4 error laws x 3 values
of c = 684 cells.

SHARED WITH five_stats_mc. The keys and dates of the designs (five_stats_mc.designs), the
four error laws (five_stats_mc.LAWS), the two estimators (s2_Delta, s2_AR with MAIC k <= 12), the seven
columns (MZ_a, MSB, MZ_t, P_T, MPT at -7; P_T, MPT at the tangency point), the draws and
statistics (five_stats_mc.draw_stats), R = 250,000, and the summary of a cell (summarize:
the body of five_stats_mc.cell_unit after its draws, the same code). The tangency points
are read from five_stats_mc's record and the critical values from its critical-value file,
in reference/serial_dependence/five_stats_mc/ (five_stats_mc.json, five_stats_mc_cv.csv;
sha256 checked); neither is recomputed. The rows of five_stats_mc at c = 0, -7, -10
(five_stats_mc.csv, the same folder, sha256 checked) enter the validation and the paired
table. These files are read, never written.

SEEDS. One position per (design, errors, c) cell, by mlb/app_seeds' rule (seed0 = BASE +
STRIDE * position; replication r: default_rng(seed0 + r)): the positions of mlb/general_seeds
(producer five_stats_k2, positions 12000 on), work item j (general_items()) = the j-th cell
in the order of cells(): 684 items, positions 12000-12683. The items k2|cell|... of
mlb/app_seeds.REGISTRY (positions 2214-2465 of mlb/app_seeds_extra.csv: this simulation at
earlier designs, at T = 52 and 100) are no longer drawn and keep their positions;
positions() lists them too.

VALIDATION. Under i.i.d. innovations with s2_Delta, P_T and MPT at -7 and at the tangency
point have an exact power (mlb/pt_exact: probability_budget on forms at the arm's cbar,
y = L_c e, at the critical value the simulation uses, which is exact for these four
statistics on every design). For the 57 designs x 4 statistics x 6 alternatives (0, -7,
-10 of five_stats_mc and these three): z = (simulated - exact) / sqrt(exact (1 - exact) /
n), 1,368 rows. The exact part comes first and is checked on five_stats_mc's three
alternatives before any simulation; the largest |z| is printed, before and after the
simulation, and written (five_stats_k2_validation.csv, the record); it never stops the run.
A largest |z| above the note threshold Z_STOP = 3.5 is printed with a note and the run goes
on (with 1,368 rows, about half of the runs of a correct simulation have one, since
P(|N(0, 1)| > 3.5) = 4.65e-4). In the run record, max_abs_z_five_stats_mc is the
largest |z| at c = 0, -7, -10 and max_abs_z that of all six alternatives. In
five_stats_k2_validation.csv the column source is K for the rows at c = 0, -7, -10
(five_stats_mc's alternatives) and K2 for those at c = -5, -15, -20 (this module's).

PAIRED TABLE. From the per-replication decisions of both simulations (each cell's two
disagreement shares, which are counts / n): for a pair (A, B) on the same draws, d =
rej(A) - rej(B) = (#A-not-B - #B-not-A) / n, paired se = sqrt(((#A-not-B + #B-not-A)/n -
d^2) / n) (the standard deviation of the per-replication difference in {-1, 0, 1}, divisor
n, over sqrt(n)). Pairs: P_T at the tangency point minus P_T at -7; the same for MPT; P_T
at -7 minus MZ_t; P_T at the tangency point minus MZ_t. Per design, errors, estimator and
c in {0, -5, -7, -10, -15, -20}; then the min and max over the designs with the same number
of breaks, twice: grouping "m" and grouping "T,m" (the designs share T = 50, so the two
groupings hold the same designs); at a tie every design at the extreme is named (its se
beside it, the count in *_n_tied). No size adjustment.

RESERVED POSITION. Position 2466 of mlb/app_seeds_extra.csv (the item k2recheck|...) is
reserved: no step of the package draws it. This module writes the paired tables whatever
the validation gives.

COST. The draws of five_stats_mc at T = 50 (about 3e-4 s per replication, both estimators
and both calls; --measure-cost): 171 million replications (684 cells of R = 250,000), about
15-20 CPU hours, about 2-2.5 hours at 8 processes; --quick about 2 minutes.

RESUMABLE (mlb/_resume.py): one checkpoint per design (exact powers) and per (design,
errors, c) cell, named by every argument of the unit (T and the break dates written out;
R; the critical values and the tangency point hashed), in --work (default
output/replicate/steps/five_stats_k2_work/<fingerprint>); at most 8 processes.

QUICK (--quick): a head run of the whole pipeline (exact powers, draws, validation, the
paired tables): the same seeds, R = QUICK_R = 2,000 replications per cell (the first draws
of each stream of the full run), against the same five_stats_mc files of reference/ (the
rows at c = 0, -7, -10 are those of the full run), written to
output/replicate/steps/five_stats_k2_quick/ (or --out-dir).

Outputs (output/replicate/steps/five_stats_k2/, or --out-dir): five_stats_k2.csv (the
columns of five_stats_mc.csv), five_stats_k2_validation.csv, five_stats_k2_paired.csv,
five_stats_k2_paired_range.csv, five_stats_k2.json (the run record).

    python mlb/five_stats_k2.py [--R N] [--jobs 8] [--measure-cost]
    python mlb/five_stats_k2.py --quick [--jobs 8]
    python mlb/five_stats_k2.py --exact-only --out-dir DIR   (not the default folder)
"""
import argparse
import csv
import hashlib
import itertools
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
from scipy import stats as sstats  # noqa: E402

from mlb import _resume  # noqa: E402
from mlb import five_stats_mc as K  # noqa: E402
from mlb import pt_exact as PE  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import envelope_exact as EX  # noqa: E402
from mlb import general_designs as GD  # noqa: E402
from mlb import general_seeds as GS  # noqa: E402
from mlb import kernel_numba as KN  # noqa: E402

# the registry items of this simulation (positions()) lie between the application's 1,793
# items and the registry's first free position, 2790
assert A.FIRST_FREE == 2790, "mlb/app_seeds_extra.csv changed: check these positions first"

CS = (-5.0, -15.0, -20.0)
CS_ALL = (0.0, -5.0, -7.0, -10.0, -15.0, -20.0)
PRODUCER = "five_stats_k2"      # the block of mlb/general_seeds
VAL_STATS = ("pt", "mpt", "pt_h", "mpt_h")
Z_STOP = 3.5
PAIRS = (("pt_h", "pt"), ("mpt_h", "mpt"), ("pt", "mzt"), ("pt_h", "mzt"))
K_REF = os.path.join(ROOT, "reference", "serial_dependence", "five_stats_mc")
K_CV = os.path.join(K_REF, "five_stats_mc_cv.csv")
K_CSV = os.path.join(K_REF, "five_stats_mc.csv")
K_JSON = os.path.join(K_REF, "five_stats_mc.json")
# the sha256 of five_stats_mc's three reference files (its full run), checked before use
SHA = {K_CV: "2820644553ec0ea08a34b6b7ab059f6bae4e619fd8dd70239fe6f13a182ebbd0",
       K_CSV: "f580d7da8dc0356281dd6cf5ebffd114f96721d73fa285ba3190e29c30f25cde",
       K_JSON: "a39df8057776808a659dc13aa1750a439d06edc5f2ca8e0a3a2bda44770239dc"}
# the same checksums keyed by the path relative to the tree: the fingerprint depends on
# content and relative paths only
SHA_REL = {os.path.relpath(p, ROOT).replace(os.sep, "/"): h for p, h in SHA.items()}
OUT = os.path.join(ROOT, "output", "replicate", "steps", "five_stats_k2")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "five_stats_k2_quick")
QUICK_R = 2000
COMPUTE_FUNCTIONS = ("_sha", "read_cvs", "read_tangency_points", "designs", "cells", "_label",
                     "_registry_positions", "general_items", "positions", "summarize",
                     "cell_unit", "exact_unit", "_unit_name", "_worker", "validation", "paired",
                     "paired_range", "_count", "_bp", "paired_rows", "main")
COMPUTE_PARAMETERS = ("CS", "CS_ALL", "PRODUCER", "VAL_STATS", "Z_STOP", "PAIRS", "SHA_REL")


def _sha(path):
    with open(path, "rb") as fh:
        h = hashlib.sha256(fh.read()).hexdigest()
    assert h == SHA[path], f"{path}: sha256 {h}, not the shipped file {SHA[path]}"
    return h


def _rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_cvs():
    """{design: {'<estimator>|<statistic>': cv}} from five_stats_mc_cv.csv (read, not
    recomputed); the floats are the stored repr, so they are five_stats_mc's values bit for bit."""
    _sha(K_CV)
    out = {}
    for r in _rows(K_CV):
        out.setdefault(r["design"], {})[f"{r['estimator']}|{r['statistic']}"] = float(r["cv"])
    return out


def read_tangency_points():
    """{design: (cbar_half, source)} as five_stats_mc took it (its record five_stats_mc.json)."""
    _sha(K_JSON)
    with open(K_JSON, encoding="utf-8") as fh:
        hp = json.load(fh)["tangency_points"]
    return {k: (float(v[0]), v[1]) for k, v in hp.items()}


def designs():
    """[(key, T, dates)]: five_stats_mc's designs at T = 50 with at least one break (57)."""
    return [(k, T, bp) for k, T, bp in K.designs() if T == GD.T_DESIGN and len(bp) > 0]


def cells():
    """[(design key, T, dates, law, param, c)]: the designs, five_stats_mc's laws, at CS."""
    return [(k, T, bp, law, prm, c) for k, T, bp in designs() for law, prm in K.LAWS for c in CS]


def _label(key):
    """The item name of a positions() key: k2|cell|<design>|<errors>|<c>."""
    return f"k2|cell|{key[1]}|{key[2]}|{key[3]!r}"


def _registry_positions():
    """{key: position} of the items k2|cell|... of mlb/app_seeds.REGISTRY (this simulation at
    earlier designs; no longer drawn)."""
    out = {}
    for p, it in enumerate(A.REGISTRY):
        f = it.split("|")
        if f[0] == "k2":
            key = ("cell", f[2], f[3], float(f[4]))
            assert f[1] == "cell" and _label(key) == it, it
            out[key] = p
    assert A.N_APPLICATION <= min(out.values()) and max(out.values()) < A.FIRST_FREE
    return out


def general_items():
    """The cells without a registry item, in the order of cells() (item names as _label
    writes them); item i draws position mlb/general_seeds.position('five_stats_k2', i)."""
    reg = _registry_positions()
    keys = [("cell", k, K._law_key(law, prm), c) for k, _T, _bp, law, prm, c in cells()]
    return [_label(key) for key in keys if key not in reg]


def positions():
    """{('cell', design, law key, c): position}: the registry's items (no longer drawn), then
    the cells at their mlb/general_seeds positions; disjoint from five_stats_mc's."""
    pos = _registry_positions()
    for it, p in GS.positions(PRODUCER, general_items()).items():
        f = it.split("|")
        pos[("cell", f[2], f[3], float(f[4]))] = p
    k_pos = K.positions()
    assert len(set(pos.values())) == len(pos) and not set(pos.values()) & set(k_pos.values())
    assert all(("cell", k, K._law_key(law, prm), c) in pos for k, _T, _bp, law, prm, c in cells())
    return pos


def summarize(X, R, cvs):
    """five_stats_mc.cell_unit's summary of the draws X (n, 2, 7), the same code."""
    out = {}
    for j, (est, _code) in enumerate(K.ESTIMATORS):
        ok = np.all(np.isfinite(X[:, j]), axis=1)
        n = int(ok.sum())
        Y = X[ok, j]
        rej = {st: Y[:, s] < cvs[f"{est}|{st}"] for s, st in enumerate(K.STATS)}
        d = dict(n=n, n_nan=R - n)
        for st in K.STATS:
            p = float(rej[st].mean())
            d[f"rej_{st}"], d[f"rej_{st}_se"] = p, float(np.sqrt(p * (1 - p) / n))
        for a, b in itertools.combinations(K.STATS, 2):
            d[f"{a}_not_{b}"] = float(np.mean(rej[a] & ~rej[b]))
            d[f"{b}_not_{a}"] = float(np.mean(rej[b] & ~rej[a]))
        i = {st: s for s, st in enumerate(K.STATS)}
        d["spearman_mzt_mza"] = float(sstats.spearmanr(Y[:, i["mzt"]], Y[:, i["mza"]])[0])
        d["spearman_pt_mpt"] = float(sstats.spearmanr(Y[:, i["pt"]], Y[:, i["mpt"]])[0])
        d["spearman_pt_pt_h"] = float(sstats.spearmanr(Y[:, i["pt"]], Y[:, i["pt_h"]])[0])
        out[est] = d
    return out


def cell_unit(job):
    key, T, bp, law, prm, c, R, cvs, cbar_h = job[:9]
    seed0 = A.BASE + A.STRIDE * positions()[("cell", key, K._law_key(law, prm), c)]
    X = K.draw_stats(T, bp, law, prm, c, seed0, R, cbar_h)
    return summarize(X, R, cvs)


def exact_unit(job):
    """{'<stat>|<c>': (power, abs_err_P)}: the exact rejection probability, i.i.d. Gaussian
    innovations, u_0 = 0, s2_Delta, at the critical value the simulation uses."""
    key, T, bp, cvs, cbar_h = job[:5]
    Fs = {False: PE.forms(T, bp, cbar=K.CBAR), True: PE.forms(T, bp, cbar=cbar_h)}
    out = {}
    for c in CS_ALL:
        L = EX._Lc(c, T)
        for st in VAL_STATS:
            p, err = PE.probability_budget(Fs[st.endswith("_h")], L, st.replace("_h", ""), "s2_delta",
                                           cvs[f"s2_delta|{st}"], T)
            out[f"{st}|{c!r}"] = (float(p), float(err))
    return out


def _bp(bp):
    return "-".join(map(str, bp)) or "none"


def _unit_name(kind, args):
    """A checkpoint name that encodes every argument of the unit (T and the break dates
    written out; the critical values and cbar_h hashed)."""
    if kind == "exact":
        tag = hashlib.sha256(json.dumps([args[3], args[4]], sort_keys=True).encode()).hexdigest()[:16]
        return f"exact__{args[0]}__T{args[1]}__bp{_bp(args[2])}__{tag}"
    tag = hashlib.sha256(json.dumps([args[7], args[8]], sort_keys=True).encode()).hexdigest()[:16]
    return (f"cell__{args[0]}__T{args[1]}__bp{_bp(args[2])}__{K._law_key(args[3], args[4])}__c{args[5]!r}"
            f"__R{args[6]}__{tag}")


def _worker(job):
    kind, args, work, fp = job
    W = _resume.Work(work, fp)
    name = _unit_name(kind, args)
    got = W.load(name)
    if got is not None:
        return kind, args, got, True
    if kind == "cell":
        KN.warm_up_numba(kmax=K.KMAX)
        res = PE._plain(cell_unit(args))
    else:
        res = PE._plain(exact_unit(args))
    W.save(name, res)
    return kind, args, res, False


def validation(EXA, rows):
    """Rows (design, statistic, c): simulated (s2_Delta, i.i.d.) against exact."""
    sim = {(r["design"], float(r["c"])): r for r in rows if r["estimator"] == "s2_delta" and r["errors"] == "iid"}
    out = []
    for k, _T, _bp in designs():
        for c in CS_ALL:
            r = sim.get((k, c))
            if r is None:
                continue
            for st in VAL_STATS:
                p_ex, err = EXA[k][f"{st}|{c!r}"]
                n = int(r["n"])
                p_sim = float(r[f"rej_{st}"])
                se = float(np.sqrt(p_ex * (1 - p_ex) / n))
                out.append(dict(design=k, statistic=st, c=c, source="K" if c in K.CS else "K2", n=n,
                                exact=p_ex, exact_abs_err_P=err, simulated=p_sim,
                                simulated_se=float(r[f"rej_{st}_se"]), se_at_exact=se,
                                z=(p_sim - p_ex) / se))
    return out


def _count(r, col):
    n = int(r["n"])
    x = float(r[col]) * n
    k = int(round(x))
    assert abs(x - k) < 1e-6, (col, x)
    return k


def paired(rows):
    """One row per design, errors, estimator and c: the four paired differences."""
    out = []
    for r in rows:
        n = int(r["n"])
        d = dict(design=r["design"], T=int(r["T"]), m=int(r["m"]), errors=r["errors"], estimator=r["estimator"],
                 c=float(r["c"]), n=n)
        for a, b in PAIRS:
            ab, ba = _count(r, f"{a}_not_{b}"), _count(r, f"{b}_not_{a}")
            diff = (ab - ba) / n
            assert abs(diff - (float(r[f"rej_{a}"]) - float(r[f"rej_{b}"]))) < 1e-12
            d[f"rej_{a}"], d[f"rej_{b}"] = float(r[f"rej_{a}"]), float(r[f"rej_{b}"])
            d[f"diff_{a}_minus_{b}"] = diff
            d[f"diff_{a}_minus_{b}_se"] = float(np.sqrt(max((ab + ba) / n - diff * diff, 0.0) / n))
            d[f"n_{a}_not_{b}"], d[f"n_{b}_not_{a}"] = ab, ba
        out.append(d)
    return out


def paired_range(prs):
    """Min and max of each difference over the designs with the same number of breaks:
    grouping "m" (T pooled) and grouping "T,m". At a tie every design at the extreme is
    named, with its se, and *_n_tied counts them."""
    laws = [K._law_key(*x) for x in K.LAWS]
    ests = [e for e, _c in K.ESTIMATORS]
    out = []
    for grouping in ("m", "T,m"):
        groups = {}
        for p in prs:
            gk = (p["m"],) if grouping == "m" else (p["T"], p["m"])
            groups.setdefault(gk + (p["errors"], p["estimator"], p["c"]), []).append(p)
        for g in sorted(groups, key=lambda g: (g[:-3], laws.index(g[-3]), ests.index(g[-2]), -g[-1])):
            G = groups[g]
            d = dict(grouping=grouping, T="|".join(sorted({str(p["T"]) for p in G}, key=int)), m=g[-4],
                     errors=g[-3], estimator=g[-2], c=g[-1], n_designs=len(G),
                     designs="|".join(p["design"] for p in G))
            for a, b in PAIRS:
                col = f"diff_{a}_minus_{b}"
                for which, f in (("min", min), ("max", max)):
                    v = f(p[col] for p in G)
                    at = [p for p in G if p[col] == v]
                    d[f"{col}_{which}"] = v
                    d[f"{col}_{which}_se"] = (at[0][col + "_se"] if len(at) == 1
                                              else "|".join(repr(p[col + "_se"]) for p in at))
                    d[f"{col}_{which}_design"] = "|".join(p["design"] for p in at)
                    d[f"{col}_{which}_n_tied"] = len(at)
            out.append(d)
    return out


def paired_rows(krows, k2rows, D):
    """The rows of both simulations (as read from their CSV files) in the order of the
    paired table: design (in the order of D), errors, estimator, then c from 0 down (the
    order of the reference paired tables)."""
    Dk = [d[0] for d in D]
    laws = [K._law_key(*x) for x in K.LAWS]
    ests = [e for e, _c in K.ESTIMATORS]
    return sorted(krows + k2rows, key=lambda r: (Dk.index(r["design"]), laws.index(r["errors"]),
                                                 ests.index(r["estimator"]), -float(r["c"])))


def _above(z):
    """The note printed beside a largest |z| above Z_STOP (information; never a stop)."""
    return f" (above Z_STOP = {Z_STOP!r}: printed, the run goes on)" if z > Z_STOP else ""


def measure_cost(n=2000):
    """Seconds per replication (both estimators, both calls) at T = 50 and 100, c = 0 and -20."""
    KN.warm_up_numba(kmax=K.KMAX)
    out = {}
    for T, law, prm in ((50, "iid", ()), (50, "ma1", (-0.8,)), (100, "ar1", (0.5,))):
        bp = tuple(K.break_dates(T, (1 / 3, 2 / 3)))
        for c in (0.0, -20.0):
            t0 = time.perf_counter()
            K.draw_stats(T, bp, law, prm, c, 12345, n, -9.0)
            out[f"T{T}_{K._law_key(law, prm)}_c{c!r}"] = (time.perf_counter() - t0) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=K.R_DEFAULT)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/five_stats_k2 (with --quick: "
                         "output/replicate/steps/five_stats_k2_quick)")
    ap.add_argument("--work", default=None)
    ap.add_argument("--designs", default=None, help="comma-separated design keys (tests)")
    ap.add_argument("--measure-cost", action="store_true")
    ap.add_argument("--exact-only", action="store_true",
                    help="the exact powers and the validation at c = 0, -7, -10 (five_stats_mc's rows) only")
    ap.add_argument("--quick", action="store_true",
                    help=f"head run: the same seeds, R = {QUICK_R} (sets --R)")
    a = ap.parse_args(argv)
    a.jobs = min(a.jobs, 8)
    if a.quick:
        a.R = QUICK_R
    if a.out_dir is None:
        a.out_dir = OUT_QUICK if a.quick else OUT
    if a.exact_only and os.path.abspath(a.out_dir) in (os.path.abspath(OUT), os.path.abspath(OUT_QUICK)):
        ap.error("--exact-only needs an --out-dir other than the default (it would overwrite a run's record)")
    if a.measure_cost:
        c = measure_cost()
        per = sum(v for k, v in c.items() if k.startswith(f"T{GD.T_DESIGN}_")) / sum(
            1 for k in c if k.startswith(f"T{GD.T_DESIGN}_"))
        est = per * a.R * len(cells())
        print(json.dumps(dict(seconds_per_replication=c, n_cells=len(cells()), n_designs=len(designs()),
                              estimate_cpu_seconds=est, estimate_wall_seconds_at_jobs=est / a.jobs,
                              jobs=a.jobs), indent=1))
        return 0
    assert a.R <= A.STRIDE
    mod = sys.modules[__name__]
    files = PE.FILES + tuple(os.path.join(ROOT, p) for p in (
        "mlb/five_stats_mc.py", "mlb/pt_exact.py", "mlb/sieve_size_mc.py",
        "mlb/app_seeds.py", "mlb/general_seeds.py", "mlb/general_designs.py", "mlb/pt_rule.py",
        "mlb/rule_comparison.py")) + (K_CV, K_CSV, K_JSON, GD.FILE)
    fp = _resume.fingerprint(mod, COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, files)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "five_stats_k2_work", fp)
    _resume.Work(work, fp)       # the folder and its FINGERPRINT, once, before the workers start: a folder
    #                              of another fingerprint stops the run here, not inside the pool
    t0 = time.time()
    CV, HP = read_cvs(), read_tangency_points()
    positions()
    keep = set(a.designs.split(",")) if a.designs else None
    D = [d for d in designs() if keep is None or d[0] in keep]
    C = [c for c in cells() if keep is None or c[0] in keep]
    if keep is not None:
        assert {d[0] for d in D} == keep, keep - {d[0] for d in D}
    print(f"[five_stats_k2] {len(D)} designs, {len(C)} cells, R = {a.R}, {a.jobs} processes; "
          f"checkpoints in {work} (fingerprint {fp})", flush=True)
    got = PE._pool_map(_worker, [("exact", (k, T, bp, {e: CV[k][e] for e in CV[k]}, HP[k][0]), work, fp)
                                 for k, T, bp in D], a.jobs, "five_stats_k2 exact")
    EXA = {args[0]: res for _k, args, res, _ in got}
    krows = [r for r in _rows(K_CSV) if r["design"] in {d[0] for d in D}]
    _sha(K_CSV)
    for k, T, bp in D:     # the dates are five_stats_mc's, design by design
        got_dates = {(r["T"], r["break_pos"]) for r in krows if r["design"] == k}
        assert got_dates == {(str(T), "|".join(map(str, bp)))}, (k, got_dates)
    val_k = validation(EXA, krows)
    zk = max(abs(v["z"]) for v in val_k)
    print(f"[five_stats_k2] validation at c = 0, -7, -10 (five_stats_mc's rows): max |z| = {zk!r}"
          f"{_above(zk)}", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    drawn = sorted(positions()[("cell", k, K._law_key(law, prm), c)] for k, _T, _bp, law, prm, c in C)
    rec = dict(fingerprint=fp, R=a.R, n_designs=len(D), n_cells=len(C),
               positions=dict(general_seeds=K._ranges(drawn)),
               inputs={os.path.relpath(p, ROOT).replace(os.sep, "/"): h for p, h in SHA.items()},
               max_abs_z_five_stats_mc=zk)
    if a.exact_only:
        K._csv(os.path.join(a.out_dir, "five_stats_k2_validation.csv"), val_k)
        rec.update(part="exact-only", max_abs_z_five_stats_mc_at=max(val_k, key=lambda v: abs(v["z"])),
                   wall_seconds=time.time() - t0)
        with open(os.path.join(a.out_dir, "five_stats_k2.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
            fh.write("\n")
        return 0
    jobs = [("cell", (k, T, bp, law, prm, c, a.R, {e: CV[k][e] for e in CV[k]}, HP[k][0]), work, fp)
            for k, T, bp, law, prm, c in C]
    got2 = PE._pool_map(_worker, sorted(jobs, key=lambda j: -j[1][1]), a.jobs, "five_stats_k2")
    res = {(args[0], K._law_key(args[3], args[4]), args[5]): r for _k, args, r, _ in got2}
    pos = positions()
    rows = []
    for k, T, bp, law, prm, c in C:
        for est, _code in K.ESTIMATORS:
            r = res[(k, K._law_key(law, prm), c)][est]
            rows.append(dict(design=k, T=T, m=len(bp), break_pos="|".join(map(str, bp)), cbar_h=HP[k][0],
                             errors=K._law_key(law, prm), c=c, estimator=est, R=a.R,
                             seed0=A.BASE + A.STRIDE * pos[("cell", k, K._law_key(law, prm), c)],
                             **{f"cv_{st}": CV[k][f"{est}|{st}"] for st in K.STATS},
                             **r))
    K._csv(os.path.join(a.out_dir, "five_stats_k2.csv"), rows)
    with open(os.path.join(a.out_dir, "five_stats_k2.csv"), encoding="utf-8", newline="") as fh:
        rows_s = list(csv.DictReader(fh))
    assert list(rows_s[0]) == list(krows[0]), "the columns differ from five_stats_mc.csv"
    val = validation(EXA, krows + rows_s)
    K._csv(os.path.join(a.out_dir, "five_stats_k2_validation.csv"), val)
    z = max(abs(v["z"]) for v in val)
    rec.update(max_abs_z=z, max_abs_z_at=max(val, key=lambda v: abs(v["z"])),
               read_from_checkpoints=sum(1 for g in got + got2 if g[3]))
    # the paired tables, from the rows read back (strings, as stored), whatever the validation
    # gives
    prs = paired(paired_rows(krows, rows_s, D))
    K._csv(os.path.join(a.out_dir, "five_stats_k2_paired.csv"), prs)
    K._csv(os.path.join(a.out_dir, "five_stats_k2_paired_range.csv"), paired_range(prs))
    rec["wall_seconds"] = time.time() - t0
    with open(os.path.join(a.out_dir, "five_stats_k2.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[five_stats_k2] wrote {a.out_dir}; validation: max |z| = {z!r}{_above(z)}; "
          f"{rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
