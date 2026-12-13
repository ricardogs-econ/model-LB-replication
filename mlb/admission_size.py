#!/usr/bin/env python3
"""The size of the unit root tests of the PPP application conditional on admission (the gates
C5 and C6 of Section S4.1 of the supplement passed: kappa2 and the Wald statistic W). The
results are quoted in Sections 6.1 and 6.3 of the article and Section S4.1 of the supplement.

For each of the nine candidates at design E, the series are simulated under the application's
column-II null: the currency's sieve (phi_hat of its E cell, ppp_application.Data), Gaussian
innovations, the application's start (make_gen_arp, u_0 = 0, BURN = 100 for the AR nuisance), at T
= 52; replication r: eps = default_rng(seed0 + r).standard_normal(T + BURN), q = gen(T, BURN, 0, phi,
eps) (the recipe of ppp_application._chunk's u0zero arm). On each draw, exactly as on the data:

  * the gates on the 51 first differences, mlb/admissible_universe.gate_statistics(q by year
    1973-2024, the currency's E event years): C5 passes iff kappa2 <= 1.358 (KAPPA2_CV[0.05]; a
    NaN kappa2 fails), C6 passes iff W <= the currency's simulated cv_5 of
    reference/application/admission/c6_critical_values.csv (the rules of mlb/admissible_universe.py);
  * MZ_t at -7 (mstats_nb with s2_AR and the MAIC, k <= 12, on the E design): column I rejects iff
    MZ_t < -1.98, column II iff MZ_t < the currency's column-II critical value (cv_II of
    reference/application/main/ppp_null.csv, fixed, not simulated again);
  * P_T at -7 (output 3 of the same call) rejects iff P_T < 3.26.
  A draw the kernel flags (ok = 0) is a non-rejection for every test (the application's rule for
  powers), counted.

RECORDED per currency: the shares passing C5, C6 and both (binomial se); for each test (I, II,
P_T) the size unconditionally and conditionally on passing both, their difference and its se by
the delta method on the four joint counts (reject, pass) (a multinomial on R draws).

SEEDS. One position per currency from FIRST_POSITION on, in the candidates' order: the items
admsize|<cur> of mlb/app_seeds.REGISTRY (mlb/app_seeds_extra.csv), after the application's 1,793
items (asserted).

OUTPUTS (--out-dir, default output/replicate/steps/admission_size): admission_size.csv (one row
per currency) and admission_size.json (the run record). The shipped results are
reference/application/admission_size/.

QUICK (--quick): R = QUICK_R (2,000) per currency, the first replications of the same seeds,
through the whole pipeline, into output/replicate/steps/admission_size_quick; compared with
reference/application/admission_size/quick/. --R n does the same with n (an --out-dir other than
the default).

RESUMABLE: one checkpoint per (currency, chunk of CHUNK replications) under --work (default
output/replicate/steps/admission_size_work/<fingerprint>); at most 8 processes.

    python mlb/admission_size.py [--jobs 8]
    python mlb/admission_size.py --quick [--jobs 8]
    python mlb/admission_size.py --measure-cost   (seconds per draw on a simulated design, for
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
from mlb import admissible_universe as AU  # noqa: E402
from mlb import app_seeds as A  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402

REF = os.path.join(ROOT, "reference", "application", "main")
C6_CSV = os.path.join(ROOT, "reference", "application", "admission", "c6_critical_values.csv")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "admission_size")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "admission_size_quick")
QUICK_R = 2000
FIRST_POSITION = 2659
R_DEFAULT = 200_000
CHUNK = 10_000
CV_PT_ASY = 3.26
KAPPA2_CV = AU.KAPPA2_CV[0.05]
YEARS = np.arange(AU.WINDOW_START, AU.WINDOW_END + 1)
TESTS = (("I", "mzt", "MZ_t < -1.98"), ("II", "mzt", "MZ_t < cv_II (main run)"), ("PT", "pt", "P_T < 3.26"))
COMPUTE_FUNCTIONS = ("setup", "positions", "chunk", "_unit", "delta_se", "summarize", "main")
COMPUTE_PARAMETERS = ("FIRST_POSITION", "R_DEFAULT", "CHUNK", "CV_PT_ASY", "KAPPA2_CV", "TESTS")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py", "mlb/kernel_numba.py",
    "mlb/admissible_universe.py", "mlb/regime_events.py", "inputs/ppp_panel.csv", "inputs/ppp_sweep/sweep_gates.csv",
    "reference/application/main/cbar_half_configs.csv", "reference/application/main/ppp_null.csv",
    "reference/application/admission/c6_critical_values.csv")]


def positions():
    return {f"admsize|{c}": FIRST_POSITION + i for i, c in enumerate(A.CANDIDATES)}


def setup():
    """{currency: dict(bp, phi, taus, cv_II, c6_cv5)} from the application's data side and files."""
    D = PA.Data(REF)
    null = {r["currency"]: r for r in PA.read_csv(os.path.join(REF, "ppp_null.csv")) if r["E"] == "1"}
    c6 = {r["currency"]: r for r in PA.read_csv(C6_CSV)}
    out = {}
    for c in A.CANDIDATES:
        x = D.cell("E", c)
        taus = list(D.taus[("E", c)])
        assert c6[c]["taus"] == ";".join(map(str, taus)) and null[c]["status"] == "ok", c
        assert x["fit"]["stationary"]
        out[c] = dict(bp=tuple(x["bp"]), phi=tuple(float(v) for v in x["fit"]["phi"]), taus=taus,
                      cv_II=float(null[c]["cv_II"]), c6_cv5=float(c6[c]["cv_5"]), admitted=int(c in PA.N8))
    return out


def chunk(bp, phi, taus, seed0, r0, r1):
    """(r1 - r0, 4): kappa2, W, MZ_t, P_T (NaN where the kernel flags ok = 0)."""
    K, gen = PA.kernels()
    Z = K["build_z"](PA.T, np.asarray(bp, dtype=np.int64))
    mc = K["method_code"]["maic"]
    ph = np.asarray(phi, dtype=np.float64)
    out = np.full((r1 - r0, 4), np.nan)
    for i, r in enumerate(range(r0, r1)):
        eps = np.random.default_rng(seed0 + r).standard_normal(PA.T + PA.BURN)
        y = gen(PA.T, PA.BURN, 0.0, ph, eps)
        g = AU.gate_statistics(dict(zip(YEARS.tolist(), y.tolist())), taus)
        out[i, 0], out[i, 1] = g["kappa2"], g["c6_wald"]
        o = K["mstats"](y, Z, PA.CBAR, mc, PA.KMAX)
        if o[5] > 0.5:
            out[i, 2], out[i, 3] = o[2], o[3]
    return out


def _unit(job):
    c, bp, phi, taus, R, r0, r1, seed0, work, fp = job
    path = os.path.join(work, f"admsize__{c}__R{R}__r{r0}-{r1}.npz")
    spec = repr((tuple(bp), tuple(phi), tuple(taus), seed0))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return c, r0, z["x"], True
        except Exception:  # a damaged checkpoint is computed again
            pass
    x = chunk(bp, phi, taus, seed0, r0, r1)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return c, r0, x, False


def delta_se(rej, ok, R):
    """The se of P(rej | ok) - P(rej) by the delta method on the multinomial of the four joint
    counts (rej, ok)."""
    p11 = np.sum(rej & ok) / R
    p10 = np.sum(rej & ~ok) / R
    p01 = np.sum(~rej & ok) / R
    p00 = np.sum(~rej & ~ok) / R
    p = np.array([p11, p10, p01, p00])
    G = p11 + p01
    grad = np.array([p01 / G ** 2 - 1.0, -1.0, -p11 / G ** 2, 0.0])
    cov = np.diag(p) - np.outer(p, p)
    return float(np.sqrt(grad @ cov @ grad / R))


def summarize(x, s):
    R = x.shape[0]
    k2, W, mz, pt = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    c4 = k2 <= KAPPA2_CV
    c6 = W <= s["c6_cv5"]
    both = c4 & c6
    row = dict(R=R, n_kernel_flagged=int(np.sum(~np.isfinite(mz))), n_kappa2_nan=int(np.sum(~np.isfinite(k2))),
               n_wald_nan=int(np.sum(~np.isfinite(W))))
    for tag, v in (("C5", c4), ("C6", c6), ("both", both)):
        sh = float(np.mean(v))
        row[f"pass_{tag}"], row[f"pass_{tag}_se"] = sh, float(np.sqrt(sh * (1 - sh) / R))
    nb = int(both.sum())
    row["n_pass_both"] = nb
    for tag, stat, _desc in TESTS:
        v = mz if stat == "mzt" else pt
        cv = PA.CV_ASY if tag == "I" else (s["cv_II"] if tag == "II" else CV_PT_ASY)
        rej = v < cv          # NaN: False, a non-rejection
        u = float(np.mean(rej))
        cnd = float(np.sum(rej & both) / nb)
        row.update({f"size_{tag}": u, f"size_{tag}_se": float(np.sqrt(u * (1 - u) / R)),
                    f"size_{tag}_given_both": cnd, f"size_{tag}_given_both_se": float(np.sqrt(cnd * (1 - cnd) / nb)),
                    f"diff_{tag}": cnd - u, f"diff_{tag}_se": delta_se(rej, both, R),
                    f"n_reject_{tag}": int(rej.sum()), f"n_reject_and_pass_{tag}": int((rej & both).sum())})
    return row


def cols():
    c = ["currency", "admitted", "break_pos", "taus", "p_hat", "phi", "cv_II", "c6_cv5", "kappa2_cv", "cv_pt",
         "position", "seed0", "R", "n_kernel_flagged", "n_kappa2_nan", "n_wald_nan"]
    for tag in ("C5", "C6", "both"):
        c += [f"pass_{tag}", f"pass_{tag}_se"]
    c.append("n_pass_both")
    for tag, _s, _d in TESTS:
        c += [f"size_{tag}", f"size_{tag}_se", f"size_{tag}_given_both", f"size_{tag}_given_both_se",
              f"diff_{tag}", f"diff_{tag}_se", f"n_reject_{tag}", f"n_reject_and_pass_{tag}"]
    return c


def measure_cost(n=1000):
    PA.kernels()
    chunk((13, 20), (0.4,), [1986, 1993], 12345, 0, 20)
    t0 = time.perf_counter()
    chunk((13, 20), (0.4,), [1986, 1993], 12345, 0, n)
    return {"seconds_per_draw": (time.perf_counter() - t0) / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--R", type=int, default=R_DEFAULT)
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/admission_size (admission_size_quick with --quick)")
    ap.add_argument("--quick", action="store_true", help=f"R = {QUICK_R} per currency (the same seeds)")
    ap.add_argument("--measure-cost", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        if a.R not in (R_DEFAULT, QUICK_R):
            ap.error(f"--quick runs R = {QUICK_R}; it takes no other --R")
        a.R = QUICK_R
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    a.jobs = min(a.jobs, 8)
    if a.R != R_DEFAULT and os.path.normcase(os.path.realpath(a.out_dir)) == os.path.normcase(os.path.realpath(OUT)):
        ap.error("a run with another R needs an --out-dir other than the default")
    if a.measure_cost:
        print(json.dumps(measure_cost(), indent=1))
        return 0
    assert len(A.ITEMS) == 1793, len(A.ITEMS)
    assert A.FIRST_FREE == 2790, A.FIRST_FREE
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "admission_size_work", fp)
    os.makedirs(work, exist_ok=True)
    st = setup()
    pos = positions()
    assert all(A.seed0(it) == A.BASE + A.STRIDE * p for it, p in pos.items()), "positions not in the registry"
    jl = []
    for c in A.CANDIDATES:
        s = st[c]
        s0 = A.BASE + A.STRIDE * pos[f"admsize|{c}"]
        jl += [(c, s["bp"], s["phi"], s["taus"], a.R, r0, min(r0 + CHUNK, a.R), s0, work, fp)
               for r0 in range(0, a.R, CHUNK)]
    print(f"[admission_size] fingerprint {fp}; 9 currencies, R = {a.R}; positions {min(pos.values())}-"
          f"{max(pos.values())}; {a.jobs} processes; checkpoints in {work}", flush=True)
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_unit, jl, chunksize=1), 1):
                got.append(g)
                if i % 20 == 0 or i == len(jl):
                    print(f"[admission_size] {i}/{len(jl)} chunks, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_unit(j) for j in jl]
    parts = {}
    for c, r0, x, _res in got:
        parts.setdefault(c, []).append((r0, x))
    rows = []
    for c in A.CANDIDATES:
        s = st[c]
        x = np.concatenate([v for _r0, v in sorted(parts[c], key=lambda t: t[0])])
        s0 = A.BASE + A.STRIDE * pos[f"admsize|{c}"]
        assert x.shape[0] == a.R and PA.same(x[:5], chunk(s["bp"], s["phi"], s["taus"], s0, 0, 5))
        # MZ_t of the head against the application's own simulator
        head = PA.simulate(s["bp"], (("u0zero", 0.0, s["phi"], PA.CBAR),), s0, PA.HEAD_CHECK, 1)[:, 0]
        assert PA.same(x[:PA.HEAD_CHECK, 2], head), c
        rows.append(dict(currency=c, admitted=s["admitted"], break_pos="|".join(map(str, s["bp"])),
                         taus="|".join(map(str, s["taus"])), p_hat=len(s["phi"]),
                         phi="|".join(repr(v) for v in s["phi"]), cv_II=s["cv_II"], c6_cv5=s["c6_cv5"],
                         kappa2_cv=KAPPA2_CV, cv_pt=CV_PT_ASY, position=pos[f"admsize|{c}"], seed0=s0,
                         **summarize(x, s)))
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols())
    for r in rows:
        w.writerow([PA.fmt(r[c]) for c in cols()])
    with open(os.path.join(a.out_dir, "admission_size.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(fingerprint=fp, registry_items=len(A.ITEMS), positions=[min(pos.values()), max(pos.values())],
               first_free_position=max(pos.values()) + 1, R=a.R, jobs=a.jobs,
               chunks_read_from_checkpoints=sum(1 for g in got if g[3]), wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "admission_size.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[admission_size] wrote {a.out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
