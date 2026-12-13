#!/usr/bin/env python3
"""The count law of the PPP application with the sampling error of R_hat, and with a one-factor
correlation.

THE COUNT LAW (mlb/ppp_application.stage_joint, the main universe N8, w = 1: R(1) = R_hat).
Replication r: eps = standard_normal((T + BURN, N)) @ chol(R).T, currency i from column i through
make_gen_arp (u_0 = 0) with its sieve phi_hat (E) and c (0 under H0; c_{h,i} of the band at h =
3, 4, 5), MZ_t at -7 on its E design: ppp_application._joint_chunk, called with L = chol(R)
for the correlation matrix R in use. K = the number of
currencies with MZ_t < their column-II critical value (cv5 of the column-II sieve null, cv_II of
reference/application/main/ppp_null.csv; a NaN draw is a non-rejection), ppp_application.k_stats.
R_hat = ppp_application.Data.rhat(N8): the correlation of the eight unrestricted ADF residuals
over their n common years (n read from it and reported).

(a) PARAMETRIC BOOTSTRAP. D = D_MATS matrices R*_d = corrcoef of n draws from N(0, R_hat) (draw d:
default_rng(seed0_mats + d).standard_normal((n, 8)) @ chol(R_hat).T); for each, the joint law of
K under H0 and at h = 3, 4, 5 with R_PER replications (replications d R_PER .. (d + 1) R_PER - 1
of the hypothesis' stream). Reported: the pooled law over the D R_PER replications (E[K], P(K =
0), P(K = 1), P(K <= 1)) and, across the D matrices, the 5th and 95th percentiles (numpy,
linear) of the per-matrix P(K <= 1).

(b) ONE FACTOR. R_f = lambda lambda' + diag(1 - lambda_i^2), lambda = sqrt(mu_1) v_1 (the first
principal component of R_hat: its largest eigenvalue mu_1 and unit eigenvector v_1, signed so that
its sum is positive), so that R_f has a unit diagonal; any lambda_i^2 >= 1 is reported and would
stop the run (R_f then not positive definite). The same quantities with R_FACTOR replications
(--R).

THE CHECK, first (part b): the stored row (N8, H0, w 1, u0zero) of ppp_count_law.csv
recomputed from its own seeds (item joint|N8|H0|k1, R = 100,000) through this path: E[K], P(K = 0)
and the pmf equal to the stored strings. With another R (--R, --quick) the stored strings cannot
be reached: the check is then made on the head, the first R replications of the same item
drawn by this path equal to ppp_application.simulate_joint's, bit for bit.

SEEDS. From FIRST_POSITION on (positions()): (a) the matrices, then one stream per hypothesis; (b)
one stream per hypothesis; the items count|<part>|... of mlb/app_seeds.REGISTRY
(mlb/app_seeds_extra.csv), after the application's 1,793 items (asserted).

OUTPUTS (--out-dir, default output/replicate/steps/count_law_rhat): count_law_rhat_b.csv and
count_law_rhat_b.json (part b: the law per hypothesis; the run record, R_hat, the factor and the
check), count_law_rhat_a.csv and count_law_rhat_a.json (part a). The shipped results are
reference/application/count_law_rhat/ (parts a and b; the quick run of part b in quick/). The
supplement quotes both parts in Section S4.2.

QUICK (--quick, part b): R = QUICK_R (2,000) per hypothesis, the first replications of the same
seeds, the check on the head; into output/replicate/steps/count_law_rhat_quick, compared with
reference/application/count_law_rhat/quick/.

RESUMABLE: one checkpoint per unit under --work (default
output/replicate/steps/count_law_rhat_work/<fingerprint>); at most 8 processes.

    python mlb/count_law_rhat.py --part b [--jobs 8]      # the check and (b)
    python mlb/count_law_rhat.py --part b --quick [--jobs 8]
    python mlb/count_law_rhat.py --part a [--jobs 8]      # (a): about 20 minutes at 8
                                                          # processes; resumable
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
OUT = os.path.join(ROOT, "output", "replicate", "steps", "count_law_rhat")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "count_law_rhat_quick")
QUICK_R = 2000
FIRST_POSITION = 2668
D_MATS = 1000
R_PER = 2000
R_FACTOR = 100_000
CHUNK = 10_000
MATS_PER_JOB = 10
HYPS = ("H0", 3, 4, 5)
CHECK_ITEM = "joint|N8|H0|k1"
COMPUTE_FUNCTIONS = ("setup", "positions", "boot_matrix", "one_factor", "_job", "law", "main")
COMPUTE_PARAMETERS = ("FIRST_POSITION", "D_MATS", "R_PER", "R_FACTOR", "CHUNK", "MATS_PER_JOB", "HYPS",
                      "CHECK_ITEM")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py", "mlb/kernel_numba.py",
    "mlb/regime_events.py", "inputs/ppp_panel.csv", "inputs/ppp_sweep/sweep_gates.csv",
    "reference/application/main/cbar_half_configs.csv", "reference/application/main/ppp_null.csv",
    "reference/application/main/ppp_count_law.csv")]


def positions():
    out = {"a|matrices": FIRST_POSITION}
    for i, h in enumerate(HYPS):
        out[f"a|{h}"] = FIRST_POSITION + 1 + i
    for i, h in enumerate(HYPS):
        out[f"b|{h}"] = FIRST_POSITION + 1 + len(HYPS) + i
    return out


def setup():
    """The universe's currencies, R_hat, its years, the designs, phi_hat, the cvs and c per h."""
    D = PA.Data(REF)
    cur, years, Rh = D.rhat(PA.N8)
    assert list(cur) == list(PA.N8)
    null = {r["currency"]: r for r in PA.read_csv(os.path.join(REF, "ppp_null.csv")) if r["E"] == "1"}
    cvs = np.array([float(null[c]["cv_II"]) for c in cur])
    hyp = {}
    for h in HYPS:
        if h == "H0":
            cs = [0.0] * len(cur)
        else:
            assert all(D.cell("E", c)["band"][h]["guard"] == "ok" for c in cur)
            cs = [float(D.cell("E", c)["band"][h]["c"]) for c in cur]
        hyp[h] = cs
    return dict(cur=list(cur), years=[int(y) for y in years], n=len(years), Rh=Rh,
                bps=[tuple(D.conf[("E", c)]) for c in cur],
                phis=[tuple(float(v) for v in D.cell("E", c)["fit"]["phi"]) for c in cur], cvs=cvs, cs=hyp)


def boot_matrix(Rh, n, seed0, d):
    """R*_d: the correlation of n draws from N(0, R_hat)."""
    X = np.random.default_rng(seed0 + d).standard_normal((n, Rh.shape[0])) @ np.linalg.cholesky(Rh).T
    return np.corrcoef(X.T)


def one_factor(Rh):
    mu, V = np.linalg.eigh(Rh)
    v = V[:, -1] * (1.0 if V[:, -1].sum() > 0 else -1.0)
    lam = np.sqrt(mu[-1]) * v
    Rf = np.outer(lam, lam) + np.diag(1.0 - lam ** 2)
    return lam, Rf, float(mu[-1])


def _job(job):
    """One unit: (tag, rows of MZ_t), checkpointed. kind 'a': matrices d0..d1-1 of hypothesis h; kind
    'b' or 'check': replications r0..r1-1 of one correlation."""
    kind, h, lo, hi, seed0, mats_seed0, st, work, fp = job
    name = f"{kind}__{h}__{lo}-{hi}"
    path = os.path.join(work, name + ".npz")
    spec = repr((kind, h, lo, hi, seed0, mats_seed0))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return kind, h, lo, z["x"], True
        except Exception:  # a damaged checkpoint is computed again
            pass
    PA.kernels()
    cs = st["cs"][h]
    if kind == "a":
        parts = []
        for d in range(lo, hi):
            Rd = boot_matrix(st["Rh"], st["n"], mats_seed0, d)
            parts.append(PA._joint_chunk(tuple(st["bps"]), tuple(st["phis"]), tuple(cs), PA.CBAR,
                                         np.linalg.cholesky(Rd), "u0zero", np.zeros((1, 1)), tuple(),
                                         seed0, d * R_PER, (d + 1) * R_PER))
        x = np.stack(parts)
    else:
        R = st["Rh"] if kind == "check" else st["Rf"]
        x = PA._joint_chunk(tuple(st["bps"]), tuple(st["phis"]), tuple(cs), PA.CBAR, np.linalg.cholesky(R),
                            "u0zero", np.zeros((1, 1)), tuple(), seed0, lo, hi)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return kind, h, lo, x, False


def law(mz, cvs):
    Kc = (mz < cvs[None, :]).sum(axis=1)
    pmf = np.bincount(Kc, minlength=len(cvs) + 1) / len(Kc)
    return dict(EK=float(Kc.mean()), P0=float(pmf[0]), P1=float(pmf[1]), Ple1=float(pmf[:2].sum()),
                pmf="|".join(repr(float(v)) for v in pmf), R=int(len(Kc)),
                n_nan=int(np.sum(~np.isfinite(mz))))


def _run(jl, jobs, tag, t0):
    got = []
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_job, jl, chunksize=1), 1):
                got.append(g)
                if i % 20 == 0 or i == len(jl):
                    print(f"[count_law_rhat {tag}] {i}/{len(jl)} units, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_job(j) for j in jl]
    return got


def _write(path, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([PA.fmt(r.get(h, "")) for h in header])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


LAW_COLS = ["part", "hypothesis", "R", "EK", "P0", "P1", "Ple1", "pmf", "n_nan", "Ple1_p05_across_matrices",
            "Ple1_p95_across_matrices", "D", "R_per_matrix", "position", "seed0"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("a", "b"), required=True)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/count_law_rhat (count_law_rhat_quick with --quick)")
    ap.add_argument("--R", type=int, default=R_FACTOR,
                    help=f"part b: replications per hypothesis (default {R_FACTOR}); another R checks the "
                         "stored row on its head and needs an --out-dir other than the default")
    ap.add_argument("--quick", action="store_true", help=f"part b with R = {QUICK_R} per hypothesis (the same seeds)")
    a = ap.parse_args(argv)
    if a.quick:
        if a.part != "b":
            ap.error("--quick is part b's")
        if a.R not in (R_FACTOR, QUICK_R):
            ap.error(f"--quick runs R = {QUICK_R}; it takes no other --R")
        a.R = QUICK_R
    if a.part == "a" and a.R != R_FACTOR:
        ap.error("--R is part b's")
    a.out_dir = a.out_dir or (OUT_QUICK if a.quick else OUT)
    if a.R != R_FACTOR and os.path.normcase(os.path.realpath(a.out_dir)) == os.path.normcase(os.path.realpath(OUT)):
        ap.error("a run with another R needs an --out-dir other than the default")
    a.jobs = min(a.jobs, 8)
    assert len(A.ITEMS) == 1793, len(A.ITEMS)
    assert A.FIRST_FREE == 2790, A.FIRST_FREE
    t0 = time.time()
    fp = _resume.fingerprint(sys.modules[__name__], COMPUTE_FUNCTIONS, COMPUTE_PARAMETERS, FILES)
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "count_law_rhat_work", fp)
    os.makedirs(work, exist_ok=True)
    st = setup()
    lam, Rf, mu1 = one_factor(st["Rh"])
    st["Rf"] = Rf
    pos = positions()
    s0 = {k: A.BASE + A.STRIDE * v for k, v in pos.items()}
    assert all(A.seed0(f"count|{k}") == v for k, v in s0.items()), "positions not in the registry"
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"[count_law_rhat] part {a.part}; fingerprint {fp}; n = {st['n']}; positions {min(pos.values())}-"
          f"{max(pos.values())}; {a.jobs} processes; checkpoints in {work}", flush=True)
    if a.part == "b":
        rec = dict(fingerprint=fp, registry_items=len(A.ITEMS), currencies=st["cur"], n_years=st["n"],
                   years=[st["years"][0], st["years"][-1]], rhat="|".join(repr(float(v)) for v in st["Rh"].ravel()),
                   positions=[min(pos.values()), max(pos.values())], first_free_position=max(pos.values()) + 1)
        # the check: the stored (N8, H0, w 1, u0zero) row from its own seeds; with another R,
        # its first R replications against the application's own simulator
        full = a.R == R_FACTOR
        R_chk = PA.R_JOINT if full else a.R
        n_head = PA.HEAD_CHECK if full else R_chk
        jl = [("check", "H0", r0, min(r0 + CHUNK, R_chk), A.seed0(CHECK_ITEM), 0, st, work, fp)
              for r0 in range(0, R_chk, CHUNK)]
        got = sorted(_run(jl, a.jobs, "check", t0), key=lambda g: g[2])
        mz = np.concatenate([g[3] for g in got])
        L = np.linalg.cholesky(st["Rh"])
        head = PA.simulate_joint(st["bps"], st["phis"], [0.0] * 8, PA.CBAR, L, "u0zero", np.zeros((1, 1)), [],
                                 A.seed0(CHECK_ITEM), n_head, 1)
        assert PA.same(mz[:n_head], head)
        if full:
            st_ = PA.k_stats(mz, st["cvs"], 1)
            ref = [r for r in PA.read_csv(os.path.join(REF, "ppp_count_law.csv"))
                   if (r["universe"], r["h"], r["w"], r["arm"]) == ("N8", "H0", "1", "u0zero")][0]
            got_s = dict(EK=PA.fmt(st_["EK"]), P0=PA.fmt(st_["P0"]),
                         pmf="|".join(repr(float(v)) for v in st_["pmf"]))
            diffs = {k: (ref[k], v) for k, v in got_s.items() if ref[k] != v}
            rec["check_printed_row"] = dict(item=CHECK_ITEM, R=R_chk, fields=list(got_s), differences=diffs)
        else:
            diffs = {}
            rec["check_printed_row"] = dict(
                item=CHECK_ITEM, R=R_chk, mode=f"head: the first {R_chk} replications against "
                                               "ppp_application.simulate_joint, bit for bit", equal=True)
        if diffs:
            with open(os.path.join(a.out_dir, "count_law_rhat_b.json"), "w", encoding="utf-8", newline="\n") as fh:
                json.dump(dict(rec, stopped="the printed row is not reproduced"), fh, indent=1)
            print(f"[count_law_rhat] the stored row is NOT reproduced: {diffs}", flush=True)
            return 2
        rec["one_factor"] = dict(mu1=mu1, lam="|".join(repr(float(v)) for v in lam),
                                 lam2_max=float(np.max(lam ** 2)), any_lam2_ge1=bool(np.any(lam ** 2 >= 1.0)),
                                 Rf="|".join(repr(float(v)) for v in Rf.ravel()),
                                 Rf_min_eig=float(np.linalg.eigvalsh(Rf)[0]))
        if np.any(lam ** 2 >= 1.0):
            raise SystemExit(f"one factor: lambda_i^2 >= 1 ({lam ** 2}); R_f is not a correlation matrix")
        jl = [("b", h, r0, min(r0 + CHUNK, a.R), s0[f"b|{h}"], 0, st, work, fp)
              for h in HYPS for r0 in range(0, a.R, CHUNK)]
        got = _run(jl, a.jobs, "b", t0)
        rows = []
        for h in HYPS:
            mz = np.concatenate([g[3] for g in sorted([g for g in got if g[1] == h], key=lambda g: g[2])])
            assert PA.same(mz[:PA.HEAD_CHECK], PA.simulate_joint(
                st["bps"], st["phis"], st["cs"][h], PA.CBAR, np.linalg.cholesky(Rf), "u0zero", np.zeros((1, 1)), [],
                s0[f"b|{h}"], PA.HEAD_CHECK, 1))
            rows.append(dict(part="b", hypothesis=h, position=pos[f"b|{h}"], seed0=s0[f"b|{h}"], **law(mz, st["cvs"])))
        _write(os.path.join(a.out_dir, "count_law_rhat_b.csv"), LAW_COLS, rows)
        rec.update(R=a.R, chunks_read_from_checkpoints=sum(1 for g in got if g[4]), jobs=a.jobs,
                   wall_seconds=time.time() - t0)
        with open(os.path.join(a.out_dir, "count_law_rhat_b.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
            fh.write("\n")
        print(f"[count_law_rhat] wrote part b; {rec['wall_seconds']:.0f} s", flush=True)
        return 0
    # part a
    jl = [("a", h, d0, min(d0 + MATS_PER_JOB, D_MATS), s0[f"a|{h}"], s0["a|matrices"], st, work, fp)
          for h in HYPS for d0 in range(0, D_MATS, MATS_PER_JOB)]
    got = _run(jl, a.jobs, "a", t0)
    rows = []
    for h in HYPS:
        x = np.concatenate([g[3] for g in sorted([g for g in got if g[1] == h], key=lambda g: g[2])])  # (D, R_PER, 8)
        assert x.shape == (D_MATS, R_PER, 8)
        R0 = boot_matrix(st["Rh"], st["n"], s0["a|matrices"], 0)
        assert PA.same(x[0, :PA.HEAD_CHECK], PA.simulate_joint(
            st["bps"], st["phis"], st["cs"][h], PA.CBAR, np.linalg.cholesky(R0), "u0zero", np.zeros((1, 1)), [],
            s0[f"a|{h}"], PA.HEAD_CHECK, 1))
        per = np.array([law(x[d], st["cvs"])["Ple1"] for d in range(D_MATS)])
        rows.append(dict(part="a", hypothesis=h, D=D_MATS, R_per_matrix=R_PER, position=pos[f"a|{h}"],
                         seed0=s0[f"a|{h}"], Ple1_p05_across_matrices=float(np.percentile(per, 5)),
                         Ple1_p95_across_matrices=float(np.percentile(per, 95)),
                         **law(x.reshape(-1, 8), st["cvs"])))
    _write(os.path.join(a.out_dir, "count_law_rhat_a.csv"), LAW_COLS, rows)
    rec = dict(fingerprint=fp, registry_items=len(A.ITEMS), n_years=st["n"], D=D_MATS, R_per_matrix=R_PER,
               positions=[min(pos.values()), max(pos.values())], matrices_position=pos["a|matrices"],
               chunks_read_from_checkpoints=sum(1 for g in got if g[4]), jobs=a.jobs, wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "count_law_rhat_a.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[count_law_rhat] wrote part a; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
