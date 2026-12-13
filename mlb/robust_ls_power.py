#!/usr/bin/env python3
"""The power of the robust level-shift tests at T = 52, on the designs of the PPP application
(Section S4.5 of the supplement; Section 6.4 of the article quotes it: the unit-root noise at
kappa = 0 and 1; the rows at kappa = 2 and with the AR(1) noise are not quoted in the texts).

DGP, for each of the nine candidates: q_t = sum_j kappa delta_j DU_{j,t} + u_t, t0 = 0..51, DU_{j,t}
= 1{t0 >= b_j} with b_j the design-E break positions of the currency (break_pos: the number of
pre-break observations, mlb/ppp_sieve's convention), delta_j = the signed difference of consecutive
regime means (regime_means[j + 1] - regime_means[j] of reference/application/main/
series_summary.json), kappa in KAPPAS = (0, 1, 2) (kappa = 0 is the size). Noise:
  (a) "unit_root": a unit root whose first difference follows the currency's sieve (phi_hat of its
      E cell) with the innovation variance of the sieve fit (s2 of ppp_sieve.sieve_fit): u =
      make_gen_arp(T, BURN, 0, phi_hat, sigma eps), u_0 = 0 (the application's start; the AR
      nuisance burnt in BURN = 100 periods);
  (b) "ar1_hl4": a stationary AR(1) in levels with alpha = ppp_sieve.alpha_h(4) = 0.5^(1/4)
      (0.8409, a half-life of four years) and the same innovation variance, the start drawn from its
      stationary law: u_0 = sigma z / sqrt(1 - alpha^2), u_t = alpha u_{t-1} + sigma e_t.
  Replication r of (currency, noise): g = default_rng(seed0 + r); (a) eps = g.standard_normal(T +
  BURN); (b) e = g.standard_normal(T), then z = g.standard_normal(). The same u serves the three
  kappa (common random numbers).

TESTS, exactly the calls of mlb/robust_level_shift.run on a series x = q:
  * Harvey, Leybourne and Taylor (2010), level_shifts.hlt_test(x, w, k_max, SEL_K) at the windows
    0.15 and 0.10 (k_max = level_shifts.k_max_rule(52)): a break detected iff nb_U > 0 (the
    union, robust_level_shift's "series with U break"), its dates brk_dates_U;
  * Carrion-i-Silvestre and Gadea (2023), both dating strategies (joint: gssr 1; one at a time: 0),
    trimming 0.15, m_max 5: the union tests of zero breaks, level_shifts.ftest_0_m_max and
    ftest_union_decisions, UDmax_U and WDmax_U at 5% (no dates: a test of zero breaks); the
    sequential procedure (multiple_breaks_joint or _one_at_a_time, multiple_breaks_inference,
    locate_breaks_bp), the union counts F_Ua and F_Ub at 5% and at 10% (robust_level_shift's
    "sequential union"), a break detected iff the count > 0, its dates the count's break points.
  Dates are T_B, the last observation of the old regime (1-based); a detected date is within one
  year of the true break j iff |T_B - b_j| <= 1 (b_j = T_B of the true break).

RECORDED per (currency, noise, kappa, test): the frequency of detecting at least one break and, for
each true break j of the design, the frequency of detecting a break within one year of it; binomial
standard errors. R = R_DEFAULT per (currency, noise) (se <= 0.01 for every frequency when R >= 2,500).

SEEDS. One position per (currency, noise) from FIRST_POSITION on (positions()): the items
rlspower|<cur>|<noise> of mlb/app_seeds.REGISTRY (mlb/app_seeds_extra.csv), after the
application's 1,793 items (asserted).

OUTPUTS (--out-dir, default output/replicate/steps/robust_ls_power): robust_ls_power.csv (one row
per currency, noise, kappa, test and quantity) and robust_ls_power.json (the run record).

QUICK (--quick): R = QUICK_R (10) per (currency, noise), the first replications of the same
seeds, through the whole pipeline, into output/replicate/steps/robust_ls_power_quick; compared
with reference/application/robust_ls_power/quick/. --R n does the same with n (an --out-dir
other than the default).

RESUMABLE: one checkpoint per (currency, noise, chunk of CHUNK replications) under --work (default
output/replicate/steps/robust_ls_power_work/<fingerprint>); at most 8 processes.

    python mlb/robust_ls_power.py [--R 2500] [--jobs 8]
    python mlb/robust_ls_power.py --quick [--jobs 8]
    python mlb/robust_ls_power.py --measure-cost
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
from mlb import level_shifts as LS  # noqa: E402
from mlb import ppp_application as PA  # noqa: E402
from mlb import ppp_sieve as S  # noqa: E402
from mlb import robust_level_shift as RL  # noqa: E402

REF = os.path.join(ROOT, "reference", "application", "main")
SUMMARY = os.path.join(REF, "series_summary.json")
OUT = os.path.join(ROOT, "output", "replicate", "steps", "robust_ls_power")
OUT_QUICK = os.path.join(ROOT, "output", "replicate", "steps", "robust_ls_power_quick")
QUICK_R = 10
FIRST_POSITION = 2677
R_DEFAULT = 2500
CHUNK = 50
KAPPAS = (0, 1, 2)
NOISES = ("unit_root", "ar1_hl4")
ALPHA_B = S.alpha_h(4)
TESTS = ("HLT_w0.15", "HLT_w0.10", "CISG_UDmax_U_05_joint", "CISG_WDmax_U_05_joint", "CISG_UDmax_U_05_one_at_time",
         "CISG_WDmax_U_05_one_at_time", "CISG_seq_F_Ua_05_joint", "CISG_seq_F_Ub_05_joint", "CISG_seq_F_Ua_10_joint",
         "CISG_seq_F_Ub_10_joint", "CISG_seq_F_Ua_05_one_at_time", "CISG_seq_F_Ub_05_one_at_time",
         "CISG_seq_F_Ua_10_one_at_time", "CISG_seq_F_Ub_10_one_at_time")
COMPUTE_FUNCTIONS = ("setup", "positions", "noise", "detect", "chunk", "_unit", "main")
COMPUTE_PARAMETERS = ("FIRST_POSITION", "R_DEFAULT", "CHUNK", "KAPPAS", "NOISES", "ALPHA_B", "TESTS")
FILES = [os.path.join(ROOT, *p.split("/")) for p in (
    "mlb/ppp_application.py", "mlb/ppp_sieve.py", "mlb/app_seeds.py", "mlb/ppp_ar_null.py", "mlb/kernel_numba.py",
    "mlb/level_shifts.py", "mlb/robust_level_shift.py", "mlb/regime_events.py", "inputs/ppp_panel.csv",
    "inputs/ppp_sweep/sweep_gates.csv", "reference/application/main/cbar_half_configs.csv",
    "reference/application/main/series_summary.json")] + sorted(
    os.path.join(ROOT, "inputs", "level_shift_cv", f) for f in os.listdir(os.path.join(ROOT, "inputs", "level_shift_cv")))


def positions():
    return {f"rlspower|{c}|{nz}": FIRST_POSITION + 2 * i + j for i, c in enumerate(A.CANDIDATES)
            for j, nz in enumerate(NOISES)}


def setup():
    """{currency: dict(bp, delta, phi, sigma)} from the application's data side and series_summary.json."""
    D = PA.Data(REF)
    with open(SUMMARY, encoding="utf-8") as fh:
        ss = json.load(fh)["currencies"]
    out = {}
    for c in A.CANDIDATES:
        x = D.cell("E", c)
        rm = ss[c]["regime_means"]
        assert len(rm) == len(x["bp"]) + 1 and [int(t) for t in ss[c]["tau"]] == list(D.taus[("E", c)])
        assert x["fit"]["stationary"]
        out[c] = dict(bp=tuple(int(b) for b in x["bp"]), delta=tuple(float(rm[j + 1] - rm[j]) for j in range(len(rm) - 1)),
                      phi=tuple(float(v) for v in x["fit"]["phi"]), sigma=float(np.sqrt(x["fit"]["s2"])))
    return out


def noise(nz, phi, sigma, seed0, r):
    g = np.random.default_rng(seed0 + r)
    if nz == "unit_root":
        _K, gen = PA.kernels()
        eps = g.standard_normal(PA.T + PA.BURN)
        return gen(PA.T, PA.BURN, 0.0, np.asarray(phi, dtype=np.float64), sigma * eps)
    e = g.standard_normal(PA.T)
    z = g.standard_normal()
    u0 = sigma * z / np.sqrt(1.0 - ALPHA_B ** 2)
    return PA.gen_levels_nb(PA.T, 0, np.array([ALPHA_B]), np.array([u0]), sigma * e)


def detect(x, bp):
    """{test: (detected, [within one year of b_j for j])} for one series."""
    t = len(x)
    k_max = LS.k_max_rule(t)
    years = np.arange(1, t + 1)       # dates as positions: T_B itself

    def near(tbs):
        tbs = [int(v) for v in tbs]
        return [int(any(abs(tb - b) <= 1 for tb in tbs)) for b in bp]

    out = {}
    for w in (0.15, 0.10):
        h = LS.hlt_test(x, w, k_max, RL.SEL_K)
        n = int(h["nb_U"])
        out[f"HLT_w{w:.2f}"] = (int(n > 0), near(np.asarray(h["brk_dates_U"]).ravel()[:n] if n else []))
    for st, gssr in RL.STRATEGIES:
        f = LS.ftest_0_m_max(x, RL.M_MAX, RL.TRIM, gssr)
        rud, rwd = LS.ftest_union_decisions(f)
        out[f"CISG_UDmax_U_05_{st}"] = (int(rud[1]), None)
        out[f"CISG_WDmax_U_05_{st}"] = (int(rwd[1]), None)
        if gssr == 1:
            s = LS.multiple_breaks_joint(x, RL.M_MAX, RL.TRIM)
            held = s["datevec"]
        else:
            s = LS.multiple_breaks_one_at_a_time(x, RL.M_MAX, RL.TRIM)
            held = s["mat_Tbe"]
        counts, _ = LS.multiple_breaks_inference(s["mat_BP_1"], s["mat_BP_1_mod_a"], s["mat_BP_1_mod_b"],
                                                 s["mat_BP_0"], held, t, RL.TRIM)
        _dates, pos = LS.locate_breaks_bp(counts, s["mat_Tbe"], s["mat_Tbe_mod_a"], s["mat_Tbe_mod_b"], RL.M_MAX,
                                          years)
        for name in ("F_Ua", "F_Ub"):
            si = LS.CISG_STATISTICS.index(name)
            for lv, level in enumerate(LS.CISG_LEVELS):
                k = int(counts[name][lv])
                out[f"CISG_seq_{name}_{level}_{st}"] = (int(k > 0), near(pos[:k, si, lv] if k else []))
    assert set(out) == set(TESTS)
    return out


def chunk(c, nz, st, seed0, r0, r1):
    """(r1 - r0, kappas, tests, 1 + m): detected, then within one year of each true break."""
    bp, delta = st["bp"], st["delta"]
    m = len(bp)
    t0 = np.arange(PA.T)
    shift = sum(d * (t0 >= b).astype(float) for d, b in zip(delta, bp))
    out = np.zeros((r1 - r0, len(KAPPAS), len(TESTS), 1 + m), dtype=np.int8)
    for i, r in enumerate(range(r0, r1)):
        u = noise(nz, st["phi"], st["sigma"], seed0, r)
        for k, kap in enumerate(KAPPAS):
            res = detect(kap * shift + u, bp)
            for j, tst in enumerate(TESTS):
                d, nr = res[tst]
                out[i, k, j, 0] = d
                if nr is not None:
                    out[i, k, j, 1:] = nr
                else:
                    out[i, k, j, 1:] = -1          # not applicable (no dates)
    return out


def _unit(job):
    c, nz, st, R, r0, r1, seed0, work, fp = job
    path = os.path.join(work, f"rlspower__{c}__{nz}__R{R}__r{r0}-{r1}.npz")
    spec = repr((c, nz, st["bp"], st["delta"], st["phi"], st["sigma"], seed0))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if str(z["fp"]) == fp and str(z["spec"]) == spec:
                    return c, nz, r0, z["x"], True
        except Exception:  # a damaged checkpoint is computed again
            pass
    x = chunk(c, nz, st, seed0, r0, r1)
    buf = io.BytesIO()
    np.savez(buf, x=x, fp=fp, spec=spec)
    _resume._sync_write(path, buf.getvalue())
    return c, nz, r0, x, False


COLS = ["currency", "noise", "kappa", "test", "quantity", "break_pos", "delta", "R", "frequency", "se", "position",
        "seed0"]


def measure_cost(n=4):
    st = setup()
    chunk("AUD", "unit_root", st["AUD"], 12345, 0, 1)
    t0 = time.perf_counter()
    chunk("GBP", "unit_root", st["GBP"], 12345, 0, n)
    chunk("GBP", "ar1_hl4", st["GBP"], 12345, 0, n)
    return {"seconds_per_replication_3_kappas": (time.perf_counter() - t0) / (2 * n)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--R", type=int, default=R_DEFAULT)
    ap.add_argument("--work", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/robust_ls_power (robust_ls_power_quick with --quick)")
    ap.add_argument("--quick", action="store_true", help=f"R = {QUICK_R} per (currency, noise) (the same seeds)")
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
    work = a.work or os.path.join(ROOT, "output", "replicate", "steps", "robust_ls_power_work", fp)
    os.makedirs(work, exist_ok=True)
    st = setup()
    pos = positions()
    assert all(A.seed0(it) == A.BASE + A.STRIDE * p for it, p in pos.items()), "positions not in the registry"
    jl = [(c, nz, st[c], a.R, r0, min(r0 + CHUNK, a.R), A.BASE + A.STRIDE * pos[f"rlspower|{c}|{nz}"], work, fp)
          for c in A.CANDIDATES for nz in NOISES for r0 in range(0, a.R, CHUNK)]
    print(f"[robust_ls_power] fingerprint {fp}; R = {a.R}; positions {min(pos.values())}-{max(pos.values())}; "
          f"{len(jl)} units; {a.jobs} processes; checkpoints in {work}", flush=True)
    got = []
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, g in enumerate(pool.imap_unordered(_unit, jl, chunksize=1), 1):
                got.append(g)
                if i % 20 == 0 or i == len(jl):
                    print(f"[robust_ls_power] {i}/{len(jl)} units, {time.time() - t0:.0f} s", flush=True)
    else:
        got = [_unit(j) for j in jl]
    parts = {}
    for c, nz, r0, x, _res in got:
        parts.setdefault((c, nz), []).append((r0, x))
    rows = []
    for c in A.CANDIDATES:
        s = st[c]
        for nz in NOISES:
            x = np.concatenate([v for _r0, v in sorted(parts[(c, nz)], key=lambda t: t[0])])
            s0 = A.BASE + A.STRIDE * pos[f"rlspower|{c}|{nz}"]
            assert x.shape[0] == a.R and np.array_equal(x[:2], chunk(c, nz, s, s0, 0, 2))
            for k, kap in enumerate(KAPPAS):
                for j, tst in enumerate(TESTS):
                    qs = [("detect_any", "")] + ([] if x[0, k, j, 1] < 0 else
                                                [(f"within_1y_of_break_{i + 1}", str(b)) for i, b in enumerate(s["bp"])])
                    for qi, (qn, b) in enumerate(qs):
                        f = float(np.mean(x[:, k, j, qi]))
                        rows.append(dict(currency=c, noise=nz, kappa=kap, test=tst, quantity=qn, break_pos=b or
                                         "|".join(map(str, s["bp"])), delta="|".join(repr(d) for d in s["delta"]),
                                         R=a.R, frequency=f, se=float(np.sqrt(f * (1 - f) / a.R)),
                                         position=pos[f"rlspower|{c}|{nz}"], seed0=s0))
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in rows:
        w.writerow([PA.fmt(r[c]) for c in COLS])
    with open(os.path.join(a.out_dir, "robust_ls_power.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(fingerprint=fp, registry_items=len(A.ITEMS), positions=[min(pos.values()), max(pos.values())],
               first_free_position=max(pos.values()) + 1, R=a.R, jobs=a.jobs, alpha_b=ALPHA_B,
               sigma={c: st[c]["sigma"] for c in A.CANDIDATES},
               chunks_read_from_checkpoints=sum(1 for g in got if g[4]), wall_seconds=time.time() - t0)
    with open(os.path.join(a.out_dir, "robust_ls_power.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[robust_ls_power] wrote {a.out_dir}; {rec['wall_seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
