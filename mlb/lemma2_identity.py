#!/usr/bin/env python3
"""The finite-sample identity of the GLS estimate of the constant (Lemma 2 of the
article, on the weight omega_T, Section 3.2), in exact rational arithmetic. The weights
are printed in Sections 1 and 3.2 of the article, the squared length of the constant's
tail in Section 3.1, and the normal equation of a level dummy in Section 3.2 and
Section S2.3 of the supplement.

With the constant alone, quasi-differencing at abar = 1 + cbar/T with the first row kept
(z = (1, kappa/T, ..., kappa/T)', kappa = -cbar > 0, y^abar = (y_1, y_2 - abar y_1, ...,
y_T - abar y_{T-1})'), the GLS estimate theta_hat(cbar) = z'y^abar / z'z satisfies, for
every sample y_1..y_T,

    theta_hat = omega_T ybar + (1 - omega_T) (y_1 + (kappa/T) y_T) / (1 + kappa/T),
    omega_T   = kappa^2 T / (T^2 + kappa^2 (T - 1)).

And for regressor j of Model LB (tau_0 = 0 for the constant; y_0 := 0), with z_j the
quasi-differenced dummy 1{t > tau_j} (mlb/lemma1_bounds.scaled_columns, exact):

    z_j' y^abar = (y_{tau_j+1} - abar y_{tau_j}) + (kappa/T)(y_T - y_{tau_j+1})
                  + (kappa^2/T^2) sum_{t=tau_j+1}^{T-1} y_t .

Checked (fractions.Fraction, nothing rounded) on:
  * the edge-case designs of mlb/lemma1_bounds.FIXED (T = 2 included), every cbar of
    lemma1_bounds.CBARS and of the table below, with integer samples;
  * N_RANDOM random designs: T uniform on {2..80}, m uniform on {0..min(5, T-1)}, distinct
    dates, cbar from the same list, y_t integers uniform on [-50, 50]. The draws use
    random.Random(SEED); SEED = BASE + STRIDE * 1937 (mlb/app_seeds' rule): position
    1937 of mlb/app_seeds.REGISTRY, the item "lemma2|random.Random(SEED): the checks'
    draws" of mlb/app_seeds_extra.csv.
The table: omega_T for cbar in {-7, -13.5, -21.7} and T in {45, 50, 52, 60, 80, 100,
150, 200, 300, 400}, exact (p/q) and as a float.
Two closed forms (closed_forms in lemma2_identity.json), each checked exactly:
  * the squared length of the tail of the quasi-differenced constant at cbar = -7 and
    T = 50 (Section 3.1), cbar^2 (T - 1)/T^2 of Lemma 1, equal to z'z - 1 for the
    column z of mlb/lemma1_bounds.scaled_columns and to kappa^2/(omega_T T) - 1;
  * the bound of Section 3.2: omega_T >= 1/2 if and only if
    T <= {kappa^2 + kappa (kappa^2 + 4)^(1/2)}/2, the positive root of
    T^2 - kappa^2 T - kappa^2 (the equivalence checked at every T from 1 to 400), and the
    bound lies strictly between cbar^2 + 1 - cbar^-2 and cbar^2 + 1; for each cbar of the
    table.

Outputs (output/replicate/steps/lemma2_identity/, or --out-dir; --quick, the same
computation, writes to output/replicate/steps/lemma2_identity_quick/):
lemma2_identity.json (the counts of designs and checks, all passing, the seed and
position, and the two closed forms) and lemma2_omega.csv; the reference results are in reference/theory/lemma2/.
The exit status is 1 if any check fails.

    python mlb/lemma2_identity.py [--out-dir D]
    python mlb/lemma2_identity.py --quick

Exact; about a second.
"""
import argparse
import csv
import io
import json
import math
import os
import random
import sys
import time
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mlb import app_seeds as A  # noqa: E402
from mlb import lemma1_bounds as L1  # noqa: E402

OUT = os.path.join(ROOT, "output", "replicate", "steps", "lemma2_identity")
QUICK_OUT = os.path.join(ROOT, "output", "replicate", "steps", "lemma2_identity_quick")
POSITION = 1937
SEED = A.BASE + A.STRIDE * POSITION
N_RANDOM = 2000
CBARS_TABLE = (Fraction(-7), Fraction(-27, 2), Fraction(-217, 10))
T_TABLE = (45, 50, 52, 60, 80, 100, 150, 200, 300, 400)
CBARS = tuple(dict.fromkeys(tuple(L1.CBARS) + CBARS_TABLE))
TAIL_CBAR, TAIL_T = Fraction(-7), 50


def omega(T, cbar):
    k = -cbar
    return k * k * T / (T * T + k * k * (T - 1))


def yabar(y, abar):
    return [y[0]] + [y[t] - abar * y[t - 1] for t in range(1, len(y))]


def theta_hat(y, cbar):
    T = len(y)
    k = -cbar
    z = [Fraction(1)] + [k / T] * (T - 1)
    ya = yabar(y, 1 + cbar / T)
    return sum(a * b for a, b in zip(z, ya)) / sum(a * a for a in z)


def lemma2_rhs(y, cbar):
    T = len(y)
    k = -cbar
    w = omega(T, cbar)
    ybar = Fraction(sum(y), T)
    return w * ybar + (1 - w) * (y[0] + k / T * y[-1]) / (1 + k / T)


def zj_y_rhs(y, cbar, tau):
    """(y_{tau+1} - abar y_tau) + (kappa/T)(y_T - y_{tau+1}) + (kappa^2/T^2) sum."""
    T = len(y)
    k = -cbar
    abar = 1 + cbar / T
    yy = [Fraction(0)] + list(y)                   # yy[t] = y_t, y_0 = 0
    first = yy[tau + 1] - abar * yy[tau]
    return first + k / T * (yy[T] - yy[tau + 1]) + k * k / (T * T) * sum(yy[tau + 1:T])


def check(T, taus, cbar, y):
    """{check: bool} on one design and sample."""
    y = [Fraction(v) for v in y]
    ok = {"theta": theta_hat(y, cbar) == lemma2_rhs(y, cbar)}
    s, cols = L1.scaled_columns(T, tuple(taus), cbar)
    ya = yabar(y, 1 + cbar / T)
    good = True
    for tau, col in zip((0,) + tuple(taus), cols):
        lhs = sum(Fraction(c, s) * v for c, v in zip(col, ya))
        good &= lhs == zj_y_rhs(y, cbar, tau)
    ok["zj"] = good
    return ok


def tail_sq(T, cbar):
    """(cbar^2 (T - 1)/T^2, ok): the squared length of the tail of the quasi-differenced
    constant (Lemma 1), checked equal to z'z - 1 and to kappa^2/(omega_T T) - 1."""
    k = -cbar
    v = k * k * (T - 1) / Fraction(T * T)
    s, cols = L1.scaled_columns(T, (), cbar)
    zz = sum(Fraction(c, s) ** 2 for c in cols[0])
    return v, zz - 1 == v == k * k / (omega(T, cbar) * T) - 1


def half_weight_bound(cbar):
    """(bound, ok): omega_T >= 1/2 if and only if T <= {kappa^2 + kappa (kappa^2 + 4)^(1/2)}/2;
    ok is the equivalence at T = 1..T_TABLE[-1] and cbar^2 + 1 - cbar^-2 < bound < cbar^2 + 1,
    both exact (the bound is the positive root of q(T) = T^2 - kappa^2 T - kappa^2)."""
    k = -cbar
    k2 = k * k

    def q(x):
        return x * x - k2 * x - k2
    ok = all((omega(T, cbar) >= Fraction(1, 2)) == (q(T) <= 0) for T in range(1, T_TABLE[-1] + 1))
    ok = ok and k2 / 2 < k2 + 1 - 1 / k2 and q(k2 + 1 - 1 / k2) < 0 < q(k2 + 1)
    return (float(k2) + float(k) * math.sqrt(float(k2) + 4)) / 2, ok


def designs():
    rng = random.Random(SEED)
    out = []
    for T, taus, cb in L1.FIXED:
        for c in CBARS:
            out.append((T, tuple(taus), c, [rng.randint(-50, 50) for _ in range(T)]))
    for _ in range(N_RANDOM):
        T = rng.randint(2, 80)
        m = rng.randint(0, min(5, T - 1))
        taus = tuple(sorted(rng.sample(range(1, T), m)))
        c = CBARS[rng.randrange(len(CBARS))]
        out.append((T, taus, c, [rng.randint(-50, 50) for _ in range(T)]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None,
                    help="default output/replicate/steps/lemma2_identity (_quick with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="the whole computation (exact, about a second) into the quick folder")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = QUICK_OUT if a.quick else OUT
    assert POSITION >= 1937 and len(A.ITEMS) == 1793
    assert A.FIRST_FREE == 2790
    assert A.REGISTRY[POSITION].startswith("lemma2|"), A.REGISTRY[POSITION]
    t0 = time.time()
    ds = designs()
    n = {"theta": 0, "zj": 0}
    fails = []
    for T, taus, c, y in ds:
        ok = check(T, taus, c, y)
        for k, v in ok.items():
            n[k] += int(v)
            if not v:
                fails.append(dict(T=T, taus=list(taus), cbar=str(c), check=k))
    rows = []
    for c in CBARS_TABLE:
        for T in T_TABLE:
            w = omega(T, c)
            rows.append(dict(cbar=str(c), cbar_float=repr(float(c)), T=T,
                             omega_exact=f"{w.numerator}/{w.denominator}", omega=repr(float(w))))
    os.makedirs(a.out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(os.path.join(a.out_dir, "lemma2_omega.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    rec = dict(n_designs=len(ds), n_fixed=len(L1.FIXED) * len(CBARS), n_random=N_RANDOM,
               cbars=[str(c) for c in CBARS], passed=n, failures=fails, seed=SEED,
               seed_position=POSITION,
               identity="theta_hat = omega ybar + (1 - omega)(y_1 + (kappa/T) y_T)/(1 + kappa/T)",
               zj="z_j'y^abar = (y_{tau+1} - abar y_tau) + (kappa/T)(y_T - y_{tau+1}) + "
                  "(kappa^2/T^2) sum_{t=tau+1}^{T-1} y_t")
    tv, tok = tail_sq(TAIL_T, TAIL_CBAR)
    bounds = [(c, *half_weight_bound(c)) for c in CBARS_TABLE]
    if not tok:
        fails.append(dict(T=TAIL_T, cbar=str(TAIL_CBAR), check="tail_sq"))
    fails += [dict(cbar=str(c), check="half_weight_bound") for c, _b, ok in bounds if not ok]
    rec["failures"] = fails
    rec["closed_forms"] = dict(
        tail_sq=dict(formula="cbar^2 (T-1)/T^2 (Lemma 1): the squared length of the tail of the "
                             "quasi-differenced constant; equal to z'z - 1 and to "
                             "kappa^2/(omega_T T) - 1",
                     cbar=str(TAIL_CBAR), T=TAIL_T, exact=f"{tv.numerator}/{tv.denominator}",
                     value=float(tv), passed=tok),
        half_weight_bound=dict(formula="{kappa^2 + kappa (kappa^2 + 4)^(1/2)}/2: omega_T >= 1/2 "
                                       "if and only if T <= bound (checked at T = 1..400); "
                                       "cbar^2 + 1 - cbar^-2 < bound < cbar^2 + 1",
                               values=[dict(cbar=str(c), cbar_float=float(c), bound=b, passed=ok)
                                       for c, b, ok in bounds]))
    with open(os.path.join(a.out_dir, "lemma2_identity.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[lemma2_identity] {len(ds)} designs: theta {n['theta']}, z_j {n['zj']} pass; "
          f"{len(fails)} failures; {time.time() - t0:.1f} s")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
