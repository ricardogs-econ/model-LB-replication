"""The five M statistics of Model LB on a series: a user function, and their asymptotic
critical values.

    m_statistics(y, break_dates, cbar=-7.0, kmax=12)
        MZ_alpha, MSB, MZ_t, P_T and MPT of the series y with level shifts at the dates
        given, GLS-detrended at cbar, with the long-run variance s2_AR whose order is
        selected by the MAIC (k <= kmax), and the MAIC lag itself.
    asymptotic_critical_values()
        the asymptotic 1%, 5% and 10% critical values of the five statistics.

Model LB: y_t = Z_t' theta + u_t, Z_t = [1, DU_{1,t}, ..., DU_{m,t}], DU_{j,t} =
1{t > tau_j} (t = 1, ..., T); the test of a unit root in u against a stationary
alternative. Every statistic rejects the unit root for SMALL values (very negative for
MZ_alpha and MZ_t; small and positive for MSB, P_T and MPT): reject when the statistic is
below the critical value.

The computation is the package's kernel (mlb/kernel_numba.py), called exactly as the
size Monte Carlo of the asymptotic critical values with the MAIC calls it:
build_z_nb(T, tau) for the design; mstats_nb(y, Z, cbar, 1, kmax) for the statistics
(code 1: s2_AR on the GLS-detrended series, at the order that the MAIC selects on the
OLS-detrended series, Perron and Qu 2007); maic_select_k_nb(ols_detrend_nb(y, Z), kmax)
for the lag, the order that mstats_nb uses. This module adds argument checks and no
computation of its own.

The break dates are integers in 1..T-1 (the last period of the first regime of each
break); mlb/break_dates.break_dates(T, lambdas) gives them from break fractions,
tau_j = floor(lambda_j T).

Example (from the package root):

    import numpy as np
    from mlb.lb_tests import m_statistics, asymptotic_critical_values
    y = np.cumsum(np.random.default_rng(1).standard_normal(100))
    s = m_statistics(y, [50])
    cv = asymptotic_critical_values()
    reject_5 = s["P_T"] < cv["P_T"][5]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from mlb import kernel_numba as KN  # noqa: E402

STATISTICS = ("MZ_alpha", "MSB", "MZ_t", "P_T", "MPT")     # the order of mstats_nb's output
LEVELS = (1, 5, 10)
_ASY = {"MZ_alpha": (-13.8, -8.1, -5.7), "MSB": (0.174, 0.233, 0.275),
        "MZ_t": (-2.58, -1.98, -1.62), "P_T": (1.99, 3.26, 4.48), "MPT": (1.78, 3.17, 4.45)}


def m_statistics(y, break_dates, cbar=-7.0, kmax=12):
    """The five M statistics of Model LB on the series y.

    y            the observed series y_1, ..., y_T (one-dimensional, finite);
    break_dates  the m break dates tau_1 < ... < tau_m, integers in 1..T-1 (empty for no
                 break): the level dummy DU_{j,t} = 1{t > tau_j};
    cbar         the noncentrality parameter of GLS detrending (negative; the package's -7 by default):
                 the quasi-difference is 1 + cbar / T;
    kmax         the largest lag of the MAIC (a non-negative integer, 12 by default).

    Returns a dict: MZ_alpha, MSB, MZ_t, P_T and MPT (floats; each rejects the unit root
    for small values, see asymptotic_critical_values), and maic_lag, the order k of the
    autoregressive long-run variance s2_AR that the MAIC selected on the OLS-detrended
    series. Raises ValueError on invalid arguments, and when the kernel reports a
    degenerate draw (ok = 0: a non-finite GLS fit or a zero sum of squares).
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"y must be one-dimensional, not of shape {y.shape}")
    if not np.all(np.isfinite(y)):
        raise ValueError("y has a value that is not finite")
    T = y.shape[0]
    try:
        given = list(break_dates)
        bd = [int(b) for b in given]
    except (TypeError, ValueError):
        raise ValueError("break_dates must be a sequence of integers (empty for no break)") from None
    if any(b != g for b, g in zip(bd, given)):
        raise ValueError(f"the break dates must be integers: {given}")
    if any(not 1 <= b <= T - 1 for b in bd):
        raise ValueError(f"every break date must lie in 1..T-1 = 1..{T - 1}: {bd}")
    if any(b2 <= b1 for b1, b2 in zip(bd[:-1], bd[1:])):
        raise ValueError(f"the break dates must be strictly increasing: {bd}")
    if isinstance(kmax, bool) or int(kmax) != kmax or kmax < 0:
        raise ValueError(f"kmax must be a non-negative integer, not {kmax!r}")
    kmax = int(kmax)
    if T - kmax < 5:
        raise ValueError(f"T = {T} is too short for kmax = {kmax}: the MAIC's common sample "
                         f"needs T - kmax >= 5 (the kernel would return lag 0 without a selection)")
    cbar = float(cbar)
    if not (np.isfinite(cbar) and cbar < 0.0):
        raise ValueError(f"cbar must be negative and finite, not {cbar!r}")
    y = np.ascontiguousarray(y)
    Z = KN.build_z_nb(T, np.asarray(bd, dtype=np.int64))
    o = KN.mstats_nb(y, Z, cbar, 1, kmax)
    if not o[5] > 0.5:
        raise ValueError("the kernel reports a degenerate series (ok = 0): the statistics "
                         "are not defined")
    out = {name: float(v) for name, v in zip(STATISTICS, o[:5])}
    out["maic_lag"] = int(KN.maic_select_k_nb(KN.ols_detrend_nb(y, Z), kmax))
    return out


def asymptotic_critical_values():
    """The asymptotic critical values of the five M statistics at the 1%, 5% and 10%
    levels: {statistic: {1: cv, 5: cv, 10: cv}}.

        P_T       1.99    3.26    4.48
        MZ_alpha  -13.8   -8.1    -5.7
        MZ_t      -2.58   -1.98   -1.62
        MSB       0.174   0.233   0.275
        MPT       1.78    3.17    4.45

    They are Ng and Perron's (2001) asymptotic values for the model with a constant only
    (cbar = -7); with level shifts the GLS-detrended statistics have the same limit (the
    level dummies drop out of it), so the same values apply to Model LB asymptotically.
    Every statistic rejects the unit root for SMALL values: reject at level a when the
    statistic is below cv[a]. In finite samples, and with the MAIC long-run variance, the
    size of the tests at these values differs from a.
    """
    return {s: dict(zip(LEVELS, v)) for s, v in _ASY.items()}
