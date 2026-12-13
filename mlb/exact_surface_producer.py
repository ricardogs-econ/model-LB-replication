"""Table 1 of the article: the exact tangency points of Model LB (Panel A).

Printed in Panel A of Table 1 and in Section 4.1 of the article (also in Section 1),
and used in Sections S3.1 and S3.4 of the supplement.

For each break configuration (m, T, lambda), cbar_half is the root of pi_T(cbar) = 1/2,
where pi_T(cbar) is the power, on the diagonal c = cbar, of the 5% point-optimal test
L_T(cbar) = [S(abar) - S(1)] / sigma^2. Under Gaussian innovations with u_0 = 0 and
sigma^2 known, L_T is a quadratic form in the innovations with a known matrix, so its
distribution function is Imhof's (1961) integral over the eigenvalues of that form, as
in Dufour and King (1991); see mlb/envelope_exact.py. No simulation enters, and
there is no seed.

The configurations are kernel_numba.enumerate_configs(kernel_numba.DEFAULTS), the
grid of the article (Table 1 and Section 4.1): T in {45, 50, 60, 80, 100, 150, 200,
300}, m = 0, ..., 5 at every T (DEFAULTS["m_min_T"][m] = 45 for every m), and break
fractions on the equispaced lattices of make_lambdas (1, 7, 15, 20, 5 and 6 per T for
m = 0, ..., 5); 432 configurations in 48 cells.

Outputs (default output/critical_values/cbar_surface_exact/):
  cbar_surface_exact.csv   one row per configuration:
      config_key, T, m, lambda1..lambda5  the configuration (kernel_numba.config_key)
      cbar_half_exact                     the tangency point
      b_T                                 the 5% null quantile of L_T at cbar_half_exact
      imhof_tol, break_convention         the integration tolerance and the break dates
      The values are exact: they carry no simulation error.
  tab_cbar_mT_exact.tex    Table 1 as the article prints it, line for line: its
                           caption and note, Panel A (the mean of cbar_half_exact over the
                           configurations of each (m, T) cell), Panel B (rendered
                           from reference/theory/limit_cv_size/limit_cv_designs.csv
                           and limit_cv_summary.json and the level of
                           reference/theory/limit_envelope/limit_envelope.json: per
                           (m, T) the size of the limiting 5% critical value b_inf in
                           percent and the power of the exact test at cbar = c = -7,
                           as ranges over the designs: the constant-only design and
                           the 53 break configurations of the grid at T = 50
                           (mlb/general_designs.py), at T = 50, 100, 200 and 400;
                           mlb/limit_cv_size.py computes them, step limit_cv_rows or
                           full_limit_cv_size)
  cbar_surface_exact.manifest.json   the grid, the parameters, the conventions, the
                           sha256 of the source modules (of their LF bytes) and of
                           the outputs; nothing time- or machine-dependent.
Every printed number is rounded half up (away from zero) from the full-precision
value.

--check regenerates everything and compares cbar_surface_exact.csv with the reference
(reference/calibration/cbar_surface_exact/), after normalizing line endings to
LF. The CSV is reported identical when its bytes are; otherwise every text field
must be equal and every number close:
cbar_half_exact and b_T to 1e-6 absolute (the root of pi_T = 1/2 is bracketed to
xtol = 1e-6, and the last digits of the symmetric eigensolver and of the adaptive
quadrature can differ between platforms and library versions).

A full run takes at most about 432 x 3.5 / N seconds with --jobs N (about 25
CPU-minutes, an upper bound); that estimate is printed first.

    python mlb/exact_surface_producer.py [--out-dir D] [--jobs N]
        [--check]
"""

import argparse
import csv
import hashlib
import inspect
import io
import json
import math
import os
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

# One BLAS thread per worker, set before numpy is imported: every configuration is a
# dense T x T eigenproblem, and multi-threaded BLAS inside concurrent workers
# oversubscribes the machine.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_pp = os.environ.get("PYTHONPATH", "")
if _ROOT not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = _ROOT + (os.pathsep + _pp if _pp else "")

from mlb import envelope_exact as EX  # noqa: E402
from mlb import kernel_numba as kn  # noqa: E402  (the grid only; no simulation)
from mlb import paths  # noqa: E402

SECTION, OBJ = "critical_values", "cbar_surface_exact"
CSV_NAME = f"{OBJ}.csv"
TAB_NAME = "tab_cbar_mT_exact.tex"
MANIFEST_NAME = f"{OBJ}.manifest.json"
REFERENCE_DIR = paths.reference_dir(SECTION) / OBJ
REFERENCE_OUTPUTS = (CSV_NAME,)  # the outputs --check compares with the reference

GRID_KEYS = ("T_grid", "m_grid", "m_min_T", "trim", "min_spacing", "n_grid")
SECONDS_PER_CONFIG = 3.5  # an upper bound of the time per configuration and worker

COLUMNS = [
    "config_key",
    "T",
    "m",
    "lambda1",
    "lambda2",
    "lambda3",
    "lambda4",
    "lambda5",
    "cbar_half_exact",
    "b_T",
    "imhof_tol",
    "break_convention",
]
IMHOF_TOL = (
    f"epsabs={EX.IMHOF_EPSABS:g},epsrel={EX.IMHOF_EPSREL:g},limit={EX.IMHOF_LIMIT}"
)
_ROOT_DEFAULTS = inspect.signature(EX.tangency_point).parameters  # bracket, xtol
_QUANTILE_DEFAULTS = inspect.signature(EX.quantile).parameters  # xtol of the null cv
ABS_COLUMNS = ("cbar_half_exact", "b_T")
TOL = 1e-6


# ------------------------------------------------------------------- the grid
def grid_parameters():
    """The entries of kernel_numba.DEFAULTS that define the configurations."""
    return {k: kn.DEFAULTS[k] for k in GRID_KEYS}


def configurations():
    """[(T, m, lambdas, config_key)] in the order of kernel_numba.enumerate_configs."""
    out = []
    for T, m, lam in kn.enumerate_configs(dict(kn.DEFAULTS)):
        lam = [float(x) for x in lam]
        out.append((int(T), int(m), lam, kn.config_key(T, m, lam)))
    return out


# --------------------------------------------------------- one configuration
def one(T, m, lambdas, key):
    """The CSV row of one configuration: the exact tangency point."""
    lam = tuple(lambdas)
    cbar, b_T = EX.tangency_point(T, lam)
    row = dict(config_key=key, T=T, m=m)
    for i in range(1, 6):
        row[f"lambda{i}"] = lam[i - 1] if i <= len(lam) else ""
    row.update(
        cbar_half_exact=cbar,
        b_T=b_T,
        imhof_tol=IMHOF_TOL,
        break_convention=EX.BREAK_CONVENTION,
    )
    return row


def csv_text(rows):
    """The CSV as text: LF line endings, every float at full precision (repr)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def read_rows(path):
    """The rows of a cbar_surface_exact.csv with T, m as int and cbar as float."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["T"], r["m"] = int(r["T"]), int(r["m"])
        r["cbar_half_exact"] = float(r["cbar_half_exact"])
    return rows


# ---------------------------------------------------------------- the table
def fmt2(x):
    """x at two decimals, rounded half up (away from zero) from its repr."""
    d = Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return "0.00" if d == 0 else f"{d}"


def num(x):
    s = fmt2(x)
    return f"${s}$" if s.startswith("-") else s


def cells(rows):
    """{(m, T): [cbar_half_exact, ...]} over the configurations."""
    out = {}
    for r in rows:
        out.setdefault((int(r["m"]), int(r["T"])), []).append(
            float(r["cbar_half_exact"])
        )
    return out


def cell_summary(rows):
    """Per (m, T) cell: n, mean, min, max, range and sd (ddof 1; None if n = 1)."""
    out = {}
    for k, v in sorted(cells(rows).items()):
        n = len(v)
        mean = math.fsum(v) / n
        sd = None
        if n > 1:
            sd = math.sqrt(math.fsum((x - mean) ** 2 for x in v) / (n - 1))
        lo, hi = min(v), max(v)
        out[k] = dict(n=n, mean=mean, min=lo, max=hi, range=hi - lo, sd=sd)
    return out


def _spread(summ):
    multi = {k: s for k, s in summ.items() if s["n"] > 1}
    lo = min(multi, key=lambda k: multi[k]["range"])
    hi = max(multi, key=lambda k: multi[k]["range"])
    mean_range = math.fsum(s["range"] for s in multi.values()) / len(multi)
    mean_sd = math.fsum(s["sd"] for s in multi.values()) / len(multi)
    return multi, lo, hi, mean_range, mean_sd


# Panel B of Table 1: the size of the limiting critical value and the power of the exact
# test at cbar = c (mlb/limit_cv_size.py; reference/theory/limit_cv_size/), per m, as
# ranges over the designs at each T
PANEL_B_ROWS = (("size_limit_cv", r"size of $b_\infty$ (\%)", 100, 1),
                ("power_exact", "power of the exact test", 1, 3))
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
                "sixteen", "seventeen", "eighteen", "nineteen", "twenty")


def count_text(n):
    """A count as the caption prints it: in words up to twenty, in numerals beyond."""
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def is_grid_lattice(b, T):
    """True when the break designs of Panel B at T are the break configurations of the
    grid at T = mlb/general_designs.T_DESIGN (the lattice of mlb/general_designs.py, by
    its keys)."""
    from mlb import general_designs as GD
    if T != GD.T_DESIGN:
        return False
    want = {k for k, m, _lam in GD.lattice() if m >= 1}
    got = {r["key"] for r in b["rows"] if int(r["T"]) == T and int(r["m"]) >= 1}
    return got == want


def half_up(x, d, scale=1):
    """x (a float) times scale, rounded half up (away from zero) to d decimals from its
    repr."""
    v = Decimal(repr(float(x))) * scale
    return f"{v.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)}"


def read_panel_b(designs=None, summary=None, envelope=None):
    """The files of Panel B: limit_cv_designs.csv (one row
    per design and T), limit_cv_summary.json (cbar, pi_inf) and limit_envelope.json (the
    level of b_inf)."""
    designs = paths.resolve("limit_cv_designs") if designs is None else designs
    summary = paths.resolve("limit_cv_summary") if summary is None else summary
    envelope = paths.resolve("limit_envelope") if envelope is None else envelope
    with open(designs, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with open(summary, encoding="utf-8") as fh:
        summ = json.load(fh)
    with open(envelope, encoding="utf-8") as fh:
        env = json.load(fh)
    if float(summ["cbar"]) != float(env["cbar"]):
        raise SystemExit("limit_cv_summary.json and limit_envelope.json: cbar differs")
    return dict(rows=rows, cbar=summ["cbar"], pi_inf=summ["pi_inf"], level=env["size"])


def panel_b_cell(vals, scale, d):
    """The range over the designs of a cell, rounded half up: one number when both ends
    print alike."""
    lo, hi = half_up(min(vals), d, scale), half_up(max(vals), d, scale)
    return lo if lo == hi else f"{lo}--{hi}"


def panel_b_lines(b):
    """The tabular of Panel B: per m, the size of b_inf in percent and the power of the
    exact test at cbar = c, as ranges over the designs of each (m, T)."""
    ts = sorted({int(r["T"]) for r in b["rows"]})
    ms = sorted({int(r["m"]) for r in b["rows"]})
    nt = len(ts)
    lines = [
        "\\begin{tabular}{ll" + "r" * nt + "}",
        "\\toprule",
        f"\\multicolumn{{{nt + 2}}}{{l}}{{\\emph{{Panel B: distance to the limit at "
        f"$\\bar c=c={integer(b['cbar'])}$}}}}\\\\",
        "\\midrule",
        "$m$ & & " + " & ".join((f"$T={t}$" if i == 0 else f"${t}$")
                                for i, t in enumerate(ts)) + " \\\\",
        "\\midrule",
    ]
    for m in ms:
        for j, (col, label, scale, d) in enumerate(PANEL_B_ROWS):
            cells_ = []
            for t in ts:
                vals = [float(r[col]) for r in b["rows"]
                        if int(r["m"]) == m and int(r["T"]) == t]
                if not vals:
                    raise SystemExit(f"Panel B: no design with m = {m} at T = {t}")
                cells_.append(panel_b_cell(vals, scale, d))
            lines.append((f"{m}" if j == 0 else "") + f" & {label} & "
                         + " & ".join(cells_) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def integer(x):
    """A float that is an integer, printed as one (-7.0 -> -7)."""
    if float(x) != int(float(x)):
        raise SystemExit(f"not an integer: {x!r}")
    return str(int(float(x)))


def table1_tex(rows, panel_b=None):
    """Table 1 of the article as printed, line for line: the caption (Panel A: the
    tangency point, mean over the configurations of each cell; Panel B: cbar = c and
    the level), Panel A (the cell means of cbar_half_exact over the configurations of
    each (m, T)), Panel B (from read_panel_b(): the size of b_inf in percent and the
    power of the exact test at cbar = c, as ranges over the designs of each (m, T))
    and the note under the table (the spread of the cells of Panel A, b_inf, the
    number of break configurations at the smallest T of Panel B and the limit values).
    The note says that the break designs are those of Panel A when they are the
    lattice of mlb/general_designs.py (is_grid_lattice)."""
    b = read_panel_b() if panel_b is None else panel_b
    summ = cell_summary(rows)
    ms = sorted({m for m, _ in summ})
    ts = sorted({t for _, t in summ})
    multi, lo, hi, _, _ = _spread(summ)
    r_lo, r_hi = fmt2(multi[lo]["range"]), fmt2(multi[hi]["range"])
    nt = len(ts)
    t_b = min(int(r["T"]) for r in b["rows"])
    n_breaks = sum(1 for r in b["rows"] if int(r["T"]) == t_b and int(r["m"]) >= 1)
    of_grid = " of Panel~A" if is_grid_lattice(b, t_b) else ""
    level = half_up(b["level"], 0, 100)
    lines = [
        "\\begin{table}[!htb]",
        "\\centering",
        "\\caption{The Gaussian power envelope for Model~LB, computed exactly "
        "($\\sigma^2$ known,",
        "$u_0=0$). Panel~A: tangency point $\\bar c_{1/2}(m,T)$, mean over the break",
        "configurations of each $(m,T)$ cell. Panel~B: at "
        f"$\\bar c=c={integer(b['cbar'])}$, size of the",
        f"limiting ${level}\\%$ critical value $b_\\infty$ and power of the exact "
        f"${level}\\%$ test.}}",
        "\\label{tab:cbar}",
        "\\small",
        "\\begin{tabular}{l" + "r" * nt + "}",
        "\\toprule",
        f"\\multicolumn{{{nt + 1}}}{{l}}{{\\emph{{Panel A: tangency point "
        "$\\bar c_{1/2}(m,T)$}}\\\\",
        "\\midrule",
        "$m$ & " + " & ".join((f"$T={t}$" if i == 0 else f"${t}$")
                              for i, t in enumerate(ts)) + " \\\\",
        "\\midrule",
    ]
    for m in ms:
        vals = [num(summ[(m, t)]["mean"]) if (m, t) in summ else "---" for t in ts]
        lines.append(f"{m} & " + " & ".join(vals) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\medskip",
        *panel_b_lines(b),
        "\\par\\medskip",
        "\\begin{minipage}{0.94\\linewidth}\\footnotesize",
        "Panel~A: the entries carry no simulation error; within a cell, the break "
        "placement moves",
        f"$\\bar c_{{1/2}}$ by between ${r_lo}$ and ${r_hi}$. Panel~B: $b_\\infty$ is "
        "the limiting critical",
        "value of $L_T-\\bar c$; ranges over the constant-only design and the "
        f"{count_text(n_breaks)} break",
        f"configurations{of_grid} at $T={t_b}$ with $m$ breaks, at their break "
        "fractions at each",
        f"$T$; the limit values are ${level}\\%$ and ${half_up(b['pi_inf'], 3)}$.",
        "\\end{minipage}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ the check
def _lf(path):
    return open(path, "rb").read().replace(b"\r\n", b"\n")


def compare_csv(new_text, ref_path):
    """(verdict, details): 'identical', 'close' (within the tolerances) or 'differs'."""
    ref = _lf(ref_path)
    new = new_text.encode("utf-8")
    if new == ref:
        return "identical", {}
    a = list(csv.DictReader(io.StringIO(new_text)))
    b = list(csv.DictReader(io.StringIO(ref.decode("utf-8"))))
    if len(a) != len(b) or (a and list(a[0]) != list(b[0])):
        return "differs", {"shape": [len(a), len(b)]}
    worst = {c: 0.0 for c in ABS_COLUMNS}
    bad = []
    for ra, rb in zip(a, b):
        for c in COLUMNS:
            if c in worst:
                x, y = float(ra[c]), float(rb[c])
                d = abs(x - y)
                worst[c] = max(worst[c], d)
                if d > TOL:
                    bad.append((ra["config_key"], c, x, y))
            elif ra[c] != rb[c]:
                bad.append((ra["config_key"], c, ra[c], rb[c]))
    return ("differs" if bad else "close"), {"largest": worst, "failures": bad[:20]}


# ---------------------------------------------------------------------- main
def _sha_lf(path):
    return hashlib.sha256(_lf(path)).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", default=None, help="default output/critical_values/"
                    "cbar_surface_exact")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes")
    ap.add_argument("--check", action="store_true",
                    help="compare the outputs with the reference")
    a = ap.parse_args(argv)
    out = paths.out_dir(SECTION) / OBJ if a.out_dir is None else Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfgs = configurations()
    est = len(cfgs) * SECONDS_PER_CONFIG / max(a.jobs, 1)
    print(
        f"[{OBJ}] {len(cfgs)} configurations, --jobs {a.jobs}; estimated "
        f"{est / 60:.0f} min ({SECONDS_PER_CONFIG} s per configuration and worker)",
        flush=True,
    )
    t0 = time.time()
    from joblib import Parallel, delayed

    rows = []
    gen = Parallel(n_jobs=a.jobs, backend="loky", batch_size=1, return_as="generator")(
        delayed(one)(*c) for c in cfgs
    )
    for r in gen:
        rows.append(r)
        if len(rows) % 25 == 0 or len(rows) == len(cfgs):
            el = time.time() - t0
            eta = el / len(rows) * (len(cfgs) - len(rows))
            print(f"  [{len(rows)}/{len(cfgs)}] {el:6.0f} s, eta {eta:6.0f} s",
                  flush=True)
    keys = [r["config_key"] for r in rows]
    assert len(set(keys)) == len(rows), "config_key is not unique"

    texts = {CSV_NAME: csv_text(rows), TAB_NAME: table1_tex(rows)}
    for name, text in texts.items():
        with open(out / name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    mods = {
        m: _sha_lf(os.path.join(_ROOT, "mlb", m))
        for m in ("envelope_exact.py", "kernel_numba.py")
    }
    manifest = dict(
        producer="mlb/exact_surface_producer.py",
        command="python mlb/exact_surface_producer.py",
        method="exact (Imhof), no simulation",
        seeds="none (no simulation)",
        grid=dict(source="mlb/kernel_numba.py enumerate_configs(DEFAULTS)",
                  **{k: v for k, v in grid_parameters().items() if k != "m_min_T"},
                  m_min_T={str(k): v for k, v in kn.DEFAULTS["m_min_T"].items()}),
        n_configurations=len(rows),
        table=dict(cell_statistic="mean over the configurations of each (m, T) cell",
                   rounding="two decimals, half up (away from zero)",
                   panel_b=("Table 1, Panel B, rendered from the files of mlb/"
                            "limit_cv_size.py: per (m, T) the range over the designs of "
                            "the size of b_inf (percent, one decimal) and of the power "
                            "of the exact test (three decimals), half up"),
                   panel_b_inputs_sha256_lf={
                       k: _sha_lf(paths.resolve(k))
                       for k in ("limit_cv_designs", "limit_cv_summary",
                                 "limit_envelope")}),
        root=dict(bracket=list(_ROOT_DEFAULTS["bracket"].default),
                  xtol=_ROOT_DEFAULTS["xtol"].default, target_power=EX.TARGET_POWER,
                  null_quantile_xtol=_QUANTILE_DEFAULTS["xtol"].default),
        conventions=EX.conventions(),
        modules_sha256_lf=mods,
        outputs_sha256={n: hashlib.sha256(t.encode("utf-8")).hexdigest()
                        for n, t in texts.items()},
    )
    with open(out / MANIFEST_NAME, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(f"[{OBJ}] {len(rows)} configurations in {time.time() - t0:.0f} s -> {out}")

    if not a.check:
        return 0
    status = 0
    for name in REFERENCE_OUTPUTS:
        verdict, det = compare_csv(texts[name], REFERENCE_DIR / name)
        if verdict == "identical":
            print(f"--check {name}: identical to the reference")
        elif verdict == "close":
            print(f"--check {name}: equal within the tolerances; largest "
                  f"differences {det['largest']}")
        else:
            status = 1
            print(f"--check {name}: DIFFERS from the reference {det}")
    return status


if __name__ == "__main__":
    sys.exit(main())
