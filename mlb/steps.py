"""The steps of the section scripts, each defined once (sections share steps).

A step runs one module of mlb/ from the package root:

  argv       the script and its arguments ("{jobs}" is replaced by --jobs);
  compare    (regenerated file, reference file) pairs that the runner compares
             (TOLERANCE); a third element Rows(k, keys) compares only the rows the
             module wrote (a subset of the reference's rows, matched on their first k
             fields), and requires the rows `keys`; a third element Subset(k) requires
             every row of the reference among the rows written, equal to it (the other
             rows written are not compared);
  ignore_keys  fields of a JSON file (or columns of a CSV) left out of the comparison;
  info_rc    exit statuses of the module that report only its own byte comparison with
             the reference: the runner then compares the files itself (`compare`) and
             its comparison decides; any other non-zero status is a failure;
  check      how the step decides, when the module compares its outputs itself (its
             tolerance and why); otherwise the step is decided by `compare`;
  source     'recomputed' (the step computes the result again and compares it) or
             'reference' (the step shows a result from reference/: it draws or renders
             it, or rebuilds it from other reference files);
  regenerated_by  for a 'reference' step: the --full steps (and scripts) that
             regenerate the results it shows;
  needs      steps whose outputs the step reads (run first, once);
  setup      (reference file, destination) copies made before the step (a module that
             reads the recorded values from its output folder);
  products   the tables and figures the step writes (printed after the step);
  echo       prefixes of lines of the module's console that the runner prints after the
             step, as information (the result of a check that does not decide the step,
             e.g. the agreement checks of ar1_size_power.py);
  fresh      folders of resumable stores removed before the step, so that it recomputes
             (the long regenerations keep theirs: an interrupted --full run resumes);
  tol        the fields with a tolerance of their own (Tol);
  located    the fields that hold a point located numerically, compared by the value of
             the objective there (Located; mlb/located.py);
  seconds    the wall time at 8 worker processes (TIME_BASIS).
"""

from dataclasses import dataclass

# How the runner compares a regenerated file with its reference file. Line endings are
# normalized to LF; identical bytes are reported 'byte-identical'. Otherwise the two
# files are compared token by token (JSON: as parsed documents): text and integers
# exactly, floating-point numbers to |a - b| <= REL_TOL max(1, |b|), and the step
# reports 'equal within 1e-9 (largest relative difference X)'. The floating-point
# results of the package (least squares, eigensolvers, sums in numpy) can differ in
# their last digits between numpy, LAPACK and BLAS builds and between platforms; 1e-9
# is far below every precision the paper prints and far above those differences (about
# 1e-16 relative).
REL_TOL = 1e-9
TOLERANCE = ("byte-identical after LF normalization, or token by token: text and "
             "integers exactly, floats to |a - b| <= 1e-9 max(1, |b|) (numpy, LAPACK "
             "and BLAS builds move the last digits of floating-point results; 1e-9 is "
             "far below every printed precision)")

TIME_BASIS = ("wall time at --jobs 8; the quick-mode times were measured on a Windows "
              "machine with 12 logical processors, nothing else running and an empty "
              "numba cache; the --full regenerations are estimated from their CPU time "
              "divided by 8, or from the wall time measured on that machine where it "
              "differed from that estimate by more than 30%; the over-detrending run "
              "(full_overdetrend) has no measured wall time, so its time is the CPU "
              "estimate")

PY = "mlb/"
APP = "output/replicate/steps/application"
APP_WORK = "output/replicate/steps/application_work"
VAR = "output/replicate/steps/variance_scope"
CVO = "output/critical_values"

RT = "reference/theory"
RC = "reference/calibration"
RS = "reference/serial_dependence"
RF = "reference/figures"
RM = "reference/application/main"
RCD = "reference/application/crisis_design"
RV = "reference/application/variance"
RR = "reference/application/robust_tests"
RTB = "reference/application/tables"
RAD = "reference/application/admission"


@dataclass(frozen=True)
class Rows:
    """A comparison by rows: every row the module wrote equals the reference's row with
    the same first `key_cols` fields, and the rows `keys` (tuples of those fields, as
    written) are among them."""
    key_cols: int
    keys: tuple = ()


@dataclass(frozen=True)
class Subset:
    """A comparison of a whole regenerated table with a shipped subset of it: every row of the
    reference is written, equal to it, keyed by its first `key_cols` fields; the other rows the
    module writes are not compared (the shipped file holds the rows the text prints)."""
    key_cols: int


@dataclass(frozen=True)
class Tol:
    """The tolerance of one field (a CSV column, or a JSON key anywhere on a value's path)
    whose value is located numerically: |a - b| <= abs, or <= rel max(1, |b|), besides the
    runner's REL_TOL. `why` is the method that sets it (printed on the step's tolerance
    line)."""
    field: str
    abs: float = 0.0
    rel: float = 0.0
    why: str = ""

    def text(self):
        bound = f"{self.abs:g}" if self.abs else f"{self.rel:g} max(1, |b|)"
        return f"{self.field}: |a - b| <= {bound} ({self.why})"


@dataclass(frozen=True)
class Located:
    """The fields of a step's files (CSV columns, or JSON keys anywhere on a value's
    path) that hold a point located numerically: the point of a supremum or of a maximum.
    The runner does not compare their positions. The step evaluates the objective at the
    point that reference/ holds and writes the result to `record` (mlb/located.py); the
    runner requires one row there for every located point of the files it compares, and
    in each the objective at the reference's point equal to the recomputed value to
    REL_TOL. `what` says it for the step (printed on the step's tolerance line)."""
    fields: tuple
    record: str
    what: str

    def text(self):
        return f"{', '.join(self.fields)}: {self.what}"


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    argv: tuple
    seconds: float
    compare: tuple = ()
    ignore_keys: tuple = ()
    info_rc: tuple = ()
    check: str = ""
    source: str = "recomputed"
    regenerated_by: str = ""
    needs: tuple = ()
    setup: tuple = ()
    products: tuple = ()
    fresh: tuple = ()
    echo: tuple = ()
    tol: tuple = ()
    located: Located = None


# The points located numerically (the point of a supremum or of a maximum, found by
# scipy's bounded Brent). Bounded Brent stops when |x_f - x_m| <= tol2 - (b - a)/2 with
# tol1 = sqrt(eps) |x_f| + xatol/3 and tol2 = 2 tol1, sqrt(eps) = 1.48e-8: a point is
# located to 2 sqrt(eps) |x| + (2/3) xatol, two runs can differ by twice that (3.0e-6 at
# |x| = 49 with xatol = 1e-7), and where the objective is flat to machine precision over
# a wider interval the point is not determined inside it. They are therefore compared by
# the value of the objective, which the step evaluates at the reference's point
# (mlb/located.py); the printed suprema and maxima keep REL_TOL. No printed number reads
# a located point.
def _brent(xatol, objective, value):
    return ("the point is compared by the value of the objective, not by its position: "
            f"the step evaluates {objective} at the reference's point, and it must equal "
            f"the recomputed {value} to 1e-9 max(1, |b|) (located_points.csv). The point "
            "is located by scipy's bounded Brent, which stops when |x_f - x_m| <= tol2 - "
            "(b - a)/2, tol1 = sqrt(eps) |x_f| + xatol/3, tol2 = 2 tol1 (sqrt(eps) = "
            f"1.48e-8, xatol = {xatol}): it is determined to 2 sqrt(eps) |x| + (2/3) "
            "xatol at best, and no further where the objective is flat to machine "
            "precision; not printed")


_TOL_KD = (
    Tol("err_factor", rel=1.0,
        why="d_T over the sum of two numerical error estimates of about 1e-11, which move "
            "between platforms; the module writes d_T only when it exceeds 100; not printed"),)


def _loc_kd(folder):
    return Located(("t_argmax",), f"output/replicate/steps/{folder}/located_points.csv",
                   _brent("1e-7", "|F_T - G|", "d_T"))


def _loc_lcv(folder):
    return Located(("lt_t_null", "lt_t_diagonal", "lt_t_null_by_T", "lt_t_diagonal_by_T",
                    "lt_t_null_by_m", "lt_t_diagonal_by_m"),
                   f"output/replicate/steps/{folder}/located_points.csv",
                   _brent("1e-7", "|F_T - G|", "lt_sup_null or lt_sup_diagonal"))




def _same(names, new_dir, ref_dir):
    """compare pairs: the files of one folder against the same names in a reference
    folder."""
    return tuple((f"{new_dir}/{n}", f"{ref_dir}/{n}") for n in names)


_SURFSUM = ("surface_cells.csv", "surface_summaries.csv", "surface_trimming.csv",
            "surface_trimming_configs.csv", "surface_trimming_range.csv")
_SURFSUM_OUT = f"{CVO}/surface_summaries"
_RECAL_OUT = "output/robustness/ar1_recalibration"
_RULE = ("rule_configs.csv", "rule_levels.csv")
_RULE_OUT = f"{CVO}/rule_comparison"
_AR1 = ("ar1_size_power.csv", "ar1_maic_cv.csv")
_AR1_OUT = "output/robustness/ar1_size_power"
_MAIC_OUT = f"{CVO}/maic_lag_zero"
_MAIC_FILES = ("maic_k_by_cell.csv", "maic_k0_share_table.csv")
_TABLES_TEX = ("tab_ppp.tex", "stab_app_dates.tex", "stab_app_power.tex",
               "stab_app_count.tex", "stab_app_sets.tex", "stab_app_hl.tex",
               "stab_app_corr.tex")
_VAR_SETUP = ((RM, ("ppp_null.csv", "ppp_ar_diagnostic.csv", "readings.csv",
                    "cbar_half_configs.csv")),
              (RCD, ("sj_null.csv", "sj_statistics.csv", "sj_readings.csv",
                     "sj_cbar_half_configs.csv")))
# exit status 4 of surface_summaries.py, ar1_recalibration.py, rule_comparison.py,
# ar1_size_power.py and maic_lag_zero.py --check: their own byte comparison with the
# reference found a difference (information; see info_rc)
_BYTE_RC = (4,)


def _app_stage(key, stage, names, seconds, needs, work=True):
    argv = (PY + "ppp_application.py", "--stage", stage, "--out-dir", APP)
    if work:
        argv += ("--work", APP_WORK)
    return Step(key, f"the application, stage {stage}: regenerated and compared",
                argv + ("--jobs", "{jobs}"), seconds, compare=_same(names, APP, RM),
                needs=needs)


def _sj_stage(key, stage, names, seconds, needs, work=True, title=None):
    argv = (PY + "ppp_sj.py", "--stage", stage, "--out-dir", APP)
    if work:
        argv += ("--work", APP_WORK)
    return Step(key, title or (f"the crisis design S-JST, stage {stage}: regenerated "
                               "and compared"),
                argv + ("--jobs", "{jobs}"), seconds, compare=_same(names, APP, RCD),
                needs=needs)


_steps = [
    # ---- the quick mode: exact computations, small simulations, and results shown
    #      from reference/ -----------------------------------------------------------
    Step("limit_envelope",
         "the limit envelope (inversion of the characteristic function), recomputed",
         (PY + "limit_envelope.py", "--check"), 76.9,
         check="limit_envelope.py --check: limit_envelope.json byte-identical, or "
               "every number within 1e-9 (1 + |b|) (complex transcendentals and a "
               "symmetric eigensolver move the last digits between machines)"),
    Step("lemma1_bounds",
         "Lemma 1 in exact rational arithmetic on 3,004 designs, recomputed",
         (PY + "lemma1_bounds.py", "--out-dir", "output/replicate/steps/lemma1_bounds",
          "--check"), 3.1,
         check="lemma1_bounds.py --check: lemma1_bounds.json byte-identical (exact "
               "rational arithmetic)"),
    Step("regularity",
         "the (m+1) regularity of the cell means, recomputed",
         (PY + "regularity_m_plus_1.py", "--out-dir",
          "output/replicate/steps/regularity"), 0.1,
         compare=_same(("regularity_m_plus_1.json",),
                       "output/replicate/steps/regularity",
                       f"{RC}/regularity_m_plus_1")),
    Step("monotonicity_reference",
         "strict decrease of the envelope: the verdicts and totals of "
         "reference/calibration/envelope_monotonicity/",
         (PY + "envelope_monotonicity.py", "--show-reference"), 0.5,
         source="reference",
         regenerated_by="full_monotonicity (replicate_sec_2_3.py --full)",
         check="envelope_monotonicity.py --show-reference: prints the verdict and the "
               "totals of each of the four summaries and exits 1 unless every one "
               "reports strict decrease"),
    Step("tabcv_from_reference",
         "the block critical values of the five statistics with s2_Delta (Section S3 of "
         "the supplement; an input of ar1_size_power.py): the block means and the table "
         "rebuilt from the 20 blocks of the reference file",
         (PY + "critical_values_blocks.py", "--aggregate", "--from-reference",
          "--table"), 0.7,
         compare=((f"{CVO}/critical_values_blocks/critical_values_blocks.json",
                   f"{RC}/critical_values_blocks/critical_values_blocks.json"),
                  (f"{CVO}/critical_values_blocks/tabcv_full_percentiles.csv",
                   f"{RC}/tabcv_full_percentiles.csv")),
         source="reference",
         regenerated_by=("full_tabcv_blocks (replicate_sec_4.py or "
                        "replicate_sup_S3.py --full)"),
         products=(f"{CVO}/critical_values_blocks/tabcv_full_percentiles.csv",)),
    Step("prose_grid",
         "the grid summaries that the prose prints, re-derived from reference/",
         (PY + "prose_numbers_grid.py",), 0.7,
         compare=_same(("prose_numbers_grid.json",),
                       "output/critical_values/prose_numbers_grid",
                       f"{RC}/prose_numbers_grid"),
         source="reference",
         regenerated_by=("the --full steps of replicate_sec_4.py and "
                         "replicate_sec_5.py, which regenerate the files it reads")),
    Step("ckp_table1",
         "the CKP (2009) response surface at the 45 cells of its Table 1, recomputed",
         (PY + "ckp_cbar_surface.py", "--table1-json",
          "output/replicate/steps/ckp_table1/ckp_table1_grid.json"), 0.1,
         compare=(("output/replicate/steps/ckp_table1/ckp_table1_grid.json",
                   f"{RC}/ckp_table1_grid.json"),)),
    Step("exact_surface",
         "Table 1: the 432 exact tangency points, recomputed; the table rendered",
         (PY + "exact_surface_producer.py", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/exact_surface", "--check"), 67.0,
         check="exact_surface_producer.py --check: cbar_surface_exact.csv "
               "byte-identical, or every number within the module's 1e-6 (the "
               "tangency points are roots found to xtol = 1e-6)",
         products=("output/replicate/steps/exact_surface/tab_cbar_mT_exact.tex",)),
    Step("propflat",
         "the displacements and the power gap of the exact envelope (Section 4.1; the "
         "rate of Section S3.1 of the supplement), recomputed",
         (PY + "propflat_exact.py", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/propflat", "--check"), 31.0,
         check="propflat_exact.py --check: both CSV files byte-identical, or every "
               "number within the module's 1e-7 (1 + |b|) (tangency points found to "
               "xtol = 1e-9)"),
    Step("surface_summaries",
         "the surface summaries and the trimming lattices (exact), recomputed",
         (PY + "surface_summaries.py", "--jobs", "{jobs}"), 39.0,
         compare=_same(_SURFSUM, _SURFSUM_OUT, f"{RC}/surface_summaries"),
         info_rc=_BYTE_RC),
    Step("ar1_recalibration",
         "the tangency point under AR(1) errors that Section 5 quotes (exact), "
         "recomputed; its table rendered (the paper prints no table of it)",
         (PY + "ar1_recalibration.py", "--jobs", "{jobs}"), 7.0,
         compare=_same(("ar1_recalibration_envelope.csv",), _RECAL_OUT,
                       f"{RS}/ar1_recalibration"),
         info_rc=_BYTE_RC, products=(f"{_RECAL_OUT}/stab_recal.tex",)),
    Step("rule_agreement",
         "the rule comparison's engine against the kernel, and against the power "
         "of reference/calibration/overdetrend_power.json",
         (PY + "rule_comparison.py", "--part", "agreement"), 26.0,
         check="rule_comparison.py --part agreement: the engine against the kernel "
               "(relative difference below 1e-7, draw for draw) and Pi(-7) against "
               "overdetrend_power.json (within 2 se)"),
    Step("oracle_cells",
         "the oracle null quantile ladder at T = 300 and 1,200 (8 of its 12 cells), "
         "recomputed",
         (PY + "oracle_sigma2_ladder.py", "--cells", "0:300", "1:300", "2:300", "3:300",
          "0:1200", "1:1200", "2:1200", "3:1200", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/oracle_cells", "--check"), 13.7,
         check="oracle_sigma2_ladder.py --check: the rows of the 8 cells "
               "byte-identical, or every number within 1e-9 (1 + |b|)"),
    Step("maic_cells",
         "the MAIC lag-zero shares of the two cells that bound the printed range, "
         "recomputed",
         (PY + "maic_lag_zero.py", "--cells", "0:300", "5:60", "--check", "--jobs",
          "{jobs}"), 9.0,
         compare=tuple((f"{_MAIC_OUT}/{n}", f"{RC}/maic_lag_zero/{n}",
                        Rows(2, (("0", "300"), ("5", "60"))))
                       for n in _MAIC_FILES),
         info_rc=_BYTE_RC),
    Step("robust_tests",
         "the robust level-shift tests (HLT 2010, CISG 2023) on the nine series, "
         "recomputed",
         (PY + "robust_level_shift.py", "--out-dir",
          "output/replicate/steps/robust_tests", "--check"), 1.8,
         check="robust_level_shift.py --check: tokens identical except floats, which "
               "agree to a relative 1e-9 (of max(|a|, |b|))"),
    Step("ppp_tables",
         "Table 4 (MZ_t beside P_T, in the layout of the article), Tables S3 and S4 and the "
         "other tables of the application, rendered from reference/application/",
         (PY + "ppp_tables.py",), 0.3,
         compare=_same(("readings_tables.csv",), "output/bootstrap_empirical/tables",
                       RTB),
         source="reference",
         regenerated_by=("the --full steps of replicate_sec_6.py and "
                         "replicate_sup_S4.py, which regenerate the files it reads"),
         products=tuple(f"output/bootstrap_empirical/tables/{n}" for n in _TABLES_TEX)),
    Step("figure_envelope",
         "Figure 1: the exact Gaussian power envelope at T = 50 without breaks, with one "
         "break at lambda = 1/2 and with two at lambda = (1/3, 2/3), against its limit, and "
         "the four tangency points, recomputed exactly",
         (PY + "envelope_figure.py", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/figure_envelope"), 61.0,
         compare=(("output/replicate/steps/figure_envelope/Figure_1_data.csv",
                   f"{RF}/Figure_1_data.csv"),
                  ("output/replicate/steps/figure_envelope/Figure_1_tangency.csv",
                   f"{RF}/Figure_1_tangency.csv")),
         products=("output/replicate/steps/figure_envelope/Figure_1.pdf",
                   "output/replicate/steps/figure_envelope/Figure_1.eps")),
    Step("figure_series",
         "Figure 2: the nine series with the break dates of design E and "
         "the regime means, and the facts of Section 6.1, recomputed",
         (PY + "series_figure.py", "--out-dir", "output/replicate/steps/figure_series"),
         2.0,
         compare=(("output/replicate/steps/figure_series/Figure_2_data.csv",
                   f"{RF}/Figure_2_data.csv"),
                  ("output/replicate/steps/figure_series/series_summary.json",
                   f"{RM}/series_summary.json")),
         products=("output/replicate/steps/figure_series/Figure_2.pdf",
                   "output/replicate/steps/figure_series/Figure_2.eps")),
    Step("regime_events",
         "the break dates of rule E: f and tau regenerated from the event dates",
         (PY + "regime_events.py", "--check"), 0.1,
         check="regime_events.py --check: f and tau of every event equal those "
               "generated from its date (text and integers, exactly)"),
    Step("sj_events",
         "the crisis design's dates (inputs/sj_dates.csv) regenerated",
         (PY + "sj_events.py", "--check"), 0.1,
         check="sj_events.py --check: inputs/sj_dates.csv regenerated byte for byte "
               "(dates and integers)"),
    Step("app_seeds",
         "the seed list of the application, printed and compared",
         (PY + "app_seeds.py", "--out",
          "output/replicate/steps/app_seeds/app_seeds.csv"), 0.2,
         compare=(("output/replicate/steps/app_seeds/app_seeds.csv",
                   f"{RM}/app_seeds.csv"),)),
    _app_stage("app_design", "design", ("cbar_half_configs.csv",), 4.6, (),
               work=False),
    _app_stage("app_data", "data", ("ppp_ar_diagnostic.csv", "ppp_statistics.csv",
                                    "band_bounds.csv", "rhat_sample.csv",
                                    "pesaran_cd.csv"), 1.9, ("app_design",),
               work=False),
    _sj_stage("sj_design", "design", ("sj_cbar_half_configs.csv",), 5.0, ("app_data",),
              work=False),
    _sj_stage("sj_data", "data", ("sj_statistics.csv",), 1.9, ("sj_design",),
              work=False),
    Step("half_lives",
         "Table S4 and Section 6.5: the grid-bootstrap half-lives (B = 19,999), "
         "regenerated and compared",
         (PY + "ppp_half_lives.py", "--out-dir", APP, "--work", APP_WORK, "--jobs",
          "{jobs}"), 123.2,
         compare=_same(("hl_cells.csv", "hl_nodes.csv"), APP, RM),
         needs=("app_data",), fresh=(APP_WORK,)),
    Step("variance_scope",
         "the unit-root tests under the variance profile (Section 6.3; Section S4.7 of "
         "the supplement), regenerated and compared",
         (PY + "ppp_variance_scope.py", "--out-dir", VAR, "--work",
          "output/replicate/steps/variance_scope_work", "--jobs", "{jobs}"), 132.8,
         compare=_same(("ppp_variance_scope.csv",), VAR, RV),
         setup=tuple((f"{g}/{n}", f"{VAR}/{n}") for g, ns in _VAR_SETUP for n in ns),
         products=(f"{VAR}/stab_app_var.tex",),
         fresh=("output/replicate/steps/variance_scope_work",)),
    Step("ar1_table",
         "the size and power of MZ_t with s2_Delta under AR(1) errors (quoted in "
         "Section 5 and Section S3.5 of the supplement): their table rendered from "
         "reference/serial_dependence/ar1_size_power/",
         (PY + "ar1_size_power.py", "--table-from-reference", "--out-dir",
          "output/replicate/steps/ar1_table"), 0.5,
         source="reference",
         regenerated_by=("full_ar1_size_power (replicate_sec_5.py or "
                         "replicate_sup_S3.py --full)"),
         check="ar1_size_power.py --table-from-reference: the table of size and power "
               "under AR(1) errors rendered from the reference data by the function that "
               "renders it after the simulation; nothing is simulated or compared",
         products=("output/replicate/steps/ar1_table/stab_ar1.tex",)),
    # ---- the full mode: the simulations regenerated from the recorded seeds ---------
    Step("full_tabcv_blocks",
         "the block critical values of the five statistics with s2_Delta: the 20 blocks "
         "of 165,000 draws of each of its 51 cells",
         (PY + "critical_values_blocks.py", "--blocks", "20", "--r-block", "165000",
          "--jobs", "{jobs}", "--name", "replicate_full"),
         748.0),
    Step("full_tabcv_table",
         "the block critical values: the block means and the table rebuilt from the "
         "regenerated blocks, compared",
         (PY + "critical_values_blocks.py", "--aggregate", "--table", "--name",
          "replicate_full"), 0.9,
         compare=(("output/critical_values/replicate_full/critical_values_blocks.json",
                   f"{RC}/critical_values_blocks/critical_values_blocks.json"),
                  ("output/critical_values/replicate_full/tabcv_full_percentiles.csv",
                   f"{RC}/tabcv_full_percentiles.csv")),
         needs=("full_tabcv_blocks",),
         products=(
             "output/critical_values/replicate_full/tabcv_full_percentiles.csv",)),
    Step("full_overdetrend",
         "the power of the over-detrending shortcuts: 428,000,000 replications (the "
         "data of Section 4.3 and of Section S3.4 of the supplement)",
         (PY + "overdetrend_power_precise.py", "--seed", "520260724", "--n-null",
          "320000000", "--n-printed", "80000000", "--n-figure", "2000000", "--jobs",
          "{jobs}", "--out",
          "output/replicate/steps/full_overdetrend/overdetrend_power.json"),
         8350.5,
         compare=(("output/replicate/steps/full_overdetrend/overdetrend_power.json",
                   f"{RC}/overdetrend_power.json"),)),
    Step("full_oracle",
         "the oracle null quantile ladder, all 12 cells (T = 300, 1,200 and 9,600), "
         "recomputed",
         (PY + "oracle_sigma2_ladder.py", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/full_oracle", "--check"), 157.6,
         check="oracle_sigma2_ladder.py --check: the CSV byte-identical, or every "
               "number within 1e-9 (1 + |b|)"),
    Step("full_figure_size",
         "the true size of MZ_t at cbar = -7 in the 18 cells (m, T) at N = 200,000 whose "
         "draws the oracle comparison of Section 4.2 reuses (the paper prints no figure "
         "of them), regenerated",
         (PY + "size_figure.py", "--jobs", "{jobs}", "--check", "--out-dir",
          "output/replicate/steps/full_figure_size"), 65.0,
         check="size_figure.py --check: the data file byte-identical, or its counts "
               "exactly and its critical values within 1e-9 (1 + |b|)",
         products=("output/replicate/steps/full_figure_size/size_figure.pdf",)),
    Step("full_monotonicity",
         "the strict decrease of the envelope (Section 2) on the 647 configurations of "
         "Section 4, recomputed",
         (PY + "envelope_monotonicity.py", "--jobs", "{jobs}", "--out-dir",
          "output/replicate/steps/full_monotonicity", "--check"), 482.0,
         check="envelope_monotonicity.py --check: the four summaries byte-identical, "
               "or every number within 1e-9 (1 + |b|)"),
    Step("full_rule_comparison",
         "the rule comparison (88 configurations, R = 200,000), regenerated and "
         "compared",
         (PY + "rule_comparison.py", "--part", "all", "--state-dir",
          "output/replicate/steps/full_rule_comparison/state", "--jobs", "{jobs}"),
         426.0,
         compare=_same(_RULE, _RULE_OUT, f"{RC}/rule_comparison"), info_rc=_BYTE_RC),
    Step("full_maic_T45_100",
         "the MAIC lag-zero shares, part T45_100 (T = 45-100), compared row by row",
         (PY + "maic_lag_zero.py", "--part", "T45_100", "--check", "--jobs",
          "{jobs}"), 134.0,
         compare=tuple((f"{_MAIC_OUT}/{n}", f"{RC}/maic_lag_zero/{n}", Rows(2))
                       for n in _MAIC_FILES),
         info_rc=_BYTE_RC),
    Step("full_maic_T150_300",
         "the MAIC lag-zero shares, part T150_300 (T = 150-300), compared; then the "
         "whole table of the two parts",
         (PY + "maic_lag_zero.py", "--part", "T150_300", "--check", "--jobs",
          "{jobs}"), 91.0,
         compare=_same(_MAIC_FILES, _MAIC_OUT, f"{RC}/maic_lag_zero"), info_rc=_BYTE_RC,
         needs=("full_maic_T45_100",)),
    Step("full_ar1_size_power",
         "size and power under AR(1) errors (Section 5 and Section S3.5 of the "
         "supplement; R = 200,000 per entry), regenerated and compared",
         (PY + "ar1_size_power.py", "--part", "all", "--state-dir",
          "output/replicate/steps/full_ar1_size_power/state", "--jobs", "{jobs}",
          "--proceed-after-agreement-failure"), 424.4,
         compare=_same(_AR1, _AR1_OUT, f"{RS}/ar1_size_power"), info_rc=_BYTE_RC,
         products=(f"{_AR1_OUT}/stab_ar1.tex",),
         # the agreement checks of the const arm (z per cell, the cells beyond 2 se, the
         # joint chi-square): some cells are beyond 2 se, the joint tests do not reject
         # at 5% (README, 'The agreement checks of the AR(1) computation'); the run
         # proceeds (--proceed-after-agreement-failure), the lines are printed as
         # information and the comparison decides the step
         echo=("[ar1_size_power] cv_agreement", "[ar1_size_power] size_agreement",
               "[ar1_size_power] agreement checks")),
    _app_stage("full_app_null", "null", ("ppp_null.csv",), 357.5, ("app_data",)),
    _app_stage("full_app_bb", "bb", ("ppp_berger_boos_summary.csv",), 96.8,
               ("full_app_null",)),
    _app_stage("full_app_power", "power", ("ppp_power.csv", "ppp_power_band.csv"),
               632.8, ("full_app_null",)),
    _app_stage("full_app_joint", "joint", ("ppp_count_law.csv",), 754.1,
               ("full_app_power",)),
    Step("full_half_lives",
         "Table S4 and Section 6.5: the grid-bootstrap half-lives, regenerated and "
         "compared",
         (PY + "ppp_half_lives.py", "--out-dir", APP, "--work", APP_WORK, "--jobs",
          "{jobs}"), 143.1,
         compare=_same(("hl_cells.csv", "hl_nodes.csv"), APP, RM),
         needs=("app_data",)),
    _app_stage("full_app_sets", "sets", ("ppp_sets.csv",), 2.2,
               ("full_app_null", "full_half_lives"), work=False),
    _app_stage("full_app_readings", "readings", ("readings.csv",), 2.3,
               ("full_app_joint", "full_app_sets"), work=False),
    _sj_stage("full_sj_null", "null", ("sj_null.csv",), 69.4,
              ("sj_data", "full_app_null")),
    _sj_stage("full_sj_hl", "hl", (), 170.3, ("sj_data", "full_half_lives"),
              title="the crisis design S-JST, stage hl: the half-lives that the sets "
                    "of Table S3 read, regenerated"),
    _sj_stage("full_sj_sets", "sets", ("sj_sets.csv",), 1.5,
              ("full_sj_null", "full_sj_hl", "full_app_sets"), work=False),
    _sj_stage("full_sj_readings", "readings", ("sj_readings.csv",), 1.4,
              ("full_sj_sets",), work=False),
    Step("full_variance_scope",
         "the variance profile on the regenerated application (Section 6.3; Section "
         "S4.7 of the supplement), compared",
         (PY + "ppp_variance_scope.py", "--out-dir", APP, "--work",
          "output/replicate/steps/full_variance_work", "--jobs", "{jobs}"),
         122.6,
         compare=_same(("ppp_variance_scope.csv",), APP, RV),
         needs=("full_app_readings", "full_sj_readings"),
         products=(f"{APP}/stab_app_var.tex",)),
    Step("full_c6",
         "the simulated critical values of the admission test C6 (Section S4.1 of the "
         "supplement), regenerated and compared",
         (PY + "c6_critical_values.py", "--out",
          "output/replicate/steps/full_c6/c6_critical_values.csv", "--jobs", "{jobs}"),
         144.2,
         compare=_same(("c6_critical_values.csv",), "output/replicate/steps/full_c6",
                       RAD)),
    Step("full_gate_sizes",
         "the size and power of the admission tests C5 and C6 (Section 6.1; Section "
         "S4.1 of the supplement), regenerated and compared",
         (PY + "gate_sizes.py", "--out",
          "output/replicate/steps/full_gate_sizes/gate_sizes.csv", "--jobs", "{jobs}"),
         100.0,
         compare=_same(("gate_sizes.csv",), "output/replicate/steps/full_gate_sizes",
                       RAD)),
]
# ---- further steps, quick and full (one entry per step; see the module docstrings)
_steps += [
    Step('ppp_pt',
         'P_T beside MZ_t in the PPP application: every item at R // 100 (the same seeds), the statistics on the data whole, regenerated and compared',
         ('mlb/ppp_pt.py', '--quick', '--work', 'output/replicate/steps/ppp_pt_quick_work', '--jobs', '{jobs}'), 18.0,
         compare=(('output/replicate/steps/ppp_pt_quick/ppp_pt_cells.csv', 'reference/application/ppp_pt/quick/ppp_pt_cells.csv'), ('output/replicate/steps/ppp_pt_quick/ppp_pt_sets.csv', 'reference/application/ppp_pt/quick/ppp_pt_sets.csv'), ('output/replicate/steps/ppp_pt_quick/ppp_pt_berger_boos_summary.csv', 'reference/application/ppp_pt/quick/ppp_pt_berger_boos_summary.csv'), ('output/replicate/steps/ppp_pt_quick/ppp_pt.json', 'reference/application/ppp_pt/quick/ppp_pt.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints'),
         fresh=('output/replicate/steps/ppp_pt_quick_work',)),
    Step('model_lb_table4',
         "Table 4 by model_lb: python -m model_lb's test on the nine series at their design-E break dates with the application's seeds, every MZ_t and P_T field at R // 100, recomputed and compared",
         ('mlb/model_lb_table4.py', '--quick', '--jobs', '{jobs}'), 17.0,
         check="model_lb_table4.py --quick: every field that model_lb computes (51 per currency, MZ_t and P_T) equals the application's row of reference/application/ppp_pt/quick/ppp_pt_cells.csv, the continuous fields (statistics, critical values, standard errors, cbar_half) within 1e-9, the p-values, sizes, counts, verdicts and p_hat exactly, and the printed row equals the row rendered from it, cell for cell; every difference is listed (exit status 1 otherwise)",
         products=('output/replicate/steps/model_lb_table4_quick/model_lb_table4_rows.txt',)),
    Step('ppp_designs_op',
         "the PPP application's constant-only design (O) and the Australian dollar with two impulses (P): every item at R // 100 (the same seeds), the statistics on the data, the tangency points and the identity of P whole, regenerated and compared",
         ('mlb/ppp_designs_op.py', '--quick', '--work', 'output/replicate/steps/ppp_designs_op_quick_work', '--jobs', '{jobs}'), 18.0,
         compare=(('output/replicate/steps/ppp_designs_op_quick/ppp_op_cells.csv', 'reference/application/ppp_designs_op/quick/ppp_op_cells.csv'), ('output/replicate/steps/ppp_designs_op_quick/ppp_op_berger_boos_summary.csv', 'reference/application/ppp_designs_op/quick/ppp_op_berger_boos_summary.csv'), ('output/replicate/steps/ppp_designs_op_quick/ppp_op_holm.csv', 'reference/application/ppp_designs_op/quick/ppp_op_holm.csv'), ('output/replicate/steps/ppp_designs_op_quick/ppp_op.json', 'reference/application/ppp_designs_op/quick/ppp_op.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints'),
         fresh=('output/replicate/steps/ppp_designs_op_quick_work',)),
    Step('admission_size',
         'the size of the PPP unit root tests conditional on admission: R = 2,000 per currency (the same seeds), regenerated and compared',
         ('mlb/admission_size.py', '--quick', '--work', 'output/replicate/steps/admission_size_quick_work', '--jobs', '{jobs}'), 9.0,
         compare=(('output/replicate/steps/admission_size_quick/admission_size.csv', 'reference/application/admission_size/quick/admission_size.csv'), ('output/replicate/steps/admission_size_quick/admission_size.json', 'reference/application/admission_size/quick/admission_size.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs'),
         fresh=('output/replicate/steps/admission_size_quick_work',)),
    Step('count_law_rhat_b',
         'the count law with a one-factor correlation (part b): R = 2,000 per hypothesis '
         '(the same seeds), the stored row checked on its first replications, regenerated and compared',
         ('mlb/count_law_rhat.py', '--part', 'b', '--quick', '--work', 'output/replicate/steps/count_law_rhat_quick_work', '--jobs', '{jobs}'), 12.0,
         compare=(('output/replicate/steps/count_law_rhat_quick/count_law_rhat_b.csv', 'reference/application/count_law_rhat/quick/count_law_rhat_b.csv'), ('output/replicate/steps/count_law_rhat_quick/count_law_rhat_b.json', 'reference/application/count_law_rhat/quick/count_law_rhat_b.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs'),
         fresh=('output/replicate/steps/count_law_rhat_quick_work',)),
    Step('robust_ls_power',
         "the power of the robust level-shift tests on the application's designs: R = 10 per (currency, noise) (the same seeds), regenerated and compared",
         ('mlb/robust_ls_power.py', '--quick', '--work', 'output/replicate/steps/robust_ls_power_quick_work', '--jobs', '{jobs}'), 20.0,
         compare=(('output/replicate/steps/robust_ls_power_quick/robust_ls_power.csv', 'reference/application/robust_ls_power/quick/robust_ls_power.csv'), ('output/replicate/steps/robust_ls_power_quick/robust_ls_power.json', 'reference/application/robust_ls_power/quick/robust_ls_power.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs'),
         fresh=('output/replicate/steps/robust_ls_power_quick_work',)),
    Step('full_ppp_pt',
         'P_T beside MZ_t in the PPP application (R = 200,000; 50,000), regenerated and compared',
         ('mlb/ppp_pt.py', '--jobs', '{jobs}'), 325.9,
         compare=(('output/replicate/steps/ppp_pt/ppp_pt_cells.csv', 'reference/application/ppp_pt/ppp_pt_cells.csv'), ('output/replicate/steps/ppp_pt/ppp_pt_sets.csv', 'reference/application/ppp_pt/ppp_pt_sets.csv'), ('output/replicate/steps/ppp_pt/ppp_pt_berger_boos_summary.csv', 'reference/application/ppp_pt/ppp_pt_berger_boos_summary.csv'), ('output/replicate/steps/ppp_pt/ppp_pt.json', 'reference/application/ppp_pt/ppp_pt.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints')),
    Step('full_model_lb_table4',
         "Table 4 by model_lb at R = 200,000: every MZ_t field of ppp_null.csv and every P_T field of ppp_pt_sets.csv of design E, and the printed rows, recomputed and compared",
         ('mlb/model_lb_table4.py', '--jobs', '{jobs}'), 85.0,
         check="model_lb_table4.py: every field that model_lb computes equals the application's row of reference/application/main/ppp_null.csv (MZ_t) and reference/application/ppp_pt/ppp_pt_sets.csv (P_T, design E), the continuous fields (statistics, critical values, standard errors, cbar_half) within 1e-9, the p-values, sizes, counts, verdicts and p_hat exactly, and the printed row equals the row rendered from them at the rounding of Table 4, cell for cell; every difference is listed (exit status 1 otherwise)",
         products=('output/replicate/steps/model_lb_table4/model_lb_table4_rows.txt',)),
    Step('full_ppp_designs_op',
         "the PPP application's constant-only design (O) and the Australian dollar with two impulses (P), R = 200,000 and 50,000, regenerated and compared",
         ('mlb/ppp_designs_op.py', '--jobs', '{jobs}'), 397.3,
         compare=(('output/replicate/steps/ppp_designs_op/ppp_op_cells.csv', 'reference/application/ppp_designs_op/ppp_op_cells.csv'), ('output/replicate/steps/ppp_designs_op/ppp_op_berger_boos_summary.csv', 'reference/application/ppp_designs_op/ppp_op_berger_boos_summary.csv'), ('output/replicate/steps/ppp_designs_op/ppp_op_holm.csv', 'reference/application/ppp_designs_op/ppp_op_holm.csv'), ('output/replicate/steps/ppp_designs_op/ppp_op.json', 'reference/application/ppp_designs_op/ppp_op.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints')),
    Step('full_admission_size',
         'the size of the PPP unit root tests conditional on admission (R = 200,000 per currency), regenerated and compared',
         ('mlb/admission_size.py', '--jobs', '{jobs}'), 205.7,
         compare=(('output/replicate/steps/admission_size/admission_size.csv', 'reference/application/admission_size/admission_size.csv'), ('output/replicate/steps/admission_size/admission_size.json', 'reference/application/admission_size/admission_size.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs')),
    Step('full_count_law_rhat_b',
         'the count law with a one-factor correlation, part b (R = 100,000 per '
         'hypothesis; the recorded row of the count law recomputed), regenerated and '
         'compared',
         ('mlb/count_law_rhat.py', '--part', 'b', '--jobs', '{jobs}'), 71.8,
         compare=(('output/replicate/steps/count_law_rhat/count_law_rhat_b.csv', 'reference/application/count_law_rhat/count_law_rhat_b.csv'), ('output/replicate/steps/count_law_rhat/count_law_rhat_b.json', 'reference/application/count_law_rhat/count_law_rhat_b.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs')),
    Step('bb_sets_quick',
         'the Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity designs S1 and S2: a head run (500 draws per point, the same seeds), regenerated and compared',
         ('mlb/bb_sets.py', '--quick', '--work', 'output/replicate/steps/bb_sets_quick_work', '--jobs', '{jobs}'), 19.0,
         compare=(('output/replicate/steps/bb_sets_quick/bb_sets_summary.csv', 'reference/application/bb_sets/quick/bb_sets_summary.csv'), ('output/replicate/steps/bb_sets_quick/bb_sets.json', 'reference/application/bb_sets/quick/bb_sets.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs'),
         fresh=('output/replicate/steps/bb_sets_quick_work',)),
    Step('full_bb_sets',
         'the Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity designs S1 and S2 (R = 50,000 per point), regenerated and compared',
         ('mlb/bb_sets.py', '--jobs', '{jobs}'), 51.1,
         compare=(('output/replicate/steps/bb_sets/bb_sets_summary.csv', 'reference/application/bb_sets/bb_sets_summary.csv'), ('output/replicate/steps/bb_sets/bb_sets.json', 'reference/application/bb_sets/bb_sets.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs')),
    Step('ppp_pt_sj_quick',
         'P_T beside MZ_t in the crisis design S-JST: every item at R // 100 (the same seeds), regenerated and compared',
         ('mlb/ppp_pt_sj.py', '--quick', '--work', 'output/replicate/steps/ppp_pt_sj_quick_work', '--jobs', '{jobs}'), 4.0,
         compare=(('output/replicate/steps/ppp_pt_sj_quick/ppp_pt_sj.csv', 'reference/application/ppp_pt_sj/quick/ppp_pt_sj.csv'), ('output/replicate/steps/ppp_pt_sj_quick/ppp_pt_sj.json', 'reference/application/ppp_pt_sj/quick/ppp_pt_sj.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints'),
         needs=('ppp_pt',), fresh=('output/replicate/steps/ppp_pt_sj_quick_work',)),
    Step('full_ppp_pt_sj',
         'P_T beside MZ_t in the crisis design S-JST (R = 200,000), regenerated and compared',
         ('mlb/ppp_pt_sj.py', '--jobs', '{jobs}'), 66.0,
         compare=(('output/replicate/steps/ppp_pt_sj/ppp_pt_sj.csv', 'reference/application/ppp_pt_sj/ppp_pt_sj.csv'), ('output/replicate/steps/ppp_pt_sj/ppp_pt_sj.json', 'reference/application/ppp_pt_sj/ppp_pt_sj.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints')),
    Step('full_count_law_rhat_a',
         'the count law with the sampling error of R_hat, part a (D = 1,000 matrices, R = 2,000 per matrix and hypothesis), regenerated and compared',
         ('mlb/count_law_rhat.py', '--part', 'a', '--jobs', '{jobs}'), 1084.4,
         compare=(('output/replicate/steps/count_law_rhat/count_law_rhat_a.csv', 'reference/application/count_law_rhat/count_law_rhat_a.csv'), ('output/replicate/steps/count_law_rhat/count_law_rhat_a.json', 'reference/application/count_law_rhat/count_law_rhat_a.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs')),
    Step('full_robust_ls_power',
         "the power of the robust level-shift tests on the application's designs (R = 2,500 per currency and noise), regenerated and compared",
         ('mlb/robust_ls_power.py', '--jobs', '{jobs}'), 1887.7,
         compare=(('output/replicate/steps/robust_ls_power/robust_ls_power.csv', 'reference/application/robust_ls_power/robust_ls_power.csv'), ('output/replicate/steps/robust_ls_power/robust_ls_power.json', 'reference/application/robust_ls_power/robust_ls_power.json'),),
         ignore_keys=('wall_seconds', 'fingerprint', 'chunks_read_from_checkpoints', 'jobs')),
    Step('oracle_size_quick',
         'the size of -1.98 for MZ_t with the true long-run variance beside s2_Delta '
         '(Section 4.2) at the 18 cells of size_figure.py, on the same draws: a head run '
         '(N = 2,000 per cell, the same seeds), regenerated and compared',
         ('mlb/oracle_size.py', '--quick', '--jobs', '{jobs}'), 6.0,
         compare=(('output/replicate/steps/oracle_size_quick/oracle_size.csv', 'reference/calibration/oracle_size/quick/oracle_size.csv'), ('output/replicate/steps/oracle_size_quick/oracle_size.json', 'reference/calibration/oracle_size/quick/oracle_size.json'),),
         ignore_keys=('seconds', 'fingerprint')),
    Step('full_oracle_size',
         "the size of -1.98 for MZ_t with the true long-run variance beside s2_Delta "
         "(Section 4.2) at the 18 cells of size_figure.py (N = 1,000,000 per cell: its "
         "200,000 draws and the next 800,000 of the same streams), regenerated and "
         "compared",
         ('mlb/oracle_size.py', '--nrep', '1000000', '--jobs', '{jobs}'), 267.6,
         compare=(('output/replicate/steps/oracle_size/oracle_size.csv', 'reference/calibration/oracle_size/oracle_size.csv'), ('output/replicate/steps/oracle_size/oracle_size.json', 'reference/calibration/oracle_size/oracle_size.json'),),
         ignore_keys=('seconds', 'fingerprint')),
    Step('pt_exact_quick',
         'exact critical values, sizes and powers of P_T, MPT, MZ_alpha and MSB (two '
         'quadratic-form variance estimators) on the 54 designs of the lattice at T = 50 '
         'and the equispaced cells at T = 100, recomputed; each '
         'row written compared with the shipped row of the same design (the shipped '
         'table holds the rows the text prints)',
         ('mlb/pt_exact.py', '--quick', '--jobs', '{jobs}'), 132.0,
         compare=(('output/replicate/steps/pt_exact_quick/pt_exact_cv.csv', 'reference/calibration/pt_exact/pt_exact_cv.csv', Rows(8)), )),
    Step('pt_exact_ers',
         "the exact critical values of P_T (omega2_ERS, no break, T = 50, 100, 200) beside ERS (1996), Table I, and equal to the reference table's rows",
         ('mlb/pt_exact.py', '--ers-table', '--out-dir', 'output/replicate/steps/pt_exact_ers'), 2.0,
         check="pt_exact.py --ers-table: the twelve exact critical values of P_T with no break equal the reference table's rows within 1e-9 max(1, |x|); the values of Elliott, Rothenberg and Stock (1996, Table I) are printed beside them as information"),
    Step('pt_exact_equispaced',
         'exact critical values, sizes and powers of P_T, MPT, MZ_alpha and MSB with s2_Delta at the equispaced designs (m = 0, ..., 5 at T = 50 and 100; m = 0, 1, 2 at T = 52), and the exact power and the size against its limit critical value of the envelope test (sigma^2 known, u_0 = 0) at the same break dates, recomputed and compared',
         ('mlb/pt_exact.py', '--equispaced', '--out-dir', 'output/replicate/steps/pt_exact_equispaced'), 10.0,
         compare=(('output/replicate/steps/pt_exact_equispaced/pt_exact_equispaced.csv', 'reference/calibration/pt_exact/pt_exact_equispaced.csv'),)),
    Step('full_pt_exact',
         'exact critical values, sizes and powers of P_T, MPT, MZ_alpha and MSB on 555 '
         'rows (467 designs), regenerated and compared: every shipped row (the rows the '
         'text prints) written and equal',
         ('mlb/pt_exact.py', '--jobs', '{jobs}'), 1168.0,
         compare=(('output/replicate/steps/pt_exact/pt_exact_cv.csv', 'reference/calibration/pt_exact/pt_exact_cv.csv', Subset(8)), ('output/replicate/steps/pt_exact/pt_exact_summary.json', 'reference/calibration/pt_exact/pt_exact_summary.json'),),
         ignore_keys=('fingerprint', 'wall_seconds', 'read_from_checkpoints')),
    Step('pt_rule',
         'the rule for cbar for the feasible P_T, exactly: the 88 configurations of the rule comparison and the values of the noncentrality parameter at (2, 60), recomputed and compared',
         ('mlb/pt_rule.py', '--quick', '--jobs', '{jobs}'), 61.0,
         compare=(('output/replicate/steps/pt_rule_quick/pt_rule_configs.csv', 'reference/calibration/pt_rule/pt_rule_configs.csv'), ('output/replicate/steps/pt_rule_quick/pt_rule_noncentrality_values.csv', 'reference/calibration/pt_rule/pt_rule_noncentrality_values.csv'), ('output/replicate/steps/pt_rule_quick/pt_rule_summary.json', 'reference/calibration/pt_rule/pt_rule_summary.json'),),
         ignore_keys=('fingerprint', 'wall_seconds', 'read_from_checkpoints')),
    Step('five_stats_mc_quick',
         'the five unit-root statistics in finite samples (64 designs, four error laws, c = 0, -7, -10, two variance estimators): a head run (R = 2,000 per cell, R_cv = 4,000 per critical-value stream, the same seeds), regenerated and compared',
         ('mlb/five_stats_mc.py', '--quick', '--work', 'output/replicate/steps/five_stats_mc_quick_work', '--jobs', '{jobs}'), 140.0,
         compare=(('output/replicate/steps/five_stats_mc_quick/five_stats_mc.csv', 'reference/serial_dependence/five_stats_mc/quick/five_stats_mc.csv'), ('output/replicate/steps/five_stats_mc_quick/five_stats_mc_cv.csv', 'reference/serial_dependence/five_stats_mc/quick/five_stats_mc_cv.csv'), ('output/replicate/steps/five_stats_mc_quick/five_stats_mc.json', 'reference/serial_dependence/five_stats_mc/quick/five_stats_mc.json'),),
         ignore_keys=('fingerprint', 'seconds_cv', 'wall_seconds', 'read_from_checkpoints'),
         fresh=('output/replicate/steps/five_stats_mc_quick_work',)),
    Step('five_stats_k2_quick',
         'the five statistics at the distant alternatives c = -5, -15, -20, their validation against the exact power and the paired table of P_T against its tangency-point arm and MZ_t: a head run (R = 2,000 per cell, the same seeds), regenerated and compared',
         ('mlb/five_stats_k2.py', '--quick', '--work', 'output/replicate/steps/five_stats_k2_quick_work', '--jobs', '{jobs}'), 97.0,
         compare=(('output/replicate/steps/five_stats_k2_quick/five_stats_k2.json', 'reference/serial_dependence/five_stats_k2/quick/five_stats_k2.json'), ('output/replicate/steps/five_stats_k2_quick/five_stats_k2_paired.csv', 'reference/serial_dependence/five_stats_k2/quick/five_stats_k2_paired.csv'), ),
         ignore_keys=('fingerprint', 'wall_seconds', 'read_from_checkpoints', 'inputs', 'stopped'),
         fresh=('output/replicate/steps/five_stats_k2_quick_work',)),
    Step('full_five_stats_mc',
         'the five unit-root statistics in finite samples (64 designs, four error laws, c = 0, -7, -10, two variance estimators; R = 250,000 per cell, R_cv = 1,000,000), regenerated and compared',
         ('mlb/five_stats_mc.py', '--jobs', '{jobs}'), 12599.0,
         compare=(('output/replicate/steps/five_stats_mc/five_stats_mc.csv', 'reference/serial_dependence/five_stats_mc/five_stats_mc.csv'), ('output/replicate/steps/five_stats_mc/five_stats_mc_cv.csv', 'reference/serial_dependence/five_stats_mc/five_stats_mc_cv.csv'), ('output/replicate/steps/five_stats_mc/five_stats_mc.json', 'reference/serial_dependence/five_stats_mc/five_stats_mc.json'),),
         ignore_keys=('fingerprint', 'seconds_cv', 'wall_seconds', 'read_from_checkpoints')),
    Step('full_five_stats_k2',
         'the five statistics at the distant alternatives c = -5, -15, -20 (R = 250,000 per cell), their validation against the exact power and the paired tables, regenerated and compared',
         ('mlb/five_stats_k2.py', '--jobs', '{jobs}'), 8397.0,
         compare=(('output/replicate/steps/five_stats_k2/five_stats_k2.json', 'reference/serial_dependence/five_stats_k2/five_stats_k2.json'), ('output/replicate/steps/five_stats_k2/five_stats_k2_paired.csv', 'reference/serial_dependence/five_stats_k2/five_stats_k2_paired.csv'), ),
         ignore_keys=('fingerprint', 'wall_seconds', 'read_from_checkpoints', 'inputs', 'stopped')),
    Step('ls_median_bias_quick',
         'the median bias of least squares by the number of level dummies (T = 52): a head run (R = 2,000 per cell, the same seeds), regenerated and compared',
         ('mlb/ls_median_bias.py', '--quick', '--work', 'output/replicate/steps/ls_median_bias_quick_work', '--jobs', '{jobs}'), 7.0,
         compare=(('output/replicate/steps/ls_median_bias_quick/ls_median_bias.csv', 'reference/serial_dependence/ls_median_bias/quick/ls_median_bias.csv'), ('output/replicate/steps/ls_median_bias_quick/ls_median_bias.json', 'reference/serial_dependence/ls_median_bias/quick/ls_median_bias.json'),),
         ignore_keys=('fingerprint', 'jobs', 'chunks_read_from_checkpoints', 'wall_seconds'),
         fresh=('output/replicate/steps/ls_median_bias_quick_work',)),
    Step('full_ls_median_bias',
         'the median bias of least squares by the number of level dummies (T = 52, 40 cells, R = 100,000), regenerated and compared',
         ('mlb/ls_median_bias.py', '--jobs', '{jobs}'), 83.0,
         compare=(('output/replicate/steps/ls_median_bias/ls_median_bias.csv', 'reference/serial_dependence/ls_median_bias/ls_median_bias.csv'), ('output/replicate/steps/ls_median_bias/ls_median_bias.json', 'reference/serial_dependence/ls_median_bias/ls_median_bias.json'),),
         ignore_keys=('fingerprint', 'jobs', 'chunks_read_from_checkpoints', 'wall_seconds')),
    Step('sieve_size_mc_pt_quick',
         'the nested sieve Monte Carlo (MZ_t, P_T, MZ_alpha, P_T at the tangency point; rules I and II): the head run, the first 20 outer replications of each of the 72 (cell, hypothesis) pairs with B = 999, regenerated and compared',
         ('mlb/sieve_size_mc_pt.py', '--quick', '--jobs', '{jobs}'), 75.0,
         compare=(('output/replicate/steps/sieve_size_mc_pt_quick/sieve_size_mc_pt.csv', 'reference/serial_dependence/sieve_size_mc/quick/sieve_size_mc_pt.csv'), ('output/replicate/steps/sieve_size_mc_pt_quick/sieve_size_mc_pt.json', 'reference/serial_dependence/sieve_size_mc/quick/sieve_size_mc_pt.json'),),
         ignore_keys=('fingerprint', 'jobs', 'cpu_seconds_per_cell', 'wall_seconds', 'resumed_blocks', 'mzt_columns_vs_sieve_size_mc_csv')),
    Step('asy_size_maic_quick',
         'the size of the asymptotic critical values with s2_AR and the MAIC on the grid of the critical-value table: 20 blocks of 50 replications of every stream (the first 1,000), regenerated and compared',
         ('mlb/asy_size_maic.py', '--quick', '--jobs', '{jobs}'), 14.0,
         compare=(('output/replicate/steps/asy_size_maic_quick/asy_size_rates.csv', 'reference/serial_dependence/asy_size_maic/quick/asy_size_rates.csv'), ('output/replicate/steps/asy_size_maic_quick/asy_size_quantiles.csv', 'reference/serial_dependence/asy_size_maic/quick/asy_size_quantiles.csv'), ('output/replicate/steps/asy_size_maic_quick/asy_size_cells.csv', 'reference/serial_dependence/asy_size_maic/quick/asy_size_cells.csv'), ('output/replicate/steps/asy_size_maic_quick/asy_size_maic.json', 'reference/serial_dependence/asy_size_maic/quick/asy_size_maic.json'),),
         ignore_keys=('fingerprint', 'read_from_checkpoints', 'wall_seconds', 'max_abs_z_a', 'max_abs_z_b', 'to_look_at', 'rerun_positions', 'rerun_max_abs_z')),
    Step('ar1_rho08_iv_quick',
         'the nested sieve Monte Carlo under AR(1) errors with root 0.8: the first 20 outer replications of each of the 12 (cell, hypothesis) pairs with B = 999, regenerated and compared',
         ('mlb/ar1_rho08.py', '--part', 'iv', '--quick', '--jobs', '{jobs}'), 22.0,
         compare=(('output/replicate/steps/ar1_rho08_quick/sieve_size_mc_pt_rho08.csv', 'reference/serial_dependence/ar1_rho08/quick/sieve_size_mc_pt_rho08.csv'), ('output/replicate/steps/ar1_rho08_quick/ar1_rho08_iv.json', 'reference/serial_dependence/ar1_rho08/quick/ar1_rho08_iv.json'),),
         ignore_keys=('fingerprint', 'jobs', 'wall_seconds', 'blocks_read_from_checkpoints')),
    Step('sieve_size_varbreak_quick',
         'the sieve procedure under variance breaks at the Australian dates of design E: the first 20 outer replications of each of the 4 cells with B = 999, regenerated and compared',
         ('mlb/sieve_size_varbreak.py', '--quick', '--jobs', '{jobs}'), 17.0,
         compare=(('output/replicate/steps/sieve_size_varbreak_quick/sieve_size_varbreak.csv', 'reference/application/sieve_size_varbreak/quick/sieve_size_varbreak.csv'), ('output/replicate/steps/sieve_size_varbreak_quick/sieve_size_varbreak.json', 'reference/application/sieve_size_varbreak/quick/sieve_size_varbreak.json'),),
         ignore_keys=('fingerprint', 'jobs', 'cpu_seconds_per_cell', 'wall_seconds', 'resumed_blocks')),
    Step('full_sieve_size_mc_pt',
         'the nested sieve Monte Carlo (R = 5,000 outer, B = 999 inner, 72 pairs), regenerated and compared',
         ('mlb/sieve_size_mc_pt.py', '--jobs', '{jobs}'), 15000.0,
         compare=(('output/replicate/steps/sieve_size_mc_pt/sieve_size_mc_pt.csv', 'reference/serial_dependence/sieve_size_mc/sieve_size_mc_pt.csv'), ('output/replicate/steps/sieve_size_mc_pt/sieve_size_mc_pt.json', 'reference/serial_dependence/sieve_size_mc/sieve_size_mc_pt.json'),),
         ignore_keys=('fingerprint', 'jobs', 'cpu_seconds_per_cell', 'wall_seconds', 'resumed_blocks', 'mzt_columns_vs_sieve_size_mc_csv')),
    Step('full_asy_size_maic',
         'the size of the asymptotic critical values with s2_AR and the MAIC (66 streams, '
         '200,000 replications each), regenerated and compared (the quantiles: every '
         'shipped row, the rows the text prints, written and equal)',
         ('mlb/asy_size_maic.py', '--jobs', '{jobs}'), 1227.0,
         compare=(('output/replicate/steps/asy_size_maic/asy_size_rates.csv', 'reference/serial_dependence/asy_size_maic/asy_size_rates.csv'), ('output/replicate/steps/asy_size_maic/asy_size_quantiles.csv', 'reference/serial_dependence/asy_size_maic/asy_size_quantiles.csv', Subset(10)), ('output/replicate/steps/asy_size_maic/asy_size_cells.csv', 'reference/serial_dependence/asy_size_maic/asy_size_cells.csv'), ('output/replicate/steps/asy_size_maic/asy_size_maic.json', 'reference/serial_dependence/asy_size_maic/asy_size_maic.json'),),
         ignore_keys=('fingerprint', 'read_from_checkpoints', 'wall_seconds', 'max_abs_z_a', 'max_abs_z_b', 'to_look_at', 'rerun_positions', 'rerun_max_abs_z')),
    Step('full_ar1_rho08_iv',
         'the nested sieve Monte Carlo under AR(1) errors with root 0.8 (R = 5,000 outer, B = 999 inner, 12 pairs), regenerated and compared',
         ('mlb/ar1_rho08.py', '--part', 'iv', '--jobs', '{jobs}'), 2751.5,
         compare=(('output/replicate/steps/ar1_rho08/sieve_size_mc_pt_rho08.csv', 'reference/serial_dependence/ar1_rho08/sieve_size_mc_pt_rho08.csv'), ('output/replicate/steps/ar1_rho08/ar1_rho08_iv.json', 'reference/serial_dependence/ar1_rho08/ar1_rho08_iv.json'),),
         ignore_keys=('fingerprint', 'jobs', 'wall_seconds', 'blocks_read_from_checkpoints')),
    Step('full_sieve_size_varbreak',
         'the sieve procedure under variance breaks at the Australian dates of design E (R = 5,000 outer, B = 999 inner, 4 cells), regenerated and compared',
         ('mlb/sieve_size_varbreak.py', '--jobs', '{jobs}'), 792.0,
         compare=(('output/replicate/steps/sieve_size_varbreak/sieve_size_varbreak.csv', 'reference/application/sieve_size_varbreak/sieve_size_varbreak.csv'), ('output/replicate/steps/sieve_size_varbreak/sieve_size_varbreak.json', 'reference/application/sieve_size_varbreak/sieve_size_varbreak.json'),),
         ignore_keys=('fingerprint', 'jobs', 'cpu_seconds_per_cell', 'wall_seconds', 'resumed_blocks')),
    Step('kolmogorov_distance_rows',
         'the distance between the finite-sample and the limit law of L_T at the 54 designs '
         'of the lattice at T = 50 and their fractions at T = 100, 200, 400: the extreme '
         'rows of T d_T of the reference (at most six), recomputed exactly and compared',
         ('mlb/kolmogorov_distance.py', '--quick', '--jobs', '{jobs}'), 155.0,
         compare=(('output/replicate/steps/kolmogorov_distance_quick/kolmogorov_distance.csv', 'reference/theory/kolmogorov_distance/kolmogorov_distance.csv', Rows(7)),),
         tol=_TOL_KD, located=_loc_kd('kolmogorov_distance_quick')),
    Step("kolmogorov_distance_table",
         "T times the Kolmogorov distance at cbar = -7 under the null and at c = cbar "
         "(Table S1 of the supplement, Section S3.2): its table rendered from "
         "reference/theory/kolmogorov_distance/",
         (PY + "kolmogorov_distance.py", "--table-from-reference", "--out-dir",
          "output/replicate/steps/kolmogorov_distance_table"), 1.1,
         source="reference",
         regenerated_by=("full_kolmogorov_distance (replicate_sec_2_3.py, replicate_sec_4.py, "
                         "replicate_sec_5.py, replicate_sup_S2.py, replicate_sup_S3.py or "
                         "replicate_sup_S4.py --full)"),
         check="kolmogorov_distance.py --table-from-reference: the ranges over the designs "
               "of T d_T at cbar = -7, both ends rounded half up to two decimals, rendered "
               "from the reference rows by dist_table; nothing is computed or compared",
         products=("output/replicate/steps/kolmogorov_distance_table/stab_dist.tex",)),
    Step('full_kolmogorov_distance',
         'the distance between the finite-sample and the limit law of L_T at the 54 designs '
         'of the lattice at T = 50 and their fractions at T = 100, 200, 400: all 864 rows '
         '(54 designs x 4 T x 2 cbar x 2 laws), recomputed exactly and compared',
         ('mlb/kolmogorov_distance.py', '--jobs', '{jobs}'), 5073.0,
         compare=(('output/replicate/steps/kolmogorov_distance/kolmogorov_distance.csv', 'reference/theory/kolmogorov_distance/kolmogorov_distance.csv'), ('output/replicate/steps/kolmogorov_distance/kolmogorov_distance_summary.json', 'reference/theory/kolmogorov_distance/kolmogorov_distance_summary.json'),),
         ignore_keys=('fingerprint',),
         tol=_TOL_KD, located=_loc_kd('kolmogorov_distance')),
    Step('lemma1_designs',
         "the quasi-differenced Gram matrix G_T - I of Lemma 1 (trace, v'Dv, certified "
         "spectral norm) on the 432 surface configurations, recomputed exactly "
         "and compared",
         ('mlb/lemma1_designs.py', '--quick'), 1.0,
         compare=(('output/replicate/steps/lemma1_designs_quick/lemma1_surface.csv', 'reference/theory/lemma1_designs/lemma1_surface.csv'), ('output/replicate/steps/lemma1_designs_quick/lemma1_designs_summary.json', 'reference/theory/lemma1_designs/lemma1_designs_summary.json'),)),
    Step('theory_readings',
         'four results recomputed from the shipped files (the power gap of the flat envelope, the constant-mean half-lives and their medians, the Berger-Boos p-values, the Holm-adjusted P_T p-values over the eight) and compared',
         ('mlb/theory_readings.py', '--quick'), 1.0,
         compare=(('output/replicate/steps/theory_readings_quick/theory_readings.json', 'reference/theory/theory_readings/theory_readings.json'),)),
    Step('general_designs',
         'the break designs of the general results at T = 50 (the 54 designs of the lattice '
         'and the equispaced designs) and their exact tangency points: the constant, the '
         'seven one-break designs and the equispaced design with five breaks, recomputed '
         'exactly and compared with the reference rows',
         ('mlb/general_designs.py', '--quick', '--jobs', '{jobs}'), 6.0,
         compare=(('output/replicate/steps/general_designs_quick/general_designs.csv', 'reference/theory/designs/general_designs.csv', Rows(1)),)),
    Step('full_general_designs',
         'the break designs of the general results at T = 50 and their exact tangency '
         'points: all 58 rows, recomputed exactly and compared',
         ('mlb/general_designs.py', '--jobs', '{jobs}'), 10.0,
         compare=(('output/replicate/steps/general_designs/general_designs.csv', 'reference/theory/designs/general_designs.csv'),)),
    Step('lemma2_identity',
         'the finite-sample identity of the GLS constant estimate (Lemma 2; exact, 2,028 '
         'designs) and the table of omega_T, recomputed and compared',
         ('mlb/lemma2_identity.py', '--quick'), 2.0,
         compare=(('output/replicate/steps/lemma2_identity_quick/lemma2_identity.json', 'reference/theory/lemma2/lemma2_identity.json'), ('output/replicate/steps/lemma2_identity_quick/lemma2_omega.csv', 'reference/theory/lemma2/lemma2_omega.csv'),)),
    Step('limit_cv_rows',
         'the size of the limiting critical value and the exact power at -7 (Table 1, '
         'Panel B): the 54 designs of the lattice at T = 50, recomputed exactly and '
         'compared with the reference rows',
         ('mlb/limit_cv_size.py', '--quick', '--jobs', '{jobs}'), 44.0,
         compare=(('output/replicate/steps/limit_cv_size_quick/limit_cv_designs.csv', 'reference/theory/limit_cv_size/limit_cv_designs.csv', Rows(3)),),
         located=_loc_lcv('limit_cv_size_quick')),
    Step('full_limit_cv_size',
         'the size of the limiting critical value and the exact power at -7: the 216 design rows (54 designs at T = 50, 100, 200, 400) and the 432 surface configurations, recomputed exactly and compared',
         ('mlb/limit_cv_size.py', '--jobs', '{jobs}'), 412.0,
         compare=(('output/replicate/steps/limit_cv_size/limit_cv_designs.csv', 'reference/theory/limit_cv_size/limit_cv_designs.csv'), ('output/replicate/steps/limit_cv_size/limit_cv_summary.json', 'reference/theory/limit_cv_size/limit_cv_summary.json'),),
         ignore_keys=('fingerprint',),
         located=_loc_lcv('limit_cv_size')),
    Step('remainder_matrix',
         'the remainder of the quadratic form of L_T on the null slice and the diagonal (surface, scale in T), recomputed and compared',
         ('mlb/remainder_matrix.py', '--quick'), 2.0,
         compare=(('output/replicate/steps/remainder_matrix_quick/remainder_surface.csv', 'reference/theory/remainder/remainder_surface.csv'), ('output/replicate/steps/remainder_matrix_quick/remainder_scale.csv', 'reference/theory/remainder/remainder_scale.csv'), ('output/replicate/steps/remainder_matrix_quick/remainder_summary.json', 'reference/theory/remainder/remainder_summary.json'),)),
]
# ---- end of the list of steps
STEPS = {s.key: s for s in _steps}
assert len(STEPS) == len(_steps), "duplicate step key"
for _s in _steps:
    assert not _s.info_rc or _s.compare, f"{_s.key}: info_rc without compare"
    assert all(len(c) == 2 or isinstance(c[2], (Rows, Subset)) for c in _s.compare), _s.key
    assert all(c[1].startswith("reference/") for c in _s.compare), _s.key
    assert _s.source in ("recomputed", "reference"), _s.key
    assert (_s.source == "reference") == bool(_s.regenerated_by), _s.key
    assert all(n in STEPS for n in _s.needs), _s.key


def plan(keys):
    """The steps to run for the step keys given, in order: a step's prerequisites
    first, each step once."""
    out = []

    def add(k):
        if k in out:
            return
        for n in STEPS[k].needs:
            add(n)
        out.append(k)

    for k in keys:
        add(k)
    return out


def seconds(keys):
    """The estimated wall time (8 workers) of the plan of the step keys given."""
    return sum(STEPS[k].seconds for k in plan(keys))
