#!/usr/bin/env python3
"""Section S3 of the supplement: Design of the Computations.

Exhibits: Sections S3.1-S3.6 of the supplement, and Tables S1 and S2.

    python replicate_sup_S3.py                  # quick mode: about 17.1 min at 8 workers
    python replicate_sup_S3.py --full           # the warning and the plan; runs nothing
    python replicate_sup_S3.py --full --yes     # regenerates the simulations: about 16.0 h
    python replicate_sup_S3.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section S3 of the supplement: Design of the Computations"
EXHIBITS = (
    ("S3.1: the calibration grid",
     "the exact surface, its trimming, the rate and the (m+1) regularity "
     "recomputed (reference/calibration/)"),
    ("S3.2 and Table S1: the distance to the limit",
     "the extreme rows of T d_T (at most six) at the 54 designs of the lattice at "
     "T = 50 and their fractions at T = 100, 200 and 400, and the limiting critical "
     "value at the 54 designs at T = 50, recomputed exactly, with the designs and "
     "their tangency points (reference/theory/designs/general_designs.csv, "
     "reference/theory/kolmogorov_distance/, reference/theory/limit_cv_size/; "
     "--full regenerates the three); Table S1 rendered from "
     "reference/theory/kolmogorov_distance/kolmogorov_distance.csv"),
    ("S3.3: exact critical values",
     "recomputed exactly on the 54 designs of the lattice at T = 50 and the "
     "equispaced cells at T = 100 (reference/calibration/pt_exact/; --full "
     "regenerates the whole table)"),
    ("S3.4 and Table S2: the noncentrality parameter",
     "the rule comparison and the five statistics under serially dependent "
     "innovations: the quick runs recomputed, the full runs read from "
     "reference/ (--full regenerates them)"),
    ("S3.4: trend-calibrated values",
     "the CKP (2009) response surface re-evaluated; the power of the "
     "over-detrending shortcuts read from "
     "reference/calibration/overdetrend_power.json (--full regenerates its "
     "428,000,000 draws)"),
    ("S3.5: simulations with the autoregressive estimator",
     "the oracle cells, the MAIC lag-zero shares and the asymptotic-size "
     "grid: the quick runs recomputed (--full regenerates them)"),
    ("S3.6: the sieve procedure",
     "the head of the sieve Monte Carlo recomputed "
     "(reference/serial_dependence/sieve_size_mc/, "
     "reference/serial_dependence/ar1_rho08/; --full regenerates them, with the "
     "application's sets that the cells of design E start from)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope", "tabcv_from_reference", "regime_events", "general_designs",
         "kolmogorov_distance_rows", "kolmogorov_distance_table", "exact_surface",
         "propflat", "regularity", "surface_summaries", "prose_grid", "rule_agreement",
         "oracle_cells",
         "ckp_table1", "pt_exact_quick", "pt_exact_ers", "pt_rule", "limit_cv_rows",
         "maic_cells", "ar1_recalibration", "ar1_table", "five_stats_mc_quick",
         "five_stats_k2_quick", "sieve_size_mc_pt_quick", "asy_size_maic_quick",
         "ar1_rho08_iv_quick", "app_design")
FULL = ("limit_envelope", "tabcv_from_reference", "regime_events", "full_general_designs",
        "full_kolmogorov_distance", "kolmogorov_distance_table", "exact_surface",
        "full_tabcv_blocks",
        "full_tabcv_table", "full_overdetrend", "propflat", "regularity",
        "surface_summaries", "prose_grid", "full_rule_comparison",
        "full_oracle", "full_ar1_size_power", "ckp_table1", "full_pt_exact", "pt_rule",
        "full_limit_cv_size", "full_maic_T45_100", "full_maic_T150_300",
        "ar1_recalibration", "full_five_stats_mc", "full_five_stats_k2",
        "full_sieve_size_mc_pt", "full_asy_size_maic", "full_ar1_rho08_iv", "app_design",
        "full_app_null", "full_half_lives", "full_app_sets")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sup_S3.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
