#!/usr/bin/env python3
"""Section 4 of the article: Exact Calibration.

Exhibits: Sections 4.1 to 4.3 (Tables 1 and 2), and their restatements in the abstract,
the introduction and the conclusion.

    python replicate_sec_4.py                  # quick mode: about 16.7 min at 8 workers
    python replicate_sec_4.py --full           # the warning and the plan; runs nothing
    python replicate_sec_4.py --full --yes     # regenerates the simulations: about 11.1 h
    python replicate_sec_4.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section 4 of the article: Exact Calibration"
EXHIBITS = (
    ("Table 1",
     "Panel A: the 432 exact tangency points, recomputed "
     "(reference/calibration/cbar_surface_exact/); the table rendered. Panel B: "
     "the 54 designs of the lattice at T = 50 recomputed exactly, with the designs "
     "and their tangency points (reference/theory/designs/general_designs.csv, "
     "reference/theory/limit_cv_size/; --full: every row, at T = 50, 100, 200 "
     "and 400)"),
    ("Table 2",
     "Panel C: the exact critical values of P_T with s2_Delta, recomputed "
     "(reference/calibration/pt_exact/; --full regenerates the whole table). "
     "Panels A and B: the size and the quantiles of the asymptotic critical values "
     "with s2_AR, a head run recomputed (reference/serial_dependence/asy_size_maic/; "
     "--full regenerates it)"),
    ("Sections 4.1-4.3: the limit, b_inf(-7) and its level of 5%",
     "the limit envelope recomputed exactly (reference/theory/limit_envelope/)"),
    ("Figure 1 (Section 4.1)",
     "the exact envelope at T = 50 of the no-break design and of the equispaced "
     "designs with one break (lambda = 1/2) and two (lambda = 1/3, 2/3) against its "
     "limit, with the four tangency points, recomputed exactly "
     "(reference/figures/Figure_1_data.csv, Figure_1_tangency.csv) and drawn"),
    ("Section 4.1: displacements, the power that the breaks cost, (m+1) regularity, "
     "ranges, trimming",
     "recomputed exactly; the grid summaries re-derived from reference/, with the "
     "MAIC lag-zero shares and the tangency point under AR(1) errors they read "
     "recomputed"),
    ("Section 4.1: the distance to the limit",
     "at the 54 designs of the lattice at T = 50 and their fractions at T = 100, "
     "200 and 400: the extreme rows of T d_T (at most six) recomputed exactly "
     "(reference/theory/kolmogorov_distance/; --full: all 864 rows)"),
    ("Section 4.2: P_T against ERS (1996), the true long-run variance, the limit "
     "quantile",
     "the exact values of P_T recomputed (reference/calibration/pt_exact/); the size "
     "with the true long-run variance at a head run and 8 of the 12 oracle cells "
     "recomputed (--full: 1,000,000 draws per cell and all 12 cells)"),
    ("Section 4.3: fixing -7 against following the tangency point",
     "the exact comparison for P_T recomputed, with its exact powers at (2, 60) "
     "(Section S3.4); the comparison "
     "for MZ_t read from reference/calibration/rule_comparison/ (--full "
     "regenerates it)"),
    ("Section 4.3: the five statistics",
     "head runs recomputed (reference/serial_dependence/five_stats_mc/, "
     "reference/serial_dependence/five_stats_k2/; --full regenerates them)"),
    ("Section 4.3: the power cost of a trend-calibrated c-bar",
     "the CKP (2009) surface re-evaluated; the power read from "
     "reference/calibration/overdetrend_power.json (--full regenerates its "
     "428,000,000 draws)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope", "exact_surface", "figure_envelope", "tabcv_from_reference",
         "propflat", "regularity", "surface_summaries", "general_designs",
         "kolmogorov_distance_rows", "maic_cells", "ar1_recalibration", "prose_grid",
         "rule_agreement", "oracle_cells", "ckp_table1", "oracle_size_quick",
         "pt_exact_quick", "pt_exact_ers", "pt_exact_equispaced", "pt_rule",
         "limit_cv_rows", "five_stats_mc_quick", "five_stats_k2_quick",
         "asy_size_maic_quick")
FULL = ("limit_envelope", "exact_surface", "figure_envelope", "full_figure_size",
        "full_tabcv_blocks", "full_tabcv_table", "full_overdetrend", "propflat",
        "regularity", "surface_summaries", "full_general_designs",
        "full_kolmogorov_distance", "full_maic_T45_100", "full_maic_T150_300",
        "ar1_recalibration", "prose_grid", "full_rule_comparison", "full_oracle",
        "full_ar1_size_power", "ckp_table1", "full_oracle_size", "full_pt_exact",
        "pt_exact_equispaced", "pt_rule", "full_limit_cv_size", "full_five_stats_mc",
        "full_five_stats_k2", "full_asy_size_maic")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sec_4.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
