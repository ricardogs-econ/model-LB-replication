#!/usr/bin/env python3
"""Section 5 of the article: Serially Dependent Innovations.

Exhibits: Section 5 and Table 3; the simulations with s2_AR that Table 2 (Panels A and B)
prints; the MAIC lag-zero share of Section S3.5 of the supplement.

    python replicate_sec_5.py                  # quick mode: about 10.2 min at 8 workers
    python replicate_sec_5.py --full           # the warning and the plan; runs nothing
    python replicate_sec_5.py --full --yes     # regenerates the simulations: about 10.2 h
    python replicate_sec_5.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section 5 of the article: Serially Dependent Innovations"
EXHIBITS = (
    ("Table 3",
     "the sieve procedure: the head of its Monte Carlo recomputed "
     "(reference/serial_dependence/sieve_size_mc/, "
     "reference/serial_dependence/ar1_rho08/; --full regenerates them)"),
    ("Section 5: MZ_t with s2_Delta under AR(1) errors",
     "the size and power read from "
     "reference/serial_dependence/ar1_size_power/ar1_size_power.csv and rendered as "
     "a table that the paper does not print (--full regenerates them)"),
    ("Section 5: the tangency point under AR(1) errors",
     "recomputed exactly (reference/serial_dependence/ar1_recalibration/)"),
    ("Section 5: the grid summaries",
     "re-derived from reference/, with the exact surface and its summaries they "
     "read recomputed (--full: the rule comparison too); the exact surface with "
     "Table 1, whose Panel B is rendered from the 54 designs of the lattice at "
     "T = 50 of the limiting critical value and the distance to the limit they "
     "read, recomputed, with the designs "
     "(reference/theory/designs/general_designs.csv, "
     "reference/theory/limit_cv_size/, reference/theory/kolmogorov_distance/; "
     "--full regenerates the three)"),
    ("Section 5: the application's sieve (R = 200,000, the critical values, u_0 = 0)",
     "read from reference/application/main/; the cells of design E of the sieve "
     "Monte Carlo start from its sets (--full regenerates the application's nulls, "
     "power, count law, half-lives and sets)"),
    ("Section 5 at T = 200; Table 2, Panels A and B",
     "the size and the quantiles of the asymptotic critical values with s2_AR: "
     "a head run recomputed (reference/serial_dependence/asy_size_maic/; --full "
     "regenerates it)"),
    ("Section S3.5 of the supplement: the MAIC lag-zero share",
     "the two cells that bound the printed range recomputed "
     "(reference/calibration/maic_lag_zero/; --full: every cell)"),
    ("Section 5: the five statistics at the distant alternatives",
     "the paired table of P_T against MZ_t: a head run recomputed "
     "(reference/serial_dependence/five_stats_k2/; --full regenerates it)"),
    ("The block critical values with s2_Delta (the i.i.d. critical values of the "
     "AR(1) results of Section 5)",
     "rebuilt from the 20 blocks of "
     "reference/calibration/critical_values_blocks/ (--full regenerates the "
     "blocks)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope", "regime_events", "general_designs", "kolmogorov_distance_rows",
         "limit_cv_rows", "exact_surface", "surface_summaries", "prose_grid", "maic_cells",
         "ar1_recalibration", "tabcv_from_reference", "ar1_table", "sieve_size_mc_pt_quick",
         "asy_size_maic_quick", "ar1_rho08_iv_quick", "five_stats_k2_quick")
FULL = ("limit_envelope", "full_general_designs", "full_kolmogorov_distance",
        "full_limit_cv_size", "exact_surface", "surface_summaries", "full_rule_comparison",
        "prose_grid", "full_maic_T45_100", "full_maic_T150_300", "tabcv_from_reference",
        "full_tabcv_blocks", "full_tabcv_table", "full_ar1_size_power", "ar1_recalibration",
        "regime_events", "app_design", "full_app_null", "full_app_power", "full_app_joint",
        "full_half_lives", "full_app_sets", "full_sieve_size_mc_pt", "full_asy_size_maic",
        "full_ar1_rho08_iv", "full_five_stats_k2")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sec_5.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
