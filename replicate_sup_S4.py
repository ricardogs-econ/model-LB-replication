#!/usr/bin/env python3
"""Section S4 of the supplement: Application.

Exhibits: Sections S4.1-S4.8 of the supplement, and Tables S3 and S4.

    python replicate_sup_S4.py                  # quick mode: about 14.5 min at 8 workers
    python replicate_sup_S4.py --full           # the warning and the plan; runs nothing
    python replicate_sup_S4.py --full --yes     # regenerates the simulations: about 7.9 h
    python replicate_sup_S4.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section S4 of the supplement: Application"
EXHIBITS = (
    ("S4.1: admission and break dates",
     "the event dates, the seed list and the statistics on the data (stage data of "
     "mlb/ppp_application.py) recomputed; the "
     "admission sizes and critical values read from "
     "reference/application/admission/ (--full regenerates them)"),
    ("S4.2-S4.3: multiplicity, cross-section dependence and power in the Rogoff band",
     "rendered from reference/application/main/; the count law with a one-factor "
     "correlation at a head run (R = 2,000 per hypothesis) recomputed "
     "(reference/application/count_law_rhat/; --full regenerates them)"),
    ("S4.4 and Table S3: the sensitivity designs",
     "the designs E, S1 to S4 and S-JST (labels of designs, not of sections) rendered "
     "from reference/application/; "
     "P_T beside MZ_t and the Berger-Boos sets recomputed at R // 100 "
     "(--full regenerates them)"),
    ("S4.5: robust level-shift tests",
     "recomputed (reference/application/robust_tests/); their power at a head run "
     "(R = 10 per currency and noise) recomputed "
     "(reference/application/robust_ls_power/; --full regenerates it)"),
    ("S4.6 and Table S4: half-lives",
     "the half-lives recomputed (B = 19,999); the readings of the half-lives "
     "recomputed from the shipped files (reference/theory/theory_readings/), with "
     "the limit envelope and the exact power that the breaks cost that they read "
     "recomputed (reference/theory/limit_envelope/, "
     "reference/calibration/propflat_exact/); the median bias of the "
     "least-squares estimate at a head run (R = 2,000 per cell); the tables "
     "rendered"),
    ("S4: the exact surface of tangency points",
     "recomputed exactly (reference/calibration/cbar_surface_exact/), with "
     "Table 1, whose Panel B is rendered from the 54 designs of the lattice at "
     "T = 50 of the limiting critical value and the distance to the limit they "
     "read, with the designs (reference/theory/designs/general_designs.csv, "
     "reference/theory/limit_cv_size/, reference/theory/kolmogorov_distance/; "
     "--full regenerates the three)"),
    ("S4.7: size under the variance profile, and the sieve procedure under variance breaks",
     "recomputed (R = 200,000 per cell, B = 19,999) from the application's "
     "reference values and compared with reference/application/variance/; the "
     "complete sieve procedure with the variance changed at the Australian dates at a "
     "head run (reference/application/sieve_size_varbreak/; --full regenerates it), "
     "beside the same procedure with a constant variance (the Australian cell of "
     "Table 3, reference/serial_dependence/sieve_size_mc/; head run, --full "
     "regenerates it)"),
    ("S4.8: the point-optimal statistic",
     "P_T at the three columns recomputed at R // 100 "
     "(reference/application/ppp_pt/; --full regenerates it)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope", "propflat", "theory_readings", "general_designs",
         "kolmogorov_distance_rows", "limit_cv_rows", "exact_surface", "figure_series",
         "regime_events", "sj_events", "app_seeds", "app_design", "app_data", "sj_design",
         "sj_data", "half_lives", "robust_tests", "ppp_tables", "ppp_pt",
         "model_lb_table4", "ppp_designs_op", "admission_size", "count_law_rhat_b",
         "robust_ls_power", "ls_median_bias_quick", "bb_sets_quick", "ppp_pt_sj_quick",
         "variance_scope", "sieve_size_varbreak_quick", "sieve_size_mc_pt_quick")
FULL = ("limit_envelope", "propflat", "theory_readings", "full_general_designs",
        "full_kolmogorov_distance", "full_limit_cv_size", "exact_surface", "figure_series",
        "regime_events", "sj_events", "app_seeds", "app_design", "app_data",
        "full_app_null", "full_app_bb", "full_app_power", "full_app_joint",
        "full_half_lives", "full_app_sets", "full_app_readings", "sj_design", "sj_data",
        "full_sj_null", "full_sj_hl", "full_sj_sets", "full_sj_readings",
        "full_variance_scope", "robust_tests", "ppp_tables", "full_ppp_pt",
        "full_model_lb_table4", "full_ppp_designs_op", "full_admission_size",
        "full_count_law_rhat_b", "full_count_law_rhat_a", "full_robust_ls_power",
        "full_bb_sets", "full_ppp_pt_sj", "full_ls_median_bias", "full_c6",
        "full_gate_sizes", "full_sieve_size_varbreak", "full_sieve_size_mc_pt")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sup_S4.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
