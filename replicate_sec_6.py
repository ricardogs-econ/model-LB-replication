#!/usr/bin/env python3
"""Section 6 of the article: Application: The Persistence of Real Exchange Rates.

Exhibits: Section 6 (Figure 2 and Table 4) and its restatements in the abstract, the
introduction, the conclusion and the data availability statement.

    python replicate_sec_6.py                  # quick mode: about 7.7 min at 8 workers
    python replicate_sec_6.py --full           # the warning and the plan; runs nothing
    python replicate_sec_6.py --full --yes     # regenerates the simulations: about 6.0 h
    python replicate_sec_6.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section 6 of the article: Application: The Persistence of Real Exchange Rates"
EXHIBITS = (
    ("Figure 2",
     "the nine series with the break dates of design E and the regime means, "
     "and the facts of Section 6.1, recomputed from inputs/ppp_panel.csv "
     "(reference/figures/Figure_2_data.csv, "
     "reference/application/main/series_summary.json)"),
    ("Table 4",
     "the statistics of the nine series and c-bar_1/2 recomputed on the "
     "data; the simulated nulls read from reference/application/main/ "
     "(--full regenerates them); P_T beside MZ_t recomputed at R // 100 "
     "(reference/application/ppp_pt/); the table rendered"),
    ("Sections 6.3-6.4: the count, the band's power, the sets",
     "read from reference/application/main/ (--full regenerates them)"),
    ("Section 6.5: the half-lives",
     "the grid bootstrap (B = 19,999) recomputed"),
    ("Section 6.4: the robust level-shift tests",
     "recomputed on the nine series (reference/application/robust_tests/)"),
    ("Section 6.1: the admission gate",
     "the sizes of the gate read from reference/application/admission/ (--full "
     "regenerates them and the critical values of C6); the size given admission at "
     "a head run recomputed"),
    ("Section 6.3: the variance profile",
     "recomputed (R = 200,000 per cell, B = 19,999) from the application's "
     "reference values and compared with reference/application/variance/ (--full "
     "regenerates it)"),
    ("Sections 6.1-6.3: the weight on the sample mean, the sizes at the sieves, "
     "the Berger-Boos p-values, the Holm-adjusted P_T p-value, the variance breaks",
     "omega_T recomputed exactly (reference/theory/lemma2/); Table 3's sizes at the "
     "currencies' sieves from a head run (reference/serial_dependence/sieve_size_mc/; "
     "--full regenerates them); the Berger-Boos p-values read from "
     "reference/application/main/ (--full regenerates them); the Holm-adjusted P_T "
     "p-values recomputed from the shipped files (reference/theory/theory_readings/); "
     "the complete sieve procedure with the variance changed at the Australian dates "
     "at a head run (reference/application/sieve_size_varbreak/; --full regenerates it)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("figure_series", "regime_events", "sj_events", "app_design", "app_data",
         "sj_design", "sj_data", "half_lives", "robust_tests", "ppp_tables", "ppp_pt",
         "model_lb_table4", "ppp_designs_op", "admission_size", "robust_ls_power",
         "ls_median_bias_quick", "ppp_pt_sj_quick", "variance_scope", "lemma2_identity",
         "sieve_size_mc_pt_quick", "theory_readings", "sieve_size_varbreak_quick")
FULL = ("figure_series", "regime_events", "sj_events", "app_design", "app_data",
        "full_app_null", "full_app_power", "full_app_joint", "full_half_lives",
        "full_app_sets", "full_app_readings", "sj_design", "sj_data", "full_sj_null",
        "full_sj_hl", "full_sj_sets", "full_sj_readings", "full_variance_scope",
        "robust_tests", "ppp_tables", "full_ppp_pt", "full_model_lb_table4",
        "full_ppp_designs_op", "full_c6", "full_gate_sizes", "full_admission_size",
        "full_robust_ls_power", "full_ppp_pt_sj", "full_ls_median_bias", "full_app_bb",
        "lemma2_identity", "full_sieve_size_mc_pt", "theory_readings",
        "full_sieve_size_varbreak")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sec_6.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
