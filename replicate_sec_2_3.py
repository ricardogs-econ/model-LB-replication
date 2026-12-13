#!/usr/bin/env python3
"""Sections 2-3 of the article: Model, Statistics and the Tangency Point; Why the
Limit Is Far.

Exhibits: Sections 2 and 3 (Lemmas 1 and 2) and their restatements in the introduction.

    python replicate_sec_2_3.py                  # quick mode: about 6.0 min at 8 workers
    python replicate_sec_2_3.py --full           # the warning and the plan; runs nothing
    python replicate_sec_2_3.py --full --yes     # regenerates the simulations: about 4.2 h
    python replicate_sec_2_3.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and the small simulations and compares
them with reference/; it shows the long simulations from reference/. --full regenerates
every simulation of the section from the recorded seeds and compares it with
reference/. Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and
compares their files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = ("Sections 2-3 of the article: Model, Statistics and the Tangency Point; "
         "Why the Limit Is Far")
EXHIBITS = (
    ("Section 2: c-bar_inf = -7.01, the slope -0.09; Pi_inf(-7) = 0.499 (Table 1)",
     "the limit envelope, recomputed exactly "
     "(reference/theory/limit_envelope/)"),
    ("Section 2: the exact surface of tangency points (its level of 5%)",
     "recomputed exactly (reference/calibration/cbar_surface_exact/), with "
     "Table 1, which the exact surface renders, its Panel B from the 54 "
     "designs of the lattice at T = 50 of the limiting critical value and the "
     "distance to the limit they read, recomputed, with the designs "
     "(reference/theory/designs/general_designs.csv, "
     "reference/theory/limit_cv_size/, reference/theory/kolmogorov_distance/; "
     "--full regenerates the three)"),
    ("Section 2: strict decrease of the envelope on K = [-20, -3]",
     "the verdicts of reference/calibration/envelope_monotonicity/ (--full "
     "recomputes them, with the files whose configurations they scan: the "
     "trimming of the surface, the lattices of reference/calibration/propflat_exact/ "
     "and the configurations of reference/calibration/rule_comparison/)"),
    ("Section 3: c-bar = -13.5 of ERS (1996)",
     "read from reference/calibration/overdetrend_power.json (--full regenerates "
     "its 428,000,000 draws)"),
    ("Section 3.1, Lemma 1",
     "the exact Gram entries and bounds on 3,004 designs, recomputed in "
     "rational arithmetic (reference/theory/lemma1_bounds/)"),
    ("Section 3.2, Lemma 2: omega_T, the remainder R_T and the norm of G_T - I",
     "the identity and the table of omega_T, recomputed exactly "
     "(reference/theory/lemma2/); the remainder of the quadratic form "
     "(reference/theory/remainder/); G_T - I on the 432 configurations of the "
     "exact surface (reference/theory/lemma1_designs/)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope", "general_designs", "kolmogorov_distance_rows", "limit_cv_rows",
         "exact_surface", "lemma1_bounds", "monotonicity_reference", "lemma1_designs",
         "lemma2_identity", "remainder_matrix")
FULL = ("limit_envelope", "full_general_designs", "full_kolmogorov_distance",
        "full_limit_cv_size", "exact_surface", "lemma1_bounds", "propflat",
        "surface_summaries", "full_rule_comparison", "full_overdetrend",
        "monotonicity_reference", "full_monotonicity", "lemma1_designs", "lemma2_identity",
        "remainder_matrix")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sec_2_3.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
