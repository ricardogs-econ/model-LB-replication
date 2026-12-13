#!/usr/bin/env python3
"""Section S2 of the supplement: Finite-Sample Algebra.

Exhibits: Sections S2.2-S2.4 of the supplement (Section S2.1, the invariance remark,
computes nothing).

    python replicate_sup_S2.py                  # quick mode: about 8.1 min at 8 workers
    python replicate_sup_S2.py --full           # the warning and the plan; runs nothing
    python replicate_sup_S2.py --full --yes     # regenerates the exact tables: about 1.9 h
    python replicate_sup_S2.py --jobs 4         # worker processes (default min(8, CPUs))

The quick mode recomputes the exact results and compares them with reference/; of the
table of exact critical values and of the exact tables that Table 1 reads (the designs and
their tangency points, the limiting critical value, the distance to the limit) it
recomputes a part of the rows and shows the others from reference/. --full regenerates
the whole tables and compares them with reference/. Nothing in this section is simulated.
Each step is defined in mlb/steps.py; mlb/runner.py runs the steps and compares their
files. Everything a run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section S2 of the supplement: Finite-Sample Algebra"
EXHIBITS = (
    ("S2.2: the proof of Lemma 1",
     "the exact Gram entries and bounds recomputed in rational arithmetic "
     "(reference/theory/lemma1_bounds/)"),
    ("S2.3: the normal equation of a level dummy",
     "the identity recomputed (reference/theory/lemma2/)"),
    ("S2.4: the statistics as quadratic forms",
     "the exact surface and the exact critical values of P_T recomputed "
     "(reference/calibration/cbar_surface_exact/, "
     "reference/calibration/pt_exact/; --full regenerates the whole table of "
     "exact critical values); Table 1, which the exact surface renders, with its "
     "Panel B from the 54 designs of the lattice at T = 50 of the limiting critical "
     "value and the distance to the limit they read, recomputed, with the designs "
     "(reference/theory/designs/general_designs.csv, "
     "reference/theory/limit_cv_size/, reference/theory/kolmogorov_distance/; "
     "--full regenerates the three)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("lemma1_bounds", "lemma2_identity", "limit_envelope", "general_designs",
         "kolmogorov_distance_rows", "limit_cv_rows", "exact_surface", "pt_exact_quick",
         "pt_exact_ers")
FULL = ("lemma1_bounds", "lemma2_identity", "limit_envelope", "full_general_designs",
        "full_kolmogorov_distance", "full_limit_cv_size", "exact_surface", "full_pt_exact")

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sup_S2.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
