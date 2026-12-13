#!/usr/bin/env python3
"""Section S1 of the supplement: Conventions and the Limit Envelope.

Exhibits: Section S1 of the supplement.

    python replicate_sup_S1.py                  # quick mode: about 77 s at 8 workers
    python replicate_sup_S1.py --full           # the warning and the plan; runs nothing
    python replicate_sup_S1.py --full --yes     # the same step (no simulation): about 77 s
    python replicate_sup_S1.py --jobs 4         # worker processes (default min(8, CPUs))

Both modes recompute the limit envelope exactly (no simulation) and compare it with
reference/: the section has no long simulation, so --full runs the same step. The step
is defined in mlb/steps.py; mlb/runner.py runs it and compares its files. Everything a
run writes goes to output/.
"""
import sys

from mlb import runner

TITLE = "Section S1 of the supplement: Conventions and the Limit Envelope"
EXHIBITS = (
    ("S1: the limit envelope and c-bar_inf",
     "recomputed exactly (reference/theory/limit_envelope/)"),
)
# the steps of each mode, in order (mlb/steps.py defines each step)
QUICK = ("limit_envelope",)
FULL = ("limit_envelope",)

if __name__ == "__main__":
    sys.exit(runner.main("replicate_sup_S1.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
