#!/usr/bin/env python3
"""Every section of the article and the supplement, each step once.

    python replicate_all.py                  # quick mode: about 25.4 min at 8 workers
    python replicate_all.py --full           # the warning and the plan; runs nothing
    python replicate_all.py --full --yes     # every simulation: about 18.3 h

The steps of the eight section scripts (replicate_sec_2_3.py, replicate_sec_4.py,
replicate_sec_5.py, replicate_sec_6.py, replicate_sup_S1.py to replicate_sup_S4.py), in
their order, each run once: sections share steps (the exact surface of Table 1, the stages
of the application), so the eight scripts one after the other take longer (81.6 min in
the quick mode, 57.3 h in the full mode) and run the shared steps again.
"""
import sys

from mlb import runner

TITLE = "every section of the article and the supplement"
EXHIBITS = (("Article", "Sections 2-6: Tables 1-4, Figures 1 and 2 and the printed numbers"),
            ("Supplement",
             "Sections S1-S4 of the supplement: Tables S1-S4 and the printed numbers"))
QUICK = tuple(runner.all_keys("quick"))
FULL = tuple(runner.all_keys("full"))

if __name__ == "__main__":
    sys.exit(runner.main("replicate_all.py", TITLE, EXHIBITS, QUICK, FULL, doc=__doc__))
