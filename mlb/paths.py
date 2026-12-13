"""The package root, the folders under it, and the paths of a few shared files.

REPO_ROOT is found by walking up from this module's own location to the first
directory that holds both `inputs/` and `mlb/`, so it does not depend on where a
script is invoked from. INPUTS, REFERENCE and OUTPUT are the folders inputs/ (the
data), reference/ (the results the paper prints, as shipped) and output/ (everything
a run writes) under it. reference_dir(section) is the folder of reference/ that holds
the shipped results of a key of _REFERENCE_DIRS below. out_dir(section) is the folder of
a regenerated output (under output/, never under reference/ or inputs/).
resolve(name) gives the path of one of the shared files or folders (the keys of _FILES
below); the other modules build their paths from these folders.
"""
import os
from pathlib import Path


def _discover_root():
    here = Path(os.path.abspath(__file__)).resolve()
    for d in [here.parent, *here.parents]:
        if (d / "inputs").is_dir() and (d / "mlb").is_dir():
            return d
    raise RuntimeError(f"no package root (a folder with inputs/ and mlb/) above "
                       f"{here}")


REPO_ROOT = _discover_root()
INPUTS = REPO_ROOT / "inputs"
REFERENCE = REPO_ROOT / "reference"
OUTPUT = REPO_ROOT / "output"

# the folder of reference/ for each key that the modules pass to reference_dir(); a key is
# mostly the module's folder of output/ (SECTION), but mlb/ar1_recalibration.py and
# mlb/ar1_size_power.py look up "calibration_robustness" and write under output/robustness/,
# and mlb/size_figure.py looks up "figures" and writes under output/critical_values/. The
# keys are folder labels only; they do not name parts of the article or the supplement.
_REFERENCE_DIRS = {
    "supplement_appendix": "theory",
    "critical_values": "calibration",
    "calibration_robustness": "serial_dependence",
    "bootstrap_empirical": "application",
    "figures": "figures",
}

# The files and folders read through resolve().
_FILES = {
    "regime_events": INPUTS / "regime_events.csv",
    "candidates": INPUTS / "ppp_sweep" / "candidates.csv",
    "sweep_funnel": INPUTS / "ppp_sweep" / "funnel.txt",
    "gate_sizes": REFERENCE / "application" / "admission" / "gate_sizes.csv",
    "c6_critical_values": REFERENCE / "application" / "admission"
    / "c6_critical_values.csv",
    "overdetrend_power": REFERENCE / "calibration" / "overdetrend_power.json",
    "tabcv_full": REFERENCE / "calibration" / "tabcv_full_percentiles.csv",
    "application": REFERENCE / "application" / "main",
    "crisis_design": REFERENCE / "application" / "crisis_design",
    "tables": REFERENCE / "application" / "tables",
    "ppp_pt_sets": REFERENCE / "application" / "ppp_pt" / "ppp_pt_sets.csv",
    "ppp_pt_sj": REFERENCE / "application" / "ppp_pt_sj" / "ppp_pt_sj.csv",
    "limit_cv_designs": REFERENCE / "theory" / "limit_cv_size" / "limit_cv_designs.csv",
    "limit_cv_summary": REFERENCE / "theory" / "limit_cv_size" / "limit_cv_summary.json",
    "limit_envelope": REFERENCE / "theory" / "limit_envelope" / "limit_envelope.json",
}


def reference_dir(section: str) -> Path:
    """The folder of reference/ that holds the shipped results of the key `section` (see
    _REFERENCE_DIRS)."""
    return REFERENCE / _REFERENCE_DIRS[section]


def resolve(name: str) -> Path:
    """Resolve a KNOWN key to its path in inputs/ or reference/ (a typo fails loudly,
    not by silently reading the wrong file)."""
    if name in _FILES:
        return _FILES[name]
    raise KeyError(f"unknown key {name!r}; known: {sorted(_FILES)}")


def out_dir(section: str) -> Path:
    """Directory for a regenerated output of a section's objects, under OUTPUT/ (never
    REFERENCE/, never INPUTS/). Created on demand."""
    d = OUTPUT / section
    d.mkdir(parents=True, exist_ok=True)
    return d
