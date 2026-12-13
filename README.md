# GLS Point-Optimal Unit Root Tests in Finite Samples: Why Level Shifts Matter

**Replication package, version 4.0.0**

This package accompanies the article *GLS Point-Optimal Unit Root Tests in Finite Samples: Why
Level Shifts Matter* (Ricardo Gonçalves Silva; submitted for publication) and its Supplementary
Material. It holds the code, the data and the result files that reproduce the tables, the two
figures and the numbers of the two documents, one script per section, and a command that applies
the article's procedure to your own series.

- Version 4.0.0 reproduces this article. The earlier versions in the archive, 1.0.1 to 2.0.1,
  accompany earlier drafts and do not. Version 3.0.0, which `CHANGELOG.md` describes, was not
  deposited in the archive; it is the first commit of the public repository.
- The concept DOI [10.5281/zenodo.21229773](https://doi.org/10.5281/zenodo.21229773) always
  resolves to the latest version. The version DOI of 4.0.0 is added at release.
- To cite the article and this archive, see [Citation](#9-license-citation-contact-and-changelog)
  and `CITATION.cff`.

## Checking the paper in about 25 minutes

```bash
python -m pip install -r requirements.txt     # Python 3.12
python replicate_all.py                       # every section, quick mode: about 25 minutes
```

The run closes with a table of the steps and the line `56 step(s), 0 failed; ... PASS` (exit
status 0), then one line on the full mode. Each step either computed its result again and found
it equal to the result file of `reference/` that the paper prints (byte for byte, or within the
tolerance the step prints on its `how:` line: 1e-9 relative for most files, 1e-6 for the
tangency points of Table 1, 1e-7 (1 + |b|) for the exact power that the breaks cost in
Section 4.1, `mlb/propflat_exact.py`), or ran the first replications of a long simulation with its
own seeds and found them equal to a small reference file, or read result files of `reference/`
and rendered from them a table, the numbers the paper prints or the verdict it states. Nothing in
the quick mode is a long simulation; the long simulations are read from `reference/`, and `--full`
regenerates them from their seeds (hours;
[section 2](#2-reproduce-the-paper)). One section alone: `python replicate_sec_4.py`, ...,
`python replicate_sup_S4.py`.

Where each exhibit is (the files the run writes are under `output/`):

| Exhibit | Script (steps) | What the quick run writes | Compared with, or drawn from |
|---|---|---|---|
| Table 1 | `replicate_sec_4.py` (`exact_surface`, `limit_cv_rows`) | `output/replicate/steps/exact_surface/tab_cbar_mT_exact.tex` (the table as printed: Panel A recomputed, Panel B rendered from `reference/theory/limit_cv_size/`); `output/replicate/steps/limit_cv_size_quick/limit_cv_designs.csv` (Panel B) | Panel A: `reference/calibration/cbar_surface_exact/cbar_surface_exact.csv`, the 432 tangency points recomputed exactly; Panel B: `reference/theory/limit_cv_size/limit_cv_designs.csv`, its 54 designs of the lattice at T = 50 recomputed exactly (`--full`: every row, at T = 50, 100, 200 and 400) |
| Figure 1 | `replicate_sec_4.py` (`figure_envelope`) | `output/replicate/steps/figure_envelope/Figure_1.pdf` and `Figure_1.eps` | the exact envelope at T = 50 (no break; one break at lambda = 1/2; two at lambda = 1/3 and 2/3) and its limit, recomputed exactly (`mlb/envelope_figure.py`) and compared with `reference/figures/Figure_1_data.csv` and `Figure_1_tangency.csv` |
| Table 2 | Panels A and B: `replicate_sec_4.py` and `replicate_sec_5.py` (`asy_size_maic_quick`); Panel C: `replicate_sec_4.py` (`pt_exact_quick`, `pt_exact_equispaced`) | `output/replicate/steps/asy_size_maic_quick/`; `output/replicate/steps/pt_exact_quick/pt_exact_cv.csv` | Panels A and B: `reference/serial_dependence/asy_size_maic/asy_size_rates.csv` and `asy_size_quantiles.csv`; the quick run draws the first 1,000 replications of every stream and compares them with `reference/serial_dependence/asy_size_maic/quick/` (`--full`: `full_asy_size_maic`). Panel C: `reference/calibration/pt_exact/pt_exact_cv.csv`; the quick run recomputes a subset of its rows exactly (`--full`: `full_pt_exact`) |
| Table 3 | `replicate_sec_5.py` (`sieve_size_mc_pt_quick`, `ar1_rho08_iv_quick`) | `output/replicate/steps/sieve_size_mc_pt_quick/`; `output/replicate/steps/ar1_rho08_quick/` | `reference/serial_dependence/sieve_size_mc/sieve_size_mc_pt.csv` and, for the rows with an autoregressive root of 0.8, `reference/serial_dependence/ar1_rho08/sieve_size_mc_pt_rho08.csv`; the quick runs draw the first 20 outer replications of every (cell, hypothesis) pair and compare them with the `quick/` files of the two folders (`--full`: `full_sieve_size_mc_pt`, `full_ar1_rho08_iv`) |
| Figure 2 | `replicate_sec_6.py` (`figure_series`) | `output/replicate/steps/figure_series/Figure_2.pdf` and `Figure_2.eps` | recomputed from `inputs/ppp_panel.csv` (`mlb/series_figure.py`) and compared with `reference/figures/Figure_2_data.csv` and `reference/application/main/series_summary.json` |
| Table 4 | `replicate_sec_6.py` (`app_data`, `ppp_pt`, `ppp_tables`) | `output/bootstrap_empirical/tables/tab_ppp.tex` (the layout of Table 4: MZ_t beside P_T, read from `reference/application/main/ppp_null.csv` and `reference/application/ppp_pt/ppp_pt_sets.csv`); `output/replicate/steps/ppp_pt_quick/` | P_T: `reference/application/ppp_pt/ppp_pt_sets.csv`, its statistics recomputed on the data and every simulated item run at R // 100 with the same seeds, compared with `reference/application/ppp_pt/quick/` (`--full`: `full_ppp_pt`); MZ_t: `reference/application/main/ppp_statistics.csv` (the statistics, recomputed on the data) and `ppp_null.csv` (the simulated nulls; `--full`: `full_app_null`) |
| Table S1 | `replicate_sup_S3.py` (`kolmogorov_distance_table`) | `output/replicate/steps/kolmogorov_distance_table/stab_dist.tex` (the table as printed: caption and tabular, rendered from `reference/theory/kolmogorov_distance/`) | `reference/theory/kolmogorov_distance/kolmogorov_distance.csv`, its rows at c-bar = -7: the 54 designs at T = 50, 100, 200 and 400, each range's ends rounded half up to two decimals; the quick run recomputes the extreme rows of T d_T (at most six) exactly (`kolmogorov_distance_rows`; `--full`: every row, `full_kolmogorov_distance`) |
| Table S2 | `replicate_sup_S3.py` and `replicate_sec_4.py` (`five_stats_k2_quick`) | `output/replicate/steps/five_stats_k2_quick/` | `reference/serial_dependence/five_stats_k2/five_stats_k2_paired.csv`, with the critical values of `reference/serial_dependence/five_stats_mc/five_stats_mc_cv.csv`; the quick run (2,000 replications per cell, the same seeds) is compared with `reference/serial_dependence/five_stats_k2/quick/` (`--full`: `full_five_stats_k2`, `full_five_stats_mc`) |
| Table S3 | `replicate_sup_S4.py` (`app_data`, `sj_data`, `ppp_tables`, `ppp_pt`, `ppp_pt_sj_quick`) | `output/bootstrap_empirical/tables/stab_app_sets.tex` (the table as printed: caption, tabular, note; the note mark b where P_T rejects in column II and MZ_t does not) | `reference/application/main/ppp_sets.csv` and `reference/application/crisis_design/sj_null.csv` (MZ_t), `reference/application/ppp_pt/ppp_pt_sets.csv` and `reference/application/ppp_pt_sj/ppp_pt_sj.csv` (P_T) |
| Table S4 | `replicate_sup_S4.py` (`half_lives`, `ppp_tables`) | `output/replicate/steps/application/hl_cells.csv`; `output/bootstrap_empirical/tables/stab_app_hl.tex` (the table as printed: caption, tabular, note) | `reference/application/main/hl_cells.csv` and `hl_nodes.csv`, recomputed (B = 19,999 per grid node); the corrections from `reference/application/tables/readings_tables.csv` |

**The fonts of the figures.** Figures 1 and 2 are drawn at their printed widths, with no text,
sub- and superscripts included, below 7 pt (`mlb/_figstyle.py`), in Arial where Arial is installed
(as on Windows and macOS). Where it is not, they are drawn in the first of Helvetica, Liberation Sans
and DejaVu Sans that is installed: on Linux usually Liberation Sans, whose letters have Arial's
widths; DejaVu Sans ships with matplotlib. The figures the article prints are the PDFs of a Windows
run, in Arial. The data of the figures, which the run compares with `reference/figures/`, do not
depend on the font.

Besides its tables and figures, a run writes next to each result a small run record
(`<name>.manifest.json`: the parameters, the seeds and the sha256 of the files it read and wrote);
nothing compares it. The numbers that the prose prints are read from the same result files; each section script lists
its exhibits and the files they come from when it starts, and [section 3](#3-monte-carlo-design-and-simulation-error)
gives the seeds and the Monte Carlo error of the simulated numbers.

**Contents.**
[1 Requirements](#1-requirements-and-installation) ·
[2 Reproduce the paper](#2-reproduce-the-paper) ·
[3 Monte Carlo design and simulation error](#3-monte-carlo-design-and-simulation-error) ·
[4 Data](#4-data) ·
[5 Robust level-shift tests](#5-the-robust-level-shift-tests) ·
[6 Your own series](#6-apply-the-test-to-your-own-series) ·
[7 Layout](#7-repository-layout) ·
[8 Limits](#8-what-the-package-does-not-contain) ·
[9 License, citation](#9-license-citation-contact-and-changelog)

---

## 1. Requirements and installation

Python 3.12. The results in `reference/` were computed with Python 3.12.4 on Windows.

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` lists seven packages at the exact versions that computed the results in
`reference/`:

| Package | Version | Used for |
|---|---|---|
| `numpy` | 2.3.5 | everything |
| `scipy` | 1.16.3 | exact laws (Imhof, the limit envelope), the application's tests |
| `numba` | 0.65.1 | the compiled kernel (`mlb/kernel_numba.py`); there is no pure-Python fallback |
| `llvmlite` | 0.47.0 | numba's compiler backend, the version numba 0.65.1 requires |
| `matplotlib` | 3.10.7 | Figures 1 and 2, and the figure files of other steps |
| `joblib` | 1.5.2 | the worker processes (`--jobs`) |
| `pandas` | 2.3.3 | the reader of the crisis database (`mlb/build_jst_crises.py`), `mlb/prose_numbers_grid.py` |

With these versions the comparisons reproduce `reference/` byte for byte wherever they can.
Other versions of numpy, and of the LAPACK and BLAS builds it ships, move the last digits of
least squares and eigensolvers; such differences stay within the tolerances that each comparison
states:

- 1e-9 relative (to max(1, |b|)) for most files;
- 1e-6 for the tangency points of Table 1, whose roots are found to xtol = 1e-6;
- 1e-7 (1 + |b|) for the exact power gaps of Section 4.1, whose tangency points are found to
  xtol = 1e-9;
- the points located by bounded Brent are compared by the value of the objective there, not by
  their position. They are the points of the suprema of the Kolmogorov distance (`t_argmax` of
  `kolmogorov_distance.csv`; `lt_t_null` and `lt_t_diagonal` of `limit_cv_designs.csv`; xatol =
  1e-7); none is printed. scipy's bounded Brent stops when
  |x_f - x_m| <= tol2 - (b - a)/2, with tol1 = sqrt(eps) |x_f| + xatol/3 and tol2 = 2 tol1
  (sqrt(eps) = 1.48e-8). A point is therefore located to 2 sqrt(eps) |x| + (2/3) xatol, not to
  xatol (with xatol = 1e-7: 8.4e-7 at |x| = 26 and 1.5e-6 at |x| = 49), and two runs can differ
  by twice that; where the objective is flat to machine precision over a wider interval, the
  point is not determined inside that interval. Each of these steps evaluates the objective at
  the point that `reference/` holds, and the point passes if that value equals the recomputed
  supremum to 1e-9 max(1, |b|) (`located_points.csv` in the step's output folder;
  `mlb/located.py`). The suprema themselves, which are printed, keep 1e-9;
- a factor of 2 for `err_factor` of `kolmogorov_distance.csv`, the ratio of d_T to two numerical error
  estimates of about 1e-11 (not printed; the module writes d_T only when it exceeds 100).

Numbers that a JSON file holds as strings (a single number, or a list joined by `|`) are
compared as numbers to the same tolerances, their text exactly. Each step prints the tolerances
of its own fields on a `tolerance:` line, and a step that fails lists every row that differs.

An earlier state of this version, with 56 steps in the quick mode, was run on Windows 11 (x86_64),
Python 3.12.4, with the versions above and 8 worker processes: `python replicate_all.py` ran its
56 steps, 0 failed, in 24.3 minutes (8 December 2026);
`reference/` and `inputs/` were unchanged by the run.
An earlier state of this version, with 55 steps in the quick mode, was run on Linux (Ubuntu
24.04.5 x86_64, Python 3.13.18, the pinned versions, 2 worker processes):
`python replicate_all.py --jobs 2` ran its 55 steps, 0 failed, in 20.2 minutes;
`reference/` and `inputs/` were unchanged by the run.

- No `PYTHONPATH` is needed, and the current directory does not matter: every script resolves its
  paths from the package root.
- The first run compiles the numba kernels and caches them; the compilation costs about 20 to
  45 s of CPU once.
- The section scripts write under `output/` only; they never overwrite `reference/` or `inputs/`.
  `.gitignore` excludes `output/`. (The data-building modules of [section 4](#4-data) can
  rewrite a shipped input when asked to: `mlb/build_ppp_panel.py` writes the file named by
  `--out`, whose default is `inputs/ppp_panel.csv`, and `mlb/build_jst_crises.py --write` and
  `mlb/sj_events.py --write` rewrite `inputs/jst_crises.csv` and `inputs/sj_dates.csv`.)

---

## 2. Reproduce the paper

One script per section of the paper, at the root of the package. Each has two modes.

**Quick mode** (the default: no option, or `--quick`). It takes minutes. It recomputes the exact
results of the section (Table 1, the limit envelope, Lemmas 1 and 2, the exact critical values
of P_T, the rule for P_T of Section 4.3...; the largest exact tables on a subset of their rows)
and the small simulations (the oracle cells, the MAIC cells, the half-lives, the variance profile
of Section S4.7 of the supplement...) with the recorded seeds, and compares each with
`reference/`. Of most long simulations (Tables 2, 3 and S2, P_T in Table 4, and others of the
application) it runs the first replications with the same seeds (a head run;
[below](#the-quick-checks-of-the-long-computations)).
Where a section has a figure, it draws it from what it recomputes (Figure 1 from the exact
envelope and its limit, Figure 2 from the series of `inputs/`) and compares the figure's data
with `reference/`. The rest it shows from `reference/`, where its section uses it: Table 4 and
the other tables of the application, Table S1, and the table of size and power under AR(1) errors,
rendered from the result files; the grid numbers the prose prints, re-derived; the verdict of the
envelope's monotonicity; and the block critical values of the five statistics with s^2_Delta of
`mlb/critical_values_blocks.py`, rebuilt from their 20 blocks. It is enough to check the paper.

**Full mode** (`--full`). It regenerates every simulation of the section from the recorded seeds
into `output/` and compares each regenerated file with `reference/`. Some sections take hours.
Without `--yes` the script prints a warning, the plan and the estimated time of each step, runs
nothing and exits with status 2; `--full --yes` starts. The long steps keep resumable state
(`output/replicate/steps/`, and `output/critical_values/replicate_full/` for the critical values of
`mlb/critical_values_blocks.py`), so an interrupted run resumes where it stopped; remove those
folders to start again from nothing.

```bash
python replicate_sec_4.py                # Section 4, quick mode
python replicate_sec_4.py --full         # the warning and the plan; nothing runs
python replicate_sec_4.py --full --yes   # Section 4, full mode
python replicate_all.py                  # every section, each step once
python replicate_all.py --jobs 4         # 4 worker processes (default: min(8, processors))
python replicate_sec_6.py --help         # the options
```

| Script | Reproduces | Quick (est.) | Full (est.) |
|---|---|---|---|
| `replicate_sec_2_3.py` | Sections 2 and 3: Model, Statistics and the Tangency Point; Why the Limit Is Far (Lemmas 1 and 2) | 6.0 min | 4.2 h |
| `replicate_sec_4.py` | Section 4: Exact Calibration (the tangency points, the critical values and the noncentrality parameter) | 16.7 min | 11.1 h |
| `replicate_sec_5.py` | Section 5: Serially Dependent Innovations | 10.2 min | 10.2 h |
| `replicate_sec_6.py` | Section 6: Application: The Persistence of Real Exchange Rates | 7.7 min | 6.0 h |
| `replicate_sup_S1.py` | Section S1 of the supplement: Conventions and the Limit Envelope | 77 s | 77 s |
| `replicate_sup_S2.py` | Section S2 of the supplement: Finite-Sample Algebra (the proof of Lemma 1) | 8.1 min | 1.9 h |
| `replicate_sup_S3.py` | Section S3 of the supplement: Design of the Computations | 17.1 min | 16.0 h |
| `replicate_sup_S4.py` | Section S4 of the supplement: Application | 14.5 min | 7.9 h |
| `replicate_all.py` | every section, each step once | 25.4 min | 18.3 h |

The times are estimates in wall time at 8 worker processes, from the steps' times in
`mlb/steps.py`; each script prints them. A quick-mode time was measured on a Windows machine with
12 logical processors; a full-mode time is the CPU time of the regeneration divided by 8, or the
wall time measured on that machine where the two differed by more than 30%. The time grows
roughly in proportion as the number of worker processes falls, and a single step varies from one
run to the next. Sections share steps (the exact surface of Table 1, the stages of the
application), so the eight scripts run one after the other take 81.6 min in the quick mode and
57.3 h in the full mode, against 25.4 min and 18.3 h for `replicate_all.py`, which runs each step
once.

**What a run prints.** Each script first lists the exhibits of its section and what each mode
does with them. Then, for each step, its command, its result and its time:

- `recomputed: equal to reference/ (...)`: the step computed the result again and found it equal
  to the reference file, byte-identical or within 1e-9 relative (with the largest relative
  difference), or as the module's own comparison states (the `how:` line);
- `shown from reference/ (regenerated by ...); ...`: the step rendered a table, the numbers the
  paper prints or a verdict from `reference/`, or rebuilt a table from other reference files; the
  rest of the line says what it checked (the table of size and power under AR(1) errors, which the
  paper does not print, is only rendered);
- `DIFFERENT or FAILED: ...`: a difference, with the file and the first value that differs.

A step writes its tables (`.tex`) and figures (`.pdf`) under `output/` and prints their paths
(`wrote:`); its console goes to `output/replicate/logs/<step>.log`. At the end a table gives each
step's result and time, and the exit status is 0 only if every step passed (1 otherwise, 2 on a
usage error or a `--full` run without `--yes`).

### The steps of each section

Each script lists its steps in the tuples `QUICK` and `FULL`; `mlb/steps.py` defines each step
once (its command, the reference files it is compared with, how it decides, its time). The quick
mode of each section:

| Script | Recomputed in the quick mode | Shown from `reference/` in the quick mode (each such step names the `--full` step and script that regenerate it) |
|---|---|---|
| `replicate_sec_2_3.py` | the limit envelope; the exact surface and Table 1 (its level of 5%; Panel B from the 54 designs of the lattice at T = 50 of the limiting critical value, with the extreme rows of the distance to the limit and the designs and their tangency points that they read, a subset of the rows of each); Lemma 1 (the exact bounds on 3,004 designs, and the Gram matrix on the surface); the identity of Lemma 2; the remainder of Section 3.2 | the strict decrease of the envelope (regenerated by `--full`, with the trimming of the surface, the propflat lattices and the rule comparison whose configurations it scans) |
| `replicate_sec_4.py` | the limit envelope; Figure 1 (the exact envelope at T = 50 and its limit); Table 1 (Panel A whole; Panel B at the 54 designs of the lattice at T = 50); the exact critical values of P_T of Section 4.2 and Table 2, Panel C (a subset of the rows, the equispaced designs, and the no-break values beside Elliott, Rothenberg and Stock, 1996); Table 2, Panels A and B (head run); the power that the breaks cost and the (m+1) regularity of Section 4.1; the designs of the general results at T = 50 and their tangency points (a subset of the rows); the extreme rows of the distance to the limit; the surface summaries; the MAIC lag-zero shares and the tangency point under AR(1) errors that the grid summaries read; the rule for P_T (88 configurations, exactly); 8 of the 12 oracle cells; the oracle comparison of Section 4.2 (head run); the CKP (2009) surface; the agreement of the rule comparison's engine with the kernel; the five statistics of Section 4.3 (head runs) | the MZ_t critical values with s^2_Delta rebuilt from their blocks; the grid summaries of the prose |
| `replicate_sec_5.py` | the limit envelope, the exact surface and Table 1 (Panel B as in `replicate_sec_2_3.py`) and the surface summaries (read by the grid summaries); Table 2, Panels A and B (head run); Table 3 (head runs, the rows with an autoregressive root of 0.8 included; the event dates, which give the break dates of its cells of design E); the MAIC lag-zero shares of the two cells that bound the printed range; the tangency point under AR(1) errors (exact); the five statistics at the distant alternatives (head run) | the sizes and powers under AR(1) errors of Section 5 (`ar1_size_power.csv`, rendered); the MZ_t critical values with s^2_Delta rebuilt from their blocks; the grid summaries |
| `replicate_sec_6.py` | Figure 2 (the nine series, the break dates of design E, the regime means) and the facts of Section 6.1; the event dates; c-bar_1/2 of each design; the statistics on the data; the half-lives (B = 19,999); the robust level-shift tests; head runs of P_T in Table 4 and in the crisis design, the designs O and P, the size conditional on admission, the power of the robust tests, the median bias of least squares and the sieve procedure under breaks in the innovation variance at the Australian dates; the Holm-adjusted P_T p-values recomputed from the shipped files; the variance profile of Section 6.3 (R = 200,000 per cell, B = 19,999); the table of omega_T (Lemma 2, exact); Table 3 (head run: the sizes at the currencies' sieves) | the simulated nulls, the power, the count and the sets; the sizes of the admission gate and the critical values of C6; Table 4 rendered (MZ_t beside P_T) |
| `replicate_sup_S1.py` | the limit envelope | - |
| `replicate_sup_S2.py` | Lemma 1 (the exact bounds); the identity of Lemma 2 (the normal equation of a level dummy); the exact surface and Table 1 (Panel B as in `replicate_sec_2_3.py`, with the limit envelope); the exact critical values of P_T (a subset of the rows and the no-break values) | - |
| `replicate_sup_S3.py` | the limit envelope; the exact surface, the power that the breaks cost and the (m+1) regularity; the designs of the general results at T = 50 and their tangency points (a subset of the rows), the extreme rows of the distance to the limit and the 54 designs at T = 50 of the limiting critical value; the exact critical values of P_T (a subset of the rows and the no-break values); the rule for P_T; 8 of the 12 oracle cells; the CKP (2009) surface; the five statistics, Table 3 and Table 2, Panels A and B (head runs); the MAIC lag-zero shares; the tangency point under AR(1) errors; the agreement of the rule comparison's engine with the kernel; the event dates and the design stage of the application (the cells of design E of the sieve, Section S3.6) | Table S1 rendered (the distance to the limit); the MZ_t critical values with s^2_Delta rebuilt from their blocks; the sizes and powers under AR(1) errors (rendered); the grid summaries |
| `replicate_sup_S4.py` | as `replicate_sec_6.py`, and the seed list, the count law with a one-factor correlation, the Berger-Boos p-values, the variance profile of Section S4.7 (R = 200,000 per cell, B = 19,999), the exact surface and Table 1 (Panel B as in `replicate_sec_2_3.py`), four results recomputed from the shipped files, with the limit envelope and the exact power that the breaks cost that they read | as `replicate_sec_6.py`; Tables 4, S3 and S4 rendered |

Some numbers of a section are read from `reference/` by no quick step of its script: the quick mode leaves them as shipped, and `--full` regenerates them with the script's own steps: in `replicate_sec_2_3.py`, c-bar = -13.5 of ERS (1996) (`overdetrend_power.json`, `full_overdetrend`); in `replicate_sec_5.py`, the application's nulls, count law and sets (`full_app_null`, `full_app_joint`, `full_app_sets`); in `replicate_sec_6.py`, the Berger-Boos p-values (`ppp_berger_boos_summary.csv`, `full_app_bb`); in `replicate_sup_S3.py`, the application's nulls and sets (`full_app_null`, `full_app_sets`).

### The quick checks of the long computations

Each module below has a `--quick` check in its section script (part a of the count law excepted) and a
`--full` step that regenerates the shipped result from the recorded seeds. For a long simulation the quick check is a head run: the same seeds with a
small number of replications, through the whole pipeline (draws, statistics, aggregation, the written table),
compared with a small reference written once with the same command (`reference/.../quick/`). For a long exact
computation the quick check recomputes a subset of rows and compares it with the shipped table.

| Result | Where the texts print it | Module | Shipped result | Quick check | Full |
|---|---|---|---|---|---|
| P_T, MPT, MZ_alpha and MSB at -7 with a quadratic-form variance: exact critical values, size and power | Table 2, Panel C; Sections 4.2, S2.4 and S3.3 | `mlb/pt_exact.py` | `reference/calibration/pt_exact/` (the rows the texts print and those of the quick check) | a subset of the rows, the equispaced designs, and the no-break values beside Elliott, Rothenberg and Stock (1996) | `full_pt_exact` (555 rows, 467 designs; the shipped rows compared) |
| the rule for c-bar with P_T, exactly (the 88 configurations and the grid of values of the noncentrality parameter at (2, 60)) | Sections 4.3 and S3.4 | `mlb/pt_rule.py` | `reference/calibration/pt_rule/` | whole | whole (`pt_rule`) |
| the size of -1.98 for MZ_t with the true long-run variance, beside s^2_Delta, on the same 1,000,000 draws per cell | Section 4.2 | `mlb/oracle_size.py` | `reference/calibration/oracle_size/` | head run (2,000 per cell) | `full_oracle_size` |
| the Kolmogorov distance to the limit at the 54 designs of the lattice at T = 50 and their fractions at T = 100, 200 and 400 | Section 4.1; Table S1 and Section S3.2 | `mlb/kolmogorov_distance.py` (which also renders Table S1, `stab_dist.tex`, with `--table-from-reference`) | `reference/theory/kolmogorov_distance/` | the extreme rows of T d_T (at most six); Table S1 rendered from the shipped file (`kolmogorov_distance_table`) | `full_kolmogorov_distance` |
| the size of the limiting critical value and the power of the exact test | Table 1, Panel B | `mlb/limit_cv_size.py` | `reference/theory/limit_cv_size/` | the 54 designs at T = 50 | `full_limit_cv_size` |
| the designs of the general results at T = 50 and their exact tangency points | the designs of Table 1 (Panel B), of the distance to the limit, of the exact critical values and of the five statistics (Sections 4 and S3) | `mlb/general_designs.py` | `reference/theory/designs/general_designs.csv` | nine of the 58 rows (the constant, the seven designs with one break, the equispaced design with five breaks) | `full_general_designs` |
| Lemma 1 on the surface; the identity of Lemma 2; the remainder of the quadratic form; four results recomputed from the shipped files | Sections 3.1, 3.2, S2.3 and S4.6 | `mlb/lemma1_designs.py`, `mlb/lemma2_identity.py`, `mlb/remainder_matrix.py`, `mlb/theory_readings.py` | `reference/theory/` | whole (exact) | whole |
| the size of the asymptotic critical values of P_T and the other four statistics with s^2_AR and the MAIC, and their finite-sample critical values | Table 2, Panels A and B; Sections 4.2 and S3.5 | `mlb/asy_size_maic.py` | `reference/serial_dependence/asy_size_maic/` (the quantile table: the rows the texts print and those of the quick check) | the first 1,000 replications of every stream | `full_asy_size_maic` |
| the five statistics in finite samples, and at the distant alternatives | Section 4.3; Table S2 | `mlb/five_stats_mc.py`, `mlb/five_stats_k2.py` | `reference/serial_dependence/five_stats_mc/`, `five_stats_k2/` | head runs | `full_five_stats_mc`, `full_five_stats_k2` |
| the sieve procedure with P_T, MZ_t and MZ_alpha (nested Monte Carlo) | Table 3; Sections 5 and S3.6 | `mlb/sieve_size_mc_pt.py` (on `mlb/sieve_size_mc.py`) | `reference/serial_dependence/sieve_size_mc/` | head run | `full_sieve_size_mc_pt` |
| the sieve procedure under an autoregressive root of 0.8 (part iv of the module) | Table 3; Sections 5 and S3.6 | `mlb/ar1_rho08.py --part iv` | `reference/serial_dependence/ar1_rho08/` | head run | `full_ar1_rho08_iv` |
| the median bias of least squares by the number of level dummies | Sections 6.5 and S4.6 | `mlb/ls_median_bias.py` | `reference/serial_dependence/ls_median_bias/` | head run | `full_ls_median_bias` |
| P_T in the application, beside MZ_t | Table 4; Sections 6 and S4.8 | `mlb/ppp_pt.py` | `reference/application/ppp_pt/` | the statistics on the data and a head run of every null item | `full_ppp_pt` |
| P_T in the crisis design S-JST | Table S3; Section S4.4 | `mlb/ppp_pt_sj.py` | `reference/application/ppp_pt_sj/` | head run | `full_ppp_pt_sj` |
| the constant-only design, and the Australian dollar with two impulses | Sections 6.4 and S4.4 | `mlb/ppp_designs_op.py` | `reference/application/ppp_designs_op/` | the same | `full_ppp_designs_op` |
| the Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity designs S1 and S2 | Section S4.4 | `mlb/bb_sets.py` | `reference/application/bb_sets/` | head run | `full_bb_sets` |
| the size of the unit root tests conditional on admission | Sections 6.1 and S4.1 | `mlb/admission_size.py` | `reference/application/admission_size/` | head run | `full_admission_size` |
| the count law with a one-factor correlation (part b), and with the sampling error of R-hat (part a) | Section S4.2 | `mlb/count_law_rhat.py` | `reference/application/count_law_rhat/` | head run of part b | `full_count_law_rhat_b`, `full_count_law_rhat_a` |
| the power of the robust level-shift tests | Sections 6.4 and S4.5 | `mlb/robust_ls_power.py` | `reference/application/robust_ls_power/` | head run | `full_robust_ls_power` |
| the sieve procedure for the Australian dollar under breaks in the innovation variance at its break dates, (r_1, r_2) in {2, 1/2}^2 | Sections 6.3 and S4.7 | `mlb/sieve_size_varbreak.py` (on `mlb/sieve_size_mc.py`) | `reference/application/sieve_size_varbreak/` | head run | `full_sieve_size_varbreak` |

Three of these runs need a note: the power of the robust level-shift tests
(`full_robust_ls_power`, 31.5 min), the count law with the sampling error of R-hat
(`full_count_law_rhat_a`, 18.1 min) and the sieve procedure with an autoregressive root of 0.8
(`full_ar1_rho08_iv`, 45.9 min). Their results ship whole in `reference/`, and each has its
`--full` step: the first in `replicate_sec_6.py` and `replicate_sup_S4.py`, the second in
`replicate_sup_S4.py` and the third in `replicate_sec_5.py` and `replicate_sup_S3.py`. Part a of the count law has no quick
check: the quick mode reads it from `reference/`.

### Full mode: the long steps

8 steps take more than 20 minutes:

| Step | Estimated time |
|---|---|
| `full_sieve_size_mc_pt` | 4.2 h |
| `full_five_stats_mc` | 3.5 h |
| `full_five_stats_k2` | 2.3 h |
| `full_overdetrend` | 2.3 h |
| `full_kolmogorov_distance` | 84.5 min |
| `full_ar1_rho08_iv` | 45.9 min |
| `full_robust_ls_power` | 31.5 min |
| `full_asy_size_maic` | 20.4 min |

The time of `full_overdetrend` is not a measured wall time. The step was run at one twentieth of
its size, with the same seeds and structure, and its critical values, powers and losses agree with
`reference/calibration/overdetrend_power.json` within sampling error; its time is its CPU time
divided by 8. The steps between 10 and 20 minutes are the exact critical values (`full_pt_exact`,
19.5 min), the count law with the sampling error of R-hat (18.1 min), the sieve procedure under
breaks in the innovation variance (`full_sieve_size_varbreak`, 13.2 min), the application's joint
stage (12.6 min), the 20 blocks of the MZ_t critical values with s^2_Delta (12.5 min) and the
application's power stage (10.5 min).

**The agreement checks of the AR(1) computation.** Before it writes its results,
`mlb/ar1_size_power.py` (the sizes and powers under AR(1) errors of Section 5 and Section S3.5 of
the supplement) checks that its `const` arm reproduces the calibration of
`reference/calibration/tabcv_full_percentiles.csv` (the MZ_t critical values with s^2_Delta of
`mlb/critical_values_blocks.py`) in the nine cells T in {30, 60, 100}, m in {0, 1, 2} at rho = 0
and c = 0: the 5% critical value from its 200,000 draws within 2 standard errors of that table
(`cv_agreement`), and the size at the table's critical value within 2 standard errors of 0.05
(`size_agreement`). In the run that computed `reference/`, one cell of the first check (T = 60,
m = 0, z = +2.30) and two of the second ((60, 0), z = -2.34; (60, 1), z = -2.22) are beyond 2
standard errors. These are 18 two-sided tests with no allowance for multiplicity; the joint tests
over the nine cells do not reject at 5% (sums of z^2 12.74 and 13.51, p = 0.17 and 0.14), and the
Bonferroni threshold for nine tests at 5% is 2.77. The results are computed anyway (the option
`--proceed-after-agreement-failure`). In the full mode the step `full_ar1_size_power` prints these
results as information (the lines starting `[ar1_size_power]`); the step is decided by the
comparison of the regenerated files with `reference/`.

---

## 3. Monte Carlo design and simulation error

### What is exact and what is simulated

- Table 1 is computed with no simulation: the Gaussian envelope statistic is a quadratic form in
  the innovations, and its distribution is inverted numerically (Imhof).
  `reference/calibration/cbar_surface_exact/cbar_surface_exact.csv` (Panel A) has one row per
  configuration: 432 configurations of break fractions and sample sizes, of which 424 have one to
  five breaks and 8 have none. Its entries carry no simulation error, nor do those of Panel B
  (`mlb/limit_cv_size.py`). The limit envelope (`mlb/limit_envelope.py`), Lemma 1 on 3,004
  designs (`mlb/lemma1_bounds.py`, exact rational arithmetic), the designs of the general results
  and their tangency points (`mlb/general_designs.py`), the distance to the limit
  and Table S1 (`mlb/kolmogorov_distance.py`), the exact critical values of P_T and Panel C of Table 2
  (`mlb/pt_exact.py`), the comparison of values of the noncentrality parameter for P_T (`mlb/pt_rule.py`) and the
  tangency point under AR(1) errors of Section 5 (`mlb/ar1_recalibration.py`) are exact as well.
- Panels A and B of Table 2, Table 3, Table S2, the oracle comparison of Section 4.2 and the
  oracle ladder of Section S3.5, the comparison of values of the noncentrality parameter for MZ_t and the power of
  the trend-calibrated values (Sections 4.3 and S3.4), the sizes and powers under AR(1) errors of
  Section 5, the MZ_t critical values with s^2_Delta of `mlb/critical_values_blocks.py`, and the
  application (Table 4, Tables S3 and S4, and Section S4 of the supplement) are simulated.

### Grid

Sample sizes T in {45, 50, 60, 80, 100, 150, 200, 300} and numbers of breaks m in {0, ..., 5}, every
m at every T: 48 cells (m, T) and 432 configurations. For m = 1, ..., 5 the break
fractions are points of an equispaced lattice on [0.15, 0.85] with 7, 7, 8, 11 and 14 nodes, each
node rounded to three decimals, with consecutive breaks at least 1, 2, 2, 3 and 3 lattice steps
apart. This gives 7, 15, 20, 5 and 6 configurations of break fractions, and minimum spacings of
0.23 (m = 2), 0.20, 0.21 and 0.16 (m = 5) (Section S3.1 of the supplement). The break dates are
tau_j = floor(lambda_j T), clamped to [1, T - 1] and computed exactly: in binary floating point
lambda_j T can fall just below an integer that the exact product equals (0.57 x 100 evaluates to
56.99999999999999), so `mlb/break_dates.py` rounds the product to three decimals before the
floor, which is exact for every fraction the package uses. The noncentrality parameter is
c-bar = -7 in every configuration unless a computation says otherwise (the tangency point, the
trend-calibrated values). The statistics are P_T and the M statistics (MZ_t, MZ_alpha, MSB, MPT),
as each module states, with the difference-based long-run variance s^2_Delta (`const`), the
autoregressive one s^2_AR (`maic`, Perron and Ng, with the lag chosen by the MAIC up to
k_max = 12) or, for the exact computations, a quadratic-form variance. The GLS detrending does
not depend on the break magnitudes (Section S2.1 of the supplement); the kernel solves its normal
equations with a ridge of 1e-10 on the diagonal, so this invariance holds to about nine
significant digits.

The general results (Sections 1-5 of the article and S1-S3 of the supplement) are computed at
T = 50, at designs of their own (`mlb/general_designs.py`,
`reference/theory/designs/general_designs.csv`): the lattice of the grid at T = 50, that is the
constant-only design and the 53 configurations with m = 1, ..., 5 breaks, with the same fractions
at T = 100, 200 and 400 where a result follows the sample size (the distance to the limit and
Panel B of Table 1); and the equispaced designs lambda_j = j/(m + 1), m = 0, ..., 5, of which
m = 0 and m = 1 are lattice designs. The file gives each of its 58 designs at T = 50 with its
exact tangency point. The application (Section 6 of the article and S4 of the supplement) has
its own sample size, T = 52, and its own break dates; no general result uses its break dates.

### Replications, blocks and seeds

Replication r of a work item draws from `numpy.random.default_rng(seed0 + r)`. The seed `seed0` is
a pure function of the work item, so the number of worker processes, the chunking and a resumed
run do not change any number.

| Object | Replications | Seeds | Result file |
|---|---|---|---|
| Table 2, Panels A and B (`mlb/asy_size_maic.py`), 66 streams: the 48 cells of the grid under i.i.d. errors and 18 under AR(1) and MA(1) errors | 20 blocks of 10,000 = 200,000 per stream | the seed list below (positions 2467-2527) and, for the cells (4, 45), (4, 50), (5, 45), (5, 50) and (5, 60), the seeds of the general results below (positions 14300-14304) | `reference/serial_dependence/asy_size_maic/asy_size_rates.csv`, `asy_size_quantiles.csv` |
| Table 3 (`mlb/sieve_size_mc_pt.py`; the rows with an autoregressive root of 0.8, `mlb/ar1_rho08.py --part iv`) | 5,000 outer replications per cell and hypothesis, each with 999 inner draws; 72 and 12 (cell, hypothesis) pairs | the seed list below (the cells at T = 100 and of design E) and the seeds of the general results below (the cells at T = 50) | `reference/serial_dependence/sieve_size_mc/sieve_size_mc_pt.csv`, `reference/serial_dependence/ar1_rho08/sieve_size_mc_pt_rho08.csv` |
| Section 4.3 and Table S2 (`mlb/five_stats_mc.py`, `mlb/five_stats_k2.py`) | 250,000 per cell, on the same draws for every statistic; each critical value from 1,000,000 i.i.d. null replications | the seed list below (the equispaced designs with m = 0, 1, 2 at T = 100) and the seeds of the general results below (the other designs, and every design of `mlb/five_stats_k2.py`) | `reference/serial_dependence/five_stats_mc/`, `reference/serial_dependence/five_stats_k2/five_stats_k2_paired.csv` |
| Section 4.2, oracle comparison (`mlb/oracle_size.py`) at the 18 cells (m, T) of `mlb/size_figure.py` | 1,000,000 per cell: the 200,000 draws of `mlb/size_figure.py` and the next 800,000 of the same streams | 20,260,720 + k x 10^6 for the cell index k | `reference/calibration/oracle_size/oracle_size.csv` (the first 200,000 draws: `reference/figures/size_figure_data.csv`) |
| Section S3.5 and the footnote of Section 4.2, oracle ladder at T = 300, 1,200 and 9,600 | 200,000 per cell, blocks of 2,000 | 54,020,802 + 1000 T + m | `reference/calibration/oracle_sigma2_ladder/oracle_sigma2_ladder.csv` |
| Sections 4.3 and S3.4, comparison of values of the noncentrality parameter for MZ_t | 200,000 on each of 88 configurations; alternatives c in {-5, -10, -15, -20} | 20,260,925 + 1,000,003 T + (crc32 of the configuration's id mod 10^6); the alternatives at stride 10^9 | `reference/calibration/rule_comparison/rule_levels.csv` |
| Sections 4.3 and S3.4, power of the trend-calibrated values (`mlb/overdetrend_power_precise.py`) | 320,000,000 under the null; 80,000,000 at c = -10; 2,000,000 at each of 14 other points, which the texts do not print; 428,000,000 in all | 520,260,724 at stride 10^9 | `reference/calibration/overdetrend_power.json` |
| Sections 5 and S3.5, sizes and powers under AR(1) errors (`mlb/ar1_size_power.py`) | 200,000 per entry; the `maic` critical value from 1,000,000 separate i.i.d. null replications | 20,260,926; cells at stride 10^8 | `reference/serial_dependence/ar1_size_power/ar1_size_power.csv` |
| MZ_t critical values with s^2_Delta (`mlb/critical_values_blocks.py`), 51 cells: the critical values that the AR(1) computation uses and the rule for block standard errors stated in Section S3 | K = 20 blocks of 165,000 = 3,300,000 per cell, one stream per block shared by every cell (common random numbers within a block) | block b, replication r: 22,240,601 + b x 10^9 + r | `reference/calibration/critical_values_blocks/critical_values_blocks.json` |
| Application, columns II and III of Table 4 (MZ_t) and the sets of Table S3 | 200,000 null replications per configuration, 33 configurations | the seed list below | `reference/application/main/ppp_null.csv` |
| Application, P_T in Table 4 (`mlb/ppp_pt.py`) | 200,000 null replications per configuration; 50,000 per point of the Berger-Boos p-values | the seed list below | `reference/application/ppp_pt/ppp_pt_sets.csv` |
| Half-lives (Table S4; Sections 6.5 and S4.6) | B = 19,999 per node of the grid alpha = k/200, per bootstrap scheme | the seed list below | `reference/application/main/hl_cells.csv` |
| Section S4.2, the count law | 100,000 per item of the count law (`ppp_count_law.csv`) and per hypothesis of its one-factor part b; part a: 1,000 correlation matrices, 2,000 replications per matrix and hypothesis | the seed list below | `reference/application/main/ppp_count_law.csv`, `reference/application/count_law_rhat/` |
| Section S4.5, power of the robust level-shift tests | 2,500 per currency and noise | the seed list below | `reference/application/robust_ls_power/robust_ls_power.csv` |
| Section S4.7, size under the variance profile | 200,000 per cell; a wild sieve bootstrap of 19,999 draws | the seed list below | `reference/application/variance/ppp_variance_scope.csv` |
| Sections 6.3 and S4.7, the sieve procedure under breaks in the innovation variance at the Australian dates (`mlb/sieve_size_varbreak.py`) | 5,000 outer replications per profile, each with 999 inner draws; four profiles | the seed list below (positions 2782-2789) | `reference/application/sieve_size_varbreak/sieve_size_varbreak.csv` |
| Section S4.1, admission condition C6 | 100,000 null draws per currency to calibrate and 100,000 fresh draws to validate | the seed list below | `reference/application/admission/c6_critical_values.csv` |

The other simulations of the application (the size conditional on admission, the designs O and
P, the Berger-Boos p-values of Section S4.4, the median bias of least squares, P_T in the crisis
design) draw from the same seed list; each module's docstring and `mlb/app_seeds_extra.csv` give
their replications.

**The seed list.** `mlb/app_seeds.py` declares 2,790 work items (the seed list), written to
`reference/application/main/app_seeds.csv`: the application's 1,793 (positions 0-1792) and, after
them, 997 items of the package's other simulations (positions 1793-2789, listed with their
replications and the module that draws them in `mlb/app_seeds_extra.csv`; four of them are
reserved: no step of the package draws them, and they keep their positions so that no other
item's seed moves; 534 others were drawn by the general results at their earlier designs and are
drawn no more, and they keep their positions too). Replication r of
item i draws from `numpy.random.default_rng(seed0 + r)` with seed0 = 10^16 + 10^9 x (the position
of i), and no item draws more than 10^9 replications, so the intervals of two items are disjoint;
the seed list asserts this, and that every seed lies above the seeds of
`mlb/critical_values_blocks.py`, whose critical values the application reads. An item added at the
end leaves the seeds of every item before it unchanged. Where two arms of the application are
compared (the sieve null against the i.i.d. null, the start u_0 = 0 against the stationary start,
the column-II null with and without the variance profile), they share their draws; the rules are
in `mlb/app_seeds.py`. The items of the count law are named `joint|<universe>|<h>|k<w>`: `k0`, `k0.5` and `k1` are
the weights w = 0, 0.5 and 1 of the correlation R(w) = (1 - w)I + wR_hat of Section S4.2, the
column `w` of `ppp_count_law.csv`.

**The seeds of the general results.** The simulations of the general results at the designs of
`mlb/general_designs.py` draw from a second list, `mlb/general_seeds.py`, by the same rule
(seed0 = 10^16 + 10^9 x the position) at positions from 10,000 on, above every position of the seed
list (asserted), so no seed of one list equals a seed of the other. Each module owns a block of
positions and numbers its own work items in a fixed order (its function `general_items()`); an
item added at the end of a module's list leaves the seeds of the items before it unchanged. The
list holds 1,530 items: the five statistics (`mlb/five_stats_mc.py`, 793 items, positions
10000-10792) and at the distant alternatives (`mlb/five_stats_k2.py`, 684, positions
12000-12683), the generic cells of Table 3 at T = 50 (`mlb/sieve_size_mc.py`, whose cells and
seeds `mlb/sieve_size_mc_pt.py` runs, 36, positions 14000-14035) and its rows at T = 50 with an autoregressive root of 0.8 (`mlb/ar1_rho08.py --part
iv`, 12, positions 14200-14211), and the five cells that the complete grid adds to Table 2, Panels
A and B (`mlb/asy_size_maic.py`, 5, positions 14300-14304).

### Simulation-error accounting

The supplement states the rules for the Monte Carlo errors at the opening of its Section S3
(Design of the Computations), and the article and the supplement give the errors of each
simulated exhibit in its note or beside the number. The rules, and the files that hold each:

- **Rejection frequencies against a critical value fixed in advance** carry the binomial standard
  error sqrt(p (1 - p) / R). Examples: the `size_I_se` column of
  `reference/application/main/ppp_null.csv`, and the `const` arm of
  `reference/serial_dependence/ar1_size_power/ar1_size_power.csv`, whose critical values come from
  `reference/calibration/tabcv_full_percentiles.csv`.
- **A critical value** is the mean of the quantiles of independent blocks of the simulation and
  carries the standard error between blocks, their standard deviation divided by the square root
  of their number: 20 blocks for Panel B of Table 2 (`se` in `asy_size_quantiles.csv`) and for the
  MZ_t critical values with s^2_Delta (the 20 block quantiles are in
  `critical_values_blocks.json`), and the larger of the 8- and 20-block values for the critical
  values of the application (`cv_II_se8`, `cv_II_se20` and their larger, `cv_II_se`, in
  `ppp_null.csv`).
- **The quantile at T = 9,600** carries the asymptotic standard error sqrt(p (1 - p) / R) / f,
  with f the density estimated from the spacing of the quantiles at 4 and 6% (columns `q_lo`,
  `q_hi` and `se_oracle` of `reference/calibration/oracle_sigma2_ladder/oracle_sigma2_ladder.csv`).
- **A power confronted with a critical value estimated from the same simulation:** the
  replications are split into B in {8, 20} independent blocks, the critical value and the power
  are recomputed within each block, and the larger block standard error is reported. In
  `ar1_size_power.csv` the reported `se` is the larger of that and the binomial standard error;
  the file keeps the block standard error in `se_block` and names the one reported in `se_kind`:
  of its 48 entries, 24 use the binomial error against a fixed critical value, 19 the block error,
  and 5 the binomial error because it exceeds the block error. The largest `se` of the file is
  0.0022.
- **The powers of the trend-calibrated values** (Section S3.4) add to the binomial variance the
  variance of the critical value carried through the density of the statistic (`se_cv` and
  `f_null_at_cv` in `reference/calibration/overdetrend_power.json`).

Most result files ship whole, so some rows and columns of `reference/` are read by no table,
figure or printed number (the stationary-start and unscaled arms of the power in the Rogoff band
of Section S4.3, the i.i.d. arms of the null and power stages, the joint law of the
nine-currency set N9 and the rows of the count law at w = 0.5 under the alternatives (Section S4.2
prints its w = 0.5 row under the null only), column III of
`reference/application/crisis_design/sj_null.csv`, and the columns of the application's null and
power results that no table reads); their seeds stay in the seed list, so that the seeds of every
other item are the ones the results were computed with.

**N8 and N9.** In the code, the result files and the seed list, N8 and N9 name the application's
two sets of currencies: N8 is the universe of eight currencies of equation (S.6) of the
supplement (the currencies that pass the six admission conditions of Section S4.1), and N9 is
the nine-currency sensitivity set, N8 and the Swiss franc, which fails the last condition (C6).
They are not the notes (N1)-(N4) of the supplement. Two large tables ship only the rows that
the texts print and those of the quick check: `reference/calibration/pt_exact/pt_exact_cv.csv` and
`reference/serial_dependence/asy_size_maic/asy_size_quantiles.csv`; `--full` regenerates the whole
table and compares the shipped rows.

---

## 4. Data

No raw source file is redistributed. The files under `inputs/` are derived from public sources or
compiled from published records; `inputs/DATA_TERMS.md` gives their sources, the download dates,
their terms and the references to cite.

| Source | What is used | Raw file and date | Derived input |
|---|---|---|---|
| Bank for International Settlements, bilateral US dollar exchange rates (`WS_XRU`, annual, period average) | the nominal exchange rates | the bulk export `WS_XRU_csv_flat.zip` from `data.bis.org`, a data file dated 2026-08-12 | `inputs/ppp_panel.csv`; the admission screen in `inputs/ppp_sweep/` |
| World Bank, World Development Indicators, `FP.CPI.TOTL` (consumer prices, 2010 = 100) | the consumer price indexes | the indicators API payload, last updated 2026-07-13 | the same |
| OECD list of members and United Nations Treaty Collection (UNTS vol. 888, p. 179) | the members by 31 December 1973 (admission condition C1 of Section S4.1 of the supplement) and the date the Convention entered into force for each | public records, cited in each row | `inputs/oecd_1973.csv` |
| Central bank and government publications, G-5 and G-7 communiqués | the dates of the regime events of rule E | cited in each row | `inputs/regime_events.csv` |
| Jordà, Schularick and Taylor, Macrohistory Database, release 6 | only the first year of each systemic banking crisis (`crisisJST`) of the issuers of eight currencies | `JSTdatasetR6.dta`, downloaded 2026-10-02; not redistributed | `inputs/jst_crises.csv` (12 rows) |

Later downloads of the BIS and World Bank files may differ from the ones used.

**Terms.** BIS statistics: no restriction on use provided the BIS is cited as the source. World
Bank WDI: Creative Commons Attribution 4.0; the series is used with attribution and has been
transformed (real exchange rates, annual alignment, common-sample trimming). The JST database is
distributed under CC BY-NC-SA 4.0: the dataset is not redistributed, and the crisis years are
reproduced with attribution to the database and, to the extent that its license applies to them,
under its terms (non-commercial use, share-alike), not under the license of the code. Please cite
Jordà, Schularick and Taylor (2017), *Macrofinancial history and the new business cycle facts*,
NBER Macroeconomics Annual 31, 213-263. The critical-value tables of the robust level-shift tests
are the authors' ([section 5](#5-the-robust-level-shift-tests)).

**Building the inputs from the raw downloads.** Neither mode builds the
inputs: both read `inputs/` as shipped. Three modules of `mlb/` build them from the raw files, for
a reader who wants to redo the data and the admission screen of Section 6.1 of the article and
Section S4.1 of the supplement from the sources. Download the raw files into a
folder `<dir>` (or let `--fetch` do it for the two files of the panel) and run:

```bash
python mlb/build_ppp_panel.py --cache <dir> --currencies AUD,CAD,CHF,DKK,GBP,JPY,NOK,NZD,SEK --fetch --out my_ppp_panel.csv
python mlb/admissible_universe.py --cache <dir> --check
python mlb/build_jst_crises.py --cache <dir> --check
```

The first reads (or, with `--fetch`, downloads into `<dir>`) the BIS bulk file
`WS_XRU_csv_flat.zip` and the World Bank payload `wb_cpi.json`, and computes
q = ln X + ln P_US - ln P; the panel is written to the file named by `--out`, so the shipped one
is not overwritten. The second applies the six admission conditions of Section S4.1 of the
supplement (C1-C6, with their labels and in their order) to the BIS annual
dollar series, writes the three files of `inputs/ppp_sweep/` to its `--out-dir` (by default
`output/replicate/steps/admissible_universe`; it refuses `inputs/ppp_sweep/`) and, with
`--check`, reports which of them differ from the shipped ones. The third needs
`JSTdatasetR6.dta` from the database's page in `<dir>`; it regenerates the crisis years and
compares them with the shipped ones. Because later downloads may differ, a rebuilt panel can
differ from the shipped one.

---

## 5. The robust level-shift tests

Section 6.4 of the article and Section S4.5 of the supplement compare the Model LB test with two
robust procedures for multiple level shifts of unknown date:

- Harvey, D.I., Leybourne, S.J. and Taylor, A.M.R. (2010). Robust methods for detecting multiple
  level breaks in autocorrelated time series. *Journal of Econometrics* 157, 342-358.
- Carrion-i-Silvestre, J.L. and Gadea, M.D. (2023). Testing for multiple level shifts with an
  integrated or stationary noise component. *Journal of Applied Econometrics* 38(6), 801-819.

`mlb/level_shifts.py` is a Python port of the authors' MATLAB functions, one function per file;
it is this package's own code, released under the license of the package, and it was checked
against values that the authors' MATLAB functions produced on the series of
`inputs/ppp_panel.csv` (those values are not part of the package). `mlb/robust_level_shift.py` runs it on the nine series; its results are in
`reference/application/robust_tests/`. `mlb/robust_ls_power.py` simulates the power of the same
tests at the application's designs (Section S4.5; `reference/application/robust_ls_power/`). The
MATLAB code is not shipped.

The eight tables of critical values and kappa constants in `inputs/level_shift_cv/` were computed by
Carrion-i-Silvestre and Gadea and are copied byte for byte from their replication files (the
archive `jae_empirical_web.zip`, distributed from M. Dolores Gadea's web page, folder
`functions_empirical`). The critical values of Harvey, Leybourne and Taylor (2010) for the windows
0.10 and 0.15, and the response-surface coefficients of the sequential test for the trimming 0.15,
are written in the source of the port, as they are in the authors' MATLAB code.
`inputs/level_shift_cv/README.md` gives the provenance and sha256 of each table. No license
accompanies the authors' files; their readme asks users to cite the authors and their web page.
The tables are distributed here with that attribution; they are the authors' work and are not
covered by the license of this package's code.

**If you use these tables or the tests, please cite the two papers above.**

---

## 6. Apply the test to your own series

`model_lb` runs the procedure of the article on any series, at break dates you supply, and prints
one row of Table 4: MZ_t (column I, the size of I, II, III) beside P_T (I, II, III), as Section 6.2
defines them. The break dates are inputs, known and exogenous; they are not estimated.

1. MZ_t and P_T with GLS detrending on (1, DU_1, ..., DU_m) at c-bar = -7, with s^2_AR and the lag
   chosen by the MAIC (k_max = 12), from the same computation. Column I compares them with their
   asymptotic 5% critical values: -1.98 for MZ_t and 3.26 for P_T (Elliott, Rothenberg and Stock,
   1996, Table I, T = infinity, 5%).
2. The autoregressive sieve of the null (step 2 of Section 5): y detrended under the null, u_tilde,
   the residual of the GLS regression of y on (1, DU_1, ..., DU_m) at a-bar = 1 (c-bar = 0); the
   ADF regression of the first differences of u_tilde on a constant, the lagged u_tilde and p
   lagged differences, with p chosen by the BIC (k_max = 10) on the sample common to all orders;
   the sieve is the vector of the coefficients on the lagged differences, re-estimated at the
   chosen order on all the observations that order allows.
3. Column II: the null simulated at the series' own sample length and break dates under the
   estimated sieve, 200,000 replications by default, MZ_t and P_T on the same draws; for each, the
   5% critical value and the p-value (the share of null draws at or below the statistic); for
   MZ_t also the true size of -1.98 (the column "Size of I"). Column III: the same with the
   detrending at the exact tangency point c-bar_1/2 of the configuration, against its own null.

Where the two statistics disagree, both verdicts are printed and neither is selected. The printed
row has the columns and the rounding of Table 4 (statistics and p-values to 2 decimals, the size
in percent to 1; a star marks a rejection at 5%); `--json` writes every number at full precision,
with the critical values and the Monte Carlo standard errors. With the application's seeds the
command reproduces the nine rows of Table 4: the step `model_lb_table4` of `replicate_sec_6.py`
and `replicate_sup_S4.py` (`mlb/model_lb_table4.py`) does so at R = 2,000 against the quick
reference, and `python mlb/model_lb_table4.py` at R = 200,000 against the rows of Table 4
(about 1.5 minutes at 8 worker processes).

### Install

Run once, in the repository root:

```bash
python -m pip install "pip>=21.3" "setuptools>=64"
python -m pip install -r requirements.txt
python -m pip install -e .
```

The last command makes `python -m model_lb` work from any directory. An editable install of a
project described by `pyproject.toml` needs pip 21.3 or later and setuptools 64 or later; the first
command upgrades older versions and leaves newer ones as they are. The editable install adds no
further dependency (the list is `requirements.txt`) and copies no file: it points the environment at
the repository, where the package reads its inputs, and pip leaves a
`model_lb_replication.egg-info/` folder there (ignored by `.gitignore`, like `build/`). It makes the
packages `model_lb` and `mlb` importable in that environment, so a virtual environment of its own
is advisable.

Plain `pip install .` copies the two packages into the environment's `site-packages` and leaves a
`build/` folder in the repository (also ignored). `python -m model_lb` and the functions below then
work from the copy, but the copy does not follow later edits of the repository, and the section
scripts, which look for `inputs/` and `reference/` next to `mlb/`, must be run from the repository.
To switch: `python -m pip uninstall model-lb-replication`, then `python -m pip install -e .`.
Without any install, `python -m model_lb` works from the repository root.

### Example

The pound's real exchange rate of the article, read from the shipped panel, with its two breaks of
design E (1986 and 1993):

```bash
python -m model_lb --csv inputs/ppp_panel.csv --where currency=GBP --date-col year --col q --breaks 1986,1993
```

The output of a run of this command (default seeds, one worker):

```text
Model LB unit-root test: MZ_t and P_T, GLS detrending on (1, DU_1, ..., DU_m) at c-bar = -7
  series     : column 'q' of inputs/ppp_panel.csv where currency=GBP; T = 52, 1973 to 2024
  breaks     : 1986, 1993 (first date of each new regime); break_pos 13, 20; m = 2
  Table 4 row (statistics and p-values; * a rejection at 5%):
                       MZ_t                              P_T
    Breaks      p_hat  I      Size of I (%)  II    III   I     II    III
    1986, 1993  0      -1.10  9.7            0.56  0.64  8.73  0.40  0.47
  (I)   against -1.98 (MZ_t) and 3.26 (P_T): MZ_t do not reject at 5%; P_T do not reject at 5%
  (II)  against the sieve null at c-bar = -7: MZ_t do not reject at 5%; P_T do not reject at 5%
  (III) at c-bar_1/2 against its own sieve null: MZ_t do not reject at 5%; P_T do not reject at 5%
  verdicts   : MZ_t and P_T agree in every column computed
  c-bar_1/2  : -9.30
  null draws : R = 200,000 per column, MZ_t and P_T on the same draws; seed (II) 20260701, seed (III) 1020260701; degenerate draws 0 and 0
```

Two progress lines go to stderr. With the seeds that the application's seed list gives the pound,
the same command reproduces its row of Table 4 (to the last digit on the platform that wrote the
reference; on another, every number within 1e-9, with the same p-values, verdicts and printed row)
(`reference/application/main/ppp_null.csv` and `reference/application/ppp_pt/ppp_pt_sets.csv`,
row GBP of design E):

```bash
python -m model_lb --csv inputs/ppp_panel.csv --where currency=GBP --date-col year --col q --breaks 1986,1993 --seed 10000051000000000 --seed-iii 10000084000000000
```

Its row and verdicts:

```text
  Table 4 row (statistics and p-values; * a rejection at 5%):
                       MZ_t                              P_T
    Breaks      p_hat  I      Size of I (%)  II    III   I     II    III
    1986, 1993  0      -1.10  9.7            0.56  0.64  8.73  0.40  0.47
  (I)   against -1.98 (MZ_t) and 3.26 (P_T): MZ_t do not reject at 5%; P_T do not reject at 5%
  (II)  against the sieve null at c-bar = -7: MZ_t do not reject at 5%; P_T do not reject at 5%
  (III) at c-bar_1/2 against its own sieve null: MZ_t do not reject at 5%; P_T do not reject at 5%
  verdicts   : MZ_t and P_T agree in every column computed
  c-bar_1/2  : -9.30
  null draws : R = 200,000 per column, MZ_t and P_T on the same draws; seed (II) 10000051000000000, seed (III) 10000084000000000; degenerate draws 0 and 0
```

The two runs differ by Monte Carlo error only, which here does not reach the printed digits.

### Options

| Option | Meaning |
|---|---|
| `--csv FILE` | CSV with the series, one row per period, in time order (required) |
| `--col NAME` | the series column (default: the last numeric column) |
| `--date-col NAME` | the date column; `--breaks` gives values of it |
| `--where COL=VALUE` | keep the rows whose `COL` equals `VALUE` (repeatable): one series of a long panel |
| `--breaks LIST` | break dates: the first period of each new regime (without `--date-col`: their 1-based observation numbers); none = no break |
| `--break-pos LIST` | instead, the number of observations before each break |
| `--R N` | replications per simulated null (default 200,000) |
| `--seed S`, `--seed-iii S` | replication r of column II draws from `numpy.random.default_rng(S + r)` (default 20260701); column III from its own seed (default S + 10^9) |
| `--no-iii` | skip column III and the tangency point |
| `--jobs N` | worker processes; the draws, hence every number, do not depend on N |
| `--json FILE` | every number at full precision, as JSON, with the printed row (`table4_row`) |

c-bar = -7, the MAIC (k_max = 12) and the BIC sieve (k_max = 10) are the article's and are not
options. The critical values are at 5%; the p-value serves any level. A series whose estimated sieve
is not stationary is not simulated: its statistic is printed and column II says so, as in the
application.

### What the command checks

- **One series, in time order.** The dates of `--date-col` must be unique (a file that holds several
  series needs `--where`; the message suggests a column) and, when they are numbers such as years,
  quarters (`1990Q1`), months (`1990M01`, `1990-01`) or ISO dates, increasing.
- **Degenerate series.** A constant series, or one constant within every regime (it moves only at
  the breaks), is refused: the statistic is not defined.
- **Scale and the band [1e-3, 1e3].** MZ_t, the p-values and the decisions do not depend on the
  units of the series, but the numerical kernel has absolute floors (s^2_AR is at least 1e-10, the
  lag regressions carry a ridge of 1e-12) and the null is simulated at unit scale. Let s be the
  root mean square of the first differences within regimes. Multiplying 309 series (the nine
  currencies at their design-E breaks and 300 simulated random walks and AR(1) series) by powers of
  ten, the floors moved MZ_t by at most about 1.2e-12 / s^2 (1.2e-6 at s = 1e-3), with no lag or
  order changed; below s of about 1e-5 the statistic is lost (the pound times 1e-4, s = 7.5e-6,
  gives MZ_t = -2.73 instead of -1.10), and above s = 1 nothing moved (to s = 1e12). The command
  therefore uses the series as given when s lies in [1e-3, 1e3]; otherwise it divides the series by
  s before computing and prints a `scale` line (the rescaling report), and the pound times 1e-4
  then gives the pound's numbers.
- **Sample length.** T >= 24 is computable; below T = 45, where the grids of the article start, a
  warning is printed. On 500 Gaussian random walks per cell (m = 0, 1, 2): at T = 24 the BIC order
  is at its bound 10 in 51% to 56% of the series and the sieve is non-stationary in 69% to 73%
  (column II is then not simulated); at T = 30, in 1% to 6% and 7% to 16%; at T = 45 and above, in
  none and at most 1.2%. A warning is also printed whenever the BIC order reaches k_max = 10 or the
  MAIC lag reaches 12.
- **Tangency point.** The command finds c-bar_1/2 in the bracket (-25, -1), then (-40, -1), as the
  application does; the article defines it on K = [-20, -3]. A root outside K is reported with a
  warning. When no root is found (some designs whose regimes have very few observations make the
  exact computation fail), column III is reported as not computed and columns I and II are kept.

### Time

The first run compiles the numerical kernels (numba; cached afterwards). Measured on the example
above, on a Windows machine with 12 logical processors, one worker and the kernels already compiled:
31.3 s with the default seeds and 38.1 s with the application's seeds (R = 200,000 per column,
columns II and III, MZ_t and P_T on the same draws), while other jobs were running on the machine.
With 8 workers, the nine series of Table 4 took 8.3 to 10.4 s each (84.8 s in all).

### The test's functions: P_T first, with s^2_AR and the MAIC

Four functions of `mlb/` give the statistics, critical values and procedures of the article on any
series or design. They are thin, documented wrappers over the computing functions that produce the shipped results.

| Need | Function | What it returns |
|---|---|---|
| P_T and the M statistics on a series, at c-bar = -7 with s^2_AR and the MAIC | `mlb.lb_tests.m_statistics(y, break_dates, cbar=-7.0, kmax=12)`; `mlb.lb_tests.asymptotic_critical_values()` | P_T, MZ_alpha, MSB, MZ_t and MPT, and the MAIC lag; the asymptotic 1%, 5% and 10% critical values (each statistic rejects for small values) |
| exact finite-sample critical values with a quadratic-form variance | `mlb.pt_exact.exact_critical_values(T, break_dates, cbar=-7, estimator="s2_delta", levels=(0.01, 0.025, 0.05, 0.10), statistic="pt")` | per level the critical value, the probability at it, its error budget and the density there (no simulation: Imhof) |
| finite-sample quantiles with s^2_AR | `mlb.asy_size_maic.quantile_table(m, T, errors="iid", arm="kmax12")` (the grid, read from `reference/`); `mlb.asy_size_maic.simulate_quantiles(T, break_dates, R, seed)` (any design) | the 1%, 2.5%, 5% and 10% quantiles of the five statistics, with their standard errors on the grid |
| the sieve procedure with both statistics | `mlb.sieve_size_mc.sieve_test(y, break_dates, B, seed)` | P_T and MZ_t, their asymptotic and sieve critical values and p-values, the sieve order and its coefficients |

Break dates are the numbers of observations before each break (DU_j = 1{t > tau_j}, t = 1, ..., T), as in the
rest of the package.

### From Python

`model_lb` exposes the same steps as functions (`model_lb/api.py` documents each): `statistic`,
`sieve`, `null_distribution`, `summarize_null`, `column_ii`, `tangency_point`, `column_iii`,
`model_lb_test`, `table4_row` (the printed row), `prepare` (the checks and the scale above) and
`design_positions`, and, for the supplement's
application, `half_life` (the grid-bootstrap half-life, recursive or wild bootstrap),
`holm` (Holm's adjustment across series) and `variance_profile_size` (the sizes of columns I and II
under a variance that changes at the regime dates, and the wild sieve bootstrap). Every result
carries the keys `scale` and `warnings`.

```python
import csv

import model_lb as mlb

rows = csv.DictReader(open("inputs/ppp_panel.csv", encoding="utf-8"))
q = [float(r["q"]) for r in rows if r["currency"] == "GBP"]
bp = (13, 20)  # 1986 and 1993: 13 and 20 observations before the breaks

hl = mlb.half_life(q, bp, scheme="rec")  # B = 19,999 per grid node
print("alpha_GB", round(hl["alpha_mu"], 3), "half-life", round(hl["hl_mu"], 1),
      "95% set", round(hl["hl_lo"], 1), "to", hl["hl_hi"])

v = mlb.variance_profile_size(q, bp, float_breaks=(20,), first_period=1973,
                              jobs=4)
print("variance dates", v["variance_dates"], "ratio", round(v["variance_ratio"], 2),
      "size (I)", v["profile"]["size_I"], "size (II)", v["profile"]["size_IIown"])

p = {"AUD": 0.020065, "CAD": 0.37059, "DKK": 0.22123, "GBP": 0.561095,
     "JPY": 0.780305, "NOK": 0.695885, "NZD": 0.54084, "SEK": 0.612025}
print("Holm", {c: round(adj, 4) for c, adj in mlb.holm(p).items()})
```

Output of this code:

```text
alpha_GB 1.015 half-life inf 95% set 2.7 to inf
variance dates (1993,) ratio 2.16 size (I) 0.107855 size (II) 0.059445
Holm {'AUD': 0.1605, 'DKK': 1.0, 'CAD': 1.0, 'NZD': 1.0, 'GBP': 1.0, 'SEK': 1.0, 'NOK': 1.0, 'JPY': 1.0}
```

The p-values are column II of the eight admitted currencies
(`reference/application/main/ppp_null.csv`); Holm's 0.1605 for the Australian dollar is the
adjusted value of Section 6.3 and of Section S4.2 of the supplement. With the seeds of the application's
seed list, `half_life` and `variance_profile_size` return the
application's half-lives (`reference/application/main/hl_cells.csv`) and variance scope
(`reference/application/variance/ppp_variance_scope.csv`): to the last digit on the same platform,
within 1e-9 across platforms.

### Limitations of the command

- A long panel read without `--date-col` is accepted silently: nothing tells the command that the
  file holds several series. Use `--date-col` and `--where`.
- A large constant offset in the series is not handled specially: the scale rule looks at the
  first differences within regimes only.

---

## 7. Repository layout

```text
replicate_sec_2_3.py ... replicate_sec_6.py   one script per section of the article (quick and full modes)
replicate_sup_S1.py ... replicate_sup_S4.py   one script per section of the supplement
replicate_all.py               every section, each step once
requirements.txt               the exact versions of the dependencies
pyproject.toml                 makes `python -m model_lb` work from any directory (pip install -e .)
CITATION.cff, .zenodo.json     how to cite; the archive's metadata
CHANGELOG.md, LICENSE          the changes of versions 4.0.0, 3.0.0 and 2.x; the MIT license of the code
.gitattributes, .gitignore     LF line endings; output/ is not tracked
README.md                      this file
mlb/                           78 files: the code
  kernel_numba.py, envelope_exact.py, envelope_limit.py, break_dates.py, level_shifts.py,
  mzt_exact_linear.py, ppp_sieve.py, ppp_ar_null.py, pesaran_cd.py, lb_tests.py,
  app_seeds.py, app_seeds_extra.csv, general_seeds.py, general_designs.py, regime_events.py,
  sj_events.py, _figstyle.py, _resume.py, paths.py, located.py
                               the kernel, the shared functions, the two seed lists and
                               the designs of the general results
  52 modules                   one per computation (Tables 1-4, Figures 1 and 2, Tables S1-S4,
                               the numbers of the prose)
  build_ppp_panel.py, admissible_universe.py, build_jst_crises.py
                               the inputs built from the raw downloads (section 4)
  steps.py, runner.py, __init__.py
                               the steps of the section scripts and the runner
model_lb/                      3 files: `python -m model_lb` and model_lb/api.py (your own series)
inputs/                        the data: the panel (ppp_panel.csv), the regime events, the crisis
                               years and dates, the OECD members, DATA_TERMS.md
inputs/ppp_sweep/              3 files: the admission screen over the BIS annual series (the six
                               conditions C1-C6 of Section S4.1, with its labels)
inputs/level_shift_cv/         9 files: the eight critical-value tables of the robust tests and
                               their README
reference/                     156 files: the results the paper prints and the small
                               references of the quick checks (quick/);
                               every comparison is made with them
  theory/                      the limit envelope, Lemmas 1 and 2, the distance to the limit
                               (Table S1), Panel B of Table 1 and the designs of the general
                               results
  calibration/                 Table 1 (Panel A), Table 2 (Panel C), the comparisons of
                               values of the noncentrality parameter and the other numerics of Sections 4 and S3
  serial_dependence/           Table 2 (Panels A and B), Table 3, Table S2, and the
                               computations under AR(1) errors of Section 5
  application/                 the application (Table 4, Tables S3 and S4, Section S4): main/,
                               crisis_design/, variance/, robust_tests/, tables/, admission/,
                               and one folder per further module (the table of section 2)
  figures/                     the data of Figures 1 and 2 (Figure_1_data.csv,
                               Figure_1_tangency.csv, Figure_2_data.csv) and of the 18
                               cells whose draws Section 4.2 reuses (size_figure_data.csv)
```

---

## 8. What the package does not contain

- **Heavy simulations in the quick mode.** The quick mode does not rerun the long simulations
  (the full runs of Tables 2, 3 and S2, the MZ_t critical values with s^2_Delta, the power
  comparisons, the application's null, power and joint stages); it shows them from `reference/`,
  or checks their first replications with a head run. Their regeneration is the full mode.
- **A full-size run of the power of the trend-calibrated values.** The 428,000,000 draws of
  `reference/calibration/overdetrend_power.json` (Section S3.4 of the supplement;
  `full_overdetrend`, estimated 2.3 h, from its CPU time) were regenerated only at one twentieth of
  their size. The other full-mode times are estimates or measurements on one machine and scale
  with the number of processors.
- **The raw data** of the BIS and the World Bank, and the JST database (section 4). Neither mode
  rebuilds the shipped inputs from raw data; the data-building modules do, from your
  downloads.
- **The MATLAB code** of the robust level-shift tests, of which `mlb/level_shifts.py` is a port
  (section 5).
- **Exhibits other than those of the texts.** The exhibits of the package are the tables and
  the two figures that the article and the supplement print. A few modules write a figure or a table
  beside the results that the texts use (`mlb/size_figure.py` the size figure `size_figure.pdf`,
  whose draws Section 4.2 reuses; `mlb/ar1_size_power.py` and `mlb/ar1_recalibration.py` the
  tables `stab_ar1.tex` and `stab_recal.tex`, whose numbers Section 5 quotes; `mlb/ppp_tables.py`
  the application's tables other than Tables 4, S3 and S4); the texts do not print these files.
- **Other platforms.** Runs on macOS are not reported ([section 1](#1-requirements-and-installation)).

---

## 9. License, citation, contact and changelog

**License.** The code is released under the MIT license (`LICENSE`). The data keep their own terms
([section 4](#4-data), `inputs/DATA_TERMS.md`); the critical-value tables of
`inputs/level_shift_cv/` are the authors' work and are not covered by the license of the code.

**Citation.** If you use this software, please cite both the article and this archive:
`CITATION.cff` and `.zenodo.json` give the references.

**Contact.** Ricardo Gonçalves Silva, ricardogs@alumni.usp.br. Questions and reports of problems: the
issue tracker of https://github.com/ricardogs-econ/model-LB-replication, or by e-mail.

**Changelog.** `CHANGELOG.md` lists the changes of versions 4.0.0 and 3.0.0 and of the 2.x
releases (the 1.x releases are listed with their DOIs in `CITATION.cff`). Version 4.0.0 is the
version of this article; the entries for the other versions describe those versions.
