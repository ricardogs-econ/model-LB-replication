# Changelog

All notable changes to this replication package. The concept DOI
`10.5281/zenodo.21229773` always resolves to the latest version. Each version deposited in
the archive, 1.0.1 to 2.0.1, has its own version DOI, which `CITATION.cff` lists; that of
4.0.0 is added at release. Version 3.0.0 was not deposited; it is the first commit of the
public repository.

## [4.0.0]

The package accompanies the revised article *GLS Point-Optimal Unit Root Tests in Finite Samples:
Why Level Shifts Matter* (submitted for publication) and its
Supplementary Material. Against version 3.0.0 the texts report P_T first, beside MZ_t, in the calibration, the
sieve procedure and the application (the crisis design S-JST included); the application's four
sensitivity designs are labelled S1-S4 (S2-S5 in version 3.0.0, whose design S1 is dropped; the events
of the first two are now selected by uniform criteria); the supplement gives the Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity
designs; and the supplement has four sections, S1-S4, so its scripts are `replicate_sup_S1.py` to
`replicate_sup_S4.py` and `replicate_sup_S5.py` is removed. The general results (Sections 1-5 and
S1-S3) are computed at T = 50, at designs of their own, on the complete grid of Tables 1 and 2. The
article prints two figures, Figure 1, the exact envelope at T = 50 against its limit, and Figure 2,
the nine real exchange rates, and Table 4 sets P_T beside MZ_t (the package renders it in that layout). The
long runs of the count law, of the power of the robust level-shift tests, of
the sieve procedure at an autoregressive root of 0.8 and of the oracle size ship whole, each with its
`--full` step. Two large reference tables ship only the rows the texts print and the rows of the quick
check. The quick mode takes about 25 minutes for every section (`replicate_all.py`), and `--full` about
18.3 hours at 8 worker processes.

### Added

- P_T and the other M statistics beside MZ_t: exact finite-sample critical values, size and power with a
  quadratic-form variance at every design of the calibration surface (`mlb/pt_exact.py`), and the rule on
  c-bar (`mlb/pt_rule.py`); the size of the asymptotic critical values of the five statistics with s^2_AR
  and the MAIC (`mlb/asy_size_maic.py`); the five statistics in finite samples and at distant alternatives
  (`mlb/five_stats_mc.py`, `mlb/five_stats_k2.py`); the sieve procedure with MZ_t and P_T
  (`mlb/sieve_size_mc_pt.py`).
- The theory at the designs of the paper: the Kolmogorov distance to the limit (`mlb/kolmogorov_distance.py`), the
  designs' bounds and identities (`mlb/lemma1_designs.py`, `mlb/lemma2_identity.py`), the remainder matrix
  (`mlb/remainder_matrix.py`), the size of the limit critical value (`mlb/limit_cv_size.py`), the size of
  -1.98 with the true long-run variance that Section 4.2 compares with s^2_Delta, on the draws of the size
  computation of `mlb/size_figure.py` extended to 1,000,000 per cell (`mlb/oracle_size.py`), and
  values read from shipped result files (`mlb/theory_readings.py`; among them the Holm-adjusted
  column-II P_T p-values of the eight admitted currencies under design E, `holm_pt`).
- The application: P_T beside MZ_t (`mlb/ppp_pt.py`) and in the crisis design S-JST (`mlb/ppp_pt_sj.py`), the
  Berger-Boos p-values of the column-II rejections with p_hat = 1 in the sensitivity designs S1 and S2
  (`mlb/bb_sets.py`), the constant-only design and the Australian dollar with two impulses
  (`mlb/ppp_designs_op.py`), the size conditional on admission (`mlb/admission_size.py`), the count law with
  a one-factor correlation (`mlb/count_law_rhat.py`), the power of the robust level-shift tests
  (`mlb/robust_level_shift.py`'s tests in `mlb/robust_ls_power.py`), the median bias of least squares by the
  number of level dummies (`mlb/ls_median_bias.py`), the sieve procedure at an autoregressive root of
  0.8 (`mlb/ar1_rho08.py`), and the sieve procedure for the Australian dollar under breaks in the innovation
  variance at its break dates (`mlb/sieve_size_varbreak.py`).
- Functions for the test on any series or design: `mlb/lb_tests.py` (`m_statistics`,
  `asymptotic_critical_values`), `mlb.pt_exact.exact_critical_values`, `mlb.asy_size_maic.quantile_table` and
  `simulate_quantiles`, `mlb.sieve_size_mc.sieve_test`.
- A quick check for every new result (a head run of each simulation with its own seeds, or a subset of the
  exact rows), and a `--full` step that regenerates it; resumable runs (`mlb/_resume.py`).
- The seed list grows by 997 items at its end (positions 1793-2789, `mlb/app_seeds_extra.csv`); no
  seed of the earlier items moves. 534 of them are no longer drawn (Changed, the first entry).

- Figure 1 of the article (Section 4.1): the exact Gaussian power envelope at T = 50 without breaks,
  with one break at lambda = 1/2 and with two at lambda = (1/3, 2/3), against its limit, with the four
  tangency points
  (`mlb/envelope_figure.py`, new; `reference/figures/Figure_1_data.csv` and `Figure_1_tangency.csv`;
  the step `figure_envelope` of `replicate_sec_4.py` recomputes it exactly, in about 61 seconds). The
  series figure is now Figure 2 (`Figure_2.pdf`, `reference/figures/Figure_2_data.csv`).
- Table S1 of the supplement (Section S3.2) rendered as the supplement prints it, line for line:
  `stab_dist.tex` is T times the Kolmogorov distance between the finite-sample and the limiting law
  of the envelope statistic at c-bar = -7, under the null and at c = c-bar, as the range over the
  designs with m breaks at T = 50, 100, 200 and 400, both ends rounded half up to two decimals, with
  its caption. It is rendered from the rows at c-bar = -7 of
  `reference/theory/kolmogorov_distance/kolmogorov_distance.csv` and computes nothing
  (`mlb/kolmogorov_distance.py --table-from-reference`, new; the step `kolmogorov_distance_table` of
  `replicate_sup_S3.py`, new).
- `reference/calibration/pt_exact/pt_exact_equispaced.csv` has two last columns. The first,
  `envelope_LT_sigma2_known_power_c-7`: at every row (the equispaced designs lambda_j = j/(m+1),
  m = 0, ..., 5 at T = 50 and 100, and m = 0, 1, 2 at T = 52), the exact power at c = c-bar = -7 of the
  5% point-optimal envelope test L_T with sigma^2 known and u_0 = 0 at the same break dates, the
  computation of Table 1, Panel B (equal to Table 1's 0.450 at T = 50 without breaks). The second,
  `envelope_LT_sigma2_known_size_b_inf`: the exact size under the null of the same test against the
  5% point b_inf of its limit law, the other computation of Panel B (`mlb/pt_exact.py`,
  `envelope_size_limit_cv`; equal to Panel B's 6.0% at T = 50 without breaks). They bound the
  feasible statistics of the same file; they are not among them. The other columns are unchanged.

### Changed

- The general results (Sections 1-5 of the article and S1-S3 of the supplement) are computed at T = 50,
  at designs of their own, and no longer at the application's sample size, T = 52, and its break dates
  (the fifteen break configurations of the application, design E among them, in the earlier
  candidates of 4.0.0); the application (Section 6, Section S4) is unchanged. The designs are in
  `mlb/general_designs.py` and `reference/theory/designs/general_designs.csv` (new): the lattice of the
  calibration grid at T = 50 (the constant-only design and the 53 configurations with m = 1, ..., 5
  breaks), with the same fractions at T = 100, 200 and 400, and the equispaced designs
  lambda_j = j/(m+1), m = 0, ..., 5; the file holds the 58 designs at T = 50 with their exact tangency
  points (new steps `general_designs` and `full_general_designs`, in every script whose exhibits read
  the designs). On these designs: the distance to the limit (`kolmogorov_distance.csv`, 864 rows: the 54
  designs of the lattice at T = 50, 100, 200 and 400, at c-bar = -7 and at the design's own tangency
  point at T = 50); Panel B of Table 1, by m = 0, ..., 5 at T = 50, 100, 200 and 400
  (`limit_cv_designs.csv`, 216 rows); Figure 1, at T = 50 without breaks, with one break at
  lambda = 1/2 and with two at lambda = (1/3, 2/3); the exact power that the breaks cost
  (`mlb/propflat_exact.py`) at T = 50, 100, 200 and 400; the exact critical values of P_T (the designs
  of `pt_exact_cv.csv` are the lattice at T = 50; `pt_exact_equispaced.csv` holds m = 0, ..., 5 at T = 50
  and 100 beside m = 0, 1, 2 at T = 52); the five statistics (64 designs: the 58 at T = 50 and the
  equispaced m = 0, ..., 5 at T = 100) and at the distant alternatives (Table S2: the 57 designs with
  breaks at T = 50); and the generic cells of Table 3 and of its rows with an autoregressive root of
  0.8 (T = 50 and 100, m = 0, 1, 2), whose rows at T = 100 and of design E are unchanged. The new
  simulations draw from a second seed list, `mlb/general_seeds.py` (new; 1,530 items at positions from
  10,000 on, by the rule of the seed list); the seed list of `mlb/app_seeds.py` and
  `reference/application/main/app_seeds.csv` are unchanged, and the 534 of its items that the general
  results drew at their earlier designs are no longer drawn and keep their positions. The grid of
  Tables 1 and 2 is complete: m = 0, ..., 5 at every T in {45, 50, 60, 80, 100, 150, 200, 300}, 48
  cells and 432 configurations (424 with one to five breaks, 8 without), where it had 43 cells and
  404 configurations (from T = 60 for m = 4 and T = 80 for m = 5); the 404 configurations, their seeds
  and their results are unchanged, and the five new cells (4, 45), (4, 50), (5, 45), (5, 50) and
  (5, 60) add 28. The rule comparison has 88 configurations (78 before), the block critical values 51
  cells (46) and Panels A and B of Table 2 66 streams (61). The steps `regime_events` and
  `figure_series` leave `replicate_sec_2_3.py`, `replicate_sec_4.py` and `replicate_sup_S2.py`, and
  `figure_series` leaves `replicate_sec_5.py` and `replicate_sup_S3.py`: only the distance to the limit
  read them there. `app_design` and `full_app_null` leave `replicate_sec_4.py`, whose distance to the
  limit no longer reads the break dates of design E. No step leaves the package.
- `reference/calibration/regularity_m_plus_1/regularity_m_plus_1.json` states the bound of the text
  computed from the data: the largest spread d(T) over the T of Table 1, rounded up to 0.1 percentage
  point (`bound_rule`, `bound_each_T`, `bound_each_T_pct`), at most 14.1% on the complete grid (the
  largest spread, 14.03%, at T = 45; 11% in version 3.0.0): the `statement` text, the key
  `holds_bound_at_each_T` (was `holds_at_most_11pct_at_each_T`) and the bound of its run record. The
  spreads at T = 80 to 300 are unchanged; at T = 45, 50 and 60 the new cells of the grid enter.
- The rendered objects in print form. Table 1's caption states the conditioning
  ("sigma^2 known, u_0 = 0"). The note marks of Tables 4, S3 and S4 are superscript letters: a (was a
  dagger) on the currencies of N9 outside N8, b (was a double dagger) where P_T rejects in column II and
  MZ_t does not; the asterisk of a rejection is unchanged. Figures 1 and 2 are drawn at their printed
  widths (0.73 and 0.92 of the 6.27 in text width) in Arial, with no text below 7 pt, sub- and
  superscripts included (`mlb/_figstyle.printed_indices`; `save_print` asserts it glyph by glyph), and written as
  PDF and EPS (`Figure_1.eps`, `Figure_2.eps`; `mlb/_figstyle.save_print`); the panels of Figure 2 are
  labelled (A) to (I) and the Swiss franc carries the note mark a. The README, the section scripts,
  `CITATION.cff` and `.zenodo.json` use the texts' new title and headings and "Supplementary
  Material". No number changed.
- The sieve of step 2 is fitted to the series detrended under the null: u_tilde, the GLS residual at
  a-bar = 1 (u_tilde_0 = 0; the increment of u_tilde is that of y, and 0 at each break date;
  `mlb/ppp_sieve.null_residual`). Version 3.0.0 used the OLS residual u_hat. The BIC order, the sieve
  coefficients and their covariance, the sieve's null (column II and III critical values and p-values),
  the Berger-Boos values and every result built on them are recomputed with the same seeds. Without
  breaks the two fits are equal (the residuals differ by a constant that the intercept absorbs). The
  half-lives' autoregression in levels, the CD statistic on the differences of u_hat, the MAIC and the
  regime means of Figure 2 stay on u_hat. With the corrected fit, the Australian dollar under S1, design
  (1975, 1977, 1984, 1986), has p_hat = 1 and rejects in column II, so `mlb/bb_sets.py` computes the
  Berger-Boos p-values of three designs (S2 AUD, S1 NZD and this one, appended last at positions
  2771-2781 of the seed list; the rows of the other two are unchanged).
- Table S4 labels the half-lives of the grid bootstrap GB: the column heads "GB, recursive" and "GB,
  wild", the correction alpha_GB - alpha-hat and the half-life ln 0.5 / ln alpha_GB of its caption (MU,
  "median-unbiased", before); the docstrings, the README and the class names of the run's
  `tables.manifest.json` follow. The data columns keep their names (`alpha_mu`, `hl_mu`,
  `median_hl_mu_*`). No number changes.
- The constant-mean model of the half-lives (Section S4.6, Table S4) is labelled CM, as in the texts
  (MP in version 3.0.0 and the earlier candidates of 4.0.0). The label changes everywhere it is written:
  the model column and the specifications of `hl_cells.csv` and `hl_nodes.csv` (CM, CM@E, CM_own@E,
  CM_gs@E), the columns CM_* of `ppp_sets.csv` and `sj_sets.csv`, `p_hat_cm` of `ppp_ar_diagnostic.csv`,
  the readings CM_unbounded, median_hl_mu_CM, alpha_ols_LB_below_CM, hl_mu_LB_vs_CM_* and corr_CM, the
  seed items hl|<scheme>|CM|<currency>|p<p> (the same positions, seed0 and R) and Table S4. In the API,
  `model_lb.half_life(..., model="CM")` replaces `model="MP"`, which is no longer accepted. No number
  changes.
- The half-power point c-bar_1/2 is called the tangency point, as in the texts, and the names follow it,
  with no alias: `model_lb.tangency_point` replaces `model_lb.half_power_point`, and the key `tangency`
  of the result of `model_lb.model_lb_test` (and of its `--json` output) replaces `half_power`;
  `mlb.envelope_exact.tangency_point` and `tangency_point_ar1` replace `half_power_point` and
  `half_power_point_ar1`; in `mlb/envelope_monotonicity.py` and its reference files,
  `shared_tangency_points` and `n_tangency_points` replace `shared_half_power_points` and
  `n_half_power_points`. No number changes.
- The supplement's sections: `replicate_sup_S1.py` to `replicate_sup_S4.py` follow Sections S1-S4 of the
  supplement (conventions and the limit envelope; finite-sample algebra; design of the computations; the
  application). The application, Section S5 in version 3.0.0, is Section S4.
- The application's sensitivity designs: the design S1 of version 3.0.0 is dropped and S2, S3, S4 and S5
  are now S1, S2, S3 and S4 (in `inputs/regime_events.csv` and in the code); S-JST keeps its name. The new
  S1 and S2 select their events by uniform criteria (Section S4.4 of the supplement), so the break dates of
  seven currency designs change (S1: AUD, CHF, DKK, NOK, NZD, SEK; S2: AUD), and their results are
  computed on new items of the seed list.
- The figures: the article prints two figures, Figure 1, the exact envelope at T = 50 (above), and Figure 2,
  the nine real exchange rates with the break dates of design E and the regime means (`mlb/series_figure.py`,
  which writes `Figure_2.pdf` and `reference/figures/Figure_2_data.csv`; `Figure_3` in version 3.0.0). The size figure of version 3.0.0
  (Figure 1 then) is no longer printed; `mlb/size_figure.py` stays, its files renamed
  `size_figure.pdf` and `reference/figures/size_figure_data.csv`, because the oracle comparison of
  Section 4.2 reuses its draws.
- Names that referred to exhibits and results of earlier drafts are neutral: `mlb/thm1_distance.py` is
  `mlb/kolmogorov_distance.py` (folder `reference/theory/kolmogorov_distance/`, steps
  `kolmogorov_distance_rows` and `full_kolmogorov_distance`); `mlb/oracle_size_figure1.py` is
  `mlb/oracle_size.py` (folder `reference/calibration/oracle_size/`, steps `oracle_size_quick` and
  `full_oracle_size`); the keys `proposition_1_*` of `envelope_monotonicity` are `propflat_*` (the
  lattice of `mlb/propflat_exact.py`); the header of `reference/calibration/tabcv_full_percentiles.csv`,
  the first comment lines of `stab_ar1.tex` and `stab_recal.tex` and the labels of the application
  tables that the texts do not print (`app-corr`, `app-dates`, `app-power`, `app-count`) no longer name
  tables of earlier drafts. No number changed.
- `model_lb` (`python -m model_lb` and `model_lb/api.py`) reports P_T beside MZ_t, as one row of Table 4:
  MZ_t (column I, the size of I, II, III) and P_T (I, II, III) from the same detrending and the same null
  draws, P_T against 3.26 in column I (Elliott, Rothenberg and Stock, 1996, Table I, T = infinity, 5%),
  both verdicts printed where they disagree and neither selected; the printed row has the columns and the
  rounding of Table 4 and `--json` keeps every number at full precision (`table4_row`). With the
  application's seeds it reproduces the nine rows of Table 4 (`mlb/model_lb_table4.py`, new; its quick
  step `model_lb_table4` compares the first 2,000 draws of each null with the quick reference): bit for
  bit on the same platform; across platforms the continuous fields (statistics, critical values,
  standard errors) within 1e-9, and the p-values, sizes, counts, verdicts, p_hat and the printed row
  exactly. The step lists every difference.
- Table 4 (`tab_ppp.tex`, `mlb/ppp_tables.py`) is rendered in the layout of the article: MZ_t (column I, the
  size of I, II, III) beside P_T (I, II, III), with the 5% marks of the text.
- The comparisons: a number held in a JSON string (a single number, or a list joined by `|`) is compared as
  a number to the step's tolerance, and `err_factor` to a factor of 2. The points located by bounded
  Brent (`t_argmax` of the Kolmogorov distance, `lt_t_*` of `limit_cv_size`; none is printed) are
  compared by the value of the objective, not by their position: the step evaluates the objective at
  the point that `reference/` holds, and that value must equal the recomputed supremum to 1e-9 (`mlb/located.py`, `located_points.csv`). scipy's bounded Brent
  stops when |x_f - x_m| <= tol2 - (b - a)/2, with tol1 = sqrt(eps) |x_f| + xatol/3 and tol2 = 2 tol1, so
  it locates a point to 2 sqrt(eps) |x| + (2/3) xatol (1.5e-6 at |x| = 49 with xatol = 1e-7), and no
  further where the objective is flat to machine precision. A step that fails lists every row that
  differs.
- The tables: Table 2 of the article is now the critical values at c-bar = -7 by number of breaks; the
  MZ_t critical values with s^2_Delta (Table 2 of version 3.0.0) are no longer printed.
  `mlb/critical_values_blocks.py` stays: it supports c-bar = -7 (Sections 1, 4.3 and 7) and the standard
  error between blocks described in Section S3 of the supplement, and its percentiles are an input of
  `mlb/ar1_size_power.py`. The AR(1) size-and-power table and the recalibration table (Tables S1 and S2
  of version 3.0.0; `stab_ar1.tex`, `stab_recal.tex`) are no longer printed: their numbers are quoted in
  Section 5 and in Section S3.5 of the supplement, and the steps still render the two files.
- Two reference tables ship only the rows the texts print and the rows of the quick check:
  `reference/calibration/pt_exact/pt_exact_cv.csv` (3,456 of 17,760 rows) and
  `reference/serial_dependence/asy_size_maic/asy_size_quantiles.csv` (960 of 1,920 rows). A `--full` run
  computes the whole table and checks that every shipped row is present and equal.
- The string `break_convention` of `reference/calibration/cbar_surface_exact/cbar_surface_exact.csv` (and of
  `mlb/envelope_exact.py`, `reference/theory/limit_envelope/limit_envelope.json`) now states the rounding to
  three decimals that `mlb/break_dates.py` applies before the floor: `tau_j = clamp(floor(round(lambda_j*T,
  3)), 1, T-1)`. No date and no number changed; only the sha256 checksums of the two files changed.
- `mlb/series_figure.py`: the figure of the nine series at 5.77 x 3.12 inches (0.92 of the text width, the
  proportions 7.2 x 3.9 of version 3.0.0), `tight_layout(h_pad=0.5, w_pad=0.6)`.

- The notation of the texts in every file a reader opens. The admission conditions are C1-C6 of Section
  S4.1 of the supplement, in its order (equation (S.6)): `inputs/ppp_sweep/` (regenerated by
  `mlb/admissible_universe.py`; `funnel.txt` reads 192, 23, 11, 9, 9, 9, 8, and its counterfactual block
  is "C6 against the asymptotic chi2(m) reference, 5%"), the columns of
  `reference/application/admission/gate_sizes.csv` and `reference/application/admission_size/`, the
  header of `stab_app_dates.tex` and the code (the labels C0, C1, C5 and C4 of version 3.0.0 are C1, C2,
  C4 and C5). The count law's weight is w (Section S4.2): the column `w` of `ppp_count_law.csv` and
  `readings.csv` and the header of `stab_app_count.tex`; the seed items `k0`, `k0.5` and `k1` keep their
  names. Output strings cite the
  texts' equations and sections (`lemma1_bounds.json`, `robust_tests_summary.csv`, whose column
  `printed` is now `short_form`, `envelope_monotonicity_rule.json`, `envelope_monotonicity_section_4.json`,
  `regularity_m_plus_1.json`, `pt_exact_summary.json`). The step `table_s1_reference` is `ar1_table`.
  No number changed.

- Each section script lists a step only if a printed number of its sections reads the step's output,
  directly or as an input: `tabcv_from_reference` (the block critical values, an input of
  `mlb/ar1_size_power.py`) leaves `replicate_sec_2_3.py` and stays in `replicate_sec_5.py` (before
  `full_ar1_size_power`) and `replicate_sup_S3.py`; `replicate_sup_S3.py --full` keeps of the
  application the stages that `ppp_null.csv` needs (`app_design`, `full_app_null`, with `app_data` as its
  prerequisite), and
  `full_app_bb`, `full_app_power`, `full_app_joint`, `full_app_sets` and `full_app_readings` stay in the
  scripts of Sections 6 and S4. No step leaves the package.
- The same rule applied to every step, file by file (a file another computation reads as data counts as an
  input; checks, imports of functions and the constants of a module do not): the distance to the limit
  (`kolmogorov_distance_rows`, `full_kolmogorov_distance`) and the five statistics
  (`five_stats_mc_quick`, `five_stats_k2_quick`, `full_five_stats_mc`, `full_five_stats_k2`) move to
  `replicate_sec_4.py`, whose Section 4 prints them; `full_monotonicity` moves to `replicate_sec_2_3.py
  --full` (Section 2 prints the strict decrease); `theory_readings` leaves `replicate_sec_2_3.py`,
  `monotonicity_reference` leaves `replicate_sec_4.py`, the seed list, the count law with
  a one-factor correlation and the Berger-Boos runs (`app_seeds`, `count_law_rhat_b`,
  `full_count_law_rhat_b`, `full_count_law_rhat_a`, `bb_sets_quick`, `full_bb_sets`, `full_app_bb`) leave
  `replicate_sec_6.py` for `replicate_sup_S4.py` alone, and `pt_exact_equispaced` and `app_data` leave
  the supplement's scripts that print none of their numbers. `replicate_all.py` runs the
  same steps.
- Tables 1, S3 and S4 rendered as the texts print them, line for line: `tab_cbar_mT_exact.tex` is the whole
  Table 1, its Panel B (the size of the limiting critical value and the power of the exact test at
  c-bar = c = -7, as ranges over the designs) rendered from `reference/theory/limit_cv_size/`;
  `stab_app_sets.tex` is Table S3 with its caption and note, and the note mark b where P_T rejects in
  column II and MZ_t does not (NZD under S1, DKK under S4; `reference/application/ppp_pt/ppp_pt_sets.csv`
  and `reference/application/ppp_pt_sj/ppp_pt_sj.csv`); `stab_app_hl.tex` is Table S4 (alpha-hat, the
  correction alpha_GB - alpha-hat, the grid-bootstrap half-lives of the recursive and the wild scheme with
  their 95% intervals, the note mark a, "Sensitivity set only"), with its caption and note. No number changed.
- The section scripts cover every number the texts now print: `replicate_sec_5.py` adds the five statistics at the
  distant alternatives (`five_stats_k2_quick`, `full_five_stats_k2`), and `replicate_sec_6.py` the table
  of omega_T (`lemma2_identity`), Table 3's sizes at the currencies' sieves (`sieve_size_mc_pt_quick`,
  `full_sieve_size_mc_pt`) and, with `--full`, the Berger-Boos p-values (`full_app_bb`), whose numbers
  Sections 5 and 6 print; `replicate_all.py` runs the same steps as before.
- The converse of the same rule: each section script lists every step whose output a printed number of
  its sections reads, directly or as a data input of a step the script runs, so that one section's script
  checks all of that section's numbers. `replicate_sec_2_3.py` adds the exact surface and, with `--full`,
  the power of the over-detrending shortcuts (`full_overdetrend`, for c-bar = -13.5 of ERS) and the files
  whose configurations the strict decrease scans (`surface_summaries`, `propflat`,
  `full_rule_comparison`); `replicate_sec_4.py` adds the limit envelope, Panels A and B of Table 2
  (`asy_size_maic_quick`, `full_asy_size_maic`), the MAIC lag-zero shares and the tangency point
  under AR(1) errors that the grid summaries read (`maic_cells`, `full_maic_T45_100`,
  `full_maic_T150_300`, `ar1_recalibration`) and, with `--full`, the equispaced exact critical values
  (`pt_exact_equispaced`);
  `replicate_sec_5.py` adds the exact surface and its summaries (inputs of the grid summaries) and, with
  `--full`, the rule comparison, the blocks of the MZ_t critical values (`full_tabcv_blocks`,
  `full_tabcv_table`) and the application's stages to its sets (`regime_events`, `app_design`,
  `full_app_null`, `full_app_power`, `full_app_joint`, `full_half_lives`, `full_app_sets`);
  `replicate_sec_6.py` adds the variance profile (`variance_scope`), the Holm-adjusted P_T p-values
  recomputed from the shipped files (`theory_readings`) and, with `--full`, the critical
  values and sizes of the admission gate (`full_c6`, `full_gate_sizes`); `replicate_sup_S3.py` adds
  `regime_events`, `rule_agreement` and, with `--full`, `full_half_lives` and
  `full_app_sets` (the cells of design E of the sieve start from the sets); `replicate_sup_S4.py` adds the
  limit envelope and `propflat` (inputs of `theory_readings`) and the Australian cell of Table 3, the
  constant-variance size that Section S4.7 compares (`sieve_size_mc_pt_quick`, `full_sieve_size_mc_pt`). Wherever the exact surface runs
  (`replicate_sec_2_3.py`, `replicate_sec_5.py`, `replicate_sup_S2.py`, `replicate_sup_S4.py`), the script
  also runs what Panel B of Table 1 is rendered from: the limit envelope, the 54 designs at T = 50 of
  the limiting critical value (`limit_cv_rows`, `full_limit_cv_size`) and the distance to the limit, and
  the designs and tangency points that they read (`general_designs`, `full_general_designs`,
  `kolmogorov_distance_rows`, `full_kolmogorov_distance`). `replicate_all.py` runs 56 steps in the quick
  mode and 74 in the full mode: `pt_exact_equispaced` and `kolmogorov_distance_table` now run in the full
  mode too.
- The count law regenerated by its stages (`full_app_joint`, `full_app_readings`, with the chain before
  them): `ppp_count_law.csv` and `readings.csv` are byte-identical to the files shipped, their column `w`
  included.

### Removed

- The over-detrending figure (Figure 2 of version 3.0.0): `mlb/overdetrend_figure.py` and
  `reference/figures/Figure_2_data.csv`. The power comparison it drew stays in
  `reference/calibration/overdetrend_power.json` (`mlb/overdetrend_power_precise.py`).
- `replicate_sup_S5.py` (see Changed).
- P_T at the finite-sample tangency point of every design (`mlb/pt_half.py` and its reference files):
  the texts print none of its numbers.
- The parts (i)-(iii) of the computations with an autoregressive root of 0.8 (their reference files and
  steps); `mlb/ar1_rho08.py` keeps them as functions, and part (iv), the sieve procedure of Table 3, ships.
- The result files that the texts do not print: `pt_exact_size.csv`, `pt_exact_power.csv`,
  `limit_cv_surface.csv`, `five_stats_k2.csv`, `five_stats_k2_validation.csv`,
  `five_stats_k2_paired_range.csv`, `ppp_pt_berger_boos.csv`, `ppp_pt_disagreements.csv`,
  `ppp_op_berger_boos.csv` and `bb_sets.csv`; the `--full` steps still write them.
- `mlb/lemma1_designs.py` and `mlb/remainder_matrix.py` no longer compute the fifteen break
  configurations at T = 52, which no text prints: `lemma1_designs.csv`, `remainder_designs.csv` and
  the Spearman correlations within m of their summaries are gone; the surface parts are unchanged.
- The power of MZ_t over the grid of values of the noncentrality parameter at (m, T) = (2, 60) and its
  block argmaxes (its module, its two reference files, its 88 rows of `rule_levels.csv` and its step):
  the texts print none of its numbers. The rule comparison keeps its three nodes per configuration,
  and the P_T values at (2, 60) stay in `reference/calibration/pt_rule/pt_rule_noncentrality_values.csv`.
  The summary of that grid in `pt_rule_summary.json` (its maximizing c-bar, located by bounded Brent,
  the losses and the ratios) is removed: the texts print none of its numbers.

## [3.0.0]

This entry describes version 3.0.0 and the paper it accompanied: the exhibit and section numbers
below are those of that paper, not of the present article. Version 3.0.0 was not deposited in the
archive and has no version DOI.

The package now accompanies the paper *Calibrating Point-Optimal Unit Root
Tests for Level Breaks in Small Samples: Evidence from Real Exchange Rates*
(submitted for publication) and its online supplement. Versions 1.x and 2.x
accompany earlier drafts of the article and do not reproduce this paper.

### Reproducing the paper

- One script per section of the paper: `replicate_sec_2_3.py`, `replicate_sec_4.py`,
  `replicate_sec_5.py` and `replicate_sec_6.py` for Sections 2-6 of the article,
  `replicate_sup_S1.py` to `replicate_sup_S5.py` for Sections S1-S5 of the
  supplement, and `replicate_all.py` for every section with each step once. Each
  script lists the exhibits of its section and the steps of its two modes.
- The quick mode (the default; `--quick` names it) recomputes the exact results and
  the small simulations and compares them with `reference/`, byte for byte or within
  the tolerance each step states (1e-9 relative for most files), and shows the long simulations from `reference/`,
  drawing the figures and rendering the tables from it. `--full` prints a warning,
  the plan and the estimated time, and with `--yes` regenerates every simulation of
  the section from the recorded seeds into `output/` and compares it with
  `reference/`; the long regenerations resume where they stopped after an
  interruption.
- `mlb/` holds the whole code: the kernel and the shared functions, one module per
  computation, the three modules that build the data from the raw downloads, the
  steps (`mlb/steps.py`) and the runner (`mlb/runner.py`).
- `reference/` holds the results the paper prints, as computed for this version:
  `theory/`, `calibration/`, `serial_dependence/`, `application/` and `figures/`.
- The figures carry the paper's numbering: Figure 1 is the size of the nominal 5%
  test (`mlb/size_figure.py`) and Figure 2 the power of the over-detrending
  shortcuts (`mlb/overdetrend_figure.py`, drawn from
  `reference/calibration/overdetrend_power.json`); version 2 numbered them the
  other way around. Figure 3 is new: the nine real exchange rates with the break
  dates of design E and the regime means (`mlb/series_figure.py`, which also computes
  the facts of Section 6.1 and the half-power point of the constant alone at T = 52).

### New computations

- Sections 2-4 and S1-S4: Table 1 as the exact half-power points
  (`mlb/exact_surface_producer.py`); Table 2 from 20 blocks of 165,000 replications
  per cell (`mlb/critical_values_blocks.py`); the limit envelope
  (`mlb/limit_envelope.py`); Lemma 1 in exact rational arithmetic on 3,004 designs
  (`mlb/lemma1_bounds.py`); Proposition 1, the (m+1) regularity of the cell means and
  the strict decrease of the envelope (`mlb/propflat_exact.py`,
  `mlb/regularity_m_plus_1.py`, `mlb/envelope_monotonicity.py`); the comparison of a
  fixed c-bar = -7 with the half-power point (`mlb/rule_comparison.py`,
  `mlb/fixed_index.py`); the oracle quantile ladder and the MAIC lag-zero shares
  (`mlb/oracle_sigma2_ladder.py`, `mlb/maic_lag_zero.py`); the power comparison of
  Section 4.4 and the data of Figure 2 (`mlb/overdetrend_power_precise.py`,
  428,000,000 replications) and the trend-calibrated values of Carrion-i-Silvestre,
  Kim and Perron (2009) (`mlb/ckp_cbar_surface.py`); the summaries of the grid that
  the prose prints (`mlb/prose_numbers_grid.py`).
- Section 5 and S4: Tables S1 and S2 (`mlb/ar1_size_power.py`,
  `mlb/ar1_recalibration.py`).
- Section 6 and S5, the application, rebuilt: the panel of nine currencies against
  the US dollar, 1973-2024 (`mlb/build_ppp_panel.py`); the admission conditions
  C0-C6 over the BIS annual dollar series (`mlb/admissible_universe.py`,
  `mlb/c6_critical_values.py`, `mlb/gate_sizes.py`); the break dates of rule E from
  primary sources (`inputs/regime_events.csv`, `mlb/regime_events.py`); the crisis
  design S-JST (`mlb/build_jst_crises.py`, `mlb/sj_events.py`, `mlb/ppp_sj.py`); the
  statistics, the simulated nulls, the power and the count law
  (`mlb/ppp_application.py`); the half-lives (`mlb/ppp_half_lives.py`); the variance
  profile and Table S9 (`mlb/ppp_variance_scope.py`); the robust level-shift tests
  of Harvey, Leybourne and Taylor (2010) and Carrion-i-Silvestre and Gadea (2023)
  (`mlb/level_shifts.py`, a Python port of the authors' MATLAB functions, and
  `mlb/robust_level_shift.py`); Tables 3 and S3-S8 rendered from `reference/`
  (`mlb/ppp_tables.py`).
- Break dates. The date of the j-th break, floor(lambda_j T), is computed exactly
  (`mlb/break_dates.py`; the product is rounded to three decimals before the
  floor), where versions 2.x evaluated it in binary floating point: six of the 404
  calibration configurations of Table 1 (lambda = (0.15, 0.36, 0.57, 0.78) and
  (0.15, 0.36, 0.57, 0.85) at T = 100, 200 and 300) had the third break one period
  early. Table 1 is unchanged at the printed precision.

### Standalone use

- `python -m model_lb --csv FILE --date-col year --col q --breaks 1986,1993` applies
  the paper's Model LB test to a user's own series with known break dates: MZ_t with
  GLS detrending at c-bar = -7 and the MAIC lag, against the asymptotic critical
  value, a critical value simulated at the series' own configuration under its BIC
  sieve, and the same at the exact half-power point. The functions are in
  `model_lb/api.py`; `pip install -e .` (`pyproject.toml`) makes the package
  importable from any directory.

### Environment and files

- `requirements.txt` lists the exact versions that computed the results in
  `reference/` (numpy 2.3.5, scipy 1.16.3, numba 0.65.1, llvmlite 0.47.0,
  matplotlib 3.10.7, joblib 1.5.2, pandas 2.3.3; Python 3.12).
- Every text file has LF line endings.
- `inputs/DATA_TERMS.md` gives the sources and terms of the data, including the
  crisis years taken from the Jordà-Schularick-Taylor Macrohistory Database (the
  years only; the dataset is not redistributed), the OECD membership dates and the
  critical-value tables of the robust level-shift tests
  (`inputs/level_shift_cv/README.md`).

### Rows and columns that no exhibit prints

- Each result file ships whole, so some rows and columns are read by no table,
  figure or printed number: the band's impulse-response and unscaled arms; the
  i.i.d. arms of the null and power stages; the joint law of the nine-currency sample and the
  kappa = 0.5 rows; column III of `reference/application/crisis_design/sj_null.csv`;
  and the columns of the application's null and power results that no table reads.
  Their seeds stay in the registry (`mlb/app_seeds.py`), so that the seeds of every
  other item are the ones the results were computed with.

### Removed

The exhibits of the earlier drafts that this paper does not print, with the
inputs, results and code that served only them:

- the figure of the real exchange rate series of the earlier drafts (without the break
  dates and the regime means of the new Figure 3), Figure S1 (the limiting null
  density) and Figure S2 (the half-life intervals);
- the applied calibration surface of version 2 and the sensitivity arms of its
  supplement section (the common nuisance family, other seeds, the exact break
  fractions);
- the empirical modulus and displacement tables of the earlier supplement;
- the Monte Carlo calibration surface and its table (Table 1 is now computed
  exactly), and the version-2 results of the AR(1) tables, the PPP table and the
  half-lives, which the new computations replace;
- the hand-curated break dates of version 2 (replaced by `inputs/regime_events.csv`)
  and its AR-order diagnostic input (now a result of the application,
  `reference/application/main/ppp_ar_diagnostic.csv`);
- the command-line interface of version 2 and its section modules (replaced by the
  section scripts), the modules that nothing used, and the command-line
  experiments of version 2 that no section runs.

## Earlier versions

The entries below describe versions 2.0.1 and 2.0.0 (the 1.x versions are listed with their DOIs
in `CITATION.cff`): the commands, modules and files they mention belong to those versions and are
not part of the current one.

## [2.0.1] — 2026-08-24

- Regenerated the half-life results (the half-life table of that version) at the size their documentation
  states (`nsim = 1,000,000`, `B = 19,999`, seed `20260704`). The results of 2.0.0
  had been computed with about `nsim = 10,000`, so the regeneration mode of version 2
  did not reproduce the printed values of the half-life table and Figure S2 of that version; after the
  regeneration it reproduced the shipped results, and the package matched the paper
  of that version.
- Figure S2 regenerated from these results.
- No code change and no change of classification: the three confidence intervals
  that collapse (JPY, NOK, SEK), whether each interval contains one, and the
  dependence of JPY's result on the bootstrap scheme are the same at both sizes.
  Only the point estimates and the interval limits move to their values at the
  larger size (the median half-life of the model without breaks, 7.2 years; the
  upper limit of JPY's interval in the model with breaks, 34.3 years; the half-life
  of each currency in the model without breaks).
- Added a provenance record for each of the two half-life results.

## [2.0.0] — 2026-08-23

- Replaced the content of the public package with a rewritten, self-contained tree:
  one Numba kernel, a single entry point with a default mode that read the shipped
  results and a regeneration mode, and five section modules.
- Ships the full finite-sample critical-value table of the M class (`P_T`,
  `MZ_alpha`, `MZ_t`, `MSB` and `MPT` at the 1%, 2.5%, 5% and 10% levels, c-bar = -7,
  20 blocks of 165,000 = 3,300,000 replications per cell).
- numba-only by design (no NumPy fallback ships); every printed table and figure
  reproduces from files inside the package.
