"""mlb: the Model LB replication package, every module (paper symbols in each module's
docstring). Run a module as `python mlb/<module>.py ...` from the package root.
In parentheses: the sections of the article that print a module's numbers, and those of
the supplement, marked S (4.1; S3.1 is Section 4.1 of the article and Section S3.1 of
the supplement).

numba-only: the kernel is `kernel_numba`, compiled by numba (`requirements.txt`
lists its version); without numba the import fails.

The kernel and the shared functions:

    kernel_numba            the numba kernel: design, detrending, M statistics, DGP
    break_dates             the break dates tau_j = floor(lambda_j T), computed exactly
    envelope_exact          the exact power envelope and tangency point (finite T)
    envelope_limit          the limiting power envelope
    mzt_exact_linear        the exact-linear MZ_t core (pure numpy)
    level_shifts            the robust level-shift tests (translated from the MATLAB
                            functions of Carrion-i-Silvestre and Gadea, 2023)
    lb_tests                the five M statistics of a series and their asymptotic
                            critical values (a user function)
    paths                   the package root, its folders and the paths of shared files
    _resume                 the checkpoints of the resumable runs
    _figstyle               the palette and typography of the figures

The computations, theory and calibration (Sections 2-4; S1-S3):

    limit_envelope          the limiting power envelope (characteristic function; S1)
    lemma1_bounds           Lemma 1 in exact rational arithmetic on 3,004 designs (3.1; S2.2)
    lemma1_designs          ||G_T - I|| on the calibration surface (3.2)
    lemma2_identity         Lemma 2: the weight omega_T, exactly (Sections 1, 3; S2.3)
    remainder_matrix        the remainder R_T of the quadratic form of L_T (3.2)
    kolmogorov_distance     the Kolmogorov distance to the limit law and Table S1 (4.1; S3.2)
    limit_cv_size           the size of the limiting critical value and the exact
                            power (Panel B of Table 1; S3.2)
    envelope_figure         Figure 1: the exact envelope at T = 50 against its limit (4.1)
    exact_surface_producer  Table 1: the exact tangency points (Panel A) and the table
    propflat_exact          the power that two breaks cost at -7, T = 50 to 400 (4.1; S3.1)
    regularity_m_plus_1     the (m+1) regularity of the tangency points (4.1; S3.1)
    surface_summaries       the summaries and trimming lattices of the exact surface
                            (4.1; S3.1)
    envelope_monotonicity   the strict decrease of the finite-sample envelope (2)
    pt_exact                the exact critical values, sizes and powers of P_T
                            (Panel C of Table 2, 4.2; S2.4, S3.3)
    critical_values_blocks  the block critical values with s2_Delta (no printed table;
                            the standard error between blocks of S3; an input of
                            ar1_size_power)
    asy_size_maic           Panels A and B of Table 2: sizes and critical values with
                            s2_AR (4.2; S3.5)
    oracle_sigma2_ladder    the null quantile of MZ_t with the true long-run variance
                            (the footnote of 4.2 on the value -1.98; S3.5)
    oracle_size             the size of -1.98 with the true long-run variance (4.2)
    size_figure             the true size of MZ_t at cbar = -7 against T, at N = 200,000 (the
                            cells whose draws the oracle comparison reuses; not printed)
    maic_lag_zero           the MAIC lag-zero shares under the calibration design (S3.5)
    prose_numbers_grid      the grid summaries the prose prints (4.1, 4.3, 5; S3)
    pt_rule                 the noncentrality parameter for P_T, exactly (4.3; S3.4)
    rule_comparison         the noncentrality parameter for MZ_t: the surface against -7
                            (4.3; S3.4)
    five_stats_mc           the five statistics in finite samples (4.3; S3.4)
    five_stats_k2           the five statistics at c = -5, -15, -20 and Table S2 (4.3; S3.4)
    ckp_cbar_surface        the CKP (2009) response surface for cbar (the -21.7; 4.3, S3.4)
    overdetrend_power_precise  the power of the over-detrending shortcuts (4.3; S3.4)
    theory_readings         values read from shipped result files: T times the power gap
                            (4.1; S3.1), the constant-mean half-lives (6.5; S4.6) and the
                            range of the Berger-Boos p-values (S4.2)

The computations, serial dependence (Section 5; S3.5, S3.6):

    ar1_size_power          MZ_t with s2_Delta under AR(1) errors (5; S3.5)
    ar1_recalibration       the tangency point under AR(1) errors, exact (5)
    ar1_rho08               the autoregressive root of 0.8 (Table 3; 5, S3.6)
    sieve_size_mc           the sieve procedure as a Monte Carlo design, and the user
                            function sieve_test
    sieve_size_mc_pt        Table 3: the nested Monte Carlo of the sieve procedure (5; S3.6)

The computations, the PPP application (Section 6; S4):

    regime_events           the regime events: dates -> tau -> break positions
    sj_events               the dates of the crisis design S-JST (inputs/sj_dates.csv)
    app_seeds               the seeds of the application's Monte Carlo (one disjoint
                            interval per item)
    ppp_application         the unit-root tests, band power, count law, sensitivity sets
                            (Table 4; 6; S4)
    ppp_ar_null             the AR(p) null (numba kernel)
    ppp_sieve               the level-shift residual, the sieve and the AR in levels
    ppp_pt                  P_T beside MZ_t (Table 4; 6.2-6.4; S4.8)
    ppp_pt_sj               P_T in the crisis design S-JST (6.4; S4.4)
    ppp_sj                  the crisis design S-JST: design E plus the banking crises
                            (6.4; Table S3, S4.4)
    ppp_designs_op          two further designs: the constant only, and the Australian
                            regime as impulses (6.4; S4.4)
    bb_sets                 the Berger-Boos p-values under the sensitivity designs S1
                            and S2 (S4.4)
    ppp_half_lives          Table S4: the grid-bootstrap half-lives (6.5; S4.6)
    ls_median_bias          the median bias of least squares by number of dummies
                            (6.5; S4.6)
    ppp_variance_scope      the unit-root tests under the variance profile (6.3; S4.7)
    count_law_rhat          the count law with the sampling error of R_hat (S4.2)
    pesaran_cd              Pesaran's cross-sectional dependence statistic (S4.2)
    robust_level_shift      the robust level-shift tests on the nine series (6.4; S4.5)
    robust_ls_power         the power of the robust level-shift tests at T = 52 (6.4; S4.5)
    c6_critical_values      the simulated critical values of the admission test C6 (S4.1)
    gate_sizes              the size and power of the admission tests C5 and C6 of S4.1
    admission_size          the size of the tests conditional on admission (6.1, 6.3; S4.1)
    series_figure           Figure 2: the nine real exchange rates (6.1)
    ppp_tables              Table 4 (MZ_t beside P_T) and Tables S3 and S4, rendered from
                            reference/application/

The data building (raw downloads; run by neither the quick nor the full mode; the
files they write ship in inputs/):

    build_ppp_panel         the real exchange rate panel (inputs/ppp_panel.csv)
    build_jst_crises        the banking crisis years (inputs/jst_crises.csv)
    admissible_universe     the admissible universe, C1-C6 (inputs/ppp_sweep/)

The runner and the steps:

    runner                  runs the steps and compares what they write with reference/
    steps                   the steps: each module's arguments and what is compared
"""

__version__ = "4.0.0"  # the same number is in README.md, CHANGELOG.md, CITATION.cff, .zenodo.json
                       # and pyproject.toml

