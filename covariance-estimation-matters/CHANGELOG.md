# Changelog

Changes in each archive release, newest first, then changes made while the analyses
were developed.

## Archive releases

### v1.4.0 (2026-12-22)

The paper was retitled *Covariance Estimation Changes Who Appears Atypical in
Normative Modeling: A Demonstration with Obsessive–Compulsive Disorder* and submitted
to the *International Journal of Methods in Psychiatric Research*. Earlier releases
go with the previous version, *Covariance Estimation Matters for Multidimensional
Normative Modeling*, which numbered tables differently: v1.3.0's Table 4
(calibration) is now Table S6, and its Tables 5a and 5b (regression coefficients and
step statistics) are now Table S7 and Table 4.

- **New script `code/09_individual_stability.py`** (Supplement S11, Tables S8 and
  S9). In Study 2, default MCD and Ledoit-Wolf share 17 of the 27 patients in their
  top deciles. This post hoc script tests whether that result depends on MCD's random
  seed (refit at seeds 0–499), on the cutoff (top 5%, 10% and 20%), or on the SHAPS
  (refit without it). It first reproduces the seed-42 result from `03`. It writes five
  summary tables and a versions file; no output has one row per participant. The
  archived outputs come from the registry data.
- **`code/check_reproduction.py`** now runs 16 checks instead of 10. The new ones
  cover the 17 of 27, `09`'s recomputation of it, and four `09` results quoted in the
  paper: a median of 16 shared across seeds 0–499, 9 of 14 at the top 5%, 37 of 53 at
  the top 20%, and 14 of 27 without the SHAPS.
- **Files the paper does not use were removed**, and the scripts no longer write them:
  `Study1_calibration.csv` (a column subset of `Study1_summary.csv`), `latent_R.npy`
  (a copy of `latent_R.csv`), `TableS_feature_correlation_pairs_hc.csv` (a re-sorted
  copy of the control correlations), `TableS_feature_correlations_full.csv`,
  `TableS_mcd_location_shift.csv`, `TableS_mcd_warnings.csv`,
  `TableS_step3_influence.csv`, `BFAS_item_diagnostics.csv`,
  `TableS_feature_reliability_bfas_aspects.csv`, the unshown figures
  `FigS_study1_error_by_N` and `FigS_zscore_profile`, and
  `data/synthetic/synthetic_data_constants.json` (the generator's constants, which
  are in the script). The Step 3 influence checks in `03` were removed with their
  output, so `03` no longer writes the participant-level
  `TableS_step3_top_leverage.csv`. Apart from the `05` flag columns below, every
  remaining output is unchanged: on the synthetic data, the old and new `03`–`09`
  write identical files (`01`, `02` and `02b` need the registry data, so their
  removals were checked by reading the code).
- **Bug fix in `05_study1_simulation.py`; no reported value changed.** Because of
  floating-point rounding, the two flags for a constant feature inside MCD's support
  (`mcd_constant_feature_raw`, `mcd_constant_feature_reweighted`) missed some constant
  features. The test is now exact (`np.ptp(...) == 0`). In the archived
  `Study1_runs.csv` and `Study1_summary.csv`, these columns are reliable only in the
  .50-floor and no-floor conditions; elsewhere they undercount (for example, 0% at
  the .75 floor, where 86 of 120 MCD fits are singular). The paper does not use them.
  Outputs were not regenerated, because re-running Study 1 changes rank-deficient
  fits between machines (see v1.2.0).
- **`run_all.bat` and `run_all.sh`** run `09` after `08`, and warn in synthetic mode
  that the run overwrites `outputs/`. `run_all.sh` no longer stops at `03` under the
  older bash that ships with macOS.
- **Documentation.** README, MANIFEST and the script headers use the new title and
  numbering, and MANIFEST maps every `09` output and every reported number it can to
  its file. Corrections: the synthetic data use group-level age and sex summaries
  from the analytic file, not only published values; Table 2, the characterizing
  rows of Table 3 and four Table 3 Range cells come from descriptives code that is not
  archived; `02b` needs the registry data; not every script takes `--base`; `07` also
  uses seeds 0–499; and a synthetic run overwrites the archived outputs.
- **`docs/supplementary_materials.pdf`** is now the supplement submitted to IJMPR
  (Supplements S1–S11). S9 and S10 hold the calibration table and regression
  coefficients that moved out of the main text. S11 is new.
- Before release, all 16 checks matched, and `check_outputs.py` flagged none of the
  CSV files in `outputs/`.

### v1.3.0 (2026-10-18)

- New `code/05c_calibration_ranges.py` counts how many of the six observed
  calibration quantities fall inside each Study 1 condition's 2.5th–97.5th
  percentile range across seeds at N = 62 (now Supplements S1 and S9). The paper
  reported these counts before any archived script computed them, and `05c`
  reproduces them. No reported value changed.
- Supplement updated. Figure S2 is now the archived `FigS_support_fraction_sweep`,
  because the earlier render did not match the data. S5 adds the 500-seed refit of
  the default MCD fit. S6's jitter range is corrected to 3.46–3.48.
- README and MANIFEST: Table 2 and the characterizing-measure rows of Table 3 are
  marked as not reproducible from the archive. Every figure now names its file. The
  Step 3 row no longer gives the unreleased leverage table as a source. `run_all`
  runs `05c`.

### v1.2.0 (2026-10-16)

- `outputs/` now holds the files from the run reported in the paper. Earlier
  releases had a later check run of the same code, seeds and package versions. The
  two runs agree to floating-point precision, except for MCD fits that are
  rank-deficient or nearly so, Spearman values in `SimS_jitter_runs.csv` (summary
  unchanged), one distinct-value count in `TableS_feature_descriptives_by_group.csv`,
  and the figure files. README now states this exception.
- New `code/05b_figure1.py` redraws Figure 1 from `Study1_runs.csv`, showing
  across-seed medians with interquartile bands. It writes every plotted value to
  `Fig_study1_data.csv`. No reported value changed.
- `07` records only the data file's name, not its local path.
- MANIFEST source notes corrected; supplement updated.

### v1.1.0 (2026-10-14)

- Added the supplement (then Supplements S1–S8) as `docs/supplementary_materials.pdf`.
- `docs/study1_amendment_2026-09-17.md` is now described as an analysis log, not a
  preregistration amendment, because the Study 1 design document was never
  time-stamped or publicly registered. No code, output or reported value changed.
- README gives the concept DOI, which resolves to the latest version.

### v1.0.0 (2026-09-21)

- Initial archive.

## Changes during development

The archived code and outputs include all of these changes.

### Post hoc additions to Study 1 (`05_study1_simulation.py`)

Added after Study 2 had been run; the paper reports them as exploratory. Each was
appended without changing existing conditions, seeds or random-number streams.

- Calibration of the reference group's own distances: the median distance as a
  ratio of the chi-square median, and the percentage beyond the .95 and .975
  quantiles. Logged, with the prediction made before the full run, in
  `docs/study1_amendment_2026-09-17.md`.
- Condition `floor_matched`: each symptom variable is censored at the floor
  prevalence observed for its measure in the Study 2 controls, not at one shared
  proportion.
- Condition `floor_matched_corr`: as `floor_matched`, plus a latent correlation
  matrix derived from the controls. `04_invert_r.py` inverts the observed
  correlations through the censoring and projects the result to the nearest
  positive-definite matrix.
- Calibration is also measured against the benchmark covariance (distances centred on
  the sample mean, as for the estimators), because chi-square holds only under
  multivariate normality with known parameters. The paper reports it as the Benchmark
  columns of Tables S1 and S6. Exceedance is also reported for the uncontaminated part
  of the reference group.

### Corrections that changed reported values

- `01`: Q-LES-Q-SF is scored over items 1–14 (range 14–70), the standard total, not
  items 1–16.
- `02b`: OCTCDQ items are scored 1–5, as elsewhere in the pipeline. A shift to 0–4 had
  put the two subscale medians ten points below Table 3. Alpha was unaffected.
- `03`: the degrees of freedom for chi-square calibration of control
  distances are each fit's numerical rank, not the feature count.
- `07`: distances used the plain sample precision instead of the estimator being
  tested (scikit-learn caches the precision at fit time), and were centred at zero
  instead of at each estimator's own location. Both are fixed.
- `07`: in the synthetic setting (Table S3), the benchmark is drawn from the real
  control sample, independently of the reference sample. Before, it was bootstrapped
  from the reference sample itself, so the untrimmed and Ledoit-Wolf fits matched it
  almost by construction.

### Other changes

- `01`: sex codes 1 and 2 were swapped (the REDCap codebook has 1 = Female). The
  analytic file behind the paper was coded correctly, so only regenerated files were
  affected. `03` now stops if the sex counts disagree with Table 2.
