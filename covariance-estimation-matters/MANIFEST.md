# Manifest

Where each table, figure and reported number in the paper comes from: the script that
computes it and the file that holds it. Paths are relative to `outputs/`. "Manual"
means the value was copied into the paper by hand, so re-check it after any re-run.
`code/check_reproduction.py` makes 16 of these checks automatically.

Some file names follow an earlier table numbering (for example,
`Table3_simulation_summary.csv` is Table S4 and `Table4a_coefficients.csv` is
Table S7). Match files to the paper by this manifest, not by file name.

## Manuscript

| Exhibit | Script | Output file | Notes |
|---|---|---|---|
| Table 1. Simulation conditions | `05_study1_simulation.py` | — | no output file; the conditions are defined in `CONDITIONS` in the script |
| Table 2. Sample statistics | — | — | no script or output: computed from the registry data by separate descriptives code that is not archived. `03` checks the analysis file's sex counts against Table 2 |
| Table 3. Study measure descriptives | `02_descriptives_octcdq_bfas.py`, `02b_feature_reliability.py`, `03_phase2_analyses.py` | `Table3_additional_rows.csv`, `TableS_feature_reliability.csv`, `TableS_feature_descriptives_by_group.csv` | manual. OCTCDQ and BFAS rows: `Table3_additional_rows.csv`. gBDI, SHAPS, PSC and DOCS rows (n, Mdn (IQR), α, % missing): `TableS_feature_reliability.csv`; their Range cells are not in `outputs/`. % HC at minimum: `pct_at_scale_min`, HC rows of the by-group file. The characterizing-measure rows are not in `outputs/` (computed from the registry data). The reliability file's Note column uses an older numbering: its "Table 1" is the current Table 3 |
| Table 4. Hierarchical regression step statistics | `03_phase2_analyses.py` | `Table4b_step_statistics.csv` | |
| Figure 1. Covariance estimation and deviation scoring under simulated conditions | `05b_figure1.py`, from the outputs of `05_study1_simulation.py` | `Fig_study1.pdf` / `.png`; plotted values in `Fig_study1_data.csv` | drawn from `Study1_runs.csv` and `Study1_summary.csv`: across-seed medians with interquartile bands (30 seeds) |
| Figure 2. What MCD discarded | `08_fig_mcd_discarded.py` | `Fig_mcd_discarded.pdf` / `.png` | drawn from `TableS_mcd_support_composition.csv`, written by `03` |

## Supplement

The supplement itself is `docs/supplementary_materials.pdf`.

| Exhibit | Script | Output file | Notes |
|---|---|---|---|
| S1. Matched-floor conditions | `05_study1_simulation.py`, `04_invert_r.py`, `05c_calibration_ranges.py` | `Study1_summary.csv`, `latent_R.csv`, `TableS_calibration_ranges.csv` | conditions `floor_matched` and `floor_matched_corr`; the across-seed range counts come from `TableS_calibration_ranges.csv` |
| S2 / Figure S1. Ordering of the deviant group | `05_study1_simulation.py` | `Study1_summary.csv`, `FigS_study1_ranking.pdf` / `.png` | |
| S3 / Table S1. Calibration by condition | `05_study1_simulation.py` | `Study1_summary.csv`, `Study1_runs.csv` | manual; *n* = 5,000. Ratio = `*_ref_med_ratio_median`; percentage = `*_ref_pct_above_q95_mean`, with `*_ref_pct_above_q95_clean_mean` in parentheses for the contamination rows; Benchmark = `oracle_*`. Cells are rounded from the exact across-seed values, which `Study1_runs.csv` gives per seed. Footnotes: the .50-floor mean of 9 × 10⁶ is `mcd_ref_med_ratio_mean`; the .75-floor SD of 2.5 × 10¹⁰ and 86.7% rank-deficient are `mcd_ref_med_ratio_sd` and `mcd_pct_singular`. Do not use the `mcd_constant_feature_*` columns: they undercount except in the .50-floor and no-floor conditions (`CHANGELOG.md`, v1.4.0) |
| S4. Instrument psychometrics | — | — | published sources only |
| S5 / Tables S2–S3 / Figure S2. Support-fraction sweep | `07_support_fraction_sweep.py` | `TableS_support_fraction_sweep_summary.csv`, `TableS_support_fraction_sweep_byseed.csv`, `FigS_support_fraction_sweep.pdf` / `.png` | the per-seed file has both settings (`setting`: real controls, Table S2; synthetic *N* = 2,000, Table S3). In each, 10 fractions × 30 seeds = 300 MCD fits, plus 30 each for default MCD, MCD at 1.0, Ledoit-Wolf and the sample covariance |
| S5. Seed sensitivity of the reported MCD fit | `07_support_fraction_sweep.py` | `TableS_support_fraction_seed_lookup.csv` | default MCD refitted at seeds 0–499 |
| S6 / Table S4 / Figure S3. Reference sample size | `06_bootstrap_sample_size.py` | `Table3_simulation_summary.csv`, `Sim2_runs.csv`, `Fig_sim2_estimator_behavior.pdf` / `.png` | jitter check in `TableS_jitter_sensitivity.csv` (per-seed runs in `SimS_jitter_runs.csv`); seed-count check in `FigS_seed_convergence.pdf` / `.png` (cited by file name, not shown) |
| S7 / Figure S4. Deviation score distributions | `03_phase2_analyses.py` | `Fig_deviation_distributions.pdf` / `.png` | |
| S8 / Table S5. Directional profiling | `03_phase2_analyses.py`, `09_individual_stability.py` | `Table5_deviation_profile.csv`, `TableS_topdecile_cutoffs.csv` | mean z-scores from `Table5_deviation_profile.csv`. The cutoff *D*² = 185.65 and *n* = 27 are in the `top_pct` = 10 row of `TableS_topdecile_cutoffs.csv` (`lw_cutoff_d2`, `n_top_lw`) |
| S9 / Table S6. Calibration against the Study 1 conditions | `05_study1_simulation.py`, `03_phase2_analyses.py`, `05c_calibration_ranges.py` | `Study1_summary.csv`, `Study1_runs.csv`, `TableS_chi2_calibration.csv`, `TableS_calibration_ranges.csv` | manual; *N* = 62. Condition columns as for Table S1, rounded from the exact across-seed values in `Study1_runs.csv`. Observed column: `TableS_chi2_calibration.csv` (HC-mean rows). Counts of observed values inside each condition's 2.5th–97.5th percentile range: `TableS_calibration_ranges.csv` |
| S10 / Table S7. Regression coefficients | `03_phase2_analyses.py` | `Table4a_coefficients.csv` | Step 3 model |
| S11 / Table S8. Top-decile agreement across MCD seeds and without the SHAPS | `09_individual_stability.py` | `TableS_topdecile_seed_summary.csv`, `TableS_topdecile_seed_stability.csv`, `TableS_noSHAPS_sensitivity.csv` | manual. Seed-42 row: the per-seed file's `seed` = 42 row. Other 11-feature rows: the summary file (`all`, `full rank`, `rank deficient`). Comparison with seed 42: median, quartiles (linear interpolation) and range of `shared_with_seed42` and `jaccard_with_seed42` in the per-seed file. 10-feature rows: the SHAPS file. One cell is rounded from full precision: the all-fits Spearman lower quartile is .794962 (.795 in the file), reported as .79 |
| S11 / Table S9. Agreement at three cutoffs; position of discordant patients | `09_individual_stability.py` | `TableS_topdecile_cutoffs.csv`, `TableS_discordant_percentiles.csv` | manual; default-MCD rows of the discordant file. Two medians are rounded from exact values: 76.05 in the file is 200/263 = 76.046 (reported 76.0), and 68.25 is 179.5/263 = 68.251 (reported 68.3). The sample covariance's discordant counts in the S11 text are the rows with blank quantiles (fewer than five patients) |
| S11. Narrative counts (distinct fits and top deciles, seeds by shared count, seeds reproducing the seed-42 top decile) | `09_individual_stability.py` | `TableS_topdecile_seed_summary.csv`, `TableS_topdecile_seed_stability.csv` | counts of seeds by `shared_with_lw`, and by `shared_with_seed42` = 27, are tallied from the per-seed file |

## Reading the Study 1 files

`Study1_summary.csv` has one row per `condition` and reference size `n`;
`Study1_runs.csv` has one row per seed as well. Conditions (Table 1 labels):
`gaussian`, `skew`, `floor10`, `floor25`, `floor50`, `floor75` (Floor .10–.75),
`gaussian_contam05` and `gaussian_contam10` (Gaussian, 5% and 10% contaminated),
`floor50_contam05` (Floor .50, 5% contaminated), `floor_matched` (Matched floors) and `floor_matched_corr`
(Matched floors and correlations). Column prefixes `sample_`, `ledoit_wolf_` and
`mcd_` name the estimator; `oracle_` is the paper's benchmark, the same distances
formed with the benchmark covariance (centred on the sample mean, as the estimators
are). Paper term and column stem: total
error `relfrob`; bias `meanmatrix_relbias`; precision-matrix error `prec_relfrob`;
distance error `d2_relerr_med`; rank agreement `spearman`; top-decile overlap
`top_jaccard`; median ratio `ref_med_ratio`; % beyond the .95 quantile
`ref_pct_above_q95` (`_clean`: uncontaminated part only); singular fits
`pct_singular`. In the summary file most stems come as `_mean`, `_sd` and `_median`
across seeds.

## Reported in text but not in a table

| Claim | Script | Output file |
|---|---|---|
| Study 1 numbers in the Abstract and Results (bias, total and precision-matrix error, distance error, rank agreement, top-decile overlap) | `05_study1_simulation.py` | `Study1_summary.csv` (column stems under Reading the Study 1 files); seed counts such as "higher in 26 of 30 seeds" (floor .50 with 5% contamination, *N* = 5,000) compare `mcd_top_jaccard` with `ledoit_wolf_top_jaccard` row by row in `Study1_runs.csv` |
| Power for the incremental test (Participants) | — | not computed by an archived script |
| What MCD retained and excluded (Study 2 Results, Figure 2) | `03_phase2_analyses.py` | `TableS_mcd_support_composition.csv`: group sizes, means (`mean_*`), % at the minimum (`pct_min_*`) and means in control-SD units (`z_*`). The mean separation of 0.82 is the average absolute difference in `z_*` between `excluded` and `reweighted_support`. The OCD values 5.85 and 4.76 are (OCD mean − control mean) / control SD, from `TableS_feature_descriptives_by_group.csv` |
| Partial correlation, 90% CI, TOST, and the ±.10 CI half-width at r = 0 | `03_phase2_analyses.py` | `TableS_partial_r_interval_tost.csv` |
| Construct overlap *R*², VIFs, zero-order r with quality of life | `03_phase2_analyses.py` | `TableS_construct_overlap.csv` |
| Estimator sensitivity of the incremental test, including the partial correlations (−.08 to .08); rank agreement and top-decile overlap with Ledoit-Wolf (17 of 27 shared with default MCD, Jaccard .46; 24 of 27 with the sample covariance, Jaccard .80; Spearman .84 default MCD, .96 sample) | `03_phase2_analyses.py` | `TableS_estimator_sensitivity.csv` (`partial_r`, `spearman_vs_LW_allOCD`, `top_decile_jaccard_vs_LW`); also `TableS_topdecile_cutoffs.csv` (`shared` = 17 and 24; written by `09`) |
| Condition numbers, retained support, Ledoit-Wolf shrinkage (.291), median distances and OCD:HC ratios; MCD's own-location median (1,752.30) is the `MCD location` row | `03_phase2_analyses.py` | `TableS_estimator_comparison_realdata.csv` |
| Chi-square calibration of control distances | `03_phase2_analyses.py` | `TableS_chi2_calibration.csv` |
| Post hoc checks on the top decile (Results): 16 of the 20 default-MCD discordant patients, and 1 of the 6 sample-covariance ones, more than 5 percentile points below the other estimator's cutoff (`n_discordant` minus `n_within_5_points_of_cutoff`, top 10% rows); median 16 shared (range 13–19) across 500 MCD seeds; 9 of 14 and 37 of 53 at the top 5% and 20%; without the SHAPS, median 15 shared across seeds and every fit full rank | `09_individual_stability.py` | `TableS_discordant_percentiles.csv`, `TableS_topdecile_seed_summary.csv`, `TableS_topdecile_seed_stability.csv`, `TableS_topdecile_cutoffs.csv`, `TableS_noSHAPS_sensitivity.csv` (`seeds_shared_median`, `seeds_pct_full_rank`) |
| Without the SHAPS, MCD's agreement with Ledoit-Wolf fell rather than rose (Discussion); the four features with control floors above .25 | `09_individual_stability.py`, `03_phase2_analyses.py` | `TableS_noSHAPS_sensitivity.csv` (17 shared with 11 features, 14 with 10); floors in `TableS_feature_descriptives_by_group.csv` (`pct_at_scale_min`, HC rows) |
| scikit-learn 1.4.2 vs 1.8.0 MCD fit (Supplement S5) | — | not an archived output; see README, Setup |
| Package versions | `03`, `05`, `06`, `07`, `09` | `versions_*.json`, `support_fraction_sweep_provenance.json` |

## Supporting files in `outputs/`

| File | Script | What it is |
|---|---|---|
| `TableS_feature_correlations_hc.csv` | `03_phase2_analyses.py` | observed feature correlations in the controls; the input `04` inverts to `latent_R.csv` |

## Post hoc analyses

No analysis was preregistered. Study 1's design was drafted before the simulation was
run, but that document was not time-stamped or registered and is not archived. These
were added after the main results were known: the Study 1 reference-group calibration
outcomes (`ref_med_ratio`, `ref_pct_above_q95`, `ref_pct_above_q975`;
`docs/study1_amendment_2026-09-17.md` records the prediction made before the full
run), the two matched-floor conditions, calibration against the benchmark, and the
`09` checks in Supplement S11. Adding them left the earlier Study 1 outcomes and
random-number streams unchanged. (Re-runs can still differ for rank-deficient MCD
fits; see `README.md`.) `09` first recomputes the 17-of-27 result at seed 42 and
records whether it matches in `versions_individual_stability.json`.

## Synthetic data

How `data/synthetic/synthetic_clinical_data.csv` is built: see `data/README.txt` and the
header of `make_synthetic_data.py`.

## Not for release

These files contain participant-level data and are excluded by `.gitignore`.
`code/check_outputs.py` flags CSVs in `outputs/` that look participant-level, judged
by their columns and row counts.

| File | Written by | Why excluded |
|---|---|---|
| `outputs/final_analyzed_dataset.csv` | `03` | one row per participant |
| `data/final_df.csv`, `data/imputed_clinical_data.csv` | registry export; `01` | registry data |
