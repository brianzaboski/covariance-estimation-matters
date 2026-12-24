# Covariance Estimation Changes Who Appears Atypical in Normative Modeling

Code, summary outputs and supplementary materials for Zaboski and Pittenger,
*Covariance Estimation Changes Who Appears Atypical in Normative Modeling: A
Demonstration with Obsessive–Compulsive Disorder*.

Multidimensional normative models score each person by their Mahalanobis distance
from a reference group of healthy controls (HC). That distance depends on how the
reference covariance is estimated. The paper compares three estimators: the sample
covariance, Ledoit-Wolf shrinkage, and the minimum covariance determinant (MCD), a
robust estimator that fits only a subset of the controls. Study 1 is a simulation.
Study 2 scores 263 adults with obsessive–compulsive disorder (OCD) against 62
controls.

- DOI (all versions; resolves to the latest): https://doi.org/10.5281/zenodo.22878835
- Which script and output file produced each table, figure and reported number: `MANIFEST.md`
- Supplement (Supplements S1–S11): `docs/supplementary_materials.pdf`
- What changed between versions: `CHANGELOG.md`
- Licence: the code (`code/`, `data/synthetic/`, `run_all.bat`, `run_all.sh`) is MIT
  (`LICENSE`); the text and summary outputs are CC BY 4.0 (`LICENSE-DOCS`). The
  registry data are covered by neither.

Versions before 1.4.0 used the paper's earlier title, *Covariance Estimation Matters
for Multidimensional Normative Modeling*.

## What is included

The clinical registry data are not included. Participant consent and institutional
review board (IRB) approval do not permit release of individual records. The data are
available from the corresponding author on reasonable request, under a data use
agreement.

Included: the analysis code, a synthetic dataset, and the summary outputs (from the
runs reported in the paper) behind the reported analyses, tables and figures. The
exceptions are Table 2; in Table 3, the characterizing-measure rows and the Range
cells of the gBDI, SHAPS, PSC and DOCS rows; and the power figure in Participants.
None of these is computed by the archived code. Measure abbreviations are as in the
paper's Table 3.

**Study 1 (simulation)** reads no data. `05_study1_simulation.py` reproduces the
reported values except where an MCD fit is singular or nearly so: mainly the
.75-floor and matched-floor conditions, and a few .50-floor cells at n = 5,000.
There, floating-point differences between machines
can move an eigenvalue across the pseudoinverse cutoff, so values such as the
.75-floor singular-fit rate can differ between runs even with the same code, seeds
and package versions. The notes to Tables S1 and S6 flag these values.

**Study 2 (clinical sample)** needs the registry data.

**Synthetic data.** `data/synthetic/synthetic_clinical_data.csv` contains no real
record. `make_synthetic_data.py` builds it from group-level summaries: means,
standard deviations, the share of each group at each scale's lowest score (the
"floor"), the latent correlation matrix and the fitted regression, all reported in
the paper or archived here, plus group-level age and sex summaries from the analytic
file. As in the real controls, many synthetic controls sit at the floor, so MCD again
fits a subset of floored controls while Ledoit-Wolf uses all of them. Scripts `03`,
`06`, `07` and `09` run on it (`--data data/synthetic/synthetic_clinical_data.csv`),
which tests the code; the numbers will not match the paper. Scripts `01`, `02` and
`02b` need the item-level registry export.

## Setup

Python 3.11 (the reported run used 3.11.8) with the packages in
`env/requirements.txt`. With conda:

```
conda create -n covest python=3.11.8 -y
conda activate covest
pip install -r env/requirements.txt
```

Without conda, create the environment from a Python 3.11 interpreter
(`python3.11 -m venv .venv` on macOS/Linux, `py -3.11 -m venv .venv` on Windows),
activate it (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows),
then run the same `pip install`. The pinned numpy 1.26.4 does not support Python 3.13
or later. Use a dedicated environment, not conda's `base`.

**scikit-learn must be 1.8.0.** Its `MinCovDet` changed between releases: at a fixed
seed on these data, version 1.4.2 gives the Study 2 MCD fit a condition number of
155.71 and keeps 40 controls, while 1.8.0 gives the reported 172.23 and 38. Nothing
outside MCD is affected.

## Running

**Work on a copy of the repository.** Every run overwrites the archived files in
`outputs/`. In the copy, empty `outputs/` first, so that a stale file cannot hide a
failed step.

```
run_all.bat                 Windows, full run (registry files in data/)
./run_all.sh                macOS and Linux
run_all.bat synthetic       synthetic data (./run_all.sh synthetic on macOS/Linux);
                            skips 01, 02 and 02b
```

The runner activates `.venv` if present, prints which Python it uses, warns if
scikit-learn is not 1.8.0, stops at the first error, and ends with the two checks
described below.

To run one script, start from the repository root and put `python` in front, for
example `python code/05_study1_simulation.py`. (On Windows, `code` on its own may
open VS Code.) Run the scripts in table order: `04` reads a file from `03`, `05b`
reads `05`, `05c` reads `03` and `05`, and `08` reads `03`.

| Script | Reads | Writes |
|---|-------|--------|
| `01_clean_and_score.py` | `data/final_df.csv` | `data/imputed_clinical_data.csv` |
| `02_descriptives_octcdq_bfas.py` | `data/final_df.csv` | Table 3 rows for the OCTCDQ and BFAS |
| `02b_feature_reliability.py` | `data/final_df.csv` | Table 3 reliability (α) and descriptives for the eleven model features |
| `03_phase2_analyses.py` | `data/imputed_clinical_data.csv` | Study 2 tables, Figure S4 and the input to Figure 2 |
| `04_invert_r.py` | `outputs/TableS_feature_correlations_hc.csv` | `outputs/latent_R.csv` |
| `05_study1_simulation.py` | nothing | Study 1 tables and figures |
| `05b_figure1.py` | `outputs/Study1_runs.csv`, `outputs/Study1_summary.csv` | Figure 1, with across-seed interquartile bands (replaces 05's version) |
| `05c_calibration_ranges.py` | `outputs/Study1_runs.csv`, `outputs/TableS_chi2_calibration.csv` | which observed calibration values fall inside each condition's across-seed range (Supplements S1 and S9) |
| `06_bootstrap_sample_size.py` | `data/imputed_clinical_data.csv` | Supplement S6 |
| `07_support_fraction_sweep.py` | `data/imputed_clinical_data.csv` | Supplement S5 |
| `08_fig_mcd_discarded.py` | `outputs/TableS_mcd_support_composition.csv` | Figure 2 |
| `09_individual_stability.py` | `data/imputed_clinical_data.csv` | Supplement S11: overlap of the MCD and Ledoit-Wolf top 10% across MCD seeds, at other cutoffs, and without the SHAPS |

Options: most scripts take `--base PATH` (default: the repository root); `07` takes
`--out DIR` instead, and `01` and `04` take no options. `03`, `06`, `07` and `09`
take `--data FILE`. For a quick check of the code (not the results), `05` and `06`
take `--quick`, and `07` and `09` take `--n-seeds N` (for `09`, N must exceed 42).
The slowest step is `05`, at about eight minutes.

**Hand-copied matrix.** No script reads `outputs/latent_R.csv`. The same matrix is
typed into `05` as `R_MATCHED` (for the `floor_matched_corr` condition) and into
`make_synthetic_data.py` as `LATENT_R`, and all three agree to four decimals in this
archive. If you re-run `04` on other data, including the synthetic file,
`latent_R.csv` changes but neither script does.

**Seeds.** Study 1 (`05`) uses seeds 1000–1029; the sample-size analysis (`06`) and
the support-fraction sweep (`07`) use 42–71. The Study 2 MCD fit (`03`) uses seed 42,
and `07` and `09` refit it at seeds 0–499. All seeds are set in the scripts.

## Checking a run

After a full run on the registry data, `python code/check_reproduction.py` makes 16
checks against what is now in `outputs/`: the Study 1 calibration and singular-fit
rates (the .75-floor rates as ranges); the Study 2 MCD fit; the partial correlation
and its interval; the sweep's singular-fit count; the 17 of 27 top-decile patients
that MCD and Ledoit-Wolf share, plus `09`'s recomputation of it; and four
Supplement S11 results. A script can finish without error and still give wrong
numbers, so passing these checks, not just a clean run, is what counts as
reproduction. If the MCD values differ, check the scikit-learn version first.

After a synthetic run, only the Study 1 checks can match, because `05` reads no data;
the rest compare against results from the registry data and will fail.

## Participant-level file

Re-running `03` writes `outputs/final_analyzed_dataset.csv`, which has one row per
participant. It is not part of this archive and must not be shared. `.gitignore`
excludes it, but a zip of the folder will include it, so delete it first.
`python code/check_outputs.py` then flags any CSV in `outputs/` that looks
participant-level (an identifier or demographic column, or a row count equal to a
sample size). It checks shape, not content.
