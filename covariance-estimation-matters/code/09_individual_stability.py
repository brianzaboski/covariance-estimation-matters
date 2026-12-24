# -*- coding: utf-8 -*-
"""Stability of individual identification in Study 2 (Supplement S11, Tables S8 and S9).

Study 2 reports that the default minimum covariance determinant (MCD) fit and
Ledoit-Wolf share 17 of the 27 patients in their top deviation deciles, while
every estimator gives the same group-level answer. This script asks three
questions about that 17-of-27 result that the other scripts do not answer.

Seeds.    Does it depend on MCD's random seed? The default MCD fit is refitted
          over seeds 0-499, the range 07 searches, and each fit's top decile is
          compared with Ledoit-Wolf's and with the seed-42 fit's. Full-rank and
          rank-deficient fits are summarized separately.
Cutoffs.  Does it depend on the 90th-percentile cutoff? Overlap is recomputed for
          the top 5%, 10% and 20%, next to the overlap expected by chance, and
          the patients in one estimator's top set but not the other's are
          located by their within-OCD percentile under the other estimator, which
          separates near misses at the cutoff from large displacements.
SHAPS.    Does it depend on the one near-constant feature? Almost every control
          scores 0 on the SHAPS, and MCD's raw support is entirely at that
          floor. The comparison is repeated on the other ten features, with the
          scaler refitted, and Ledoit-Wolf on ten features is compared with
          Ledoit-Wolf on eleven to separate the effect of dropping the SHAPS from
          the effect of the estimator.

Everything is computed as in 03_phase2_analyses.py: features standardized on the
controls, squared distances about the control mean with the same
pseudo-inverse, and a top set defined as the OCD patients at or above the
OCD-group quantile. Seed 42 therefore reproduces 03's default fit. The script
prints whether it reproduces the reported 17 of 27.

Every output is an aggregate: one row per seed, cutoff or specification, never
one per participant. Seed rows carry a fit_id and a top_set_id, which label
distinct fits and distinct top-decile memberships without listing who is in
them. Percentile summaries of discordant patients are left blank for groups of
fewer than five.

Reads   data/imputed_clinical_data.csv, or the file given by --data
Writes  in outputs/:
        TableS_topdecile_seed_stability.csv   one row per seed
        TableS_topdecile_seed_summary.csv     seed results summarized
        TableS_topdecile_cutoffs.csv          overlap at 5%, 10% and 20%
        TableS_discordant_percentiles.csv     where discordant patients fall
        TableS_noSHAPS_sensitivity.csv        ten-feature refit
        versions_individual_stability.json

Usage   python code/09_individual_stability.py [--base PATH] [--data FILE] [--n-seeds 500]
        --n-seeds must exceed 42 so that the reported seed is included. About
        1,500 MCD fits at the default, a few minutes at most.
"""

import argparse
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import linalg, stats
from sklearn.covariance import EmpiricalCovariance, LedoitWolf, MinCovDet
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
# parents[1] when run as a file, or the working directory in an interactive
# session, where __file__ does not exist.
DEFAULT_BASE = (Path(__file__).resolve().parents[1]
                if "__file__" in globals() else Path.cwd())
ap = argparse.ArgumentParser()
ap.add_argument("--base", default=DEFAULT_BASE)
ap.add_argument("--data", type=Path, default=None,
                help="input file; defaults to data/imputed_clinical_data.csv")
ap.add_argument("--n-seeds", type=int, default=500,
                help="refit default MCD at seeds 0..n-1 (500 matches the seed lookup in 07)")
args = ap.parse_args()
MCD_SEED = 42                     # the seed 03 uses for the reported fit
if args.n_seeds <= MCD_SEED:
    ap.error(f"--n-seeds must be greater than {MCD_SEED} so the seed-{MCD_SEED} fit is included")
OUT = Path(args.base) / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
IN_PATH = args.data or Path(args.base) / "data" / "imputed_clinical_data.csv"

SEEDS = range(args.n_seeds)
TOP_Q = 0.90                      # 03's top-decile rule
CUTOFFS = [0.95, 0.90, 0.80]      # top 5%, 10%, 20%

# Same features, in the same order, as 03_phase2_analyses.py
MCD_FEATURES = [
    'gbdi_total_score', 'shaps_total_score_snaith', 'psc_total_score',
    'docs_total', 'octcdq_incompleteness_score', 'octcdq_harm_score',
    'bfas_domain_neuroticism', 'bfas_domain_extraversion',
    'bfas_domain_conscientiousness', 'bfas_domain_agreeableness',
    'bfas_domain_openness_intellect'
]
SHAPS = 'shaps_total_score_snaith'
DOCS = 'docs_total'

# What 03 reports on the registry data under scikit-learn 1.8.0. Compared, not
# enforced. The synthetic file and other scikit-learn releases will not match.
REPORTED = {'lw_cutoff_d2': 185.65, 'n_top': 27, 'shared': 17}


def write_csv(frame, name, **kw):
    path = OUT / name
    try:
        frame.to_csv(path, **kw)
    except OSError:
        path = OUT / f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{path.suffix}"
        frame.to_csv(path, **kw)
    print(f"  saved {path.name}")


# ------------------------------------------------------------------
# Helpers. d2 and cond are copied from 03. If you change one, change both.
# ------------------------------------------------------------------
def d2(Z, center, cov):
    """Squared Mahalanobis distance about `center`, using the same pseudo-inverse
    scikit-learn uses internally. Returns distances and the numerical rank."""
    P, rank = linalg.pinvh(cov, return_rank=True)
    D = Z - center
    return np.einsum('ij,jk,ik->i', D, P, D), int(rank)


def cond(cov):
    ev = np.linalg.eigvalsh(cov)
    return np.inf if ev.min() <= ev.max() * cov.shape[0] * np.finfo(float).eps else ev.max() / ev.min()


def fit_mcd(Z, seed, support_fraction=None):
    """Fit MinCovDet as 07 does. Returns the fit and the number of warnings it
    raised, leaving out FutureWarning and DeprecationWarning, which come from the
    environment rather than from the fit."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = MinCovDet(support_fraction=support_fraction, random_state=seed).fit(Z)
    return m, sum(not issubclass(x.category, (FutureWarning, DeprecationWarning)) for x in w)


def top_set(v, q):
    """Positions of the patients at or above the q quantile of v (03's rule)."""
    return frozenset(np.flatnonzero(v >= np.quantile(v, q)).tolist())


def overlap(a, b):
    inter, union = len(a & b), len(a | b)
    return inter, (inter / union if union else np.nan)


def pct_rank(v):
    """Within-group percentile: the percentage of patients scoring at or below
    each patient, so the highest score is 100."""
    return 100 * stats.rankdata(v, method='max') / len(v)


def describe(x, prefix, min_n=1):
    """Median, quartiles and range of the finite values of x, under column names
    starting with prefix. `_n_finite` gives their count. A singular fit's
    condition number is infinite and is left out. Fewer than min_n finite values
    gives NaN for all five, so a summary of one or two patients cannot reproduce
    their individual values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out = {f'{prefix}_n_finite': len(x)}
    if len(x) < max(min_n, 1):
        out.update({f'{prefix}_{k}': np.nan for k in ('median', 'q1', 'q3', 'min', 'max')})
        return out
    out.update({f'{prefix}_median': np.median(x), f'{prefix}_q1': np.quantile(x, .25),
                f'{prefix}_q3': np.quantile(x, .75), f'{prefix}_min': x.min(),
                f'{prefix}_max': x.max()})
    return out


def expected_jaccard(k1, k2, n):
    """Expected Jaccard index of two sets of sizes k1 and k2 drawn at random from
    n, under the hypergeometric distribution of their intersection. (The ratio of
    expectations, E[shared] / (k1 + k2 - E[shared]), slightly understates it.)"""
    i = np.arange(0, min(k1, k2) + 1)
    pm = stats.hypergeom.pmf(i, n, k1, k2)
    return float(np.sum(pm * i / (k1 + k2 - i)))


# ------------------------------------------------------------------
# Load data and build the feature space exactly as 03 does
# ------------------------------------------------------------------
df = pd.read_csv(IN_PATH)
missing = [c for c in MCD_FEATURES + ['group'] if c not in df.columns]
if missing:
    raise SystemExit(f"Missing expected columns: {missing}")
is_hc = df['group'].eq('HC').to_numpy()
is_ocd = df['group'].eq('OCD').to_numpy()
# Stricter than 03, which checks only the controls: a missing OCD feature would
# make that patient's distance NaN and the quantile rule undefined.
if df.loc[is_hc | is_ocd, MCD_FEATURES].isna().any().any():
    raise SystemExit("Feature matrix contains NaNs; this script expects the imputed file.")
hc_raw = df.loc[is_hc].reset_index(drop=True)
print(f"Loaded {IN_PATH.name}: HC n = {int(is_hc.sum())}, OCD n = {int(is_ocd.sum())}")


def space(features):
    """Standardize on the controls, as 03 does. Returns control and OCD rows and
    the control mean (the common center for every estimator)."""
    scaler = StandardScaler().fit(df.loc[is_hc, features])
    Z = scaler.transform(df[features])
    Z_hc, Z_ocd = Z[is_hc], Z[is_ocd]
    return Z_hc, Z_ocd, Z_hc.mean(axis=0)


def scores(cov, Z_hc, Z_ocd, center):
    hc_d, rank = d2(Z_hc, center, cov)
    ocd_d, _ = d2(Z_ocd, center, cov)
    return hc_d, ocd_d, rank


Z_hc, Z_ocd, center = space(MCD_FEATURES)
n_ocd, p = Z_ocd.shape

lw = LedoitWolf().fit(Z_hc)
_, ref, _ = scores(lw.covariance_, Z_hc, Z_ocd, center)
ref_top = top_set(ref, TOP_Q)
lw_cut = float(np.quantile(ref, TOP_Q))
print(f"Ledoit-Wolf 90th-percentile D2 = {lw_cut:.2f}, top decile n = {len(ref_top)} "
      f"(03 reports {REPORTED['lw_cutoff_d2']} and {REPORTED['n_top']})")

mcd42, _ = fit_mcd(Z_hc, MCD_SEED)
_, v42, _ = scores(mcd42.covariance_, Z_hc, Z_ocd, center)
top42 = top_set(v42, TOP_Q)
shared42, jac42 = overlap(top42, ref_top)
# The Ledoit-Wolf cutoff does not involve MCD, so it is the cleanest check that
# the input file and scaling are right. The shared count then checks the MCD fit.
match = (shared42 == REPORTED['shared'] and len(ref_top) == REPORTED['n_top']
         and len(top42) == REPORTED['n_top']
         and abs(lw_cut - REPORTED['lw_cutoff_d2']) < 0.005)
print(f"Seed {MCD_SEED} default MCD shares {shared42} of {len(ref_top)} with Ledoit-Wolf "
      f"(Jaccard {jac42:.4f}); {'matches' if match else 'does NOT match'} the reported "
      f"{REPORTED['shared']} of {REPORTED['n_top']}.")
if not match:
    print("  Expected with the synthetic file or scikit-learn other than 1.8.0. On the "
          "registry data under 1.8.0, check the input file before reading anything below.")

# ------------------------------------------------------------------
# 1. Seeds: default MCD refitted over seeds 0..n-1
# ------------------------------------------------------------------
print(f"\n--- Seed stability: default MCD over seeds 0-{args.n_seeds - 1} ---")
# fit_id and top_set_id label distinct fits and distinct top-decile memberships
# in order of first appearance. They say which seeds agree, not who is in a set.
# The reweighted support fixes the reweighted covariance for given data, so
# seeds with the same support have the same fit. Keying on support size and
# condition number, as 07 does when it prints its count of distinct fits, would
# merge every singular fit of one size, since their condition numbers are all
# infinite.
fit_ids, set_ids = {}, {}
rows = []
for s in SEEDS:
    m, n_warn = fit_mcd(Z_hc, s)
    hc_d, v, rank = scores(m.covariance_, Z_hc, Z_ocd, center)
    top = top_set(v, TOP_Q)
    shared_lw, jac_lw = overlap(top, ref_top)
    shared_42, jac_42 = overlap(top, top42)
    rows.append(dict(
        seed=s,
        raw_support_size=int(m.raw_support_.sum()),
        support_retained=int(m.support_.sum()),
        rank=rank, full_rank=bool(rank == p),
        condition_number=cond(m.covariance_),
        fit_id=fit_ids.setdefault(np.packbits(m.support_).tobytes(), len(fit_ids)),
        top_set_id=set_ids.setdefault(top, len(set_ids)),
        n_top=len(top),
        shared_with_lw=shared_lw, jaccard_with_lw=jac_lw,
        spearman_with_lw=stats.spearmanr(v, ref).statistic,
        shared_with_seed42=shared_42, jaccard_with_seed42=jac_42,
        ocd_hc_median_ratio=np.median(v) / np.median(hc_d),
        mcd_warnings=n_warn,
    ))
seed_tbl = pd.DataFrame(rows)
write_csv(seed_tbl.round(4), "TableS_topdecile_seed_stability.csv", index=False)


def seed_summary(sub, label):
    out = dict(fits=label, n_fits=len(sub),
               n_distinct_fits=int(sub['fit_id'].nunique()),
               n_distinct_top_sets=int(sub['top_set_id'].nunique()),
               pct_shared_at_or_below_seed42=100 * float((sub['shared_with_lw'] <= shared42).mean())
               if len(sub) else np.nan)
    for col in ['shared_with_lw', 'jaccard_with_lw', 'spearman_with_lw',
                'shared_with_seed42', 'condition_number', 'ocd_hc_median_ratio']:
        out.update(describe(sub[col], col))
    return out


seed_sum = pd.DataFrame([
    seed_summary(seed_tbl, 'all'),
    seed_summary(seed_tbl[seed_tbl['full_rank']], 'full rank'),
    seed_summary(seed_tbl[~seed_tbl['full_rank']], 'rank deficient'),
])
write_csv(seed_sum.round(4), "TableS_topdecile_seed_summary.csv", index=False)
with pd.option_context('display.width', 200, 'display.max_columns', 12):
    print(seed_sum[['fits', 'n_fits', 'n_distinct_fits', 'n_distinct_top_sets',
                    'shared_with_lw_median', 'shared_with_lw_q1', 'shared_with_lw_q3',
                    'shared_with_lw_min', 'shared_with_lw_max',
                    'shared_with_seed42_median']].round(2).to_string(index=False))
n_fits_all = int(seed_sum.loc[0, 'n_distinct_fits'])
print(f"Shared counts are out of {len(ref_top)}. The {len(seed_tbl)} seeds gave "
      f"{n_fits_all} distinct fits and {int(seed_sum.loc[0, 'n_distinct_top_sets'])} distinct "
      "top deciles. Seed-weighted summaries count a fit once per seed that found it.")
print("Condition-number summaries cover full-rank fits only (see condition_number_n_finite).")

# ------------------------------------------------------------------
# 2. Cutoffs: overlap at 5%, 10% and 20%, and where discordant patients fall
# ------------------------------------------------------------------
print("\n--- Cutoff sensitivity (seed 42 fits) ---")
mcd1, _ = fit_mcd(Z_hc, MCD_SEED, support_fraction=1.0)
emp = EmpiricalCovariance().fit(Z_hc)
alternatives = {
    'sample': scores(emp.covariance_, Z_hc, Z_ocd, center)[1],
    'mcd_default': v42,
    'mcd_sf1': scores(mcd1.covariance_, Z_hc, Z_ocd, center)[1],
}
pr_ref = pct_rank(ref)
cut_rows, disc_rows = [], []
for name, v in alternatives.items():
    pr_alt = pct_rank(v)
    for q in CUTOFFS:
        a, b = top_set(v, q), top_set(ref, q)
        shared, jac = overlap(a, b)
        exp_shared = len(a) * len(b) / n_ocd
        top_pct = int(round(100 * (1 - q)))
        cut_rows.append(dict(
            estimator=name, top_pct=top_pct,
            lw_cutoff_d2=float(np.quantile(ref, q)),
            n_top_estimator=len(a), n_top_lw=len(b), shared=shared,
            pct_of_lw_top_shared=100 * shared / len(b), jaccard=jac,
            shared_expected_by_chance=exp_shared,
            jaccard_expected_by_chance=expected_jaccard(len(a), len(b), n_ocd),
        ))
        # A discordant patient is outside the other estimator's top set, so its
        # percentile there is below the cutoff percentile by construction. The
        # counts measure how far below. Quantiles are left blank for fewer than
        # five patients so that very small groups are not summarized. Min and max
        # (and, for five patients, every quantile) are individual within-OCD
        # percentile ranks, which carry no identifying information.
        for direction, idx, pr in (
                ('in Ledoit-Wolf top set only; percentile under the estimator', sorted(b - a), pr_alt),
                ('in estimator top set only; percentile under Ledoit-Wolf', sorted(a - b), pr_ref)):
            x = pr[idx] if idx else np.array([])
            cut_pct = 100 * q
            disc_rows.append(dict(
                estimator=name, top_pct=top_pct, cutoff_percentile=cut_pct,
                direction=direction, n_discordant=len(idx),
                **describe(x, 'percentile', min_n=5),
                n_within_5_points_of_cutoff=int(np.sum(x >= cut_pct - 5)),
                n_more_than_20_points_below_cutoff=int(np.sum(x < cut_pct - 20)),
                n_below_50th=int(np.sum(x < 50)),
            ))
cut_tbl = pd.DataFrame(cut_rows)
disc_tbl = pd.DataFrame(disc_rows)
write_csv(cut_tbl.round(4), "TableS_topdecile_cutoffs.csv", index=False)
write_csv(disc_tbl.round(2), "TableS_discordant_percentiles.csv", index=False)
print(cut_tbl[['estimator', 'top_pct', 'n_top_lw', 'shared', 'jaccard',
               'shared_expected_by_chance']].round(3).to_string(index=False))
print("\nDiscordant patients, default MCD vs Ledoit-Wolf:")
print(disc_tbl.loc[disc_tbl['estimator'] == 'mcd_default',
                   ['top_pct', 'direction', 'n_discordant', 'percentile_median',
                    'percentile_min', 'n_within_5_points_of_cutoff',
                    'n_more_than_20_points_below_cutoff', 'n_below_50th']]
      .round(1).to_string(index=False))
print("Percentile = share of OCD patients scoring at or below the patient under the other "
      "estimator; it is below the cutoff percentile by construction. Within 5 points of the "
      "cutoff is a near miss; more than 20 points below, or below the 50th, is not. "
      "Quantiles are blank for fewer than five patients.")

# ------------------------------------------------------------------
# 3. SHAPS: the comparison on the other ten features
# ------------------------------------------------------------------
print("\n--- Without the SHAPS ---")
F10 = [f for f in MCD_FEATURES if f != SHAPS]
Z10_hc, Z10_ocd, c10 = space(F10)
lw10 = LedoitWolf().fit(Z10_hc)
_, ref10, _ = scores(lw10.covariance_, Z10_hc, Z10_ocd, c10)
ref10_top = top_set(ref10, TOP_Q)
docs_hc = hc_raw[DOCS].to_numpy()


def spec_row(label, comparison, est, Zh, Zo, c, ref_v, ref_t):
    hc_d, v, rank = scores(est.covariance_, Zh, Zo, c)
    top = top_set(v, TOP_Q)
    shared, jac = overlap(top, ref_t)
    row = dict(specification=label, compared_with=comparison, n_features=Zh.shape[1],
               rank=rank, condition_number=cond(est.covariance_),
               support_retained=np.nan, raw_support_size=np.nan,
               n_constant_features_raw_support=np.nan, excluded_to_retained_docs_ratio=np.nan,
               ocd_hc_median_ratio=np.median(v) / np.median(hc_d),
               spearman=stats.spearmanr(v, ref_v).statistic,
               n_top=len(top), shared_top10=shared, jaccard_top10=jac)
    if hasattr(est, 'raw_support_'):
        sup, raw = est.support_, est.raw_support_
        row.update(support_retained=int(sup.sum()), raw_support_size=int(raw.sum()),
                   n_constant_features_raw_support=int((np.ptp(Zh[raw], axis=0) == 0).sum()))
        if (~sup).any() and docs_hc[sup].mean() > 0:
            row['excluded_to_retained_docs_ratio'] = docs_hc[~sup].mean() / docs_hc[sup].mean()
    return row


def seed_spread(Zh, Zo, c, ref_t):
    """Shared top-decile count with ref_t across the seed range, for MCD rows."""
    shared, full = [], []
    for s in SEEDS:
        m, _ = fit_mcd(Zh, s)
        _, v, rank = scores(m.covariance_, Zh, Zo, c)
        shared.append(overlap(top_set(v, TOP_Q), ref_t)[0])
        full.append(rank == Zh.shape[1])
    full = np.array(full)
    out = describe(shared, 'seeds_shared')
    out.update(describe(np.array(shared)[full], 'seeds_full_rank_shared'))
    out['seeds_pct_full_rank'] = 100 * full.mean()
    return out


mcd10, _ = fit_mcd(Z10_hc, MCD_SEED)
emp10 = EmpiricalCovariance().fit(Z10_hc)
spec = [
    spec_row('MCD default, 11 features (as reported)', 'Ledoit-Wolf, 11 features',
             mcd42, Z_hc, Z_ocd, center, ref, ref_top),
    spec_row('MCD default, 10 features (no SHAPS)', 'Ledoit-Wolf, 10 features',
             mcd10, Z10_hc, Z10_ocd, c10, ref10, ref10_top),
    spec_row('MCD default, 10 features (no SHAPS)', 'Ledoit-Wolf, 11 features',
             mcd10, Z10_hc, Z10_ocd, c10, ref, ref_top),
    spec_row('Ledoit-Wolf, 10 features (no SHAPS)', 'Ledoit-Wolf, 11 features',
             lw10, Z10_hc, Z10_ocd, c10, ref, ref_top),
    spec_row('Sample covariance, 10 features (no SHAPS)', 'Ledoit-Wolf, 10 features',
             emp10, Z10_hc, Z10_ocd, c10, ref10, ref10_top),
]
spec[0].update(seed_spread(Z_hc, Z_ocd, center, ref_top))
spec[1].update(seed_spread(Z10_hc, Z10_ocd, c10, ref10_top))
spec_tbl = pd.DataFrame(spec)
write_csv(spec_tbl.round(4), "TableS_noSHAPS_sensitivity.csv", index=False)
with pd.option_context('display.width', 200, 'display.max_columns', 14):
    print(spec_tbl[['specification', 'compared_with', 'support_retained', 'condition_number',
                    'n_constant_features_raw_support', 'excluded_to_retained_docs_ratio',
                    'shared_top10', 'jaccard_top10', 'spearman']].round(3).to_string(index=False))
print("Read row 2 against row 1 for the effect of dropping the SHAPS on the MCD-Ledoit-Wolf "
      "comparison, and row 4 for how far dropping it moves Ledoit-Wolf itself.")

# ------------------------------------------------------------------
# Versions
# ------------------------------------------------------------------
versions = {
    "python": platform.python_version(), "numpy": np.__version__,
    "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
    "pandas": pd.__version__, "data_file": IN_PATH.name,
    "mcd_seed": MCD_SEED, "seeds": [SEEDS.start, SEEDS.stop - 1], "top_q": TOP_Q,
    "cutoffs": CUTOFFS, "lw_cutoff_d2": round(lw_cut, 4),
    "lw_n_top": len(ref_top), "seed42_n_top": len(top42),
    "seed42_shared_with_lw": int(shared42),
    "seed42_matches_reported": bool(match),
}
(OUT / "versions_individual_stability.json").write_text(json.dumps(versions, indent=2))
if sklearn.__version__ != "1.8.0":
    print("\nWARNING: scikit-learn is not 1.8.0; every MCD number differs from the manuscript.")
print("\nDone.")
