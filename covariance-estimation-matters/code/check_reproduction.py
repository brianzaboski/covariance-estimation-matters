# -*- coding: utf-8 -*-
"""Check regenerated outputs against the values the manuscript reports.

Run after a full pass over the real data. Every script can finish without error
and still produce the wrong numbers, so this compares a handful of reported
quantities against what is now in outputs/. Anything missing is skipped rather
than failed, so a partial run gives a partial report.

These are the values in the submitted manuscript and supplement: Study 1,
Study 2, the support-fraction sweep (Supplement S5) and Supplement S11. Under
scikit-learn other than 1.8.0 the minimum covariance determinant (MCD) rows
will differ. That is the version dependency, not a failure.

After a synthetic run (run_all synthetic), only the four Study 1 checks can
match, because 05 reads no data and run_all runs it at full settings. The other
twelve compare against results from the registry data and are not expected to
match.

Usage   python code/check_reproduction.py [folder]
        folder defaults to outputs/
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = (Path(__file__).resolve().parents[1]
        if "__file__" in globals() else Path.cwd())


def rows(df, **eq):
    for col, val in eq.items():
        df = df[df[col] == val]
    return df


CHECKS = []


def check(name, filename, fn, expected, tol):
    CHECKS.append((name, filename, fn, expected, tol))


def check_range(name, filename, fn, lo, hi):
    """For quantities that move between machines. The .75-floor singular rate
    turns on whether a near-zero eigenvalue falls either side of a numerical
    cutoff, so it shifts by a seed or two across platforms. The manuscript
    states it in words for that reason."""
    CHECKS.append((name, filename, fn, (lo, hi), None))


check("Study 1: MCD median ratio, .50 floor, n = 5,000", "Study1_summary.csv",
      lambda d: rows(d, condition="floor50", n=5000)["mcd_ref_med_ratio_median"].iloc[0],
      2.33, 0.01)
check("Study 1: benchmark median ratio, .50 floor, n = 5,000", "Study1_summary.csv",
      lambda d: rows(d, condition="floor50", n=5000)["oracle_ref_med_ratio_median"].iloc[0],
      0.88, 0.01)
check_range("Study 1: MCD singular fits, .75 floor, n = 62 (over half)",
            "Study1_summary.csv",
            lambda d: rows(d, condition="floor75", n=62)["mcd_pct_singular"].iloc[0],
            50.0, 65.0)
check_range("Study 1: MCD singular fits, .75 floor, n = 1,000 (over nine in ten)",
            "Study1_summary.csv",
            lambda d: rows(d, condition="floor75", n=1000)["mcd_pct_singular"].iloc[0],
            90.0, 100.0)
# TableS_estimator_comparison_realdata has one row per estimator and centering.
# Take the HC-centred MCD row. The TOST table is a name/value pair table.
def mcd_row(d, col):
    r = d[(d["estimator"] == "mcd_default") & (d["center"] == "HC mean")]
    return r[col].iloc[0]


def tost(d, key):
    return float(d.set_index(d.columns[0])["value"].loc[key])


check("Study 2: MCD condition number, real controls",
      "TableS_estimator_comparison_realdata.csv",
      lambda d: mcd_row(d, "condition_number"), 172.2338, 0.01)
check("Study 2: MCD retained support", "TableS_estimator_comparison_realdata.csv",
      lambda d: mcd_row(d, "n_retained"), 38, 0)
check("Study 2: partial correlation", "TableS_partial_r_interval_tost.csv",
      lambda d: tost(d, "partial_r"), 0.0637, 0.001)
check("Study 2: upper 90% limit", "TableS_partial_r_interval_tost.csv",
      lambda d: tost(d, "ci90_high"), 0.1667, 0.001)
check("Study 2: variance at the upper limit (%)", "TableS_partial_r_interval_tost.csv",
      lambda d: 100 * tost(d, "dR2_at_ci90_high"), 1.26, 0.05)
check("Sweep: singular MCD fits out of 300", "TableS_support_fraction_sweep_byseed.csv",
      lambda d: int(d[(d["setting"].str.contains("real")) &
                      (d["estimator"] == "MCD")]["is_singular"].sum()),
      136, 0)
def shared_of_27(d, analysis):
    """Two top deciles of 27 with Jaccard J share 54J / (1 + J) patients."""
    j = float(d.set_index("analysis").loc[analysis, "top_decile_jaccard_vs_LW"])
    return round(54 * j / (1 + j))


check("Study 2: top-decile patients shared by MCD and Ledoit-Wolf, of 27",
      "TableS_estimator_sensitivity.csv",
      lambda d: shared_of_27(d, "mcd_default"), 17, 0)
# 09 recomputes the seed-42 fit. This confirms it agrees with 03.
check("Study 2: 09's seed-42 recomputation of the same overlap",
      "versions_individual_stability.json",
      lambda d: d["seed42_shared_with_lw"],
      17, 0)
# Supplement S11, also quoted in the main text. The seed median pools full-rank and
# rank-deficient fits. The other three are single seed-42 fits, both full rank.
check("S11: median top-decile patients shared across MCD seeds 0-499",
      "TableS_topdecile_seed_summary.csv",
      lambda d: rows(d, fits="all")["shared_with_lw_median"].iloc[0],
      16, 0)
check("S11: top-5% patients shared by MCD and Ledoit-Wolf, of 14",
      "TableS_topdecile_cutoffs.csv",
      lambda d: rows(d, estimator="mcd_default", top_pct=5)["shared"].iloc[0],
      9, 0)
check("S11: top-20% patients shared by MCD and Ledoit-Wolf, of 53",
      "TableS_topdecile_cutoffs.csv",
      lambda d: rows(d, estimator="mcd_default", top_pct=20)["shared"].iloc[0],
      37, 0)
check("S11: top-decile patients shared without the SHAPS, of 27",
      "TableS_noSHAPS_sensitivity.csv",
      lambda d: rows(d, specification="MCD default, 10 features (no SHAPS)",
                     compared_with="Ledoit-Wolf, 10 features")["shared_top10"].iloc[0],
      14, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", default=ROOT / "outputs", type=Path)
    args = ap.parse_args()
    if not args.folder.is_dir():
        raise SystemExit(f"{args.folder} does not exist. Run from the repository root.")

    passed = failed = skipped = 0
    for name, filename, fn, expected, tol in CHECKS:
        path = args.folder / filename
        if not path.exists():
            print(f"  -  {name}\n         skipped, {filename} not found")
            skipped += 1
            continue
        try:
            data = (json.loads(path.read_text()) if path.suffix == ".json"
                    else pd.read_csv(path))
            got = float(fn(data))
        except Exception as exc:                       # column renamed, row missing
            print(f"  !  {name}\n         could not read it: {exc}")
            failed += 1
            continue
        if tol is None:
            lo, hi = expected
            if lo <= got <= hi:
                print(f"  ok {name}: {got:g}")
                passed += 1
            else:
                print(f"  X  {name}: got {got:g}, expected between {lo:g} and {hi:g}")
                failed += 1
        elif abs(got - expected) <= tol:
            print(f"  ok {name}: {got:g}")
            passed += 1
        else:
            print(f"  X  {name}: got {got:g}, manuscript reports {expected:g}")
            failed += 1

    print(f"\n{passed} matched, {failed} did not, {skipped} skipped.")
    if failed:
        print("Trace any mismatch. Check the scikit-learn version first: MinCovDet "
              "changed across releases and the MCD rows move with it. After a "
              "synthetic run, only the Study 1 checks can match.")


if __name__ == "__main__":
    main()
