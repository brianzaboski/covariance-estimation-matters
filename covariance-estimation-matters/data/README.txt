The registry data are not included in this repository; see README.md.

If you hold them under a data use agreement, put two files here:

  final_df.csv                 item-level export; read by 01, 02 and 02b
  imputed_clinical_data.csv    analytic file; written by 01, read by 03,
                               06, 07 and 09

synthetic/ holds a stand-in with the same columns as imputed_clinical_data.csv
and no real records. make_synthetic_data.py builds it from summary statistics:
the group means, SDs and floor prevalences in
outputs/TableS_feature_descriptives_by_group.csv, the latent correlation matrix
from 04, the regression coefficients in outputs/Table4a_coefficients.csv, and
group-level age and sex summaries from the analytic file. The four scripts that
read the analytic file also run on it, for example:

  python code/03_phase2_analyses.py --data data/synthetic/synthetic_clinical_data.csv

The numbers will not match the paper, and the run overwrites the files in
outputs/, so use a copy of the repository. Scripts 01, 02 and 02b need the
item-level export and cannot use the synthetic file.
