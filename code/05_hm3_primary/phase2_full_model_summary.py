#!/usr/bin/env python
import os
import pandas as pd

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
OUT = os.path.join(PKG, "11_gwas_sensitivity")
main = pd.read_csv(os.path.join(PKG, "gwas_regenie_results", "regenie_lead_loci.csv"))
main_ids = set(main["lead"].astype(str))
rows = []
for model in ["disease", "bmi", "disease_bmi", "case", "healthy"]:
    d = os.path.join(OUT, model)
    sig = os.path.join(d, "significant_snps.csv")
    leads = os.path.join(d, "regenie_lead_loci.csv")
    if not (os.path.exists(sig) and os.path.exists(leads)):
        continue
    s = pd.read_csv(sig, low_memory=False)
    l = pd.read_csv(leads)
    ids = set(l["lead"].astype(str))
    rows.append(dict(model=model, n_significant=len(s), n_leads=len(l),
                     overlap_main_leads=len(ids & main_ids),
                     new_leads=";".join(sorted(ids - main_ids)) if ids - main_ids else ""))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "full_model_lead_summary.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
