#!/usr/bin/env python
import os
import glob
import numpy as np
import pandas as pd

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
OUT = os.path.join(PKG, "11_gwas_sensitivity")
MODELS = ["disease", "bmi", "disease_bmi", "case", "healthy"]

leads = pd.read_csv(os.path.join(PKG, "gwas_regenie_results", "regenie_lead_loci.csv"))
leads["lead"] = leads["lead"].astype(str)
main = pd.read_csv(os.path.join(PKG, "gwas_regenie_results", "significant_snps.csv"), low_memory=False)
main["ID"] = main["ID"].astype(str)
main["P"] = pd.to_numeric(main["P"], errors="coerce")
main["BETA"] = pd.to_numeric(main["BETA"], errors="coerce")
main = main[main["ID"].isin(set(leads["lead"]))][["ID", "ALLELE0", "ALLELE1", "BETA", "P"]].rename(
    columns={"ID": "lead", "ALLELE0": "main_a0", "ALLELE1": "main_a1", "BETA": "main_beta", "P": "main_P"})

rows = []
for model in MODELS:
    files = sorted(glob.glob(os.path.join(OUT, model, "targeted", "gwas_chr*_lead_*.regenie.gz")))
    if not files:
        continue
    dfs = []
    for f in files:
        d = pd.read_csv(f, sep=r"\s+", comment="#", low_memory=False)
        if "TEST" in d.columns:
            d = d[d["TEST"].astype(str) == "ADD"]
        d["P"] = 10.0 ** (-pd.to_numeric(d["LOG10P"], errors="coerce"))
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    d["ID"] = d["ID"].astype(str)
    d = d.drop_duplicates("ID")
    d = d[["ID", "ALLELE0", "ALLELE1", "BETA", "P"]].rename(
        columns={"ID": "lead", "ALLELE0": f"{model}_a0", "ALLELE1": f"{model}_a1",
                 "BETA": f"{model}_beta", "P": f"{model}_P"})
    main = main.merge(d, on="lead", how="left")

for _, r in main.iterrows():
    row = {"lead": r["lead"], "main_beta": r["main_beta"], "main_P": r["main_P"]}
    for model in MODELS:
        b = r.get(f"{model}_beta", np.nan)
        p = r.get(f"{model}_P", np.nan)
        a1m = str(r.get(f"{model}_a1", "")); a0m = str(r.get(f"{model}_a0", ""))
        if a1m == str(r["main_a0"]) and a0m == str(r["main_a1"]):
            b = -b
        row[f"{model}_beta"] = b
        row[f"{model}_P"] = p
        row[f"{model}_ratio"] = b / r["main_beta"] if pd.notna(b) and r["main_beta"] != 0 else np.nan
        row[f"{model}_same_direction"] = (np.sign(b) == np.sign(r["main_beta"])) if pd.notna(b) else np.nan
        row[f"{model}_P<5e-8"] = (p < 5e-8) if pd.notna(p) else False
    rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "lead_persistence.csv"), index=False)
lines = ["Lead persistence across REGENIE sensitivity models\n"]
for model in MODELS:
    sub = res.dropna(subset=[f"{model}_beta"])
    lines.append(f"{model}: n={len(sub)}, same direction={int((sub[f'{model}_same_direction']==True).sum())}/{len(sub)}, P<5e-8={int((sub[f'{model}_P<5e-8']==True).sum())}/{len(sub)}")
lines.append("\n")
lines.append(res.to_string(index=False))
txt = "\n".join(lines) + "\n"
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write(txt)
print(txt)
