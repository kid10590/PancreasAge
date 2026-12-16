#!/usr/bin/env python
import os
import glob
import gzip
import numpy as np
import pandas as pd

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
OLD_ROOT = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801"
OLD_DIR = os.path.join(OLD_ROOT, "gwas_regenie_results")
NEW_DIR = os.path.join(PKG, "gwas_regenie_results")
PHENO = "catb_delta_with_t1_bc_cole"


def read_chr(d, c, suffix):
    f = os.path.join(d, f"gwas_chr{c}{suffix}_{PHENO}.regenie.gz")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, sep=r"\s+", comment="#", low_memory=False)
    if "TEST" in df.columns:
        df = df[df["TEST"].astype(str) == "ADD"]
    df["P"] = 10.0 ** (-pd.to_numeric(df["LOG10P"], errors="coerce"))
    return df


def main():
    rows = []
    old_sig = pd.read_csv(os.path.join(OLD_DIR, "significant_snps.csv"), low_memory=False)
    new_sig = pd.read_csv(os.path.join(NEW_DIR, "significant_snps.csv"), low_memory=False)
    old_ids = set(old_sig["ID"].astype(str))
    new_ids = set(new_sig["ID"].astype(str))
    summary = []
    summary.append(f"old significant SNPs: {len(old_ids)}")
    summary.append(f"new significant SNPs: {len(new_ids)}")
    summary.append(f"overlap significant: {len(old_ids & new_ids)}")
    summary.append(f"Jaccard: {len(old_ids & new_ids) / len(old_ids | new_ids):.4f}")

    all_beta_old, all_beta_new = [], []
    sign_ok = 0
    n_common = 0
    for c in range(1, 23):
        old = read_chr(OLD_DIR, c, "")
        new = read_chr(NEW_DIR, c, "_v2")
        if old is None or new is None:
            continue
        m = old[["ID", "ALLELE0", "ALLELE1", "BETA", "LOG10P"]].merge(
            new[["ID", "ALLELE0", "ALLELE1", "BETA", "LOG10P"]],
            on="ID", suffixes=("_old", "_new"))
        if len(m) == 0:
            continue
        same = (m["ALLELE1_old"].astype(str) == m["ALLELE1_new"].astype(str)) & (
            m["ALLELE0_old"].astype(str) == m["ALLELE0_new"].astype(str))
        flip = (m["ALLELE1_old"].astype(str) == m["ALLELE0_new"].astype(str)) & (
            m["ALLELE0_old"].astype(str) == m["ALLELE1_new"].astype(str))
        beta_new = m["BETA_new"].where(same, -m["BETA_new"].where(flip, np.nan))
        valid = same | flip
        bo = m.loc[valid, "BETA_old"].to_numpy()
        bn = beta_new[valid].to_numpy()
        all_beta_old.append(bo)
        all_beta_new.append(bn)
        n_common += len(bo)
        sign_ok += int((np.sign(bo) == np.sign(bn)).sum())

    bo = np.concatenate(all_beta_old) if all_beta_old else np.array([])
    bn = np.concatenate(all_beta_new) if all_beta_new else np.array([])
    ok = np.isfinite(bo) & np.isfinite(bn)
    bo, bn = bo[ok], bn[ok]
    summary.append(f"common variants aligned: {len(bo)}")
    summary.append(f"beta Pearson r: {np.corrcoef(bo, bn)[0,1]:.6f}")
    summary.append(f"beta sign concordance: {sign_ok / max(n_common,1):.4f}")
    summary.append(f"old beta SD: {bo.std():.6f}; new beta SD: {bn.std():.6f}")

    old_leads = pd.read_csv(os.path.join(OLD_DIR, "regenie_lead_loci.csv"))
    new_leads = pd.read_csv(os.path.join(NEW_DIR, "regenie_lead_loci.csv"))
    old_leads["lead"] = old_leads["lead"].astype(str)
    new_leads["lead"] = new_leads["lead"].astype(str)
    all_leads = sorted(set(old_leads["lead"]) | set(new_leads["lead"]))
    lead_rows = []
    for lead in all_leads:
        o = old_leads[old_leads["lead"] == lead]
        n = new_leads[new_leads["lead"] == lead]
        lead_rows.append({
            "lead": lead,
            "old_chr": int(o["CHR"].iloc[0]) if len(o) else np.nan,
            "old_bp": int(o["BP"].iloc[0]) if len(o) else np.nan,
            "old_P": float(o["P"].iloc[0]) if len(o) else np.nan,
            "new_chr": int(n["CHR"].iloc[0]) if len(n) else np.nan,
            "new_bp": int(n["BP"].iloc[0]) if len(n) else np.nan,
            "new_P": float(n["P"].iloc[0]) if len(n) else np.nan,
            "in_old": len(o) > 0,
            "in_new": len(n) > 0,
        })
    lead_df = pd.DataFrame(lead_rows).sort_values(["new_chr", "new_bp", "old_chr", "old_bp"], na_position="last")
    lead_df.to_csv(os.path.join(NEW_DIR, "lead_comparison_1013_vs_1202.csv"), index=False)

    summary.append("")
    summary.append("Old leads not in new:")
    for _, r in lead_df[(lead_df.in_old) & (~lead_df.in_new)].iterrows():
        summary.append(f"  {r.lead} chr{r.old_chr}:{r.old_bp} oldP={r.old_P:.3g}")
    summary.append("New leads not in old:")
    for _, r in lead_df[(~lead_df.in_old) & (lead_df.in_new)].iterrows():
        summary.append(f"  {r.lead} chr{r.new_chr}:{r.new_bp} newP={r.new_P:.3g}")

    txt = "\n".join(summary) + "\n"
    with open(os.path.join(PKG, "logs", "phase1_old_new_comparison.txt"), "w") as f:
        f.write(txt)
    print(txt)
    print(lead_df.to_string(index=False))


if __name__ == "__main__":
    main()
