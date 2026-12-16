#!/usr/bin/env python
import os
import argparse
import pandas as pd
import numpy as np

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
COV = os.path.join(PKG, "00_inputs", "gwas_inputs", "covariates.cov")
COHORT = os.path.join(PKG, "00_inputs", "prs_analysis", "analysis_cohort.csv")
MERGED = os.path.join(PKG, "00_inputs", "gwas_inputs", "phenotype_covariates_merged.csv")
OUTDIR = os.path.join(PKG, "00_inputs", "gwas_inputs")
KEEPDIR = os.path.join(PKG, "00_inputs", "prs_analysis")
LOG = os.path.join(PKG, "logs", "phase0_covariates_qc.txt")

PCS = [f"PC{i}" for i in range(1, 11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", default=COV)
    ap.add_argument("--cohort", default=COHORT)
    ap.add_argument("--merged", default=MERGED)
    args = ap.parse_args()

    cov = pd.read_csv(args.cov, sep="\t", low_memory=False)
    cohort = pd.read_csv(args.cohort, low_memory=False)
    merged = pd.read_csv(args.merged, usecols=["eid", "bmi"], low_memory=False)

    cov["eid"] = cov["FID"].astype(str)
    cohort["eid"] = cohort["eid"].astype(str)
    merged["eid"] = merged["eid"].astype(str)

    df = cov.merge(cohort[["eid", "is_healthy", "is_case"]], on="eid", how="left")
    df = df.merge(merged[["eid", "bmi"]], on="eid", how="left")

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Age2"] = pd.to_numeric(df["Age2"], errors="coerce")
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["is_healthy"] = pd.to_numeric(df["is_healthy"], errors="coerce")
    df["is_case"] = pd.to_numeric(df["is_case"], errors="coerce")

    age_mean = df["Age"].mean()
    df["Age_c"] = df["Age"] - age_mean
    df["Age2_c"] = df["Age_c"] ** 2

    base_cols = ["FID", "IID", "Sex", "Age_c", "Age2_c", "Array"] + PCS
    sets = {
        "covariates_centered.cov": base_cols,
        "covariates_disease.cov": base_cols + ["is_healthy"],
        "covariates_bmi.cov": base_cols + ["bmi"],
        "covariates_disease_bmi.cov": base_cols + ["is_healthy", "bmi"],
        "covariates_case.cov": base_cols + ["is_case"],
    }
    for name, cols in sets.items():
        df[cols].to_csv(os.path.join(OUTDIR, name), sep="\t", index=False, na_rep="NA")

    healthy = df[df["is_healthy"] == 1][["FID", "IID"]]
    healthy.to_csv(os.path.join(KEEPDIR, "keep_healthy.id"), sep="\t", index=False, header=False)

    with open(LOG, "w") as f:
        f.write("Phase 0 covariate QC\n")
        f.write(f"n rows: {len(df)}\n")
        f.write(f"Age mean (centering): {age_mean:.6f}\n")
        for c in ["Age", "bmi", "is_healthy", "is_case", "Sex", "Array"] + PCS:
            x = pd.to_numeric(df[c], errors="coerce")
            f.write(f"{c}: n_missing={int(x.isna().sum())}, min={x.min()}, max={x.max()}, mean={x.mean()}\n")
        f.write("\nModel sample sizes (complete covariates):\n")
        for name, cols in sets.items():
            n = len(df.dropna(subset=cols))
            f.write(f"{name}: n_complete={n}\n")
        f.write(f"keep_healthy.id: n={len(healthy)}\n")

    print(open(LOG).read())


if __name__ == "__main__":
    main()
