#!/usr/bin/env python
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import binomtest

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
TEST_DIR = os.path.join(PKG, "gwas_regenie_hm3_test")
OUT = os.path.join(PKG, "10_replication_hm3")
os.makedirs(OUT, exist_ok=True)


def load_test():
    files = sorted(glob.glob(os.path.join(TEST_DIR, "gwas_chr*_rep_*.regenie.gz")))
    dfs = []
    for f in files:
        df = pd.read_csv(f, sep=r"\s+", comment="#", low_memory=False)
        if "TEST" in df.columns:
            df = df[df["TEST"].astype(str) == "ADD"]
        df["P"] = 10.0 ** (-pd.to_numeric(df["LOG10P"], errors="coerce"))
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def get_lead_stats(sig_csv, lead_ids):
    sig = pd.read_csv(sig_csv, low_memory=False)
    sig["ID"] = sig["ID"].astype(str)
    sig["P"] = pd.to_numeric(sig["P"], errors="coerce")
    sig["BETA"] = pd.to_numeric(sig["BETA"], errors="coerce")
    return sig[sig["ID"].isin(lead_ids)][["ID", "ALLELE0", "ALLELE1", "BETA", "P"]]


def main():
    test = load_test()
    test["ID"] = test["ID"].astype(str)
    test = test.drop_duplicates("ID")

    disc = pd.read_csv(os.path.join(PKG, "gwas_regenie_hm3_discovery", "regenie_lead_loci.csv"))
    full = pd.read_csv(os.path.join(PKG, "gwas_regenie_hm3_results", "regenie_lead_loci.csv"))
    disc["lead"] = disc["lead"].astype(str)
    full["lead"] = full["lead"].astype(str)
    disc_stats = get_lead_stats(os.path.join(PKG, "gwas_regenie_hm3_discovery", "significant_snps.csv"), set(disc["lead"]))
    full_stats = get_lead_stats(os.path.join(PKG, "gwas_regenie_hm3_results", "significant_snps.csv"), set(full["lead"]))

    def build(leads, stats, source):
        rows = []
        for _, r in leads.iterrows():
            lid = str(r["lead"])
            s = stats[stats["ID"] == lid]
            t = test[test["ID"] == lid]
            if len(s) == 0 or len(t) == 0:
                rows.append(dict(source=source, lead=lid, chr=int(r["CHR"]), bp=int(r["BP"]),
                                 discovery_beta=np.nan, discovery_P=float(r["P"]),
                                 test_beta=np.nan, test_P=np.nan, direction_concordant=np.nan,
                                 replicated_nominal=False, replicated_bonferroni=False,
                                 allele_note="missing in test or source stats"))
                continue
            sb = float(s["BETA"].iloc[0]); sp = float(s["P"].iloc[0])
            tb = float(t["BETA"].iloc[0]); tp = float(t["P"].iloc[0])
            a1s = str(s["ALLELE1"].iloc[0]); a1t = str(t["ALLELE1"].iloc[0])
            a0s = str(s["ALLELE0"].iloc[0]); a0t = str(t["ALLELE0"].iloc[0])
            note = "same"
            if a1s == a0t and a0s == a1t:
                tb = -tb; note = "flipped"
            elif not (a1s == a1t and a0s == a0t):
                note = f"allele mismatch {a0s}/{a1s} vs {a0t}/{a1t}"
            conc = (np.sign(sb) == np.sign(tb)) if np.isfinite(sb) and np.isfinite(tb) else np.nan
            rows.append(dict(source=source, lead=lid, chr=int(r["CHR"]), bp=int(r["BP"]),
                             discovery_beta=sb, discovery_P=sp, test_beta=tb, test_P=tp,
                             direction_concordant=conc, allele_note=note))
        return pd.DataFrame(rows)

    d = build(disc, disc_stats, "discovery")
    f = build(full, full_stats, "full")
    d["replicated_nominal"] = (d["test_P"] < 0.05) & (d["direction_concordant"] == True)
    d["replicated_bonferroni"] = (d["test_P"] < 0.05 / len(d)) & (d["direction_concordant"] == True)
    f["replicated_nominal"] = (f["test_P"] < 0.05) & (f["direction_concordant"] == True)
    f["replicated_bonferroni"] = (f["test_P"] < 0.05 / len(f)) & (f["direction_concordant"] == True)
    # For full-sample leads, test samples contributed to discovery; flag.
    f["independent_replication"] = False
    d["independent_replication"] = True

    allrows = pd.concat([d, f], ignore_index=True)
    allrows.to_csv(os.path.join(OUT, "lead_replication.csv"), index=False)

    lines = []
    lines.append("Discovery -> independent test replication (all REGENIE)")
    lines.append(f"Discovery leads: {len(d)}; test n=16,102")
    lines.append(f"Direction concordant: {int((d['direction_concordant']==True).sum())}/{len(d)}")
    lines.append(f"Nominal replication (same direction, P<0.05): {int(d['replicated_nominal'].sum())}/{len(d)}")
    lines.append(f"Bonferroni replication (same direction, P<{0.05/len(d):.4g}): {int(d['replicated_bonferroni'].sum())}/{len(d)}")
    if len(d) > 0:
        k = int((d['direction_concordant']==True).sum())
        lines.append(f"Binomial sign test (all leads same direction): P={binomtest(k, len(d), 0.5, alternative='greater').pvalue:.4g}")
    lines.append("")
    lines.append(d.to_string(index=False))
    lines.append("")
    lines.append("Full-sample leads tested in test subset (NOT independent; test contributed to full-sample discovery)")
    lines.append(f"Full leads: {len(f)}; direction concordant: {int((f['direction_concordant']==True).sum())}/{len(f)}; nominal P<0.05 same direction: {int(f['replicated_nominal'].sum())}/{len(f)}")
    lines.append(f.to_string(index=False))
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
