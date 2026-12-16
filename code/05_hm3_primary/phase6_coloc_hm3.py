#!/usr/bin/env python
import os
import gzip
import numpy as np
import pandas as pd
import pysam

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
GWAS = os.path.join(PKG, "gwas_regenie_hm3_results")
OUT = os.path.join(PKG, "12_annotation", "coloc_hm3")
URL = "https://storage.googleapis.com/finngen-public-data-r12/summary_stats/release/finngen_R12_T2D.gz"
os.makedirs(OUT, exist_ok=True)

REGIONS = {
    "CTRB": {"chr": "16", "start": 74_000_000, "end": 76_500_000},
    "ABO": {"chr": "9", "start": 135_500_000, "end": 136_500_000},
}


def logsum(x):
    x = np.asarray(x, float)
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def logdiff(a, b):
    if b >= a:
        return -np.inf
    return a + np.log1p(-np.exp(b - a))


def abf(beta, se, sd_prior):
    z = beta / se
    V = se ** 2
    r = sd_prior ** 2 / (sd_prior ** 2 + V)
    return 0.5 * (np.log(1 - r) + r * z ** 2)


def read_apag(chrom, start, end):
    f = os.path.join(GWAS, f"gwas_chr{chrom}_hm3_catb_delta_with_t1_bc_cole.regenie.gz")
    d = pd.read_csv(f, sep=r"\s+", comment="#", low_memory=False)
    d = d[(d["GENPOS"] >= start) & (d["GENPOS"] <= end)]
    d = d[d["ID"].astype(str).str.startswith("rs")]
    d = d[["ID", "ALLELE0", "ALLELE1", "BETA", "SE", "A1FREQ"]].rename(
        columns={"ID": "SNP", "ALLELE0": "apag_a0", "ALLELE1": "apag_a1",
                 "BETA": "apag_beta", "SE": "apag_se", "A1FREQ": "apag_eaf"})
    return d.drop_duplicates("SNP")


def fetch_finngen(chrom, start, end, rsids):
    tb = pysam.TabixFile(URL, index=URL + ".tbi")
    rows = []
    for line in tb.fetch(chrom, start - 2_000_000, end + 2_000_000):
        p = line.rstrip("\n").split("\t")
        ids = set(p[4].split(","))
        hit = ids & rsids
        if not hit:
            continue
        for snp in hit:
            rows.append((snp, p[0], p[1], p[2], p[3], float(p[8]), float(p[9]), float(p[10])))
    return pd.DataFrame(rows, columns=["SNP", "chr38", "pos38", "t2d_a0", "t2d_a1",
                                       "t2d_beta", "t2d_se", "t2d_eaf"]).drop_duplicates("SNP")


def main():
    summary = []
    for name, reg in REGIONS.items():
        apag = read_apag(reg["chr"], reg["start"], reg["end"])
        fin = fetch_finngen(reg["chr"], reg["start"], reg["end"], set(apag["SNP"]))
        m = apag.merge(fin, on="SNP")
        keep = []
        for _, r in m.iterrows():
            ea, oa = str(r["apag_a1"]), str(r["apag_a0"])
            eo, oo = str(r["t2d_a1"]), str(r["t2d_a0"])
            if ea == eo and oa == oo:
                b = r["t2d_beta"]
            elif ea == oo and oa == eo:
                b = -r["t2d_beta"]
            else:
                continue
            keep.append((r["SNP"], r["apag_beta"], r["apag_se"], b, r["t2d_se"]))
        d = pd.DataFrame(keep, columns=["SNP", "apag_beta", "apag_se", "t2d_beta", "t2d_se"]).dropna()
        d = d[(d["apag_se"] > 0) & (d["t2d_se"] > 0)]
        l1 = abf(d["apag_beta"].to_numpy(), d["apag_se"].to_numpy(), 0.15)
        l2 = abf(d["t2d_beta"].to_numpy(), d["t2d_se"].to_numpy(), 0.20)
        lsum = l1 + l2
        p1 = p2 = 1e-4
        p12 = 1e-5
        lH0 = 0.0
        lH1 = np.log(p1) + logsum(l1)
        lH2 = np.log(p2) + logsum(l2)
        lH3 = np.log(p1) + np.log(p2) + logdiff(logsum(l1) + logsum(l2), logsum(lsum))
        lH4 = np.log(p12) + logsum(lsum)
        all_l = np.array([lH0, lH1, lH2, lH3, lH4])
        pp = np.exp(all_l - logsum(all_l))
        d["lABF_apag"] = l1
        d["lABF_t2d"] = l2
        d.sort_values("lABF_t2d", ascending=False).to_csv(
            os.path.join(OUT, f"{name}_coloc_snps.csv"), index=False)
        res = dict(region=name, n_snps=len(d), PP_H0=pp[0], PP_H1=pp[1], PP_H2=pp[2],
                   PP_H3=pp[3], PP_H4=pp[4],
                   top_snp=d.sort_values("lABF_t2d", ascending=False)["SNP"].iloc[0] if len(d) else None)
        summary.append(res)
        print(name, res)
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "coloc_summary.csv"), index=False)


if __name__ == "__main__":
    main()
