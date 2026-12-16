#!/usr/bin/env python
import os
import pandas as pd
import pysam

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
LEADS = os.path.join(PKG, "gwas_regenie_results", "regenie_lead_loci.csv")
OUT = os.path.join(PKG, "07_mr", "outcomes", "prepared")
URL = "https://storage.googleapis.com/finngen-public-data-r12/summary_stats/release/finngen_R12_T2D.gz"
N = 486367


def main():
    os.makedirs(OUT, exist_ok=True)
    leads = pd.read_csv(LEADS)
    leads["lead"] = leads["lead"].astype(str)
    tb = pysam.TabixFile(URL, index=URL + ".tbi")
    rows = []
    for _, r in leads.iterrows():
        snp = r["lead"]
        chrom = str(int(r["CHR"]))
        pos37 = int(r["BP"])
        found = None
        for mb in [2, 5, 8, 12]:
            start = max(0, pos37 - mb * 1_000_000)
            end = pos37 + mb * 1_000_000
            try:
                it = tb.fetch(chrom, start, end)
            except Exception:
                continue
            for line in it:
                parts = line.rstrip("\n").split("\t")
                ids = set(parts[4].split(","))
                if snp in ids:
                    found = parts
                    break
            if found:
                break
        if not found:
            print("NOT FOUND", snp, chrom, pos37)
            continue
        parts = found
        rows.append(dict(
            SNP=snp, chr=parts[0], pos=parts[1], ref=parts[2], alt=parts[3],
            nearest_genes=parts[5], pval=float(parts[6]), beta=float(parts[8]),
            se=float(parts[9]), eaf=float(parts[10]), n=N,
            effect_allele=parts[3], other_allele=parts[2],
        ))
        print("FOUND", snp, "GRCh38", parts[0], parts[1], "beta", parts[8], "se", parts[9], "p", parts[6])
    d = pd.DataFrame(rows)
    out = os.path.join(OUT, "finngen_R12_T2D_leads.csv")
    d.to_csv(out, index=False)
    print("saved", out, len(d), "of", len(leads))
    print("missing", sorted(set(leads["lead"]) - set(d["SNP"])))


if __name__ == "__main__":
    main()
