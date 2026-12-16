#!/usr/bin/env python
import argparse
import gzip
import os
import pandas as pd

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
LEADS = os.path.join(PKG, "gwas_regenie_results", "regenie_lead_loci.csv")
OUTDIR = os.path.join(PKG, "07_mr", "outcomes", "prepared")


def open_text(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def norm(c):
    return c.strip().lstrip("#").lower().replace(".", "_")


def read_leads():
    d = pd.read_csv(LEADS)
    return set(d["lead"].astype(str))


def parse_line(fmt, header, line, leads, n_default):
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 3:
        return None
    h = {c: i for i, c in enumerate(header)}
    def get(*names):
        for n in names:
            if n in h and h[n] < len(parts):
                return parts[h[n]]
        return None
    if fmt == "finngen":
        ids = set((get("rsids") or "").split(","))
        hit = ids & leads
        if not hit:
            return None
        snp = sorted(hit)[0]
        return dict(SNP=snp, chr=get("chrom"), pos=get("pos"),
                    effect_allele=get("alt"), other_allele=get("ref"),
                    beta=get("beta"), se=get("sebeta"), pval=get("pval"),
                    eaf=get("af_alt"), n=n_default)
    if fmt == "vcf":
        snp = get("id", "rsid", "snp")
        if not snp or snp not in leads:
            return None
        lp = get("lp")
        p = 10 ** (-float(lp)) if lp not in (None, ".", "") else get("pval", "p")
        return dict(SNP=snp, chr=get("chrom", "chr"), pos=get("pos"),
                    effect_allele=get("alt", "a1"), other_allele=get("ref", "a2"),
                    beta=get("es", "beta"), se=get("se"), pval=p,
                    eaf=get("af", "eaf"), n=get("ss", "n") or n_default)
    snp = get("snp", "id", "rsid")
    if not snp or snp not in leads:
        return None
    return dict(SNP=snp, chr=get("chr", "chrom"), pos=get("pos", "bp"),
                effect_allele=get("effect_allele", "a1", "alt"),
                other_allele=get("other_allele", "a2", "ref"),
                beta=get("beta", "b"), se=get("se"), pval=get("pval", "p", "p_value"),
                eaf=get("eaf", "a1freq", "af"), n=get("n", "samplesize") or n_default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    leads = read_leads()
    with open_text(args.input) as f:
        header = [norm(c) for c in f.readline().rstrip("\n").split("\t")]
        if "rsids" in header and "sebeta" in header:
            fmt = "finngen"
        elif "lp" in header and "es" in header:
            fmt = "vcf"
        else:
            fmt = "generic"
        rows = []
        try:
            for line in f:
                r = parse_line(fmt, header, line, leads, args.n)
                if r:
                    rows.append(r)
        except EOFError:
            print("[warn] gzip file truncated; using rows found before EOF")
    d = pd.DataFrame(rows).drop_duplicates("SNP")
    out = os.path.join(OUTDIR, f"{args.name}_leads.csv")
    d.to_csv(out, index=False)
    print(f"format={fmt} found={len(d)}/{len(leads)} -> {out}")
    print("missing:", sorted(leads - set(d["SNP"])))


if __name__ == "__main__":
    main()
