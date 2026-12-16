#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
from scipy import stats

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
EXPOSURE = os.path.join(PKG, "07_mr/regenie_hm3/apag_exposure_for_mr.csv.gz")
LEADS = os.path.join(PKG, "gwas_regenie_hm3_results/regenie_lead_loci_strict.csv")
PREP = os.path.join(PKG, "07_mr/outcomes/prepared")
OUT = os.path.join(PKG, "07_mr/regenie_hm3")
os.makedirs(OUT, exist_ok=True)

OUTCOMES = {
    "finn-b-T2D": "finn-b-T2D_assoc.csv",
    "Sakaue2021": "ebi-a-GCST90018926_assoc.csv",
    "Xue2018": "ebi-a-GCST006867_assoc.csv",
    "DIAMANTE2017": "ieu-a-23_raw_assoc.csv",
    "DIAMANTE2022_EUR": "DIAMANTE2022_EUR_assoc.csv",
    "T2DGGI2023_EUR": "T2DGGI2023_EUR_assoc.csv",
}


def load_outcome(path):
    d = pd.read_csv(path)
    cols = {c.lower(): c for c in d.columns}
    def col(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None
    snp = col("rsid", "snp", "id")
    ea = col("ea", "effect_allele", "alt", "a1")
    nea = col("nea", "other_allele", "ref", "a2")
    beta = col("beta", "es")
    se = col("se", "sebeta")
    p = col("p", "pval")
    eaf = col("eaf", "af", "af_alt")
    n = col("n", "samplesize", "ss")
    out = pd.DataFrame({
        "SNP": d[snp].astype(str), "ea": d[ea].astype(str).str.upper(), "nea": d[nea].astype(str).str.upper(),
        "beta": pd.to_numeric(d[beta], errors="coerce"), "se": pd.to_numeric(d[se], errors="coerce"),
        "p": pd.to_numeric(d[p], errors="coerce"),
        "eaf": pd.to_numeric(d[eaf], errors="coerce") if eaf else np.nan,
        "n": pd.to_numeric(d[n], errors="coerce") if n else np.nan,
    })
    return out.dropna(subset=["beta", "se", "p"])


def ivw(d):
    w = 1 / d["rse"] ** 2
    est = (w * d["ratio"]).sum() / w.sum()
    se = np.sqrt(1 / w.sum())
    Q = (w * (d["ratio"] - est) ** 2).sum()
    df = len(d) - 1
    return est, se, 2 * stats.norm.sf(abs(est / se)), Q, df, stats.chi2.sf(Q, df) if df > 0 else np.nan


def egger(d):
    w = (1 / d["sy"] ** 2).to_numpy()
    X = np.column_stack([np.ones(len(d)), d["bx"].to_numpy()])
    y = d["by"].to_numpy()
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    resid = y - X @ beta
    sig2 = np.sum(w * resid ** 2) / (len(d) - 2)
    cov = np.linalg.inv(X.T @ (X * w[:, None])) * sig2
    se = np.sqrt(np.diag(cov))
    return beta[0], beta[1], se[0], se[1], 2 * stats.t.sf(abs(beta[0] / se[0]), len(d) - 2), 2 * stats.t.sf(abs(beta[1] / se[1]), len(d) - 2)


def wmedian(d):
    order = np.argsort(d["ratio"].to_numpy())
    r = d["ratio"].to_numpy()[order]
    w = (1 / d["rse"] ** 2).to_numpy()[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= w.sum()
    return float(np.interp(0.5, cw, r))


def main():
    exp = pd.read_csv(EXPOSURE, low_memory=False)
    exp["SNP"] = exp["SNP"].astype(str)
    leads = pd.read_csv(LEADS)
    leads["lead"] = leads["lead"].astype(str)
    exp = exp[exp["SNP"].isin(set(leads["lead"]))].drop_duplicates("SNP")
    rows = []
    for name, fn in OUTCOMES.items():
        path = os.path.join(PREP, fn)
        if not os.path.exists(path):
            continue
        out = load_outcome(path)
        m = exp.merge(out, on="SNP", suffixes=("_exp", "_out"))
        keep = []
        for _, r in m.iterrows():
            ea, oa = str(r["effect_allele"]).upper(), str(r["other_allele"]).upper()
            eo, oo = str(r["ea"]), str(r["nea"])
            pair = {ea, oa}
            if pair == {"A", "T"} or pair == {"C", "G"}:
                eaf = r.get("eaf_out", np.nan)
                if pd.isna(eaf) or 0.42 <= float(eaf) <= 0.58:
                    continue
            if ea == eo and oa == oo:
                b = r["beta_out"]
            elif ea == oo and oa == eo:
                b = -r["beta_out"]
            else:
                continue
            keep.append((r["SNP"], r["beta_exp"], r["se_exp"], b, r["se_out"]))
        d = pd.DataFrame(keep, columns=["SNP", "bx", "sx", "by", "sy"]).dropna()
        d = d[(d["sx"] > 0) & (d["sy"] > 0)]
        d["ratio"] = d["by"] / d["bx"]
        d["rse"] = d["sy"] / d["bx"].abs()
        d["F"] = (d["bx"] / d["sx"]) ** 2
        od = os.path.join(OUT, name)
        os.makedirs(od, exist_ok=True)
        d.to_csv(os.path.join(od, "instruments.csv"), index=False)
        if len(d) < 2:
            rows.append(dict(outcome=name, n=len(d), ivw_or=np.nan, ivw_lci=np.nan, ivw_uci=np.nan,
                             ivw_p=np.nan, q_p=np.nan, egger_intercept_p=np.nan, wm_or=np.nan, wm_p=np.nan))
            continue
        est, se, p, Q, df, qp = ivw(d)
        line = [f"{name}: {len(d)} instruments", d.to_string(index=False), "",
                f"IVW OR={np.exp(est):.3f} ({np.exp(est-1.96*se):.3f}-{np.exp(est+1.96*se):.3f}), P={p:.4g}",
                f"Cochran Q={Q:.3f}, df={df}, P={qp:.4g}"]
        it = ip = np.nan
        wm = wm_p = np.nan
        if len(d) >= 3:
            it, sl, it_se, sl_se, ip, sl_p = egger(d)
            line.append(f"MR-Egger slope={sl:.4f} (P={sl_p:.4g}); intercept={it:.4f} (P={ip:.4g})")
            wm = wmedian(d)
            # simple weighted-median SE via bootstrap omitted; report point estimate only
            line.append(f"Weighted median={wm:.4f}")
        with open(os.path.join(od, "summary.txt"), "w") as f:
            f.write("\n".join(line) + "\n")
        rows.append(dict(outcome=name, n=len(d), ivw_or=np.exp(est), ivw_lci=np.exp(est-1.96*se),
                         ivw_uci=np.exp(est+1.96*se), ivw_p=p, q_p=qp,
                         egger_intercept_p=ip, wm_or=np.exp(wm) if np.isfinite(wm) else np.nan,
                         wm_p=wm_p))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "mr_multi_summary.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
