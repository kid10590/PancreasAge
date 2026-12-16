#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
from scipy import stats

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
EXPOSURE = os.path.join(PKG, "07_mr/regenie/apag_exposure_for_mr.csv.gz")
OLD = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1013/07_mr/regenie"
OUT = os.path.join(PKG, "07_mr/regenie")


def ivw(b, se):
    w = 1 / se**2
    est = np.sum(w * b) / np.sum(w)
    se_est = np.sqrt(1 / np.sum(w))
    Q = np.sum(w * (b - est) ** 2)
    df = len(b) - 1
    p = 2 * stats.norm.sf(abs(est / se_est))
    qp = stats.chi2.sf(Q, df) if df > 0 else np.nan
    return est, se_est, p, Q, df, qp


def egger(bx, by, sx, sy):
    w = 1 / sy**2
    X = np.column_stack([np.ones(len(bx)), bx])
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * by))
    resid = by - X @ beta
    sigma2 = np.sum(w * resid**2) / (len(bx) - 2)
    cov = np.linalg.inv(X.T @ (X * w[:, None])) * sigma2
    se = np.sqrt(np.diag(cov))
    p_slope = 2 * stats.t.sf(abs(beta[1] / se[1]), len(bx) - 2)
    p_int = 2 * stats.t.sf(abs(beta[0] / se[0]), len(bx) - 2)
    return beta[1], se[1], p_slope, beta[0], se[0], p_int


def run(outcome_csv, tag):
    exp = pd.read_csv(EXPOSURE, low_memory=False)
    exp["SNP"] = exp["SNP"].astype(str)
    out = pd.read_csv(outcome_csv)
    out["SNP"] = out["SNP"].astype(str)
    m = exp.merge(out[["SNP", "beta.outcome", "se.outcome", "effect_allele.outcome",
                       "other_allele.outcome", "pval.outcome", "samplesize.outcome"]], on="SNP")
    keep = []
    for _, r in m.iterrows():
        ea = str(r["effect_allele"]); oa = str(r["other_allele"])
        eo = str(r["effect_allele.outcome"]); oo = str(r["other_allele.outcome"])
        if ea == eo and oa == oo:
            b = r["beta"]
        elif ea == oo and oa == eo:
            b = -r["beta"]
        else:
            continue
        keep.append((r["SNP"], b, r["se"], r["beta.outcome"], r["se.outcome"],
                     r["pval.outcome"], r["samplesize.outcome"]))
    d = pd.DataFrame(keep, columns=["SNP", "bx", "sx", "by", "sy", "pout", "nout"])
    d["ratio"] = d["by"] / d["bx"]
    d["ratio_se"] = d["sy"] / d["bx"].abs()
    d["F"] = (d["bx"] / d["sx"]) ** 2
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    d.to_csv(os.path.join(OUT, tag, "mr_instruments.csv"), index=False)
    if len(d) < 2:
        print(tag, "too few overlapping instruments:", len(d))
        return
    est, se, p, Q, df, qp = ivw(d["ratio"].values, d["ratio_se"].values)
    lines = [f"Outcome: {tag}", f"Overlapping instruments: {len(d)}", d.to_string(index=False), "",
             f"IVW: logOR={est:.4f}, SE={se:.4f}, OR={np.exp(est):.3f} "
             f"(95% CI {np.exp(est-1.96*se):.3f}-{np.exp(est+1.96*se):.3f}), P={p:.4g}",
             f"Cochran Q={Q:.3f}, df={df}, P={qp:.4g}"]
    if len(d) >= 3:
        eb, es, ep, it, ise, ip = egger(d["bx"].values, d["by"].values, d["sx"].values, d["sy"].values)
        lines.append(f"MR-Egger slope={eb:.4f}, SE={es:.4f}, P={ep:.4g}; intercept={it:.4f}, P={ip:.4g}")
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, tag, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    run(os.path.join(OLD, "finn-b-T2D", "mr_harmonised_data_finn-b-T2D.csv"), "overlap_finn-b-T2D")
    run(os.path.join(OLD, "ieu-a-23", "mr_harmonised_data_ieu-a-23.csv"), "overlap_ieu-a-23")
