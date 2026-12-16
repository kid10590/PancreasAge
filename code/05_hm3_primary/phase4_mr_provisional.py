#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
from scipy import stats

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
EXP = os.path.join(PKG, "07_mr/regenie/apag_exposure_for_mr.csv.gz")
LEADS = os.path.join(PKG, "gwas_regenie_results/regenie_lead_loci.csv")
OLD_OUT = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1013/07_mr/regenie/finn-b-T2D/mr_harmonised_data_finn-b-T2D.csv"
OUT = os.path.join(PKG, "07_mr/regenie/provisional_finn-b-T2D_5leads")
os.makedirs(OUT, exist_ok=True)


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
    exp = pd.read_csv(EXP, low_memory=False)
    exp["SNP"] = exp["SNP"].astype(str)
    leads = pd.read_csv(LEADS)
    leads["lead"] = leads["lead"].astype(str)
    out = pd.read_csv(OLD_OUT)
    out["SNP"] = out["SNP"].astype(str)
    m = exp[exp["SNP"].isin(set(leads["lead"]))].merge(
        out[["SNP", "beta.outcome", "se.outcome", "effect_allele.outcome", "other_allele.outcome"]], on="SNP")
    rows = []
    for _, r in m.iterrows():
        ea, oa = str(r["effect_allele"]), str(r["other_allele"])
        eo, oo = str(r["effect_allele.outcome"]), str(r["other_allele.outcome"])
        if ea == eo and oa == oo:
            b = r["beta"]
        elif ea == oo and oa == eo:
            b = -r["beta"]
        else:
            continue
        rows.append((r["SNP"], b, r["se"], r["beta.outcome"], r["se.outcome"]))
    d = pd.DataFrame(rows, columns=["SNP", "bx", "sx", "by", "sy"])
    d["ratio"] = d["by"] / d["bx"]
    d["rse"] = d["sy"] / d["bx"].abs()
    d["F"] = (d["bx"] / d["sx"]) ** 2
    d.to_csv(os.path.join(OUT, "instruments.csv"), index=False)
    est, se, p, Q, df, qp = ivw(d)
    lines = [
        "PROVISIONAL MR: new APAG exposure + old FinnGen finn-b-T2D outcome",
        "Not an independent new outcome dataset; OpenGWAS extraction timed out and FinnGen R12 download was incomplete.",
        f"Overlapping new full-sample lead instruments: {len(d)}",
        d.to_string(index=False),
        "",
        f"IVW logOR={est:.4f}, SE={se:.4f}, OR={np.exp(est):.3f} "
        f"(95% CI {np.exp(est - 1.96 * se):.3f}-{np.exp(est + 1.96 * se):.3f}), P={p:.4g}",
        f"Cochran Q={Q:.3f}, df={df}, P={qp:.4g}",
    ]
    if len(d) >= 3:
        it, sl, it_se, sl_se, it_p, sl_p = egger(d)
        lines.append(f"MR-Egger slope={sl:.4f} (SE {sl_se:.4f}, P={sl_p:.4g}); intercept={it:.4f} (SE {it_se:.4f}, P={it_p:.4g})")
        lines.append(f"Weighted median={wmedian(d):.4f}")
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
