#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
OUT = os.path.join(PKG, "15_external_validation")
os.makedirs(OUT, exist_ok=True)

FILES = {
    "SYSUFAH-healthy (n=1053)": os.path.join(PKG, "infer_cv", "predictions_ext_part1.csv"),
    "SYSUFAH-dose (n=210)": os.path.join(PKG, "infer_cv", "predictions_ext_part3.csv"),
    "SYSUFAH-obesity (n=199)": os.path.join(PKG, "ext199_rerun", "predictions_ext199_avg.csv"),
}


def load(p):
    d = pd.read_csv(p)
    if "age_pred_raw" in d.columns:
        d = d.rename(columns={"age_gt": "age", "age_pred_raw": "raw", "age_pred_bc": "corrected"})
    else:
        d = d.rename(columns={"age_gt": "age", "pred_raw": "raw", "pred_bc": "corrected"})
    return d[["age", "raw", "corrected"]].dropna()


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    mae = np.mean(np.abs(p - y))
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    r = np.corrcoef(y, p)[0, 1]
    slope, intercept = np.polyfit(p, y, 1)
    return dict(n=len(y), mae=mae, r2=r2, pearson_r=r, calib_slope=slope, calib_intercept=intercept)


def r2_model(y, X):
    m = LinearRegression().fit(X, y)
    return m.score(X, y)


def main():
    rows = []
    lines = []
    for tag, path in FILES.items():
        d = load(path)
        y = d["age"].to_numpy()
        raw = d["raw"].to_numpy()
        corr = d["corrected"].to_numpy()
        mr = metrics(y, raw)
        mc = metrics(y, corr)
        row = dict(cohort=tag, n=len(d))
        for k, v in mr.items():
            row["raw_" + k] = v
        for k, v in mc.items():
            row["corrected_" + k] = v
        row["r2_corrected_vs_age"] = np.corrcoef(corr, y)[0, 1] ** 2
        row["r2_raw_vs_age"] = np.corrcoef(raw, y)[0, 1] ** 2

        idx = np.arange(len(d))
        tr, te = train_test_split(idx, test_size=0.5, random_state=20261202)
        m_raw = LinearRegression().fit(raw[tr].reshape(-1, 1), y[tr])
        pred_raw = m_raw.predict(raw[te].reshape(-1, 1))
        m_raw_age = LinearRegression().fit(np.column_stack([raw[tr], y[tr]]), y[tr])
        pred_raw_age = m_raw_age.predict(np.column_stack([raw[te], y[te]]))
        row["split_raw_only_mae"] = np.mean(np.abs(pred_raw - y[te]))
        row["split_raw_only_r"] = np.corrcoef(pred_raw, y[te])[0, 1]
        row["split_raw_plus_age_mae"] = np.mean(np.abs(pred_raw_age - y[te]))
        row["split_raw_plus_age_r"] = np.corrcoef(pred_raw_age, y[te])[0, 1]
        rows.append(row)

        lines.append(f"\n=== {tag} ===")
        lines.append(f"Raw: MAE={mr['mae']:.2f}, R2={mr['r2']:.3f}, r={mr['pearson_r']:.3f}, calib slope={mr['calib_slope']:.3f}")
        lines.append(f"Corrected: MAE={mc['mae']:.2f}, R2={mc['r2']:.3f}, r={mc['pearson_r']:.3f}, calib slope={mc['calib_slope']:.3f}")
        lines.append(f"R2(corrected vs age)={row['r2_corrected_vs_age']:.3f}; R2(raw vs age)={row['r2_raw_vs_age']:.3f}")
        lines.append(f"Split-half (raw-only calibration, transportable): test MAE={row['split_raw_only_mae']:.2f}, r={row['split_raw_only_r']:.3f}")
        lines.append(f"Split-half (raw+age calibration, circular because age is a predictor): test MAE={row['split_raw_plus_age_mae']:.2f}, r={row['split_raw_plus_age_r']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "external_validation_reanalysis.csv"), index=False)
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
