#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import KFold

PKG = "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
COX = os.path.join(PKG, "14_clinical_utility", "cox")
OUT = os.path.join(PKG, "14_clinical_utility")
os.makedirs(OUT, exist_ok=True)

DISEASES = ["diabetes", "hypertension", "biliary", "dyslipidemia"]
BASE = ["age", "sex_male", "bmi", "waist", "sbp", "dbp"]
FULL = BASE + ["delta"]


def fit_cindex(df, cols, folds=5, seed=20261202):
    d = df[["time", "event"] + cols].dropna()
    cph = CoxPHFitter()
    cph.fit(d, duration_col="time", event_col="event")
    apparent = cph.concordance_index_
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    cs = []
    for tr, te in kf.split(d):
        m = CoxPHFitter()
        m.fit(d.iloc[tr], duration_col="time", event_col="event")
        risk = m.predict_partial_hazard(d.iloc[te])
        cs.append(concordance_index(d.iloc[te]["time"], -risk, d.iloc[te]["event"]))
    return apparent, float(np.mean(cs)), float(np.std(cs)), cph


def nri_5y(df, cph_base, cph_full, cuts=(0.05, 0.10)):
    d = df[["time", "event"] + BASE + ["delta"]].dropna().copy()
    t0 = 5.0
    d = d[(d["time"] >= t0) | ((d["event"] == 1) & (d["time"] < t0))].copy()
    d["y"] = ((d["event"] == 1) & (d["time"] <= t0)).astype(int)
    rb = 1 - cph_base.predict_survival_function(d[BASE], times=[t0]).iloc[0].values
    rf = 1 - cph_full.predict_survival_function(d[FULL], times=[t0]).iloc[0].values
    cb = np.digitize(rb, cuts)
    cf = np.digitize(rf, cuts)
    up_b = d["y"].sum()
    up_f = d["y"].sum()
    ev = d["y"] == 1
    ne = d["y"] == 0
    nri_e = ((cf[ev] > cb[ev]).sum() - (cf[ev] < cb[ev]).sum()) / max(ev.sum(), 1)
    nri_ne = ((cf[ne] < cb[ne]).sum() - (cf[ne] > cb[ne]).sum()) / max(ne.sum(), 1)
    return nri_e + nri_ne, len(d), int(d["y"].sum())


def dca_5y(df, cph_base, cph_full):
    d = df[["time", "event"] + BASE + ["delta"]].dropna().copy()
    t0 = 5.0
    d = d[(d["time"] >= t0) | ((d["event"] == 1) & (d["time"] < t0))].copy()
    d["y"] = ((d["event"] == 1) & (d["time"] <= t0)).astype(int)
    rb = 1 - cph_base.predict_survival_function(d[BASE], times=[t0]).iloc[0].values
    rf = 1 - cph_full.predict_survival_function(d[FULL], times=[t0]).iloc[0].values
    n = len(d)
    rows = []
    for pt in np.arange(0.02, 0.31, 0.02):
        for name, r in [("base", rb), ("full", rf)]:
            tp = ((r >= pt) & (d["y"] == 1)).sum()
            fp = ((r >= pt) & (d["y"] == 0)).sum()
            nb = tp / n - fp / n * (pt / (1 - pt))
            rows.append(dict(model=name, threshold=pt, net_benefit=nb))
    return pd.DataFrame(rows)


def main():
    rows = []
    for key in DISEASES:
        f = os.path.join(COX, f"survival_data_{key}.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, low_memory=False)
        df = df.dropna(subset=["time", "event"])
        cb, cb_cv, cb_sd, cph_b = fit_cindex(df, BASE)
        cf, cf_cv, cf_sd, cph_f = fit_cindex(df, FULL)
        nri, n5, e5 = nri_5y(df, cph_b, cph_f)
        row = dict(disease=key, n=len(df), events=int(df["event"].sum()),
                   cindex_base_apparent=cb, cindex_base_cv=cb_cv, cindex_base_cv_sd=cb_sd,
                   cindex_full_apparent=cf, cindex_full_cv=cf_cv, cindex_full_cv_sd=cf_sd,
                   delta_cindex_cv=cf_cv - cb_cv, nri_5y=nri, n_5y=n5, events_5y=e5)
        rows.append(row)
        dca = dca_5y(df, cph_b, cph_f)
        dca.to_csv(os.path.join(OUT, f"dca_5y_{key}.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "clinical_utility_cindex_nri.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
