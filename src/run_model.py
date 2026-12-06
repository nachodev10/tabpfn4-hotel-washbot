"""Fit one model on 2015-16 arrivals, predict cancellation probability for 2017 arrivals.
Usage: python src/run_model.py --model {logreg|lgbm|v3.5|v4} [--drop country] [--extra eng] [--drop-calendar]
Appends to results/runs.csv and saves results/pred_<name>.npy"""
import argparse, os, time, json, platform, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from prepare import load, FEATURES, CAT
from features import add_features, ENGINEERED, CALENDAR
os.makedirs("results", exist_ok=True)

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--drop", default=""); ap.add_argument("--numeric-cats", default="", help="categoricals passed as plain numbers to TabPFN")
ap.add_argument("--extra", default="", help="eng = add features.ENGINEERED (trend + group-block features)")
ap.add_argument("--drop-calendar", action="store_true", help="drop arrival week/month/day-of-month (seasonality that drifts between years)")
a = ap.parse_args()
drop = a.drop.split(",") + (CALENDAR if a.drop_calendar else [])
feats = [f for f in FEATURES if f not in drop] + (ENGINEERED if a.extra == "eng" else [])
cats = [c for c in CAT if c in feats]
tr, te = load()
if a.extra == "eng": tr, te = add_features(tr, te)
Xtr, ytr, Xte, yte = tr[feats], tr.is_canceled.values, te[feats], te.is_canceled.values
name = a.model + (f"_no-{a.drop}" if a.drop else "") + (f"_num-{a.numeric_cats}" if a.numeric_cats else "") + ("_eng" if a.extra == "eng" else "") + ("_nocal" if a.drop_calendar else "")
t0 = time.time()
if a.model == "logreg":
    from sklearn.pipeline import make_pipeline; from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler; from sklearn.linear_model import LogisticRegression
    num = [f for f in feats if f not in cats]
    m = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
                                              (StandardScaler(), num)), LogisticRegression(max_iter=2000, C=1.0))
elif a.model == "lgbm":
    import lightgbm as lgb
    Xtr = Xtr.copy(); Xte = Xte.copy()
    for c in cats: Xtr[c] = Xtr[c].astype("category"); Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
    m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
else:
    from tabpfn_client import TabPFNClassifier
    m = TabPFNClassifier(model_path=f"{a.model}_default", categorical_features_indices=[feats.index(c) for c in cats if c not in a.numeric_cats.split(",")])
m.fit(Xtr, ytr); t_fit = time.time() - t0
t1 = time.time(); p = m.predict_proba(Xte)[:, 1]; t_pred = time.time() - t1
np.save(f"results/pred_{name}.npy", p)
row = dict(model=name, n_train=len(Xtr), n_test=len(Xte), roc_auc=roc_auc_score(yte, p), log_loss=log_loss(yte, p),
           brier=brier_score_loss(yte, p), fit_s=round(t_fit, 1), predict_s=round(t_pred, 1),
           hardware=("Prior Labs API" if a.model.startswith("v") else f"{platform.machine()} {os.cpu_count()} vCPU"))
print(json.dumps(row))
pd.DataFrame([row]).to_csv("results/runs.csv", mode="a", header=not os.path.exists("results/runs.csv"), index=False)
