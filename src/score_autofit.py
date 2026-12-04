"""Add Autofit's 2017 predictions (autofit/pred_2017_autofit.csv, from `autofit predict`) to results/runs.csv."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
if os.path.exists("autofit/pred_2017_autofit.csv"):
    p = pd.read_csv("autofit/pred_2017_autofit.csv").proba_1.values
    y = pd.read_csv("autofit/test_2017_labels.csv").is_canceled.values
    np.save("results/pred_autofit.npy", p)
    r = pd.read_csv("results/runs.csv"); r = r[r.model != "autofit"]
    row = dict(model="autofit", n_train=78703, n_test=len(y), roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, p),
               brier=brier_score_loss(y, p), fit_s=np.nan, predict_s=18.8, hardware="Prior Labs API (Autofit pipeline)")
    pd.concat([r, pd.DataFrame([row])]).to_csv("results/runs.csv", index=False)
