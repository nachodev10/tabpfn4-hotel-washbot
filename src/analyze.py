"""Turn predictions into revenue-management decisions and score them on 2017 arrivals.
1) Daily wash forecast: expected cancellations per hotel x arrival day = sum of booking probabilities.
2) Overbooking: per hotel-day, sell k extra rooms, k = 10th percentile of predicted cancellations
   (normal approx. of the Poisson-binomial) -> ~10% chance a guest is walked. Scored as rooms re-sold
   (min(k, actual cancellations)) vs guests walked (max(0, k - actual)). Arrival-day view, stay length ignored.
3) Call list: top 10% highest-risk bookings -> share that really cancel.
Baseline for 1-2: 'rate' = cancellation rate of the same hotel x arrival month x market segment in 2015-16."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import norm
from prepare import load
tr, te = load()
runs = pd.read_csv("results/runs.csv").drop_duplicates("model", keep="last")
key = ["hotel", "arrival_month", "market_segment"]
rate = tr.groupby(key).is_canceled.mean().rename("p_rate")
te = te.join(rate, on=key); te["p_rate"] = te.p_rate.fillna(tr.is_canceled.mean())
preds = {"rate baseline": te.p_rate.values}
for m in runs.model: preds[m] = np.load(f"results/pred_{m}.npy")
# WashBot default: equal-weight mean of three TabPFN-4 views (Autofit pipeline, no-calendar, trend features)
ENS = ["autofit", "v4_no-country_nocal", "v4_no-country,arrival_week_eng"]
if all(m in preds for m in ENS):
    from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
    p = np.mean([preds[m] for m in ENS], axis=0); preds["ensemble"] = p; y = te.is_canceled.values
    np.save("results/pred_ensemble.npy", p)
    runs = pd.concat([runs[runs.model != "ensemble"], pd.DataFrame([dict(model="ensemble", n_train=len(tr), n_test=len(te),
        roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, p), brier=brier_score_loss(y, p),
        hardware="Prior Labs API (Autofit + 2 TabPFN-4 calls)")])], ignore_index=True)
rows = []
for name, p in preds.items():
    d = te.assign(p=p, v=p * (1 - p))
    g = d.groupby(["hotel_name", "arrival_date"]).agg(actual=("is_canceled", "sum"), exp=("p", "sum"), var=("v", "sum"))
    k = np.floor(np.maximum(0, g.exp + norm.ppf(0.10) * np.sqrt(g["var"]))).astype(int)
    resold = np.minimum(k, g.actual).sum(); walked = np.maximum(0, k - g.actual).sum()
    top = d.nlargest(int(0.1 * len(d)), "p")
    rows.append(dict(model=name, wash_mae=(g.exp - g.actual).abs().mean(), wash_bias=(g.exp - g.actual).mean(),
                     rooms_resold=int(resold), guests_walked=int(walked),
                     walk_days_pct=100 * (k > g.actual).mean(), top10_precision=top.is_canceled.mean()))
    if name in ("rate baseline", "v4", "autofit", "ensemble"): g.to_csv(f"results/daily_wash_{name.replace(' ', '_')}.csv")
dec = pd.DataFrame(rows)
out = runs.merge(dec, on="model", how="outer")
out.to_csv("results/summary.csv", index=False); print(out.round(3).to_string())
# plot: daily wash forecast, City Hotel, Jan-Aug 2017
if "v4" in preds and "autofit" in preds and "ensemble" in preds:
    plt.figure(figsize=(11, 4))
    for name, ls in (("ensemble", "-"), ("autofit", "-."), ("v4", "--"), ("rate baseline", ":")):
        g = pd.read_csv(f"results/daily_wash_{name.replace(' ', '_')}.csv", parse_dates=["arrival_date"])
        g = g[g.hotel_name == "City Hotel"].set_index("arrival_date")
        if name == "ensemble": plt.plot(g.actual.rolling(7).mean(), "k", lw=1.5, label="actual cancellations (7-day avg)")
        lab = {"ensemble": "WashBot ensemble (3 TabPFN-4 views)", "autofit": "Autofit (TabPFN-4 pipeline, no country)", "v4": "TabPFN-4 default", "rate baseline": "historical rate"}[name]
        plt.plot(g.exp.rolling(7).mean(), ls, label=f"forecast: {lab}")
    plt.ylabel("cancelled arrivals per day"); plt.title("City Hotel, 2017 arrivals: daily wash forecast"); plt.legend()
    plt.tight_layout(); plt.savefig("results/wash_forecast.png", dpi=150)
