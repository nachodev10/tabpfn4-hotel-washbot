"""WashBot: the nightly revenue-management report a hotel would actually read.

    python src/washbot.py --history data/history.csv --on-books data/on_books.csv --out report.md

history.csv : past bookings with known outcome (is_canceled), same columns as the Hotel Booking Demand data
on_books.csv: bookings not yet arrived (outcome unknown)
Output: per hotel x arrival day -> bookings on the books, expected cancellations (wash), recommended
overbooking with a ~10% walk risk, and the 20 bookings most worth a reminder call / deposit request.
Models: --model ensemble (default) = equal-weight mean of three TabPFN-4 views: the Autofit pipeline,
TabPFN-4 without calendar-position columns (they overfit seasonality that drifts) and TabPFN-4 with
trend + group-block features (src/features.py). Best 2017 log loss and AUC, near-zero wash bias.
--model autofit = the pipeline Autofit built (session 6812c8, saved in autofit/model/),
served with `autofit predict` (needs the Autofit CLI + TABPFN_TOKEN, no Claude Code, no LLM call);
--model v4 = TabPFN-4 default refit on --history through the Prior Labs API; --model lgbm runs offline."""
import argparse, os, subprocess, tempfile, numpy as np, pandas as pd
from scipy.stats import norm
import prepare
from features import add_features, ENGINEERED, CALENDAR

def features(df, vocab=None):
    d = df.copy()
    d["arrival_month"] = d.arrival_date_month.map(prepare.MONTHS)
    d["arrival_date"] = pd.to_datetime(dict(year=d.arrival_date_year, month=d.arrival_month, day=d.arrival_date_day_of_month))
    d["arrival_week"], d["arrival_dom"] = d.arrival_date_week_number, d.arrival_date_day_of_month
    d["arrival_dow"] = d.arrival_date.dt.dayofweek
    d["booking_date"] = d.arrival_date - pd.to_timedelta(d.lead_time, unit="D")
    d["booking_dow"] = d.booking_date.dt.dayofweek
    d["children"] = d.children.fillna(0); d["hotel_name"] = d.hotel
    vocab = vocab or {c: pd.Index(d[c].astype(str).unique()) for c in prepare.CAT}
    for c in prepare.CAT: d[c] = vocab[c].get_indexer(d[c].astype(str))
    return d, vocab

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True); ap.add_argument("--on-books", required=True)
    ap.add_argument("--out", default="report.md"); ap.add_argument("--model", default="ensemble", choices=["ensemble", "autofit", "v4", "v3.5", "lgbm"])
    ap.add_argument("--autofit-session", default="6812c8"); ap.add_argument("--autofit-root", default="autofit/model")
    ap.add_argument("--walk-risk", type=float, default=0.10)
    a = ap.parse_args()
    raw = pd.read_csv(a.on_books)
    h, vocab = features(pd.read_csv(a.history)); f, _ = features(raw, vocab)
    F = prepare.FEATURES; cat_idx = [F.index(c) for c in prepare.CAT]
    def autofit_probs():
        from prepare_autofit import to_autofit
        with tempfile.TemporaryDirectory() as t:
            inp, out = os.path.join(t, "on_books.csv"), os.path.join(t, "pred.csv")
            to_autofit(raw).to_csv(inp, index=False)
            subprocess.run(["autofit", "predict", inp, "-s", a.autofit_session, "--session-root", a.autofit_root, "-o", out], check=True)
            return pd.read_csv(out).proba_1.values

    def tabpfn_probs(feats, model="v4"):
        from tabpfn_client import TabPFNClassifier
        X, Z = (add_features(h, f) if set(ENGINEERED) & set(feats) else (h, f))
        m = TabPFNClassifier(model_path=f"{model}_default", categorical_features_indices=[feats.index(c) for c in prepare.CAT if c in feats])
        m.fit(X[feats], X.is_canceled)
        return m.predict_proba(Z[feats])[:, 1]

    if a.model == "ensemble":
        base = [c for c in F if c != "country"]  # country is a suspected leak (see README)
        no_cal = [c for c in base if c not in CALENDAR]                      # calendar columns drift between years
        trend = [c for c in base if c != "arrival_week"] + ENGINEERED       # Autofit features, one call
        f["p_cancel"] = np.mean([autofit_probs(), tabpfn_probs(no_cal), tabpfn_probs(trend)], axis=0)
    elif a.model == "autofit":
        f["p_cancel"] = autofit_probs()
    elif a.model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, verbose=-1)
        m.fit(h[F], h.is_canceled, categorical_feature=cat_idx)
        f["p_cancel"] = m.predict_proba(f[F])[:, 1]
    else:
        f["p_cancel"] = tabpfn_probs(F, a.model)
    g = f.assign(v=f.p_cancel * (1 - f.p_cancel)).groupby(["hotel_name", "arrival_date"]).agg(
        on_books=("p_cancel", "size"), expected_cancellations=("p_cancel", "sum"), var=("v", "sum"))
    g["overbook_by"] = np.floor(np.maximum(0, g.expected_cancellations + norm.ppf(a.walk_risk) * np.sqrt(g["var"]))).astype(int)
    g = g.drop(columns="var").round(1).reset_index()
    calls = f.nlargest(20, "p_cancel")
    lines = [f"# WashBot report ({a.model})", "", f"{len(f)} bookings on the books, "
             f"{f.p_cancel.sum():.0f} expected to cancel ({100*f.p_cancel.mean():.1f}%).", "",
             "## Next 14 arrival days", "", g.groupby("hotel_name").head(14).to_markdown(index=False), "",
             "## Call list: 20 bookings most likely to cancel", "",
             calls.assign(arrival=calls.arrival_date.dt.date)[["hotel_name", "arrival", "lead_time", "adr", "p_cancel"]]
             .round(2).to_markdown(index=False)]
    open(a.out, "w").write("\n".join(lines)); g.to_csv(a.out.replace(".md", ".csv"), index=False)
    print(f"wrote {a.out}")

if __name__ == "__main__":
    main()
