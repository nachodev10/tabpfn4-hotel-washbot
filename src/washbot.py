"""WashBot: the nightly revenue-management report a hotel would actually read.

    python src/washbot.py --history data/history.csv --on-books data/on_books.csv --out report.md

history.csv : past bookings with known outcome (is_canceled), same columns as the Hotel Booking Demand data
on_books.csv: bookings not yet arrived (outcome unknown)
Output: per hotel x arrival day -> bookings on the books, expected cancellations (wash), recommended
overbooking with a ~10% walk risk, and the 20 bookings most worth a reminder call / deposit request.
Models: --model autofit (default) = the pipeline Autofit built (session 6812c8, saved in autofit/model/),
served with `autofit predict` (needs the Autofit CLI + TABPFN_TOKEN, no Claude Code, no LLM call);
--model v4 = TabPFN-4 default refit on --history through the Prior Labs API; --model lgbm runs offline."""
import argparse, os, subprocess, tempfile, numpy as np, pandas as pd
from scipy.stats import norm
import prepare

def features(df, vocab=None):
    d = df.copy()
    d["arrival_month"] = d.arrival_date_month.map(prepare.MONTHS)
    d["arrival_date"] = pd.to_datetime(dict(year=d.arrival_date_year, month=d.arrival_month, day=d.arrival_date_day_of_month))
    d["arrival_week"], d["arrival_dom"] = d.arrival_date_week_number, d.arrival_date_day_of_month
    d["arrival_dow"] = d.arrival_date.dt.dayofweek
    d["booking_dow"] = (d.arrival_date - pd.to_timedelta(d.lead_time, unit="D")).dt.dayofweek
    d["children"] = d.children.fillna(0); d["hotel_name"] = d.hotel
    vocab = vocab or {c: pd.Index(d[c].astype(str).unique()) for c in prepare.CAT}
    for c in prepare.CAT: d[c] = vocab[c].get_indexer(d[c].astype(str))
    return d, vocab

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True); ap.add_argument("--on-books", required=True)
    ap.add_argument("--out", default="report.md"); ap.add_argument("--model", default="autofit", choices=["autofit", "v4", "v3.5", "lgbm"])
    ap.add_argument("--autofit-session", default="6812c8"); ap.add_argument("--autofit-root", default="autofit/model")
    ap.add_argument("--walk-risk", type=float, default=0.10)
    a = ap.parse_args()
    raw = pd.read_csv(a.on_books)
    h, vocab = features(pd.read_csv(a.history)); f, _ = features(raw, vocab)
    F = prepare.FEATURES; cat_idx = [F.index(c) for c in prepare.CAT]
    if a.model == "autofit":
        from prepare_autofit import to_autofit
        with tempfile.TemporaryDirectory() as t:
            inp, out = os.path.join(t, "on_books.csv"), os.path.join(t, "pred.csv")
            to_autofit(raw).to_csv(inp, index=False)
            subprocess.run(["autofit", "predict", inp, "-s", a.autofit_session, "--session-root", a.autofit_root, "-o", out], check=True)
            f["p_cancel"] = pd.read_csv(out).proba_1.values
    elif a.model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, verbose=-1)
        m.fit(h[F], h.is_canceled, categorical_feature=cat_idx)
    else:
        from tabpfn_client import TabPFNClassifier
        m = TabPFNClassifier(model_path=f"{a.model}_default", categorical_features_indices=cat_idx)
        m.fit(h[F], h.is_canceled)
    if a.model != "autofit":
        f["p_cancel"] = m.predict_proba(f[F])[:, 1]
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
