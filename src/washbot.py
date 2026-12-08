"""WashBot: the nightly revenue-management report a hotel would actually read.

    TABPFN_TOKEN=... PYTHONPATH=src python src/washbot.py --history demo/history.csv --on-books demo/on_books.csv --out report.md

history.csv : past bookings with known outcome (is_canceled), same columns as the Hotel Booking Demand data
on_books.csv: bookings not yet arrived (outcome unknown)
Output: per hotel x arrival day -> bookings on the books, expected cancellations (wash), recommended
overbooking with a ~10% walk risk, and the bookings most worth a reminder call / deposit request.
Also writes <out>.csv (the daily table) and <out>_bookings.csv (every booking, each view's probability).

Models:
  --model ensemble (default) = equal-weight mean of three TabPFN-4 views: the Autofit pipeline,
      TabPFN-4 without calendar-position columns (they overfit seasonality that drifts) and TabPFN-4 with
      trend + group-block features (src/features.py). Best 2017 log loss and AUC, near-zero wash bias.
  --model autofit  = the pipeline Autofit built (session 6812c8, saved in autofit/model/), served with
      `autofit predict`. Needs the Autofit CLI + TABPFN_TOKEN. No Claude Code, no LLM call.
  --model v4 | v3.5 = TabPFN default refit on --history through the Prior Labs API; --model lgbm runs offline.

No silent fallback: if a view cannot run (no token, no Autofit CLI, an API error), WashBot stops with a
clear message and a non-zero exit code instead of publishing a report from fewer models.
"""
import argparse, hashlib, os, shutil, subprocess, sys, tempfile, numpy as np, pandas as pd
from scipy.stats import norm
import prepare
from features import add_features, ENGINEERED, CALENDAR

API_MODELS = {"ensemble", "autofit", "v4", "v3.5"}
VIEW_NAMES = {"autofit": "Autofit pipeline", "nocal": "TabPFN-4, no calendar columns",
              "trend": "TabPFN-4, trend + group features"}


def die(msg):
    print(f"washbot: error: {msg}", file=sys.stderr)
    sys.exit(2)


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


def check_probs(p, n, view):
    p = np.asarray(p, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        die(f"view '{view}' returned invalid probabilities (shape {p.shape}, expected ({n},)); not publishing a report.")
    return p


def main():
    ap = argparse.ArgumentParser(description="Nightly hotel wash forecast + overbooking report (TabPFN-4).")
    ap.add_argument("--history", required=True, help="past bookings with is_canceled")
    ap.add_argument("--on-books", required=True, help="bookings not yet arrived")
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--model", default="ensemble", choices=["ensemble", "autofit", "v4", "v3.5", "lgbm"])
    ap.add_argument("--autofit-session", default="6812c8"); ap.add_argument("--autofit-root", default="autofit/model")
    ap.add_argument("--walk-risk", type=float, default=0.10, help="accepted risk of walking a guest per hotel-night")
    ap.add_argument("--days", type=int, default=14, help="arrival days per hotel shown in the report")
    ap.add_argument("--cache-dir", default=None,
                    help="optional: reuse each view's predictions for identical inputs (saves API tokens on reruns)")
    a = ap.parse_args()

    # Preflight: fail before any billed call if something the chosen model needs is missing.
    if a.model in API_MODELS and not os.environ.get("TABPFN_TOKEN"):
        die("TABPFN_TOKEN is not set. Get a token at https://platform.priorlabs.ai and export it "
            "(in GitHub Actions: add a repository secret named TABPFN_TOKEN).")
    if a.model in {"ensemble", "autofit"}:
        if not shutil.which("autofit"):
            die("the Autofit CLI is not on PATH. Install it with: "
                "uv tool install git+https://github.com/PriorLabs/autofit@v0.1.1")
        if not os.path.exists(os.path.join(a.autofit_root, a.autofit_session, "model.pkl")):
            die(f"no saved Autofit model at {a.autofit_root}/{a.autofit_session}/model.pkl")

    raw = pd.read_csv(a.on_books)
    h, vocab = features(pd.read_csv(a.history)); f, _ = features(raw, vocab)
    F = prepare.FEATURES; cat_idx = [F.index(c) for c in prepare.CAT]
    key = hashlib.sha1(open(a.history, "rb").read() + open(a.on_books, "rb").read()).hexdigest()[:16]

    def cached(view, fn):
        path = a.cache_dir and os.path.join(a.cache_dir, f"{view}_{key}.npy")
        if path and os.path.exists(path):
            print(f"[{view}] reusing cached predictions {path}"); return check_probs(np.load(path), len(f), view)
        print(f"[{view}] predicting {len(f)} bookings ...", flush=True)
        try:
            p = check_probs(fn(), len(f), view)
        except SystemExit:
            raise
        except Exception as e:  # surface the real cause, never fall back to fewer models
            die(f"view '{view}' failed: {type(e).__name__}: {e}")
        if path: os.makedirs(a.cache_dir, exist_ok=True); np.save(path, p)
        return p

    def autofit_probs():
        from prepare_autofit import to_autofit
        with tempfile.TemporaryDirectory() as t:
            inp, out = os.path.join(t, "on_books.csv"), os.path.join(t, "pred.csv")
            to_autofit(raw).to_csv(inp, index=False)
            r = subprocess.run(["autofit", "predict", inp, "-s", a.autofit_session, "--session-root", a.autofit_root, "-o", out])
            if r.returncode != 0:
                raise RuntimeError(f"`autofit predict` exited with code {r.returncode}")
            return pd.read_csv(out).proba_1.values

    def tabpfn_probs(feats, model="v4"):
        from tabpfn_client import TabPFNClassifier
        X, Z = (add_features(h, f) if set(ENGINEERED) & set(feats) else (h, f))
        m = TabPFNClassifier(model_path=f"{model}_default", categorical_features_indices=[feats.index(c) for c in prepare.CAT if c in feats])
        m.fit(X[feats], X.is_canceled)
        return m.predict_proba(Z[feats])[:, 1]

    views = {}
    if a.model == "ensemble":
        base = [c for c in F if c != "country"]  # country is a suspected leak (see README)
        no_cal = [c for c in base if c not in CALENDAR]                      # calendar columns drift between years
        trend = [c for c in base if c != "arrival_week"] + ENGINEERED       # Autofit features, one call
        views["autofit"] = cached("autofit", autofit_probs)
        views["nocal"] = cached("nocal", lambda: tabpfn_probs(no_cal))
        views["trend"] = cached("trend", lambda: tabpfn_probs(trend))
        f["p_cancel"] = np.mean(list(views.values()), axis=0)
        title = "ensemble: Autofit + TabPFN-4 no-calendar + TabPFN-4 trend/group"
    elif a.model == "autofit":
        f["p_cancel"] = views["autofit"] = cached("autofit", autofit_probs); title = "Autofit pipeline"
    elif a.model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, verbose=-1)
        m.fit(h[F], h.is_canceled, categorical_feature=cat_idx)
        f["p_cancel"] = m.predict_proba(f[F])[:, 1]; title = "LightGBM baseline"
    else:
        f["p_cancel"] = cached(a.model, lambda: tabpfn_probs(F, a.model)); title = f"TabPFN {a.model} default"

    # Daily wash and overbooking: Poisson-binomial sum, normal approximation, floor at the walk-risk quantile.
    g = f.assign(v=f.p_cancel * (1 - f.p_cancel)).groupby(["hotel_name", "arrival_date"]).agg(
        on_books=("p_cancel", "size"), expected_cancellations=("p_cancel", "sum"), var=("v", "sum"))
    g["overbook_by"] = np.floor(np.maximum(0, g.expected_cancellations + norm.ppf(a.walk_risk) * np.sqrt(g["var"]))).astype(int)
    g = g.drop(columns="var").round(1).reset_index()
    g["arrival_date"] = g.arrival_date.dt.date

    # Call list: identical bookings (same group block) collapse into one line with a room count.
    show = raw.assign(hotel_name=f.hotel_name, arrival=f.arrival_date.dt.date, p_cancel=f.p_cancel)
    keys = ["hotel_name", "arrival", "lead_time", "adr", "market_segment", "deposit_type", "agent"]
    show["agent"] = show.agent.map(lambda x: "none" if pd.isna(x) else str(int(x)) if isinstance(x, float) else str(x))
    calls = (show.groupby(keys, dropna=False)
             .agg(rooms=("p_cancel", "size"), p_cancel=("p_cancel", "mean")).reset_index()
             .assign(expected=lambda d: d.rooms * d.p_cancel)
             .query("p_cancel >= 0.5").sort_values(["expected", "p_cancel"], ascending=False).head(20))

    lines = [f"# WashBot report ({title})", "",
             f"{len(f)} bookings on the books, **{f.p_cancel.sum():.0f} expected to cancel** "
             f"({100*f.p_cancel.mean():.1f}%). Overbooking advice at a {100*a.walk_risk:.0f}% walk risk per hotel-night.", ""]
    if len(views) > 1:
        lines += ["## The three views", "", "| View | Expected cancellations | Share |", "|---|---:|---:|"]
        lines += [f"| {VIEW_NAMES[k]} | {p.sum():.0f} | {100*p.mean():.1f}% |" for k, p in views.items()]
        lines += [f"| **WashBot (equal-weight mean)** | **{f.p_cancel.sum():.0f}** | **{100*f.p_cancel.mean():.1f}%** |", ""]
    lines += [f"## Next {a.days} arrival days", "", g.groupby("hotel_name").head(a.days).to_markdown(index=False), "",
              "## Call list: where the most rooms are at risk", "",
              "Bookings at 50%+ cancel risk, biggest expected loss first. Identical bookings from the same block "
              "are one line; `rooms` says how many. Call the agent, or ask for a deposit.", "",
              calls.round({"adr": 0, "p_cancel": 2, "expected": 1}).to_markdown(index=False)]
    open(a.out, "w").write("\n".join(lines) + "\n")
    stem = a.out[:-3] if a.out.endswith(".md") else a.out
    g.to_csv(stem + ".csv", index=False)
    b = raw[["hotel", "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month", "lead_time", "adr"]].copy()
    for k, p in views.items(): b[f"p_{k}"] = p.round(4)
    b["p_cancel"] = f.p_cancel.round(4); b.to_csv(stem + "_bookings.csv", index=False)
    print(f"wrote {a.out}, {stem}.csv, {stem}_bookings.csv  ({f.p_cancel.sum():.0f} of {len(f)} expected to cancel)")


if __name__ == "__main__":
    main()
