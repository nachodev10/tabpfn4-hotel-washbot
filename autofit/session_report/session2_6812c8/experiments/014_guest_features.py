"""Date parts + group-block counts learned over train + rows to predict."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model, unlabeled_rows


class DateFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        arr = pd.to_datetime(X["arrival_date"], errors="coerce")
        bk = pd.to_datetime(X["booking_date"], errors="coerce")
        X["arrival_dow"] = arr.dt.dayofweek
        X["booking_dow"] = bk.dt.dayofweek
        X["booking_month"] = bk.dt.month
        X["arrival_month_num"] = arr.dt.month
        X["arrival_day_idx"] = (arr - pd.Timestamp("2015-01-01")).dt.days
        X["booking_day_idx"] = (bk - pd.Timestamp("2015-01-01")).dt.days
        X["total_nights"] = X["stays_in_weekend_nights"].fillna(0) + X["stays_in_week_nights"].fillna(0)
        guests = X["adults"].fillna(0) + X["children"].fillna(0)
        X["total_guests"] = guests + X["babies"].fillna(0)
        X["adr_per_person"] = X["adr"] / guests.where(guests > 0)
        prev = X["previous_cancellations"].fillna(0) + X["previous_bookings_not_canceled"].fillna(0)
        X["prev_cancel_rate"] = X["previous_cancellations"].fillna(0) / prev.where(prev > 0)
        return X.drop(columns=["arrival_date", "booking_date", "arrival_date_month",
                               "arrival_date_year", "arrival_date_week_number"])


GROUPS = {
    "cnt_day_agent": ["hotel", "arrival_date", "agent", "company"],
    "cnt_identical": ["hotel", "arrival_date", "booking_date", "adr", "market_segment",
                      "reserved_room_type", "deposit_type", "agent", "company"],
    "cnt_booked_together": ["hotel", "booking_date", "arrival_date"],
}


def _keys(X, cols):
    return X[cols].astype(str).agg("|".join, axis=1)


class GroupCounts(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows[[c for c in X.columns if c in rows.columns]]])
        self.maps_ = {n: _keys(both, c).value_counts().to_dict() for n, c in GROUPS.items()}
        return self

    def transform(self, X):
        X = X.copy()
        for n, c in GROUPS.items():
            X[n] = _keys(X, c).map(lambda k, m=self.maps_[n]: m.get(k, 1)).astype(float)
        return X


def _wk(X):
    return X["arrival_date_year"].astype(str) + "-" + X["arrival_date_week_number"].astype(str)


class AdrVsMarket(BaseEstimator, TransformerMixin):
    """adr / median adr of same hotel + reserved room + arrival week (learned over train + rows to predict)."""

    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows[[c for c in X.columns if c in rows.columns]]])
        both = both.assign(_wk=_wk(both))
        self.fine_ = both.groupby(["hotel", "reserved_room_type", "_wk"])["adr"].median().to_dict()
        self.room_ = both.groupby(["hotel", "reserved_room_type"])["adr"].median().to_dict()
        self.hotel_wk_ = both.groupby(["hotel", "_wk"])["adr"].median().to_dict()
        self.glob_ = float(both["adr"].median())
        return self

    def transform(self, X):
        X = X.copy()
        wk = _wk(X)
        keys = list(zip(X["hotel"], X["reserved_room_type"], wk))
        ref = np.array([self.fine_.get(k, np.nan) for k in keys], dtype=float)
        room = np.array([self.room_.get((h, r), self.glob_) for h, r, _ in keys], dtype=float)
        hw = np.array([self.hotel_wk_.get((h, w), np.nan) for h, _, w in keys], dtype=float)
        ref = np.where(np.isnan(ref), room, ref)
        adr = X["adr"].astype(float).values
        X["adr_vs_market"] = adr / np.where(ref > 0, ref, np.nan)
        X["adr_vs_room"] = adr / np.where(room > 0, room, np.nan)
        X["hotel_week_adr"] = hw
        return X


CATS = ["stays_in_weekend_nights", "adults", "children", "babies",
        "previous_cancellations", "required_car_parking_spaces",
        "total_of_special_requests", "agent", "company"]

pipeline = Pipeline([
    ("groups", GroupCounts()),
    ("adr", AdrVsMarket()),
    ("dates", DateFeatures()),
    ("model", get_model("tabpfn", categorical_features=CATS)),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="log_loss",
    experiment_name="guest_features",
    description="013 + guest domain features: total guests, adr per paying guest (adults+children), previous cancellation rate (prev_canc / (prev_canc + prev_not_canc), NaN when no history).",
    based_on="013_drop_redundant_dates",
    single_fold=False,
    timeout=1800,
)
