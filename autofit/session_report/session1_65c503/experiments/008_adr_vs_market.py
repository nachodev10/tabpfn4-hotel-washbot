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
        X["total_nights"] = X["stays_in_weekend_nights"].fillna(0) + X["stays_in_week_nights"].fillna(0)
        return X.drop(columns=["arrival_date", "booking_date", "arrival_date_month", "country"], errors="ignore")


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


class AdrVsMarket(BaseEstimator, TransformerMixin):
    """adr relative to median adr of same hotel + room type + arrival year-week."""
    KEY = ["hotel", "reserved_room_type", "arrival_date_year", "arrival_date_week_number"]

    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows[[c for c in X.columns if c in rows.columns]]])
        both = both[both["adr"] > 0]
        self.med_ = both.groupby(_keys(both, self.KEY))["adr"].median().to_dict()
        self.med2_ = both.groupby(_keys(both, ["hotel", "reserved_room_type"]))["adr"].median().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        k = _keys(X, self.KEY)
        k2 = _keys(X, ["hotel", "reserved_room_type"])
        med = k.map(lambda v: self.med_.get(v, np.nan)).astype(float)
        med = med.fillna(k2.map(lambda v: self.med2_.get(v, np.nan)).astype(float))
        X["adr_vs_market"] = X["adr"] / med
        people = X["adults"].fillna(0) + X["children"].fillna(0)
        X["adr_per_person"] = X["adr"] / people.where(people > 0)
        return X


CATS = ["stays_in_weekend_nights", "adults", "children", "babies",
        "previous_cancellations", "required_car_parking_spaces",
        "total_of_special_requests"]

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
    experiment_name="adr_vs_market",
    description="007 (no country) + adr / median adr of same hotel+reserved room+arrival year-week (learned in fit over train + unlabeled rows, adr>0), and adr per person: price vs market signals rate-shopping (user note).",
    based_on="007_drop_country",
    single_fold=False,
    timeout=1800,
)
