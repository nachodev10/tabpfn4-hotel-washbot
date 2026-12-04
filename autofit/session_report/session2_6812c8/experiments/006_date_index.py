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
        return X.drop(columns=["arrival_date", "booking_date", "arrival_date_month"])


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


CATS = ["stays_in_weekend_nights", "adults", "children", "babies",
        "previous_cancellations", "required_car_parking_spaces",
        "total_of_special_requests"]

pipeline = Pipeline([
    ("groups", GroupCounts()),
    ("dates", DateFeatures()),
    ("model", get_model("tabpfn", categorical_features=CATS)),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="log_loss",
    experiment_name="date_index",
    description="004 + numeric day indices for arrival_date and booking_date (days since 2015-01-01): restores the time position the raw date strings gave the baseline, and a booking-time trend.",
    based_on="004_group_block_counts_v2",
    single_fold=False,
    timeout=1800,
)
