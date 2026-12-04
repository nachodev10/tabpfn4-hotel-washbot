"""Build Autofit's inputs: raw booking-time columns, a blocked time `fold` column, 2017 rows to predict.

    python src/prepare_autofit.py   ->  autofit/train_2015_2016.csv, autofit/test_2017_features.csv, autofit/test_2017_labels.csv
"""
import numpy as np, pandas as pd

MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"], 1)}
LEAK = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes", "days_in_waiting_list"]


def to_autofit(d):
    """Hotel Booking Demand rows -> the columns Autofit's model was fit on (leaky columns removed)."""
    d = d.drop(columns=[c for c in LEAK if c in d.columns]).copy()
    arr = pd.to_datetime(dict(year=d.arrival_date_year, month=d.arrival_date_month.map(MONTHS), day=d.arrival_date_day_of_month))
    d["arrival_date"] = arr.dt.strftime("%Y-%m-%d")
    d["booking_date"] = (arr - pd.to_timedelta(d.lead_time, unit="D")).dt.strftime("%Y-%m-%d")
    return d


if __name__ == "__main__":
    d = to_autofit(pd.read_csv("data/hotels.csv"))
    tr, te = d[d.arrival_date < "2017-01-01"].copy(), d[d.arrival_date >= "2017-01-01"].copy()
    # blocked time folds: 0 = 2015 H2, 1 = 2016 H1, 2 = 2016 H2
    tr["fold"] = np.select([tr.arrival_date < "2016-01-01", tr.arrival_date < "2016-07-01"], [0, 1], 2)
    tr.to_csv("autofit/train_2015_2016.csv", index=False)
    te.drop(columns=["is_canceled"]).to_csv("autofit/test_2017_features.csv", index=False)
    te[["is_canceled"]].to_csv("autofit/test_2017_labels.csv", index=False)
    print("train", tr.shape, "test", te.shape)
