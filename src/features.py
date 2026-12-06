"""Booking-time engineered features (from the Autofit session and our own feature engineering).

add_features(train, test) works on the frames from prepare.load() and returns both with new columns.
Group counts and the adr reference are computed over train + rows to predict (features only, never labels),
as a hotel can at night: every booking on the books is known.
"""
import numpy as np, pandas as pd

ENGINEERED = ["arrival_day_idx", "booking_day_idx", "booking_month", "total_nights",
              "cnt_day_agent", "cnt_identical", "cnt_booked_together", "adr_vs_market"]
# Calendar-position columns overfit seasonality that shifts between years (2016 H2 vs 2015 H2 + 2016 H1 check)
CALENDAR = ["arrival_week", "arrival_month", "arrival_dom"]

GROUPS = {"cnt_day_agent": ["hotel", "ad", "agent", "company"],
          "cnt_identical": ["hotel", "ad", "bd", "adr", "market_segment", "reserved_room_type", "deposit_type", "agent", "company"],
          "cnt_booked_together": ["hotel", "bd", "ad"]}


def add_features(train, test):
    n = len(train)
    d = pd.concat([train, test], ignore_index=True)
    d["total_nights"] = d.stays_in_weekend_nights + d.stays_in_week_nights
    d["arrival_day_idx"] = (d.arrival_date - pd.Timestamp("2015-01-01")).dt.days
    d["booking_day_idx"] = d.arrival_day_idx - d.lead_time
    d["booking_month"] = d.booking_date.dt.month
    d["bd"] = d.booking_date.dt.strftime("%Y-%m-%d"); d["ad"] = d.arrival_date.dt.strftime("%Y-%m-%d")
    for name, cols in GROUPS.items():
        k = d[cols].astype(str).agg("|".join, axis=1)
        d[name] = k.map(k.value_counts()).astype(float)
    iso = d.arrival_date.dt.isocalendar(); wk = iso.year.astype(str) + "-" + iso.week.astype(str)
    med = d.groupby([d.hotel, d.reserved_room_type, wk]).adr.transform("median")
    d["adr_vs_market"] = d.adr / med.where(med > 0)
    d = d.drop(columns=["bd", "ad"])
    return d.iloc[:n].reset_index(drop=True), d.iloc[n:].reset_index(drop=True)
