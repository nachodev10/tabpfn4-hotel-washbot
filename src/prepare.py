"""Hotel Booking Demand (Antonio, Almeida & Nunes 2019, CC BY 4.0) -> booking-time features + temporal split.
Train: arrivals Jul 2015 - Dec 2016. Test: arrivals Jan - Aug 2017 (the 'future' the hotel must plan for)."""
import pandas as pd, numpy as np
MONTHS = {m: i for i, m in enumerate(["January","February","March","April","May","June","July","August",
          "September","October","November","December"], 1)}
# Only what is known when the booking is made. Dropped as leakage: reservation_status(_date),
# assigned_room_type, booking_changes, days_in_waiting_list (all updated after booking / at check-in).
NUM = ["lead_time","arrival_month","arrival_week","arrival_dom","arrival_dow","stays_in_weekend_nights",
       "stays_in_week_nights","adults","children","babies","is_repeated_guest","previous_cancellations",
       "previous_bookings_not_canceled","adr","required_car_parking_spaces","total_of_special_requests",
       "booking_dow"]
CAT = ["hotel","meal","country","market_segment","distribution_channel","reserved_room_type",
       "deposit_type","agent","company","customer_type"]
FEATURES = NUM + CAT

def load():
    d = pd.read_csv("data/hotels.csv")
    d["arrival_month"] = d.arrival_date_month.map(MONTHS)
    d["arrival_date"] = pd.to_datetime(dict(year=d.arrival_date_year, month=d.arrival_month, day=d.arrival_date_day_of_month))
    d["arrival_week"] = d.arrival_date_week_number
    d["arrival_dom"] = d.arrival_date_day_of_month
    d["arrival_dow"] = d.arrival_date.dt.dayofweek
    d["booking_date"] = d.arrival_date - pd.to_timedelta(d.lead_time, unit="D")
    d["booking_dow"] = d.booking_date.dt.dayofweek
    d["children"] = d.children.fillna(0)
    for c in CAT:
        d[c] = d[c].astype(str).fillna("NA")
    d["hotel_name"] = d.hotel
    train = d[d.arrival_date < "2017-01-01"].reset_index(drop=True)
    test = d[d.arrival_date >= "2017-01-01"].reset_index(drop=True)
    # encode categoricals with train vocabulary (unseen -> -1 -> own code)
    for c in CAT:
        cats = pd.Index(train[c].unique())
        train[c] = cats.get_indexer(train[c]); test[c] = cats.get_indexer(test[c])
    return train, test

if __name__ == "__main__":
    tr, te = load()
    print("train", tr.shape, tr.is_canceled.mean().round(3), "test", te.shape, te.is_canceled.mean().round(3))
