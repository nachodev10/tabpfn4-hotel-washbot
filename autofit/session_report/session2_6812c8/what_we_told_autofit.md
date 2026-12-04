Hotel Booking Demand (two Portuguese hotels: a Lisbon City Hotel and an Algarve Resort Hotel), one row per booking, arrivals Jul 2015 to Dec 2016. Target is_canceled. The model runs every night: it must predict, for bookings already on the books, which will cancel, so a revenue manager can forecast tomorrow's "wash" (rooms released) and decide how many rooms to overbook. Summed probabilities per arrival night must be well calibrated, which is why the metric is log loss.

Columns removed as leakage: reservation_status(_date), assigned_room_type, booking_changes, days_in_waiting_list (all updated after booking). Every remaining column is known when the booking is made. booking_date = arrival_date - lead_time.

Validation: the `fold` column holds blocked time periods (0 = 2015 H2, 1 = 2016 H1, 2 = 2016 H2). The real test is Jan to Aug 2017, a future period with drift: cancellation rates rose in 2017 and every model so far under-predicts them. Ideas that help in the next period beat ideas that fit the past.

Domain notes from 20 years in travel distribution (Booking.com, Expedia, Airbnb):
- deposit_type "Non Refund" bookings cancel at very high rates in this data. That is not real guests: they are group or tour-operator blocks that are released wholesale. Treat Non Refund x market_segment Groups / Offline TA/TO and agent/company as group-block structure (e.g. count of bookings sharing agent + arrival_date + hotel, or same lead_time and adr on the same day).
- country is partly a leak: in the original data the country of cancelled bookings was often only filled at check-in, so PRT is over-represented among cancellations. Prefer features that do not depend on country; test with and without it.
- Lead time is the strongest driver; cancellation probability rises with lead time and with OTA (Online TA) channel, falls with special requests, parking and repeat guests.
- Recency matters: weight recent bookings more, or add booking year/month trend features, because behaviour drifts (OTA free-cancellation share grew 2015 to 2017).
- adr relative to the same hotel, room type and arrival week (price vs market) signals rate-shopping guests who rebook cheaper elsewhere.
- City and Resort hotels behave differently; interactions with hotel are worth trying.

Session 2: session 65c503 confirmed country leaks (PRT cancels 56% vs 20% elsewhere) and paused, so country is dropped here. Start from the attached script (date features + group-block counts, best in session 1); remove any use of country from it.

The user removed these columns before the baseline; they are not in the data: country.

Before you run an experiment, say in one sentence why you try it.

The user wants you to start from these scripts of an earlier session: `earlier/006_group_block_counts_v2.py`. Copy each whole into an experiment folder of its own with `cp` (do not retype it), and change only `experiment_name`, `description`, `based_on` (`"baseline"`) and any `evaluate(...)` argument that differs from this session's `train.py`. Run them unchanged first; build on them after. Their scores in the earlier session were made on other data or settings: compare them only with this session's baseline and with each other, never with their earlier scores or rankings.