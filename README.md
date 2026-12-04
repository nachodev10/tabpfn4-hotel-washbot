# WashBot: hotel cancellation forecasting with TabPFN-4 + Autofit

**Advent of TabPFN-4, Door 03 "Impress the Grandmaster", Track B (in the wild).**

Every hotel revenue manager asks the same question each night: *of the guests on the books, how many will cancel, and how many extra rooms can I safely sell?* That number is the "wash". WashBot answers it from a PMS export with one command. Autofit built the model; at run time it is a plain CLI and a nightly GitHub Action, **no Claude Code and no LLM call**.

**Interface:** `python src/washbot.py --model autofit ...` calls `autofit predict` on the saved Autofit session (`autofit/model/6812c8/`). It runs locally or every night via `.github/workflows/nightly-washbot.yml`.

## Headline (Jan-Aug 2017, 40,687 bookings never seen in training)

| Model | ROC AUC | Log loss | Daily wash MAE | Wash bias | Rooms re-sold | Guests walked |
|---|---|---|---|---|---|---|
| Historical rate (hotel x month x segment) | n/a | n/a | 8.77 | -3.38 | 10,764 | 699 |
| Logistic regression | 0.873 | 0.439 | 6.47 | -5.48 | 10,937 | 61 |
| LightGBM (uses `country`) | **0.886** | 0.443 | 6.41 | -5.47 | 11,169 | 69 |
| LightGBM, no country | 0.850 | 0.468 | 5.53 | -4.02 | 11,656 | 56 |
| TabPFN-3.5 default | 0.853 | 0.521 | 7.60 | -6.89 | 10,479 | 66 |
| TabPFN-4 default | 0.857 | 0.516 | 7.72 | -7.19 | 10,380 | **37** |
| TabPFN-4 default, no country | 0.851 | 0.458 | 5.44 | -3.87 | 11,613 | 65 |
| **Autofit (TabPFN-4 pipeline, no country)** | 0.862 | **0.434** | **4.45** | **+0.26** | **13,205** | 280 |

- **Best wash forecast:** 4.45 rooms/day error, 49% below the historical-rate baseline and 31% below LightGBM.
- **Best calibrated:** mean predicted cancellation 39.0% vs actual 38.7% in 2017. Every other model under-forecast the 2017 drift by 3-7 rooms a day.
- **Not the best ranker:** LightGBM keeps the higher AUC, but it leans on `country`, a leaky column that Autofit flagged on its own (below).
- **Honest trade-off:** a calibrated forecast makes the 10%-walk-risk overbooking rule act as designed: it walks guests on 14% of nights (280 guests) and re-sells 1,592 more rooms than TabPFN-4 default. The under-forecasting models walk guests on only 1-5% of nights because they are too cautious, not because they are better.

![daily wash](results/wash_forecast.png)

## Data and honest setup
- [Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes 2019, CC BY 4.0): 119,390 bookings, a city hotel and a resort hotel in Portugal.
- **Temporal split**, as in production: fit on 78,703 bookings arriving 2015-16, predict all 40,687 arriving Jan-Aug 2017.
- Booking-time features only. Dropped as leakage: `reservation_status(_date)`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`.
- Overbooking rule: per hotel and arrival day, sell k extra rooms where k is the 10th percentile of predicted cancellations (about a 10% chance of walking a guest). Arrival-day view, stay length ignored.

## The Autofit sessions (what we told it, what it did)
Full reports, logs, every experiment's `train.py` and the steering text are in `autofit/session_report/`.

**Steering** (`autofit/autofit_steering.md`): revenue-management notes from 20 years in travel distribution: the job is a nightly wash forecast, so the metric is **log loss** (summed probabilities must be calibrated); validation uses **blocked time folds** (2015 H2 / 2016 H1 / 2016 H2) because 2017 drifts; non-refundable "cancellations" are group and tour-operator blocks; `country` is a suspected leak; price vs market signals rate shoppers; recency matters.

**Session 1 (`65c503`, all columns):** log loss 0.3609 → 0.3165 with date features and group-block counts. Then Autofit tested our leak hint, found PRT bookings cancel at 56% vs 20% elsewhere, flagged that the scores were "too good" and **paused itself**. We stopped it rather than ship a leaky model.

**Session 2 (`6812c8`, `--drop country`, seeded with session 1's best script):** 15 experiments, CV log loss 0.3716 → 0.3599 (ensemble 0.3578).

| What Autofit tried | Effect |
|---|---|
| Arrival and booking dates as day numbers | largest gain (-0.0138) |
| Group-block counts (same agent/company/day, identical bookings, booked together) | helps the most recent fold (0.4402 → 0.4131) |
| adr vs median of same hotel, room type and week | small gain |
| `agent` and `company` as categories | small gain |
| Drop year and week-number columns (2017 is an unseen year) | best single pipeline |
| Recency weights, per-agent profiles, temperature 0.9, averaging probabilities | **did not help**, kept out |

Our domain hints were half right: the group-block and leak hints paid off, recency weighting did not. Autofit's own note: the last fold still under-predicted, and it said 2017 would likely be under-counted. On the real 2017 data the ensemble came out almost unbiased (+0.26 rooms/day).

LLM cost for both sessions: about **US$0.94** (Claude Opus via Claude Code, Autofit's running estimate). TabPFN API: about 1.3M tokens.

## Run it
```bash
# the nightly report with the Autofit model (needs the Autofit CLI and a TabPFN token, no Claude)
uv tool install git+https://github.com/PriorLabs/autofit
TABPFN_TOKEN=... PYTHONPATH=src python src/washbot.py --model autofit \
  --history demo/history.csv --on-books demo/on_books.csv --out report.md

# every baseline + scoring + plot (~3 min, <1M TabPFN API tokens)
TABPFN_TOKEN=... ./run_all.sh
```
`demo/report.md` is a sample report for June 2017 arrivals. `run_all.sh` also lists the exact `autofit start` commands to redo both sessions.

## Files
- `src/washbot.py`: the nightly report (wash, overbooking, call list). `src/prepare.py`, `src/run_model.py`, `src/analyze.py`: baselines and scoring. `src/prepare_autofit.py`, `src/score_autofit.py`: Autofit inputs and scoring.
- `autofit/model/6812c8/`: the saved Autofit session that `autofit predict` serves (saved with autofit 0.1.0+4b527af).
- `autofit/session_report/`: both sessions' HTML reports, recaps, logs, leaderboards and experiment scripts.
- `results/`: runs, summary, plot.

## License
Apache 2.0. Data: CC BY 4.0, Antonio, Almeida & Nunes (2019), *Data in Brief* 22.
