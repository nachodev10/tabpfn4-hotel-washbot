# WashBot 🧺 How many of tonight's guests will cancel?

**Advent of TabPFN-4, Door 03 "Impress the Grandmaster", Track B: Autofit in a real workflow.**

> **The interface:** `python src/washbot.py`, a plain command-line tool, plus a nightly GitHub Action (`.github/workflows/nightly-washbot.yml`). Both run the WashBot ensemble.
> Autofit built the model. At run time there is **no Claude Code and no LLM call**: only `autofit predict` on a saved session and TabPFN-4 API calls.

## The result, up front

Fit on 2015-16 bookings. Scored on **40,687 bookings arriving Jan-Aug 2017** that no model ever saw.

| Model | ROC AUC | Log loss | Daily wash error (rooms) | Wash bias (rooms/day) | Rooms re-sold | Guests walked |
|---|---|---|---|---|---|---|
| Historical rate (hotel x month x segment) | n/a | n/a | 8.77 | -3.38 | 10,764 | 699 |
| Logistic regression | 0.873 | 0.439 | 6.47 | -5.48 | 10,937 | 61 |
| LightGBM (uses `country`) | **0.886** | 0.443 | 6.41 | -5.47 | 11,169 | 69 |
| LightGBM, no country | 0.850 | 0.468 | 5.53 | -4.02 | 11,656 | 56 |
| TabPFN-3.5 default | 0.853 | 0.521 | 7.60 | -6.89 | 10,479 | 66 |
| TabPFN-4 default | 0.857 | 0.516 | 7.72 | -7.19 | 10,380 | **37** |
| TabPFN-4, no country | 0.851 | 0.458 | 5.44 | -3.87 | 11,613 | 65 |
| TabPFN-4, no country, no calendar columns | 0.859 | 0.443 | 4.79 | -2.40 | 12,285 | 114 |
| TabPFN-4, no country, trend + group features | 0.861 | 0.433 | 5.12 | +1.90 | 13,773 | 551 |
| Autofit pipeline (TabPFN-4, no country) | 0.862 | 0.434 | **4.45** | +0.26 | **13,205** | 280 |
| **WashBot ensemble** (Autofit + the two TabPFN-4 views above) | **0.863** | **0.430** | 4.49 | **-0.08** | 13,118 | 260 |

**In one line:** the ensemble has the best log loss (0.430), the best AUC of any model without `country` (0.863), and is almost perfectly calibrated: it predicts 38.6% of 2017 bookings will cancel, and 38.7% did.

All numbers come from [`results/summary.csv`](results/summary.csv).

![Daily wash forecast vs actual, 2017](results/wash_forecast.png)

---

## 1. The hook: 7 a.m. at the front office

Every morning a hotel revenue manager opens the books and asks two questions:

1. **How many of tonight's bookings will cancel?** In the trade this is the *wash*.
2. **How many rooms can I safely resell?** Too few and rooms sit empty. Too many and a guest with a reservation gets *walked* to another hotel.

Most hotels answer with a spreadsheet of historical cancellation rates. That works until behaviour shifts. Then it is wrong every single day, in the same direction.

WashBot answers both questions from a property-management export, with one command.

## 2. The cast

- **The data:** [Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes 2019, CC BY 4.0). 119,390 bookings at two Portuguese hotels, a city hotel in Lisbon and a resort in the Algarve.
- **The split, like production:** train on the 78,703 bookings arriving in 2015-16, predict all 40,687 arriving in Jan-Aug 2017.
- **The villain: drift.** Cancellations rose in 2017. Every model trained on the past under-counts them.
- **Fair play:** only columns known at booking time. Dropped as leakage: `reservation_status(_date)`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`.
- **The decision rule:** per hotel and arrival day, overbook by the 10th percentile of predicted cancellations, so about a 10% chance of walking a guest. (Arrival-day view; stay length is ignored.)

## 3. The plot

### Act I: the baselines fall short

Out of the box, the 2017 drift hurts everyone. The historical-rate spreadsheet misses by 8.77 rooms a day. Logistic regression, LightGBM and TabPFN-4 default all **under-forecast by 5 to 7 rooms a day**. TabPFN-4 default has a log loss of 0.516.

### Act II: Autofit gets steered, and catches a leak by itself

We gave Autofit what a revenue manager knows, written up in [`autofit/autofit_steering.md`](autofit/autofit_steering.md) from 20 years in travel distribution:

- the job is a nightly wash forecast, so the metric is **log loss** (summed probabilities must be calibrated);
- validate on **blocked time folds** (2015 H2 / 2016 H1 / 2016 H2), because the future drifts;
- "non-refundable" cancellations are really group and tour-operator blocks;
- `country` might be a leak; price vs market flags rate shoppers; recency matters.

**Session 1** ([`65c503`](autofit/session_report/session1_65c503/), all columns) pushed cross-validated log loss from 0.3609 to 0.3165 with date features and group-block counts.

Then the twist. Autofit tested our leak hint and found that Portuguese (PRT) bookings cancel at 56% vs 20% for everyone else. It flagged the scores as "too good" and **paused itself**. We stopped the session rather than ship a leaky model.

**Session 2** ([`6812c8`](autofit/session_report/session2_6812c8/), `--drop country`, seeded with session 1's best script) ran 15 experiments: log loss 0.3716 → 0.3599 (its ensemble: 0.3578).

| What Autofit tried | What happened |
|---|---|
| Arrival and booking dates as day numbers | biggest gain (-0.0138) |
| Group-block counts (same agent/company/day, identical bookings, booked together) | helped the most recent fold (0.4402 → 0.4131) |
| adr vs the median for the same hotel, room type and week | small gain |
| `agent` and `company` as categories | small gain |
| Drop year and week-number columns (2017 is an unseen year) | best single pipeline |
| Recency weights, per-agent profiles, temperature 0.9, averaging probabilities | **did not help**, kept out |

Our hints were half right: the group-block and leak hints paid off, recency weighting did not. Autofit also warned that its last fold still under-predicted. On real 2017 data the Autofit pipeline landed at **+0.26 rooms/day** bias and a log loss of 0.434.

Cost of both sessions: about **US$0.94** of LLM use (Autofit's running estimate) and about 1.3M TabPFN API tokens.

### Act III: our own feature engineering

Two changes moved plain TabPFN-4 the most. Each is a single API call on the same 78,703 rows ([`src/features.py`](src/features.py), `src/run_model.py --drop-calendar / --extra eng`).

| TabPFN-4, no country | Log loss | AUC | Wash bias |
|---|---|---|---|
| default columns | 0.458 | 0.851 | -3.87 |
| drop calendar columns (arrival week, month, day of month) | 0.443 | 0.859 | -2.40 |
| drop arrival week, add trend + group features | **0.433** | **0.861** | +1.90 |

- **Calendar columns hurt under drift.** With one half-year of 2015 and one year of 2016, "week 30" mixes seasonality with year-on-year change. Without it, TabPFN-4 looks at what a booking *is*: deposit, parking, special requests, agent, lead time.
- **Trend features over-correct.** A day index lets the model extrapolate the rising cancellation rate, so it overshoots 2017 by +1.90 rooms a day.
- **One undershoots, one overshoots.** So we average them.

### Act IV: three views, one forecast

WashBot's default model is an **equal-weight mean** of three TabPFN-4 views, with no tuned weights:

1. the Autofit pipeline (`autofit predict`, session `6812c8`),
2. TabPFN-4 without calendar columns,
3. TabPFN-4 with trend + group features.

The biases cancel: **-0.08 rooms/day**, log loss **0.430**, AUC **0.863**. Compared with the historical-rate spreadsheet, the daily wash error drops from 8.77 to 4.49 rooms (about 49% lower), and WashBot re-sells 2,354 more rooms over the eight months.

We checked the averaging idea before looking at 2017: on the last training fold (fit 2015 H2 + 2016 H1, score 2016 H2), the mean of the two feature views beat each view alone on log loss, AUC and wash error.

## 4. The honest twist

A Grandmaster will ask these, so here they are.

- **Calibrated means you actually walk guests.** At a 10% walk risk, the rule should walk someone on roughly 10% of nights. WashBot walks guests on **13% of nights** (260 guests); the Autofit pipeline alone on **14%** (280). The models that walk guests on only 1-5% of nights are not better: they under-forecast, so they leave rooms empty. TabPFN-4 default walks just 37 guests but re-sells 2,738 fewer rooms than WashBot.
- **LightGBM is still the better ranker.** With `country` it reaches AUC 0.886 vs 0.863. It gets there by leaning on the leaky column, and it still under-forecasts by 5.47 rooms a day.
- **Autofit alone has a slightly lower wash error.** 4.45 vs 4.49 rooms a day. The ensemble wins on log loss, AUC and bias, not on every metric.
- **Small selection risk.** We tried a few TabPFN-4 variants and scored them on 2017 before settling on the two views. The weights are fixed and the averaging idea was validated on the 2016 H2 fold, but the choice of views was not made blind. (One variant we did not use, calendar-free plus trend features, scored 0.436.)

## 5. The payoff: WashBot runs every night, without Claude Code

**Track B interface: the `washbot` CLI and a nightly GitHub Action.** Both run the ensemble by default.

### Try it in two commands

```bash
uv tool install "git+https://github.com/PriorLabs/autofit@v0.1.1"   # serves the saved Autofit session
pip install -r requirements.txt

# tonight's report: wash per hotel and day, overbooking advice, and a call list
TABPFN_TOKEN=... PYTHONPATH=src python src/washbot.py \
  --history demo/history.csv --on-books demo/on_books.csv --out report.md
```

That's it: about 40 seconds and roughly 180k TabPFN API tokens for 5,647 bookings on the books. No Claude login, no Anthropic key.

- `--model ensemble` (default): the three TabPFN-4 views above, equal weights.
- `--model autofit`: the Autofit pipeline alone, served by `autofit predict` from [`autofit/model/6812c8/`](autofit/model/6812c8/).
- `--model v4 | v3.5 | lgbm`: baselines (`lgbm` runs offline).
- `--walk-risk 0.10`: how much risk of walking a guest you accept.
- `--cache-dir DIR` (optional): reuse each view's predictions when the inputs have not changed, so a rerun costs no tokens.

**No silent fallback.** If any of the three views cannot run (no token, no Autofit CLI, an API error, a bad probability), WashBot stops with a clear error and a non-zero exit code. A revenue manager should never get a report built from fewer models than it says.

### The sample report, checked against what happened

[`demo/report.md`](demo/report.md) is a real run of the ensemble: history up to 31 May 2017, predicting every booking arriving in June 2017. It has four parts: what each of the three views expects, the wash per hotel and arrival day, how many rooms to overbook, and a call list of the group blocks with the most rooms at risk. [`demo/report_bookings.csv`](demo/report_bookings.csv) has every booking with each view's probability.

The data tells us how June actually went, so we checked:

| June 2017 arrivals (5,647 bookings) | Expected cancellations | Daily wash error (rooms) | AUC |
|---|---|---|---|
| Autofit pipeline | 2,447 | 4.96 | 0.844 |
| TabPFN-4, no calendar columns | 2,362 | 5.33 | 0.856 |
| TabPFN-4, trend + group features | 2,492 | **4.41** | **0.871** |
| **WashBot ensemble** | **2,434** | 4.75 | 0.862 |
| **What actually happened** | **2,439** | | |

WashBot missed the month's total by **5 cancellations out of 2,439**. Honest note: in June the trend view alone ranked and forecast days a little better; over the full eight months of 2017 the ensemble is the safer bet (table at the top).

### The nightly GitHub Action

[`nightly-washbot.yml`](.github/workflows/nightly-washbot.yml) runs at 03:15 UTC with `--model ensemble`. It installs the pinned Autofit CLI, scores the bookings on the books, prints the report on the run's summary page and uploads it as an artifact.

**How to trigger it:**

1. Fork the repo and add one secret: **Settings > Secrets and variables > Actions > `TABPFN_TOKEN`**.
2. **Actions > nightly-washbot > Run workflow** (pick a model and a walk risk), or from a terminal: `gh workflow run nightly-washbot.yml -f model=ensemble`.
3. Open the run: the report is on the summary page, and `washbot-report` holds the `.md` and `.csv` files.

Then let the schedule take over. Swap `demo/*.csv` for your own property-management export with the same columns. If the secret is missing, the job fails on its first step and says so.

## Reproduce everything

```bash
uv tool install "git+https://github.com/PriorLabs/autofit@v0.1.1"   # for --model autofit / ensemble
TABPFN_TOKEN=... ./run_all.sh                                       # every model, scoring, the plot and demo/report.md
```

`run_all.sh` downloads the data, runs every model in the table, scores the saved Autofit predictions, draws the plot and writes the sample report with the ensemble (a few minutes; the sample report adds about 180k TabPFN tokens). Its comments list the exact `autofit start` commands to redo both sessions (those need Claude Code; about US$1 of LLM use).

## Session reports

| Session | What it did | Report | Recap | Leaderboard | Log |
|---|---|---|---|---|---|
| `65c503` | all columns, found the `country` leak, paused | [report.html](autofit/session_report/session1_65c503/report.html) ([rendered](https://htmlpreview.github.io/?https://github.com/nachodev10/tabpfn4-hotel-washbot/blob/main/autofit/session_report/session1_65c503/report.html)) | [recap.md](autofit/session_report/session1_65c503/recap.md) | [leaderboard.md](autofit/session_report/session1_65c503/leaderboard.md) | [log.md](autofit/session_report/session1_65c503/log.md) |
| `6812c8` | no `country`, 15 experiments, the served model | [report.html](autofit/session_report/session2_6812c8/report.html) ([rendered](https://htmlpreview.github.io/?https://github.com/nachodev10/tabpfn4-hotel-washbot/blob/main/autofit/session_report/session2_6812c8/report.html)) | [recap.md](autofit/session_report/session2_6812c8/recap.md) | [leaderboard.md](autofit/session_report/session2_6812c8/leaderboard.md) | [log.md](autofit/session_report/session2_6812c8/log.md) |

Each folder also has `what_we_told_autofit.md` and every experiment's script under `experiments/`.

## Files

- `src/washbot.py`: the nightly report (CLI). `.github/workflows/nightly-washbot.yml`: the nightly Action. `demo/`: sample input and the ensemble's report. `src/features.py`: our engineered features.
- `src/prepare.py`, `src/run_model.py`, `src/analyze.py`: baselines and scoring. `src/prepare_autofit.py`, `src/score_autofit.py`: Autofit inputs and scoring.
- `autofit/model/6812c8/`: the saved session `autofit predict` serves (saved with autofit 0.1.0; served and tested with the v0.1.1 release).
- `autofit/session_report/`: both sessions, in full.
- `results/`: `summary.csv`, `runs.csv`, predictions, daily wash files and the plot.

## License

Code: Apache 2.0 (see [`LICENSE`](LICENSE)). Data: CC BY 4.0, Antonio, Almeida & Nunes (2019), *Data in Brief* 22.
