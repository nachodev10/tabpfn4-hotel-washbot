#!/usr/bin/env bash
# One command to reproduce everything:  TABPFN_TOKEN=... ./run_all.sh   (a few minutes; the ensemble sample report adds ~180k API tokens)
set -euo pipefail
pip install -q -r requirements.txt
mkdir -p data && [ -f data/hotels.csv ] || curl -sL -o data/hotels.csv \
  https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv
export PYTHONPATH=src
rm -f results/runs.csv
for m in logreg lgbm v3.5 v4; do python src/run_model.py --model $m; done
python src/run_model.py --model v4 --numeric-cats country,agent,company
python src/run_model.py --model lgbm --drop country
python src/run_model.py --model v4 --drop country
python src/run_model.py --model v4 --drop country --drop-calendar
python src/run_model.py --model v4 --drop country,arrival_week --extra eng
python src/run_model.py --model v4 --drop country --extra eng --drop-calendar
python src/run_model.py --model lgbm --drop country --drop-calendar
python src/run_model.py --model lgbm --drop country,arrival_week --extra eng
[ -f autofit/test_2017_labels.csv ] || python src/prepare_autofit.py
python src/score_autofit.py
python src/analyze.py
# The sample nightly report: the WashBot ensemble (needs the Autofit CLI: uv tool install git+https://github.com/PriorLabs/autofit@v0.1.1)
python src/washbot.py --model ensemble --history demo/history.csv --on-books demo/on_books.csv --out demo/report.md

# Optional: the Autofit sessions (needs Claude Code + ANTHROPIC_API_KEY or a Claude login; about US$1 of LLM use).
# python src/prepare_autofit.py
# autofit start autofit/train_2015_2016.csv --target is_canceled --context "$(cat autofit/autofit_steering.md)" \
#   --metric log_loss --max-iterations 15 --test-set autofit/test_2017_features.csv            # session 1, flags country
# autofit start autofit/train_2015_2016.csv --target is_canceled --drop country --script <session-1 best train.py> \
#   --context "..." --metric log_loss --max-iterations 15 --test-set autofit/test_2017_features.csv   # session 2
# autofit predict autofit/test_2017_features.csv -o autofit/pred_2017_autofit.csv
