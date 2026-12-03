#!/bin/sh
set -eu
cd "$(dirname "$0")"
python make_demo.py
python nfl_cf.py train --history data/demo/rosters.csv --year 2024 --output outputs/demo_model_2024.npz
python nfl_cf.py recommend --model outputs/demo_model_2024.npz --candidates data/demo/candidates.csv --cutoff 2024-03-11 --team DEN --position WR --output outputs/demo_recommendations.csv
python nfl_cf.py evaluate --history data/demo/rosters.csv --candidates data/demo/candidates.csv --signings data/demo/signings.csv --rankings data/demo/rankings.csv --cutoff 2024:2024-03-11 --teams DEN KC BUF --positions WR CB --output outputs/demo_evaluation.csv
printf '\nWARNING: ALL demo data and demo results are SYNTHETIC, not NFL results.\n'
