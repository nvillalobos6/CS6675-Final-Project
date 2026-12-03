#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python run_hybrid_backtest.py
printf '\nOpen this file for ALS vs. hybrid results:\n%s\n' "$(pwd)/outputs/hybrid/all_k_results.csv"
