#!/usr/bin/env bash
set -euo pipefail
python run_real_baseline.py --year 2024 --start 2016 --team DEN --position WR "$@"
