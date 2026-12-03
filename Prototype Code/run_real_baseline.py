"""One-command nflverse download -> normalization -> real-roster ALS training.

The optional preview uses *UNVERIFIED* contract-expiration research leads,
not an audited free-agent candidate snapshot. Never cite those predictions as
valid historical backtest results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from nfl_cf import load_history, recommend, train
from prepare_nfl_data import fetch_and_prepare


def run_pipeline(args, provider=None):
    folder = Path(args.data_dir)
    history_csv = folder / "rosters.csv"
    report_path = folder / "data_report.json"
    cached = None
    if report_path.exists():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cached = None
    requested_seasons = list(range(args.start, args.year))
    valid_cache = (history_csv.exists() and cached is not None
                   and cached.get("target_offseason") == args.year
                   and cached.get("training_seasons") == requested_seasons)
    if args.refresh or not valid_cache:
        if provider is None:
            try:
                import nflreadpy as provider
            except ImportError as exc:
                raise SystemExit("Install dependencies first: python -m pip install -r requirements.txt") from exc
        report = fetch_and_prepare(provider, args.start, args.year - 1, args.year, folder,
                                   with_stats=not args.skip_stats, with_contracts=not args.skip_contracts,
                                   with_players=not args.skip_players)
    else:
        report = cached or {}
        print(f"Reusing local normalized data: {history_csv} (add --refresh to redownload)")
        # Avoid accidentally training a historical model from cached future years.
    history = load_history(history_csv)
    if (history["season"] >= args.year).any():
        print("Historical training cutoff applied: excluding season >= target year")
    if history["season"].max() < args.year - 1:
        print("WARNING: previous-season roster data is unavailable; recent roster filter may be incomplete")
    print("Training ALS on real historical NFL rosters ...", flush=True)
    model = train(history, args.year, args.backend, args.factors, args.iterations,
                  args.alpha, args.regularization, args.seed)
    outputs = Path(args.output_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    model_path = outputs / f"als_real_rosters_{args.year}.npz"
    model.save(model_path)
    print(json.dumps({"trained_model": str(model_path), "matrix_shape": [len(model.teams), len(model.player_ids)],
        "n_interactions": model.n_interactions, "training_seconds": round(model.training_seconds, 3)}, indent=2))

    file = folder / f"candidate_research_{args.year}_NOT_VERIFIED.csv"
    if not args.no_preview and file.exists():
        candidates = pd.read_csv(file, dtype={"player_id": "string"})
        if not candidates.empty and "position" in candidates and args.position.upper() in set(candidates["position"].astype(str)):
            print("WARNING: generating *exploratory only* predictions from unverified expiring-contract leads.")
            # This in-memory frame is NOT a dated real-candidate snapshot and
            # intentionally does not produce a validated candidates.csv.
            preview = candidates[["year", "player_id", "player_name", "position"]].copy()
            pred, stats = recommend(model, preview, args.team, args.position, args.k)
            if len(pred):
                dest = outputs / f"EXPLORATORY_NOT_VERIFIED_{args.year}_{args.team.upper()}_{args.position.upper()}.csv"
                pred.insert(len(pred.columns), "evidence_status", "NOT_VERIFIED_RESEARCH_PROXY")
                pred.to_csv(dest, index=False)
                print(pred[["rank", "player_name", "position", "als_score"]].to_string(index=False))
                print(f"Exploratory, NOT verified free-agent recommendations: {dest}")
            else:
                print("No ALS-represented candidates among the provisional leads for this request")
            print(f"Exploratory candidate coverage: {stats['coverage']:.1%}" if stats['coverage'] is not None else
                  "No eligible provisional candidates")
        else:
            print(f"No provisional {args.position.upper()} candidate leads; ALS model saved normally")
    print("Real-roster model trained. Historical signing backtesting still requires verified, dated candidate and signing records.")
    return {"model": model_path, "report": report}


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--start", type=int, default=2016)
    p.add_argument("--team", default="DEN")
    p.add_argument("--position", default="WR")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--data-dir", default="data/real")
    p.add_argument("--output-dir", default="outputs/real")
    p.add_argument("--refresh", action="store_true", help="Force fresh downloads instead of cached normalized data")
    p.add_argument("--no-preview", action="store_true", help="Train only, skip exploratory unverified candidate ranking")
    p.add_argument("--skip-stats", action="store_true")
    p.add_argument("--skip-contracts", action="store_true")
    p.add_argument("--skip-players", action="store_true")
    p.add_argument("--backend", choices=["numpy", "implicit"], default="numpy")
    p.add_argument("--factors", type=int, default=8)
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--alpha", type=float, default=20.)
    p.add_argument("--regularization", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    run_pipeline(p.parse_args())


if __name__ == "__main__":
    cli()
