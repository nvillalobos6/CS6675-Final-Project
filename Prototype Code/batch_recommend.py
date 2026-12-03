"""Batch Top-K recommendations from ONE already trained ALS model.

This is not an outcome backtest. To measure Hit/Precision/Recall, use
`nfl_cf.py evaluate` with independently verified candidate and signing CSVs.

Research-lead mode consumes `candidate_research_YEAR_NOT_VERIFIED.csv` and
stamps every output as exploratory. It never upgrades contract leads into a
verified free-agent pool.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from nfl_cf import ALSModel, TEAM_ALIASES, candidates_for_year, read_snapshots, recommend


def run_batch(model_path: str, candidate_path: str, mode: str,
              teams: list[str], positions: list[str], out_dir: str,
              cutoff: str | None = None, k: int = 10) -> dict:
    model = ALSModel.load(model_path)
    if mode not in {"exploratory", "verified"}:
        raise ValueError("mode must be exploratory or verified")
    if mode == "verified":
        if not cutoff:
            raise ValueError("--cutoff is required for verified candidate snapshots")
        if "NOT_VERIFIED" in candidate_path.upper():
            raise ValueError("Unverified candidate research data cannot be used as verified data")
        dt = date.fromisoformat(cutoff)
        if dt.year != model.year:
            raise ValueError("Cutoff and trained model must use the same offseason year")
        pool = candidates_for_year(read_snapshots(candidate_path, "candidates"), model.year, dt)
        status = "CANDIDATES_SUPPLIED_AS_VERIFIED_CHECK_SOURCES"
    else:
        pool = pd.read_csv(candidate_path, dtype={"player_id": "string"})
        required = {"year", "player_id", "player_name", "position"}
        missing = required - set(pool.columns)
        if missing:
            raise ValueError(f"Research candidate file missing columns: {sorted(missing)}")
        pool["year"] = pd.to_numeric(pool["year"], errors="raise").astype(int)
        pool = pool.loc[pool["year"] == model.year].copy()
        if pool.empty:
            raise ValueError(f"No exploratory candidates for {model.year}")
        if ("evidence_status" not in pool.columns or
                not pool["evidence_status"].astype(str).str.contains("UNVERIFIED", case=False).all()):
            raise ValueError("Exploratory data must contain evidence_status=UNVERIFIED_... for every row")
        status = "UNVERIFIED_CONTRACT_RESEARCH_ONLY_NOT_A_VALID_ACCURACY_BACKTEST"
        pool["position"] = pool["position"].astype(str).str.strip().str.upper()
        pool["player_id"] = pool["player_id"].astype("string").str.strip()
        pool = pool.drop_duplicates(["year", "player_id"])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    metrics = []
    skipped = []
    for team_raw in teams:
        team = team_raw.strip().upper()
        team = TEAM_ALIASES.get(team, team)
        for pos_raw in positions:
            pos = pos_raw.strip().upper()
            if team not in model.teams:
                skipped.append({"year": model.year, "team": team, "position": pos,
                                "reason": "Team absent from trained roster matrix"})
                continue
            if not (pool["position"] == pos).any():
                skipped.append({"year": model.year, "team": team, "position": pos,
                                "reason": "No candidate records for requested position"})
                continue
            t0 = time.perf_counter()
            predictions, info = recommend(model, pool, team, pos, k)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            for rec in predictions.to_dict("records"):
                recs.append({"year": model.year, "team": team, "position": pos, **rec,
                             "candidate_evidence_status": status})
            metrics.append({"year": model.year, "team": team, "position": pos,
                            "candidate_evidence_status": status,
                            "recommend_latency_ms": round(elapsed_ms, 3),
                            "returned_top_k": len(predictions), **info})

    predicted_cols = ["year", "team", "position", "rank", "player_id", "player_name",
                      "prior_teams", "als_score", "candidate_evidence_status"]
    predictions_df = pd.DataFrame(recs).reindex(columns=predicted_cols)
    technical_df = pd.DataFrame(metrics)
    stem = f"batch_{model.year}"
    rec_file = out / f"{stem}_top10.csv"
    technical_file = out / f"{stem}_technical_metrics.csv"
    skipped_file = out / f"{stem}_skipped_cases.csv"
    predictions_df.to_csv(rec_file, index=False)
    technical_df.to_csv(technical_file, index=False)
    pd.DataFrame(skipped, columns=["year", "team", "position", "reason"]).to_csv(skipped_file, index=False)
    summary = {
        "year": model.year,
        "evidence_status": status,
        "outcome_accuracy_measured": False,
        "note": "No signing outcomes were compared. Do not report Hit Rate/Precision/Recall from this runner.",
        "teams_requested": teams, "positions_requested": positions,
        "evaluated_cases": len(metrics), "skipped_cases": len(skipped),
        "top10_rows": len(recs), "training_seconds_recorded_in_model": model.training_seconds,
        "matrix_shape": [len(model.teams), len(model.player_ids)],
        "matrix_interactions": model.n_interactions,
        "matrix_density": model.n_interactions / (len(model.teams) * len(model.player_ids)),
        "average_case_coverage": float(technical_df["coverage"].mean()) if len(technical_df) else None,
        "average_case_cold_start_rate": float(technical_df["cold_start_rate"].mean()) if len(technical_df) else None,
        "average_recommend_latency_ms": float(technical_df["recommend_latency_ms"].mean()) if len(technical_df) else None,
        "model_factor_memory_bytes": int(model.user_factors.nbytes + model.item_factors.nbytes),
        "output_files": [str(rec_file), str(technical_file), str(skipped_file)],
    }
    summary_file = out / f"{stem}_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--research-candidates", help="Contract-derived leads, NOT VERIFIED")
    source.add_argument("--verified-candidates", help="Independently verified dated free-agent snapshot")
    p.add_argument("--cutoff", help="YYYY-MM-DD; required with --verified-candidates")
    p.add_argument("--teams", nargs="+", required=True)
    p.add_argument("--positions", nargs="+", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out-dir", default="outputs/batch")
    a = p.parse_args()
    if a.k < 1:
        p.error("--k must be positive")
    run_batch(a.model, a.research_candidates or a.verified_candidates,
              "exploratory" if a.research_candidates else "verified",
              a.teams, a.positions, a.out_dir, a.cutoff, a.k)


if __name__ == "__main__":
    cli()
