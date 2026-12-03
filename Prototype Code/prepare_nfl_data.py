"""Download, normalize and audit nflverse data for the NFL ALS baseline.

This prepares real historical roster data for model training automatically.
It ALSO makes RESEARCH-ONLY proxies from retrospective contracts, NOT validated
historical free-agent lists or signing outcomes. Never report proxy backtests
as genuine NFL evaluation results.

Technical documentation:
https://nflreadpy.nflverse.com/api/load_functions/
https://nflreadr.nflverse.com/articles/dictionary_contracts.html
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from nfl_cf import TEAM_ALIASES, canonical_team, load_history

ROSTER_URL = "https://nflreadpy.nflverse.com/api/load_functions/"
CONTRACT_URL = "https://nflreadr.nflverse.com/articles/dictionary_contracts.html"


def as_pandas(frame: Any) -> pd.DataFrame:
    """Convert Polars returned by nflreadpy without requiring pyarrow."""
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_dicts"):
        return pd.DataFrame(frame.to_dicts())
    raise TypeError("Expected an nflreadpy Polars DataFrame (or pandas test fixture)")


def select_column(df: pd.DataFrame, names: list[str], label: str, required=True):
    for name in names:
        if name in df.columns:
            return df[name]
    if required:
        raise ValueError(f"{label}: none of columns {names} available; received {list(df.columns)}")
    return pd.Series(pd.NA, index=df.index)


def safe_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def normalize_rosters(raw: Any) -> pd.DataFrame:
    df = as_pandas(raw)
    out = pd.DataFrame({
        "player_id": safe_ids(select_column(df, ["gsis_id", "player_id"], "rosters")),
        "player_name": select_column(df, ["full_name", "player_name", "display_name"], "rosters").astype("string").fillna("").str.strip(),
        "team": canonical_team(select_column(df, ["team", "recent_team"], "rosters")),
        "position": select_column(df, ["position"], "rosters").astype("string").fillna("").str.upper().str.strip(),
        "season": pd.to_numeric(select_column(df, ["season"], "rosters"), errors="coerce"),
    })
    out = out.dropna(subset=["player_id", "team", "season"])
    out = out[(out["team"] != "") & (out["season"] % 1 == 0)].copy()
    out["season"] = out["season"].astype(int)
    # Identical team/player/year records should not get extra ALS weight.
    out = out.drop_duplicates(["season", "team", "player_id"]).sort_values(["season", "team", "player_id"])
    if out.empty:
        raise ValueError("Roster download yielded no usable team-player records")
    return out.reset_index(drop=True)


def normalize_players(raw: Any) -> pd.DataFrame:
    df = as_pandas(raw)
    out = pd.DataFrame({"player_id": safe_ids(select_column(df, ["gsis_id", "player_id"], "players"))})
    mapping = {"display_name": ["display_name", "full_name", "player_name"],
               "pfr_id": ["pfr_id"], "otc_id": ["otc_id"],
               "espn_id": ["espn_id"], "birth_date": ["birth_date", "birthdate"]}
    for dest, src in mapping.items():
        out[dest] = select_column(df, src, "players", required=False)
    return out.dropna(subset=["player_id"]).drop_duplicates("player_id").reset_index(drop=True)


def normalize_stats(raw: Any) -> pd.DataFrame:
    df = as_pandas(raw)
    out = pd.DataFrame({
        "player_id": safe_ids(select_column(df, ["player_id", "gsis_id"], "stats")),
        "season": pd.to_numeric(select_column(df, ["season"], "stats"), errors="coerce"),
        "position": select_column(df, ["position"], "stats", required=False).astype("string").fillna("").str.upper().str.strip(),
    })
    feature_cols = ["receptions", "receiving_yards", "receiving_tds", "targets", "carries", "rushing_yards", "rushing_tds",
                    "passing_yards", "passing_tds", "completions", "attempts", "games",
                    "def_tackles_solo", "def_tackle_assists", "def_tackles_for_loss",
                    "def_sacks", "def_qb_hits", "def_pass_defended", "def_interceptions",
                    "def_fumbles_forced", "def_tds"]
    present = []
    for feature in feature_cols:
        if feature in df.columns:
            present.append(feature)
            out[feature] = pd.to_numeric(df[feature], errors="coerce")
    out = out.dropna(subset=["player_id", "season"])
    out = out[out["season"] % 1 == 0].copy()
    out["season"] = out["season"].astype(int)
    # With summary_level='reg' this normally is already one player-season.
    # In the event the feed has duplicates, add additive counting stats.
    if out.duplicated(["season", "player_id"]).any():
        agg = {col: "sum" for col in present}
        agg["position"] = "first"
        out = out.groupby(["season", "player_id"], as_index=False).agg(agg)
    return out.sort_values(["season", "player_id"]).reset_index(drop=True)


def normalize_contracts(raw: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = as_pandas(raw)
    ids = safe_ids(select_column(df, ["gsis_id", "player_id"], "contracts"))
    top = pd.DataFrame({
        "player_id": ids,
        "player_name": select_column(df, ["player", "player_name"], "contracts", required=False),
        "position": select_column(df, ["position"], "contracts", required=False),
        "team": canonical_team(select_column(df, ["team"], "contracts", required=False)),
        "year_signed": pd.to_numeric(select_column(df, ["year_signed"], "contracts", required=False), errors="coerce"),
        "years": pd.to_numeric(select_column(df, ["years"], "contracts", required=False), errors="coerce"),
        "otc_id": select_column(df, ["otc_id"], "contracts", required=False),
        "player_page": select_column(df, ["player_page"], "contracts", required=False),
    }).dropna(subset=["player_id"])
    hist_rows = []
    if "contract_history" in df.columns:
        for idx, row in df.iterrows():
            pid = ids.iloc[idx]
            if pd.isna(pid):
                continue
            h = row.get("contract_history")
            if not isinstance(h, (list, tuple)):
                continue
            for item in h:
                if not isinstance(item, dict):
                    continue
                hist_rows.append({
                    "player_id": str(pid),
                    "year_signed": item.get("year_signed"),
                    "years": item.get("yrs", item.get("years")),
                    "team": item.get("team"),
                    "contract_type": item.get("contract_type"),
                    "contract_status_current": item.get("status"),
                    "source_url": (row.get("player_page") if isinstance(row.get("player_page"), str) and row.get("player_page").startswith("http") else CONTRACT_URL),
                })
    fields = ["player_id", "year_signed", "years", "team", "contract_type", "contract_status_current", "source_url"]
    hist = pd.DataFrame(hist_rows, columns=fields)
    if not hist.empty:
        hist["year_signed"] = pd.to_numeric(hist["year_signed"], errors="coerce")
        hist["years"] = pd.to_numeric(hist["years"], errors="coerce")
        hist["team"] = canonical_team(hist["team"])
        hist["contract_type"] = hist["contract_type"].astype("string").str.upper().str.strip()
        hist = hist.drop_duplicates(["player_id", "year_signed", "years", "team", "contract_type"])
    return top.reset_index(drop=True), hist.reset_index(drop=True)


def create_research_proxies(rosters: pd.DataFrame, history: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate rough contract-based leads; these are NOT valid pre-event snapshots."""
    cand_cols = ["year", "player_id", "player_name", "last_team", "position", "contract_year_signed",
                 "contract_years", "scheduled_expiration_year", "evidence_status", "method", "source_url"]
    sign_cols = ["year", "player_id", "player_name", "new_team", "previous_teams", "position",
                 "contract_type", "signed_year", "exact_signed_date", "evidence_status", "method", "source_url"]
    empty_cand, empty_sign = pd.DataFrame(columns=cand_cols), pd.DataFrame(columns=sign_cols)
    if history.empty or rosters.empty:
        return empty_cand, empty_sign
    last = rosters[rosters["season"] == year - 1].copy()
    if last.empty:
        return empty_cand, empty_sign
    last = last.drop_duplicates("player_id").set_index("player_id")
    ch = history.copy()
    ch = ch.dropna(subset=["player_id", "year_signed", "years"])
    ch = ch[ch["years"] > 0].copy()
    # Important: NO information from deals signed in or after target year is
    # considered while creating the candidate proxy.
    prior = ch[ch["year_signed"] < year].copy()
    prior["scheduled_expiration_year"] = prior["year_signed"] + prior["years"]
    # Most recent dated deal is a deliberately imperfect approximation.
    latest = prior.sort_values(["player_id", "year_signed", "years"]).drop_duplicates("player_id", keep="last")
    pending = latest[(latest["scheduled_expiration_year"] <= year) & latest["player_id"].isin(last.index)].copy()
    rows = []
    for h in pending.itertuples():
        r = last.loc[h.player_id]
        rows.append({
            "year": year, "player_id": h.player_id, "player_name": r.player_name,
            "last_team": r.team, "position": r.position, "contract_year_signed": int(h.year_signed),
            "contract_years": int(h.years), "scheduled_expiration_year": int(h.scheduled_expiration_year),
            "evidence_status": "UNVERIFIED_INFERRED", "method": "last_known_contract_scheduled_end_not_FA_proof",
            "source_url": h.source_url if isinstance(h.source_url, str) and h.source_url.startswith("http") else CONTRACT_URL,
        })
    candidates = pd.DataFrame(rows, columns=cand_cols)
    # Contract type UFA is a retrospective label, and year_signed has no exact day.
    outcome_rows = []
    ufa = ch[(ch["year_signed"] == year) & ch["contract_type"].isin(["UFA", "SFA"])].copy()
    prior_team_map = (rosters[rosters["season"] == year - 1].groupby("player_id")["team"]
                      .apply(lambda col: ";".join(sorted(set(col.astype(str))))).to_dict())
    names = last["player_name"].to_dict()
    poses = last["position"].to_dict()
    for h in ufa.itertuples():
        previous = prior_team_map.get(h.player_id, "")
        if not previous or not isinstance(h.team, str) or not h.team.strip():
            continue
        new_team = h.team.strip().upper()
        if new_team in previous.split(";") or "/" in new_team:
            continue  # Avoid obvious re-signings/ambiguous contracts.
        outcome_rows.append({"year": year, "player_id": h.player_id,
            "player_name": names.get(h.player_id, ""), "new_team": new_team,
            "previous_teams": previous, "position": poses.get(h.player_id, ""),
            "contract_type": h.contract_type, "signed_year": year,
            "exact_signed_date": "UNKNOWN", "evidence_status": "UNVERIFIED_INFERRED",
            "method": "retrospective_contract_UFA_not_transaction_confirmation",
            "source_url": h.source_url if isinstance(h.source_url, str) and h.source_url.startswith("http") else CONTRACT_URL})
    signings = pd.DataFrame(outcome_rows, columns=sign_cols)
    return candidates, signings


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fetch_and_prepare(nfl: Any, start: int, end: int, year: int, out_dir: str | Path,
                      with_stats=True, with_contracts=True, with_players=True) -> dict:
    if start > end or end >= year:
        raise ValueError("Require start <= end < target offseason year to avoid look-ahead")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seasons = list(range(start, end + 1))
    report = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_seasons": seasons, "target_offseason": year,
        "provenance": {"nflreadpy": ROSTER_URL, "contracts_dictionary": CONTRACT_URL},
        "warnings": [], "files": {}, "rows": {}}

    def _fetch(name: str, fn: Any, *, required: bool = False):
        try:
            print(f"Downloading {name} via nflreadpy ...", flush=True)
            frame = fn()
            if hasattr(frame, "write_parquet"):
                dest = out / "raw" / (name + ".parquet")
                dest.parent.mkdir(parents=True, exist_ok=True)
                frame.write_parquet(str(dest))
                report["files"]["raw_" + name] = str(dest)
            return frame
        except Exception as exc:
            if required:
                raise RuntimeError(f"Required {name} download failed; check Internet and nflreadpy version: {exc}") from exc
            report["warnings"].append(f"Optional {name} unavailable: {type(exc).__name__}: {exc}")
            print(f"WARNING: {name} unavailable: {exc}")
            return None

    roster_data = _fetch("rosters", lambda: nfl.load_rosters(seasons), required=True)
    rosters = normalize_rosters(roster_data)
    if rosters["season"].min() > start or rosters["season"].max() < end:
        report["warnings"].append("Missing at least one boundary season; check source coverage")
    save_table(rosters, out / "rosters.csv")
    report["files"]["history"] = str(out / "rosters.csv")
    report["rows"]["rosters"] = len(rosters)

    if with_players:
        data = _fetch("players", nfl.load_players)
        if data is not None:
            try:
                players = normalize_players(data)
                save_table(players, out / "players.csv")
                report["files"]["players"] = str(out / "players.csv")
                report["rows"]["players"] = len(players)
            except (ValueError, KeyError) as exc:
                report["warnings"].append(f"Players normalization failed: {exc}")

    if with_stats:
        data = _fetch("player_stats", lambda: nfl.load_player_stats(seasons, summary_level="reg"))
        if data is not None:
            try:
                stats = normalize_stats(data)
                save_table(stats, out / "player_stats.csv")
                report["files"]["player_stats"] = str(out / "player_stats.csv")
                report["rows"]["player_stats"] = len(stats)
                report["rows"]["stats_player_ids_not_in_rosters"] = len(set(stats.player_id) - set(rosters.player_id))
            except (ValueError, KeyError) as exc:
                report["warnings"].append(f"Stats normalization failed: {exc}")

    history = pd.DataFrame()
    if with_contracts:
        data = _fetch("contracts", nfl.load_contracts)
        if data is not None:
            try:
                flat, history = normalize_contracts(data)
                save_table(flat, out / "contracts.csv")
                save_table(history, out / "contract_history.csv")
                report["files"]["contracts"] = str(out / "contracts.csv")
                report["files"]["contract_history"] = str(out / "contract_history.csv")
                report["rows"]["contracts"] = len(flat)
                report["rows"]["contract_history"] = len(history)
                report["rows"]["contracts_without_gsis_id"] = len(as_pandas(data)) - len(flat)
            except (ValueError, KeyError) as exc:
                report["warnings"].append(f"Contracts normalization failed: {exc}")

    research_c, research_s = create_research_proxies(rosters, history, year)
    research_c_path = out / f"candidate_research_{year}_NOT_VERIFIED.csv"
    research_s_path = out / f"signing_research_{year}_NOT_VERIFIED.csv"
    save_table(research_c, research_c_path)
    save_table(research_s, research_s_path)
    report["files"]["candidate_research_NOT_VERIFIED"] = str(research_c_path)
    report["files"]["signing_research_NOT_VERIFIED"] = str(research_s_path)
    report["rows"]["candidate_research_NOT_VERIFIED"] = len(research_c)
    report["rows"]["signing_research_NOT_VERIFIED"] = len(research_s)
    report["warnings"].append("Candidate/signing research files are NOT verified pre-cutoff eligibility/outcome lists. "
                              "No legitimate signing backtest can be run from them without independently dated evidence.")
    # Validate the exact output contract expected by existing model trainer.
    load_history(out / "rosters.csv")
    report_path = out / "data_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Normalized data saved under {out}; training rosters={len(rosters):,}; report={report_path}")
    print("IMPORTANT: contract-derived candidate/signing lists are RESEARCH LEADS, not verified NFL results.")
    return report


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=2016)
    ap.add_argument("--end", type=int, default=2023)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--out-dir", default="data/real")
    ap.add_argument("--skip-stats", action="store_true")
    ap.add_argument("--skip-contracts", action="store_true")
    ap.add_argument("--skip-players", action="store_true")
    args = ap.parse_args()
    try:
        import nflreadpy as nfl
    except ImportError as exc:
        raise SystemExit("Missing nflreadpy. Run: python -m pip install -r requirements.txt") from exc
    fetch_and_prepare(nfl, args.start, args.end, args.year, args.out_dir,
                      not args.skip_stats, not args.skip_contracts, not args.skip_players)


if __name__ == "__main__":
    cli()
