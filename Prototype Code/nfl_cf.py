"""NFL free agency implicit-feedback ALS baseline.

Inputs (CSV):
  history: player_id, player_name, team, position, season
  candidates: year, as_of_date, player_id, player_name, position, source_url
  signings: year, signed_date, team, player_id, position, acquisition_type, source_url
  optional rankings: year, as_of_date, player_id, score, source_url

No NFL transaction data are inferred from subsequent season roster membership.
Only transactions explicitly labeled 'external_free_agent' are positive outcomes.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WFT": "WAS", "WSH": "WAS"}
REQUIRED_HISTORY = {"player_id", "player_name", "team", "position", "season"}
REQUIRED_CANDIDATES = {"year", "as_of_date", "player_id", "player_name", "position", "source_url"}
REQUIRED_SIGNINGS = {"year", "signed_date", "team", "player_id", "position", "acquisition_type", "source_url"}
REQUIRED_RANKINGS = {"year", "as_of_date", "player_id", "score", "source_url"}


def require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{label}: missing required columns: {sorted(missing)}")


def canonical_team(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.upper()
    return s.replace(TEAM_ALIASES)


def parse_years(df: pd.DataFrame, col: str, label: str) -> pd.Series:
    years = pd.to_numeric(df[col], errors="coerce")
    if years.isna().any() or (years % 1 != 0).any():
        raise ValueError(f"{label}: invalid {col} values")
    return years.astype(int)


def load_history(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"player_id": "string"})
    require_columns(df, REQUIRED_HISTORY, "history")
    df = df.copy()
    df["season"] = parse_years(df, "season", "history")
    df["team"] = canonical_team(df["team"])
    df["player_id"] = df["player_id"].astype("string").str.strip()
    df["player_name"] = df["player_name"].astype("string").fillna("").str.strip()
    df["position"] = df["position"].astype("string").fillna("").str.strip().str.upper()
    df = df.dropna(subset=["player_id", "team"])
    df = df[(df["player_id"] != "") & (df["team"] != "")]
    return df.drop_duplicates(["season", "team", "player_id"])


def read_snapshots(path: str | Path, kind: str) -> pd.DataFrame:
    required = {"candidates": REQUIRED_CANDIDATES, "signings": REQUIRED_SIGNINGS,
                "rankings": REQUIRED_RANKINGS}[kind]
    df = pd.read_csv(path, dtype={"player_id": "string"})
    require_columns(df, required, kind)
    df = df.copy()
    df["year"] = parse_years(df, "year", kind)
    if df["source_url"].isna().any() or (df["source_url"].astype(str).str.strip() == "").any():
        raise ValueError(f"{kind}: a provenance source_url is required for every record")
    df["player_id"] = df["player_id"].astype("string").str.strip()
    if df["player_id"].isna().any() or (df["player_id"] == "").any():
        raise ValueError(f"{kind}: player_id cannot be empty")
    if kind == "candidates":
        df["position"] = df["position"].astype("string").str.strip().str.upper()
        df["player_name"] = df["player_name"].astype("string").str.strip()
    if kind == "signings":
        df["team"] = canonical_team(df["team"])
        df["position"] = df["position"].astype("string").str.strip().str.upper()
        df["acquisition_type"] = df["acquisition_type"].astype("string").str.lower().str.strip()
    if kind == "rankings":
        df["score"] = pd.to_numeric(df["score"], errors="raise")
    date_col = {"candidates": "as_of_date", "rankings": "as_of_date", "signings": "signed_date"}[kind]
    try:
        dates = pd.to_datetime(df[date_col], format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{kind}: {date_col} must be YYYY-MM-DD") from exc
    df[date_col] = dates.dt.date
    if df.duplicated(["year", "player_id"] if kind != "signings" else ["year", "team", "player_id"]).any():
        raise ValueError(f"{kind}: duplicate player entries in same year/team")
    return df


def candidates_for_year(candidates: pd.DataFrame, year: int, cutoff: date) -> pd.DataFrame:
    df = candidates.loc[candidates["year"] == year].copy()
    if df.empty:
        raise ValueError(f"No documented candidate snapshot for {year}")
    if (df["as_of_date"] > cutoff).any():
        raise ValueError(f"CANDIDATE DATA LEAKAGE: snapshot contains data dated after {cutoff}")
    # Must be a pre-event snapshot. The caller is responsible for verifying real free-agent status.
    return df


def signings_for_year(signings: pd.DataFrame, year: int, cutoff: date) -> pd.DataFrame:
    df = signings.loc[(signings["year"] == year) &
                      (signings["acquisition_type"] == "external_free_agent")].copy()
    if not df.empty and (df["signed_date"] < cutoff).any():
        raise ValueError(f"Outcome date precedes evaluation cutoff {cutoff}; check data")
    return df


def rankings_for_year(rankings: pd.DataFrame, year: int, cutoff: date) -> pd.DataFrame:
    df = rankings.loc[rankings["year"] == year].copy()
    if not df.empty and (df["as_of_date"] > cutoff).any():
        raise ValueError("RANKING DATA LEAKAGE: ranking published after prediction cutoff")
    return df


@dataclass
class ALSModel:
    year: int
    teams: list[str]
    player_ids: list[str]
    user_factors: np.ndarray
    item_factors: np.ndarray
    positive_teams_by_player: dict[str, int]
    team_players_last_season: dict[str, list[str]]
    n_interactions: int
    training_seconds: float
    backend: str
    settings: dict

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "year": self.year, "teams": self.teams, "player_ids": self.player_ids,
            "positive_teams_by_player": self.positive_teams_by_player,
            "team_players_last_season": self.team_players_last_season,
            "n_interactions": self.n_interactions, "training_seconds": self.training_seconds,
            "backend": self.backend, "settings": self.settings,
        }
        np.savez_compressed(path, user_factors=self.user_factors,
                            item_factors=self.item_factors,
                            metadata=json.dumps(metadata))

    @classmethod
    def load(cls, path: str | Path) -> "ALSModel":
        # Only load models you created or trust. NumPy data are not pickled.
        with np.load(path, allow_pickle=False) as z:
            md = json.loads(str(z["metadata"].item()))
            uf, itf = z["user_factors"].copy(), z["item_factors"].copy()
        return cls(user_factors=uf, item_factors=itf, **md)


def _als_update(obs: sparse.csr_matrix, fixed: np.ndarray, alpha: float,
                regularization: float) -> np.ndarray:
    """Hu/Koren/Volinsky implicit ALS normal equations for binary interactions.
    Positive preference 1, C_positive=1+alpha; unobserved preference 0, C=1.
    """
    d = fixed.shape[1]
    gram = fixed.T @ fixed + regularization * np.eye(d)
    result = np.zeros((obs.shape[0], d), dtype=np.float64)
    for row in range(obs.shape[0]):
        start, stop = obs.indptr[row], obs.indptr[row + 1]
        ids = obs.indices[start:stop]
        if not len(ids):
            continue
        Y = fixed[ids]
        A = gram + alpha * (Y.T @ Y)
        b = (1 + alpha) * Y.sum(axis=0)
        result[row] = np.linalg.solve(A, b)
    return result


def fit_factors(matrix: sparse.csr_matrix, backend: str, factors: int,
                iterations: int, alpha: float, regularization: float,
                seed: int) -> tuple[np.ndarray, np.ndarray]:
    if matrix.nnz == 0:
        raise ValueError("No historical interactions available for training")
    if factors <= 0 or iterations <= 0 or alpha <= 0 or regularization <= 0:
        raise ValueError("Training hyperparameters must be positive")
    if backend == "implicit":
        try:
            from implicit.als import AlternatingLeastSquares
        except ImportError as exc:
            raise ImportError("Install optional package: python -m pip install implicit") from exc
        conf = matrix.astype(np.float32).copy()
        conf.data[:] = 1.0 + alpha
        model = AlternatingLeastSquares(factors=factors, iterations=iterations,
                     regularization=regularization, random_state=seed)
        model.fit(conf, show_progress=False)
        return np.asarray(model.user_factors), np.asarray(model.item_factors)
    if backend != "numpy":
        raise ValueError("Unknown backend. Use 'numpy' or 'implicit'.")
    rng = np.random.default_rng(seed)
    # Exact dense normal-equation solves on top of a sparse interaction matrix.
    # Suitable for the small 32-team baseline; optimized C++ backend above scales better.
    X = rng.normal(0, 0.1, (matrix.shape[0], factors))
    Y = rng.normal(0, 0.1, (matrix.shape[1], factors))
    for _ in range(iterations):
        X = _als_update(matrix, Y, alpha, regularization)
        Y = _als_update(matrix.T.tocsr(), X, alpha, regularization)
    return X, Y


def train(history: pd.DataFrame, year: int, backend: str = "numpy", factors: int = 8,
          iterations: int = 12, alpha: float = 20., regularization: float = 0.1,
          seed: int = 42) -> ALSModel:
    hist = history.loc[history["season"] < year].copy()
    if hist.empty:
        raise ValueError(f"No training history before offseason {year}")
    interactions = hist[["team", "player_id"]].drop_duplicates()
    teams = sorted(interactions["team"].astype(str).unique().tolist())
    players = sorted(interactions["player_id"].astype(str).unique().tolist())
    team_to_index = {t: idx for idx, t in enumerate(teams)}
    player_to_index = {p: idx for idx, p in enumerate(players)}
    rows = interactions["team"].map(team_to_index).to_numpy(dtype=np.int64)
    cols = interactions["player_id"].map(player_to_index).to_numpy(dtype=np.int64)
    matrix = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                               shape=(len(teams), len(players))).tocsr()
    matrix.data[:] = 1.
    t0 = time.perf_counter()
    uf, pf = fit_factors(matrix, backend, factors, iterations, alpha, regularization, seed)
    elapsed = time.perf_counter() - t0
    counts = interactions.groupby("player_id")["team"].nunique().astype(int).to_dict()
    last = hist[hist["season"] == year - 1]
    last_map = {str(t): sorted(g["player_id"].astype(str).unique().tolist())
                for t, g in last.groupby("team")}
    return ALSModel(year=year, teams=teams, player_ids=players,
        user_factors=uf, item_factors=pf, positive_teams_by_player=counts,
        team_players_last_season=last_map, n_interactions=int(matrix.nnz),
        training_seconds=elapsed, backend=backend,
        settings={"factors": factors, "iterations": iterations,
                  "alpha": alpha, "regularization": regularization, "seed": seed,
                  "python": platform.python_version()})


def recommend(model: ALSModel, candidates: pd.DataFrame, team: str,
              position: str, k: int = 10) -> tuple[pd.DataFrame, dict]:
    team = TEAM_ALIASES.get(team.strip().upper(), team.strip().upper())
    position = position.upper().strip()
    if team not in model.teams:
        raise ValueError(f"Unknown team {team}; training teams: {model.teams}")
    cand = candidates[(candidates["year"] == model.year) &
                      (candidates["position"] == position)].copy()
    if cand.empty:
        raise ValueError(f"No candidate snapshot rows for {position} in {model.year}")
    eligible_initial = len(cand)
    already = set(model.team_players_last_season.get(team, []))
    cand = cand[~cand["player_id"].isin(already)].copy()
    excluded_roster = eligible_initial - len(cand)
    player_map = {pid: i for i, pid in enumerate(model.player_ids)}
    cand["prior_teams"] = cand["player_id"].map(model.positive_teams_by_player).fillna(0).astype(int)
    cold = cand[cand["prior_teams"] == 0].copy()
    one_team = int((cand["prior_teams"] == 1).sum())
    multiple_teams = int((cand["prior_teams"] >= 2).sum())
    known = cand[cand["prior_teams"] > 0].copy()
    if not known.empty:
        user = model.user_factors[model.teams.index(team)]
        indices = np.array([player_map[p] for p in known["player_id"]], dtype=int)
        known["als_score"] = model.item_factors[indices] @ user
        known = known.sort_values(["als_score", "player_id"], ascending=[False, True])
    else:
        known["als_score"] = pd.Series(dtype=float)
    known = known.head(k).reset_index(drop=True)
    known.insert(0, "rank", np.arange(1, len(known) + 1))
    denom = len(cand)
    stats = {
        "team": team, "year": model.year, "position": position,
        "position_candidates_before_roster_filter": int(eligible_initial),
        "excluded_previous_roster": int(excluded_roster),
        "eligible_candidates": int(denom),
        "represented_candidates": int(len(cand) - len(cold)),
        "cold_start_candidates": int(len(cold)),
        "one_team_history_candidates": one_team,
        "multiple_team_history_candidates": multiple_teams,
        "coverage": float((len(cand) - len(cold)) / denom) if denom else None,
        "cold_start_rate": float(len(cold) / denom) if denom else None,
        "matrix_shape": [len(model.teams), len(model.player_ids)],
        "matrix_interactions": model.n_interactions,
        "matrix_density": model.n_interactions / (len(model.teams) * len(model.player_ids)),
        "training_seconds": model.training_seconds,
        "model_byte_size": int(model.user_factors.nbytes + model.item_factors.nbytes),
        "backend": model.backend,
    }
    return known, stats


def ranking_order(cand: pd.DataFrame, rank_df: pd.DataFrame | None,
                  model: ALSModel) -> list[str]:
    if rank_df is not None:
        x = cand.merge(rank_df[["player_id", "score"]], on="player_id", how="inner")
        x = x.sort_values(["score", "player_id"], ascending=[False, True])
        return x["player_id"].tolist()
    # Clearly labeled fallback: NOT an independent player-quality ranking.
    x = cand.copy()
    x["popularity"] = x["player_id"].map(model.positive_teams_by_player).fillna(0).astype(int)
    x = x.sort_values(["popularity", "player_id"], ascending=[False, True])
    return x["player_id"].tolist()


def evaluate(history: pd.DataFrame, candidates: pd.DataFrame,
             signings: pd.DataFrame, cutoffs: dict[int, date],
             years: list[int], teams: list[str], positions: list[str],
             rankings: pd.DataFrame | None = None, backend: str = "numpy", k: int = 10,
             factors: int = 8, iterations: int = 12, alpha: float = 20.,
             regularization: float = 0.1, seed: int = 42) -> pd.DataFrame:
    rows = []
    for year in years:
        cutoff = cutoffs[year]
        year_cand = candidates_for_year(candidates, year, cutoff)
        year_sign = signings_for_year(signings, year, cutoff)
        year_rank = rankings_for_year(rankings, year, cutoff) if rankings is not None else None
        model = train(history, year, backend, factors, iterations, alpha, regularization, seed)
        for team in teams:
            t = TEAM_ALIASES.get(team.upper(), team.upper())
            for position in positions:
                p = position.upper()
                temp = year_cand[year_cand["position"] == p]
                if temp.empty:
                    continue
                tick = time.perf_counter()
                predictions, info = recommend(model, year_cand, t, p, k)
                latency = time.perf_counter() - tick
                eligible = temp[~temp["player_id"].isin(model.team_players_last_season.get(t, []))]
                # Evaluate only qualifying external FA signings at the requested position.
                ground_truth = set(year_sign.loc[(year_sign["team"] == t) &
                                                 (year_sign["position"] == p), "player_id"])
                missing_pool = ground_truth - set(eligible["player_id"])
                if missing_pool:
                    raise ValueError(f"Incomplete {year} {t} {p} candidate pool: "
                                     f"{sorted(missing_pool)} were signed but absent/ineligible. "
                                     "Fix the snapshot before evaluating.")
                positives = ground_truth
                predicted = predictions["player_id"].tolist()
                hits = len(set(predicted) & positives)
                pop = ranking_order(eligible, year_rank, model)[:k]
                pop_hits = len(set(pop) & positives)
                rows.append({
                    "year": year, "team": t, "position": p, "cutoff": str(cutoff),
                    "training_seconds": round(model.training_seconds, 6),
                    "recommend_latency_ms": round(latency * 1000, 3),
                    "n_actual_signings": len(positives), "n_predictions": len(predicted),
                    "n_hits": hits, "hit_at_k": int(hits > 0) if positives else np.nan,
                    "precision_at_k": hits / k,
                    "recall_at_k": hits / len(positives) if positives else np.nan,
                    "baseline_type": "pre_offseason_quality" if year_rank is not None else "history_popularity",
                    "control_hit_at_k": int(pop_hits > 0) if positives else np.nan,
                    "control_precision_at_k": pop_hits / k,
                    "control_recall_at_k": pop_hits / len(positives) if positives else np.nan,
                    "n_actual_missing_candidate_pool": 0,
                    **{k2: v for k2, v in info.items() if k2 in
                       ("coverage", "cold_start_rate", "eligible_candidates", "cold_start_candidates", "one_team_history_candidates", "multiple_team_history_candidates", "matrix_density", "matrix_interactions")},
                })
    return pd.DataFrame(rows)


def cutoff_map(texts: list[str]) -> dict[int, date]:
    result = {}
    for item in texts:
        year, sep, d = item.partition(":")
        if not sep:
            raise ValueError("Each --cutoff must have YEAR:YYYY-MM-DD format")
        date_parsed = date.fromisoformat(d)
        if date_parsed.year != int(year):
            raise ValueError("Cutoff year and date must agree")
        result[int(year)] = date_parsed
    return result


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="Train and save a pre-offseason ALS model")
    p_train.add_argument("--history", required=True)
    p_train.add_argument("--year", required=True, type=int)
    p_train.add_argument("--output", required=True)
    p_train.add_argument("--backend", choices=["numpy", "implicit"], default="numpy")
    p_train.add_argument("--factors", type=int, default=8)
    p_train.add_argument("--iterations", type=int, default=12)
    p_train.add_argument("--alpha", type=float, default=20.)
    p_train.add_argument("--regularization", type=float, default=0.1)
    p_train.add_argument("--seed", type=int, default=42)

    p_rec = sub.add_parser("recommend", help="Load existing model and rank a documented candidate snapshot")
    p_rec.add_argument("--model", required=True)
    p_rec.add_argument("--candidates", required=True)
    p_rec.add_argument("--cutoff", required=True, help="YYYY-MM-DD (must match model year)")
    p_rec.add_argument("--team", required=True)
    p_rec.add_argument("--position", required=True)
    p_rec.add_argument("--k", type=int, default=10)
    p_rec.add_argument("--output")

    p_eval = sub.add_parser("evaluate", help="Chronological backtesting against known qualifying FA signings")
    p_eval.add_argument("--history", required=True)
    p_eval.add_argument("--candidates", required=True)
    p_eval.add_argument("--signings", required=True)
    p_eval.add_argument("--rankings", help="Optional pre-cutoff player-quality scores for control")
    p_eval.add_argument("--cutoff", required=True, action="append", help="YEAR:YYYY-MM-DD; repeat for years")
    p_eval.add_argument("--teams", required=True, nargs="+")
    p_eval.add_argument("--positions", required=True, nargs="+")
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument("--backend", choices=["numpy", "implicit"], default="numpy")
    p_eval.add_argument("--output", required=True)
    p_eval.add_argument("--factors", type=int, default=8)
    p_eval.add_argument("--iterations", type=int, default=12)
    p_eval.add_argument("--alpha", type=float, default=20.)
    p_eval.add_argument("--regularization", type=float, default=0.1)
    p_eval.add_argument("--seed", type=int, default=42)

    a = parser.parse_args()
    if a.command == "train":
        model = train(load_history(a.history), a.year, a.backend, a.factors,
                      a.iterations, a.alpha, a.regularization, a.seed)
        model.save(a.output)
        print(json.dumps({"model": a.output, "offseason": model.year,
              "matrix_shape": [len(model.teams), len(model.player_ids)],
              "interactions": model.n_interactions, "training_seconds": model.training_seconds,
              "backend": model.backend}, indent=2))
    elif a.command == "recommend":
        model = ALSModel.load(a.model)
        cutoff = date.fromisoformat(a.cutoff)
        if cutoff.year != model.year:
            raise ValueError("Cutoff must be in model year")
        cand = candidates_for_year(read_snapshots(a.candidates, "candidates"), model.year, cutoff)
        tick = time.perf_counter()
        pred, info = recommend(model, cand, a.team, a.position, a.k)
        info["recommend_latency_ms"] = round((time.perf_counter() - tick) * 1000, 3)
        if a.output:
            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            pred.to_csv(a.output, index=False)
        print(pred[["rank", "player_name", "position", "prior_teams", "als_score"]].to_string(index=False))
        print(json.dumps(info, indent=2))
    elif a.command == "evaluate":
        cutoffs = cutoff_map(a.cutoff)
        frame = evaluate(load_history(a.history), read_snapshots(a.candidates, "candidates"),
                         read_snapshots(a.signings, "signings"), cutoffs, sorted(cutoffs),
                         a.teams, a.positions,
                         read_snapshots(a.rankings, "rankings") if a.rankings else None,
                         a.backend, a.k, a.factors, a.iterations, a.alpha,
                         a.regularization, a.seed)
        if frame.empty:
            raise ValueError("No evaluations could be made; inspect teams/positions/candidate pool")
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(a.output, index=False)
        print(frame.to_string(index=False))
        print("\nPer-case metrics saved to", a.output)
        print("Recall@K skips cases with zero qualifying signings. "
              "Only include verified real data when reporting paper results.")


if __name__ == "__main__":
    cli()
