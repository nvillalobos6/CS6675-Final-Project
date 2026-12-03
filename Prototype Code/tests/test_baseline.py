from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nfl_cf import (ALSModel, candidates_for_year, evaluate, load_history,
                    read_snapshots, recommend, train)
from make_demo import main as make_demo


@pytest.fixture(scope="session")
def fixture_data():
    make_demo()
    root = Path(__file__).resolve().parents[1] / "data" / "demo"
    hist = load_history(root / "rosters.csv")
    cand = read_snapshots(root / "candidates.csv", "candidates")
    sign = read_snapshots(root / "signings.csv", "signings")
    rankings = read_snapshots(root / "rankings.csv", "rankings")
    return hist, cand, sign, rankings


def test_history_cutoff_excludes_future_teams_and_players(fixture_data):
    hist, *_ = fixture_data
    base = train(hist, 2024, seed=5, iterations=4)
    altered = pd.concat([hist, pd.DataFrame([{"season": 2024, "player_id": "FUTURE",
        "player_name": "Should be excluded", "team": "DEN", "position": "WR"}])], ignore_index=True)
    same = train(altered, 2024, seed=5, iterations=4)
    assert "FUTURE" not in same.player_ids
    np.testing.assert_allclose(base.user_factors, same.user_factors)
    np.testing.assert_allclose(base.item_factors, same.item_factors)


def test_train_save_recommend_and_cold_start(tmp_path, fixture_data):
    hist, cand, *_ = fixture_data
    model = train(hist, 2024, iterations=6, factors=4)
    path = tmp_path / "model.npz"
    model.save(path)
    reloaded = ALSModel.load(path)
    valid = candidates_for_year(cand, 2024, date(2024, 3, 11))
    preds, info = recommend(reloaded, valid, "DEN", "WR")
    assert (preds["position"] == "WR").all()
    assert len(preds) <= 10
    assert all(pid not in model.team_players_last_season.get("DEN", [])
               for pid in preds["player_id"])
    assert info["cold_start_candidates"] >= 2
    assert 0 < info["coverage"] < 1
    assert not any(pid.startswith("FAKE04") for pid in preds["player_id"])
    assert model.n_interactions > 0
    assert model.user_factors.shape == (len(model.teams), 4)


def test_future_candidate_snapshot_rejected(fixture_data):
    _, cand, *_ = fixture_data
    modified = cand.copy()
    modified.loc[(modified["year"] == 2024), "as_of_date"] = date(2024, 4, 1)
    with pytest.raises(ValueError, match="LEAKAGE"):
        candidates_for_year(modified, 2024, date(2024, 3, 11))


def test_backtest_is_explicitly_synthetic(fixture_data):
    hist, cand, sign, rank = fixture_data
    results = evaluate(hist, cand, sign, {2024: date(2024, 3, 11)},
                       [2024], ["DEN", "KC"], ["WR"], rank, iterations=5)
    assert len(results) == 2
    assert (results["baseline_type"] == "pre_offseason_quality").all()
    assert results["matrix_density"].between(0, 1).all()
    assert results["coverage"].between(0, 1).all()
    assert (results["training_seconds"] >= 0).all()


def test_unverified_signing_outcome_rejected(fixture_data):
    hist, cand, sign, rank = fixture_data
    bad = sign.copy()
    bad.loc[bad["year"] == 2024, "signed_date"] = date(2024, 3, 1)
    with pytest.raises(ValueError, match="precedes evaluation cutoff"):
        evaluate(hist, cand, bad, {2024: date(2024, 3, 11)},
                 [2024], ["DEN"], ["WR"], rank, iterations=3)


def test_previous_year_player_not_recommended(fixture_data):
    hist, cand, *_ = fixture_data
    model = train(hist, 2024, iterations=4)
    target_pid = next(iter(model.team_players_last_season["DEN"]))
    # Candidate list even if included cannot recommend known previous roster player.
    extra = pd.DataFrame([{
        "year": 2024, "as_of_date": date(2024, 3, 10), "player_id": target_pid,
        "player_name": "Deliberate prior-roster case", "position": "TE",
        "source_url": "synthetic-fixture://not-real-NFL-data"}])
    extended = pd.concat([cand, extra], ignore_index=True)
    pred, stats = recommend(model, extended, "DEN", "TE")
    assert pred.empty
    assert stats["excluded_previous_roster"] == 1
