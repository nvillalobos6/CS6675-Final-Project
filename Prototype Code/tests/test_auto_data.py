"""Offline contract tests for nflreadpy schema normalization and no-leakage behavior."""
from pathlib import Path
import sys
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_nfl_data import (normalize_rosters, normalize_players, normalize_stats,
                              normalize_contracts, create_research_proxies, fetch_and_prepare)
from nfl_cf import load_history, train
from run_real_baseline import run_pipeline


class FakeNFL:
    def load_rosters(self, seasons):
        rows = []
        for season in seasons:
            rows += [{"gsis_id":"00-A", "full_name":"Alpha Receiver", "team":"OAK", "position":"WR", "season":season},
                     {"gsis_id":"00-B", "full_name":"Bravo Receiver", "team":"DEN", "position":"WR", "season":season},
                     {"gsis_id":"00-C", "full_name":"Charlie Receiver", "team":"KC", "position":"WR", "season":season},
                     {"gsis_id":"00-D", "full_name":"Delta Receiver", "team":"DEN", "position":"WR", "season":season}]
        # Prove future season is not requested: fake source only returns requested seasons.
        return pd.DataFrame(rows + [rows[0]])  # duplicate

    def load_players(self):
        return pd.DataFrame([{"gsis_id":"00-A","display_name":"Alpha Receiver","pfr_id":"Alpha01"},
                             {"gsis_id":"00-B","display_name":"Bravo Receiver","pfr_id":"Bravo02"}])

    def load_player_stats(self, seasons, summary_level):
        assert summary_level == 'reg'
        return pd.DataFrame([{"player_id":"00-A", "season":2023, "position":"WR",
                              "receptions":40,"receiving_yards":650,"receiving_tds":6},
                             {"player_id":"00-B", "season":2023,"position":"WR",
                              "receptions":25,"receiving_yards":300,"receiving_tds":3}])

    def load_contracts(self):
        return pd.DataFrame([
            {"gsis_id":"00-A", "player":"Alpha Receiver", "team":"LV", "position":"WR", "year_signed":2022, "years":2,
             "player_page":"https://overthecap.com/player/alpha/1",
             "contract_history":[{"year_signed":2022,"yrs":2,"team":"LV","contract_type":"UFA","status":"Expired"},
                                 {"year_signed":2024,"yrs":2,"team":"DEN","contract_type":"UFA","status":"Active"}]},
            {"gsis_id":"00-B", "player":"Bravo Receiver", "team":"DEN", "position":"WR", "year_signed":2023, "years":3,
             "player_page":pd.NA,
             "contract_history":[{"year_signed":2023,"yrs":3,"team":"DEN","contract_type":"Extension","status":"Active"}]},
            {"gsis_id":"00-C", "player":"Charlie Receiver", "team":"KC", "position":"WR", "year_signed":2022, "years":2,
             "player_page":pd.NA,
             "contract_history":[{"year_signed":2022,"yrs":2,"team":"KC","contract_type":"UFA","status":"Expired"},
                                 {"year_signed":2024,"yrs":1,"team":"KC","contract_type":"UFA","status":"Expired"}]},
            {"gsis_id":"00-D", "player":"Delta Receiver", "team":"DEN", "position":"WR", "year_signed":2022, "years":2,
             "player_page":pd.NA,
             "contract_history":[{"year_signed":2022,"yrs":2,"team":"DEN","contract_type":"UFA","status":"Expired"}]},
        ])


def test_nflverse_roster_normalization_and_deduplication():
    frames = FakeNFL().load_rosters([2022, 2023])
    out = normalize_rosters(frames)
    assert len(out) == 8
    assert set(out.loc[out.player_id == '00-A', 'team']) == {'LV'}
    assert set(out.columns) == {'player_id', 'player_name', 'team', 'position', 'season'}


def test_contract_candidates_ignore_target_year_future_signings():
    fake = FakeNFL()
    roster = normalize_rosters(fake.load_rosters([2022, 2023]))
    top, history = normalize_contracts(fake.load_contracts())
    assert len(top) == 4 and len(history) == 6
    candidates, signings = create_research_proxies(roster, history, 2024)
    assert set(candidates.player_id) == {'00-A', '00-C', '00-D'}
    assert '00-B' not in set(candidates.player_id)
    assert set(signings.player_id) == {'00-A'}
    assert (candidates.evidence_status == 'UNVERIFIED_INFERRED').all()
    assert (signings.exact_signed_date == 'UNKNOWN').all()
    assert 'as_of_date' not in candidates.columns
    assert 'signed_date' not in signings.columns


def test_full_downloader_builds_files_offline(tmp_path):
    report = fetch_and_prepare(FakeNFL(), 2022, 2023, 2024, tmp_path)
    assert report['rows']['rosters'] == 8
    assert report['rows']['player_stats'] == 2
    assert report['rows']['contract_history'] == 6
    assert report['rows']['candidate_research_NOT_VERIFIED'] == 3
    assert report['rows']['signing_research_NOT_VERIFIED'] == 1
    assert 'candidate_research_NOT_VERIFIED' in report['files']
    assert (tmp_path / 'data_report.json').exists()
    hist = load_history(tmp_path / 'rosters.csv')
    model = train(hist, 2024, factors=2, iterations=2)
    assert 'LV' in model.teams
    assert len(model.player_ids) == 4


def test_reject_training_cutoff_leak(tmp_path):
    with pytest.raises(ValueError, match='start <= end < target'):
        fetch_and_prepare(FakeNFL(), 2022, 2024, 2024, tmp_path)


def test_one_command_pipeline_saves_real_roster_model_and_provisional_preview(tmp_path):
    args = SimpleNamespace(data_dir=str(tmp_path / 'data'), output_dir=str(tmp_path / 'outputs'),
        refresh=False, start=2022, year=2024, team='DEN', position='WR', k=10,
        skip_stats=False, skip_contracts=False, skip_players=False,
        backend='numpy', factors=2, iterations=3, alpha=20., regularization=0.1,
        seed=42, no_preview=False)
    result = run_pipeline(args, FakeNFL())
    assert Path(result['model']).exists()
    out = tmp_path / 'outputs' / 'EXPLORATORY_NOT_VERIFIED_2024_DEN_WR.csv'
    assert out.exists()
    assert (pd.read_csv(out).evidence_status == 'NOT_VERIFIED_RESEARCH_PROXY').all()


def test_partial_optional_sources_are_reported_without_blocking_training(tmp_path):
    fake = FakeNFL()
    def fail():
        raise OSError('testing optional source outage')
    fake.load_contracts = fail
    report = fetch_and_prepare(fake, 2022, 2023, 2024, tmp_path)
    assert any('contracts unavailable' in msg for msg in report['warnings'])
    assert (tmp_path / 'rosters.csv').exists()
    assert (tmp_path / 'candidate_research_2024_NOT_VERIFIED.csv').exists()
    assert pd.read_csv(tmp_path / 'candidate_research_2024_NOT_VERIFIED.csv').empty


def test_missing_essential_roster_id_fails_clearly():
    with pytest.raises(ValueError, match='gsis_id'):
        normalize_rosters(pd.DataFrame([{'full_name':'Nobody','team':'DEN','position':'WR','season':2023}]))
