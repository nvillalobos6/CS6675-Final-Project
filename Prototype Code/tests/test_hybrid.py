from datetime import date
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nfl_cf import load_history, read_snapshots, train
from hybrid_model import build_features, hybrid_rank, load_stat_rows, POSITION_METRICS
from prepare_hybrid_data import prepare
from prepare_nfl_data import normalize_stats
from run_hybrid_backtest import backtest

ROOT = Path(__file__).resolve().parents[1]


def mini_fixture():
    hist = []
    cand = []
    sign = []
    stats = []
    teams = ['DEN','KC','NE','BUF']
    for i, pos in enumerate(['WR','WR','RB','RB','CB','CB','S','S']):
        pid = f'00-009{i:04}'
        cand.append({'year':2024,'player_id':pid,'player_name':f'Player {i}',
                     'position':pos,'as_of_date':date(2024,3,5),'source_url':'https://example.org/pre2024'})
        target_team = 'DEN' if i%2==0 else 'KC'
        sign.append({'year':2024,'team':target_team,'player_id':pid,'position':pos,
                     'signed_date':date(2024,3,14),'acquisition_type':'external_free_agent',
                     'source_url':'https://example.org/signed'})
        for season in range(2016, 2024):
            hist.append({'player_id':pid,'player_name':f'Player {i}','team':'NE',
                        'position':pos,'season':season})
        for season in (2022,2023):
            d = {'player_id':pid,'position':pos,'season':season}
            for metric in {m for feats in POSITION_METRICS.values() for m in feats}:
                d[metric] = ((i + 1) * (season-2021)) if metric in POSITION_METRICS[pos] else np.nan
            stats.append(d)
    for t in teams:
        for s in range(2016,2024):
            hist.append({'player_id':f'FILL{t}', 'player_name':f'Filler {t}',
                         'team':t,'position':'TE','season':s})
    return pd.DataFrame(hist),pd.DataFrame(cand),pd.DataFrame(sign),pd.DataFrame(stats)


def test_new_normalize_stats_keeps_defensive_fields():
    raw = pd.DataFrame([{'player_id':'00-00001','season':2023,'position':'CB',
                         'def_pass_defended':10,'def_interceptions':3,
                         'def_tackles_solo':50,'def_tackle_assists':20}])
    frame = normalize_stats(raw)
    assert frame.iloc[0]['def_interceptions'] == 3
    assert frame.iloc[0]['def_pass_defended'] == 10


def test_build_features_rejects_future_season():
    _, cand, _, stats = mini_fixture()
    bad = pd.concat([stats,stats.assign(season=2024)])
    with pytest.raises(ValueError,match='LEAKAGE'):
        build_features(cand,bad,2024)


def test_build_features_2022_23_and_actual_ids():
    _, cand, _, stats = mini_fixture()
    result = build_features(cand,stats,2024)
    assert len(result)==8
    assert result['content_score'].notna().all()
    assert (result['newest_stat_season']==2023).all()
    assert (result['content_score'].between(0,1)).all()
    assert set(result['player_id']) == set(cand['player_id'])


def test_hybrid_can_score_cold_start_from_stats():
    history, cand, _, stats = mini_fixture()
    model = train(history,2024,iterations=3,factors=4)
    new = {'year':2024,'player_id':'00-9999999','player_name':'New player',
           'position':'WR','as_of_date':date(2024,3,5),
           'source_url':'https://example.org/pre2024'}
    cand = pd.concat([cand,pd.DataFrame([new])],ignore_index=True)
    add_stats = {'season':2023,'player_id':'00-9999999','position':'WR'}
    add_stats.update({f:15 for f in POSITION_METRICS['WR']})
    stats = pd.concat([stats,pd.DataFrame([add_stats])],ignore_index=True)
    features = build_features(cand,stats,2024)
    hybrid,info,als = hybrid_rank(model,cand,features,'DEN','WR')
    assert '00-9999999' in hybrid.player_id.tolist()
    assert '00-9999999' not in als.player_id.tolist()
    assert info['hybrid_coverage']>info['coverage']
    assert info['hybrid_stats_only_candidates']==1


def test_hybrid_falls_back_to_als_without_content():
    history,cand,_,stats = mini_fixture()
    stats = stats[stats['player_id']!=cand.iloc[0].player_id]
    features = build_features(cand,stats,2024)
    hybrid,info,als = hybrid_rank(train(history,2024,iterations=3,factors=4),cand,features,'DEN','WR')
    missing = hybrid[hybrid.player_id == cand.iloc[0].player_id]
    assert missing.iloc[0]['score_source'] == 'ALS-only'


def test_run_all_k_same_trained_model_and_monotonic_hit_rate():
    hist,cand,sign,stats = mini_fixture()
    feats=build_features(cand,stats,2024)
    cases,ranks,res=backtest(history=hist,candidates=cand,signings=sign,
           features=feats,teams=['DEN','KC'],positions=['WR','RB','CB','S'],
           ks=[1,2,3],iterations=3,factors=4)
    assert len(cases)==24
    assert set(ranks.method)=={'ALS','Control','Hybrid'}
    assert list(res['summary']['K']) == [1,2,3]
    for (team,pos),group in cases.groupby(['team','position']):
        group=group.sort_values('K')
        for method in ('ALS','Control','Hybrid'):
            hits=(group[method+'_hit_at_k'].fillna(0).to_numpy())
            assert (np.diff(hits)>=0).all()
    # no future 2024 or newer source stats used.
    assert res['manifest']['feature_years']==[2022,2023]


def test_packaged_outcomes_structural_consistency():
    cand=read_snapshots(ROOT/'data/verified/candidates_2024.csv','candidates')
    sign=read_snapshots(ROOT/'data/verified/signings_2024.csv','signings')
    assert len(cand)==40 and len(sign)==30
    assert (cand.as_of_date <= date(2024,3,11)).all()
    assert (sign.signed_date >= date(2024,3,13)).all()
    assert (sign.signed_date <= date(2024,3,26)).all()
    assert set(sign.player_id).issubset(set(cand.player_id))
    assert set(cand.position)=={'WR','RB','CB','S'}


def test_direct_prepare_downloads_single_source_and_builds_features(tmp_path):
    hist,cand,sign,stats = mini_fixture()
    cand_csv = tmp_path/'candidates.csv'
    cand.assign(as_of_date='2024-03-05').to_csv(cand_csv,index=False)
    class MockNFL:
        def __init__(self): self.calls=[]
        def load_rosters(self, years):
            self.calls.append(('rosters',tuple(years)))
            return hist.rename(columns={'player_id':'gsis_id','player_name':'full_name'})
        def load_player_stats(self, years, summary_level):
            self.calls.append(('stats',tuple(years),summary_level))
            return stats
    provider=MockNFL()
    report=prepare(data_dir=tmp_path/'real', candidates_path=cand_csv,
                   nfl=provider,allow_download=False)
    assert report['features_scored']==8
    assert provider.calls[0] == ('rosters',tuple(range(2016,2024)))
    assert provider.calls[1] == ('stats',(2022,2023),'reg')
    assert (tmp_path/'real/rosters.csv').exists()
    assert (tmp_path/'real/player_features_2024.csv').exists()
    # No second download needed once the schema is adequate.
    prepare(data_dir=tmp_path/'real', candidates_path=cand_csv,
            nfl=provider,allow_download=False)
    assert len(provider.calls)==2
