"""Direct 2024 comparison: popularity control vs ALS vs ALS+content hybrid.

No review step, no editing of candidate/signing CSVs, and no future 2024 stats.
The first run automatically downloads real 2016-23 rosters and 2022-23 player
stats through nflreadpy. It trains ALS ONCE and evaluates all requested K.

Outputs:
  outputs/hybrid/all_k_results.csv             one row per K, ready for paper
  outputs/hybrid/per_case_results.csv           team x position x K metrics
  outputs/hybrid/ranked_recommendations.csv     ranks from all three models
  outputs/hybrid/run_manifest.json              provenance, hyperparameters, caveats
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_cf import (TEAM_ALIASES, candidates_for_year, load_history, read_snapshots,
                    ranking_order, signings_for_year, train)
from hybrid_model import hybrid_rank
from prepare_hybrid_data import prepare

DEFAULT_TEAMS = ['DEN', 'KC', 'BUF', 'PHI', 'GB', 'TEN', 'JAX', 'LAC']
DEFAULT_POSITIONS = ['WR', 'CB', 'RB', 'S']


def _metric(hits: int, k: int, positives: set[str]) -> dict:
    return {'hits': int(hits),
            'hit': int(hits > 0) if positives else np.nan,
            'precision': hits / k,
            'recall': hits / len(positives) if positives else np.nan}


def backtest(*, history: pd.DataFrame, candidates: pd.DataFrame, signings: pd.DataFrame,
             features: pd.DataFrame, teams: list[str], positions: list[str], ks: list[int],
             cutoff: date = date(2024, 3, 11), content_weight: float = .30,
             backend: str = 'numpy', iterations: int = 12, factors: int = 8,
             seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    year = cutoff.year
    if year != 2024:
        raise ValueError('Provided historical outcome data covers the 2024 offseason only.')
    if not ks or min(ks) < 1:
        raise ValueError('K values must be positive integers')
    if not 0 <= content_weight <= 1:
        raise ValueError('content_weight must be between 0 and 1')
    if not set(positions).issubset({'WR','RB','CB','S'}):
        raise ValueError('Positions must be WR, RB, CB or S')
    cand = candidates_for_year(candidates, year, cutoff)
    outcome = signings_for_year(signings, year, cutoff)
    if (outcome['signed_date'] > date(2024,3,26)).any():
        raise ValueError('Packaged experiment is scoped to signings through 2024-03-26')
    if set(outcome['player_id']) - set(cand['player_id']):
        raise ValueError('Signing player missing from candidate pool')
    if (features['year'] != year).any():
        raise ValueError('Features do not match the evaluation year')
    model = train(history, year, backend=backend, iterations=iterations, factors=factors, seed=seed)
    rows, rankings = [], []
    for raw_team in teams:
        team = TEAM_ALIASES.get(raw_team.strip().upper(), raw_team.strip().upper())
        for position in positions:
            pos = position.upper()
            position_pool = cand[cand['position'] == pos]
            if position_pool.empty:
                continue
            if team not in model.teams:
                raise ValueError(f'Team {team} absent from training rosters. Download full team rosters.')
            roster = set(model.team_players_last_season.get(team, []))
            eligible = position_pool[~position_pool['player_id'].isin(roster)]
            positives = set(outcome.loc[(outcome['team']==team) & (outcome['position']==pos),'player_id'])
            missing = positives - set(eligible['player_id'])
            if missing:
                raise ValueError(f'Signed {team} {pos} players excluded from candidate pool: {sorted(missing)}')
            t0 = time.perf_counter()
            hybrid, info, als = hybrid_rank(model, cand, features, team, pos, content_weight)
            ranking_latency = (time.perf_counter()-t0)*1000
            control_ids = ranking_order(eligible, None, model)
            choices = {'ALS': als, 'Hybrid': hybrid}
            for method, frame in choices.items():
                score_col = 'als_score' if method == 'ALS' else 'hybrid_score'
                for rank_index, r in enumerate(frame.itertuples(index=False), start=1):
                    rdict = r._asdict()
                    rankings.append({'year': year, 'team': team, 'position': pos,
                        'method': method, 'rank': rank_index, 'player_id': str(rdict['player_id']),
                        'player_name': str(rdict['player_name']),
                        'score': float(rdict[score_col]),
                        'observed_in_cohort_signing': int(str(rdict['player_id']) in positives),
                        'score_source': str(rdict.get('score_source', 'ALS-only'))})
            for idx, pid in enumerate(control_ids, start=1):
                row = eligible[eligible['player_id']==pid].iloc[0]
                rankings.append({'year':year,'team':team,'position':pos,'method':'Control',
                    'rank':idx,'player_id':str(pid),'player_name':str(row['player_name']),
                    'score':float(model.positive_teams_by_player.get(str(pid),0)),
                    'observed_in_cohort_signing':int(str(pid) in positives),
                    'score_source':'history_popularity'})
            for k in ks:
                scores = {}
                for method, ids in [('ALS', als['player_id'].astype(str).tolist()),
                                    ('Hybrid', hybrid['player_id'].astype(str).tolist()),
                                    ('Control', control_ids)]:
                    preds = ids[:k]
                    scores[method] = _metric(len(set(preds) & positives), k, positives)
                rows.append({'year':year,'team':team,'position':pos,'K':k,'cutoff':str(cutoff),
                    'n_actual_signings':len(positives),
                    'eligible_candidates':info['eligible_candidates'],
                    'cold_start_candidates':info['cold_start_candidates'],
                    'ALS_n_predictions':min(k,len(als)),
                    'Hybrid_n_predictions':min(k,len(hybrid)),
                    'Control_n_predictions':min(k,len(control_ids)),
                    'ALS_hit_at_k':scores['ALS']['hit'],
                    'ALS_precision_at_k':scores['ALS']['precision'],
                    'ALS_recall_at_k':scores['ALS']['recall'],
                    'Hybrid_hit_at_k':scores['Hybrid']['hit'],
                    'Hybrid_precision_at_k':scores['Hybrid']['precision'],
                    'Hybrid_recall_at_k':scores['Hybrid']['recall'],
                    'Control_hit_at_k':scores['Control']['hit'],
                    'Control_precision_at_k':scores['Control']['precision'],
                    'Control_recall_at_k':scores['Control']['recall'],
                    'ALS_candidate_coverage':info['coverage'],
                    'content_candidate_coverage':info['content_coverage'],
                    'Hybrid_candidate_coverage':info['hybrid_coverage'],
                    'cold_start_rate':info['cold_start_rate'],
                    'hybrid_stats_only_candidates':info['hybrid_stats_only_candidates'],
                    'matrix_density':info['matrix_density'],
                    'training_seconds':model.training_seconds,
                    'rank_all_latency_ms':round(ranking_latency,3)})
    per_case = pd.DataFrame(rows)
    ranking_table = pd.DataFrame(rankings)
    if per_case.empty:
        raise ValueError('No evaluated cases. Check teams and positions.')
    summary = []
    for k, all_cases in per_case.groupby('K'):
        observed = all_cases[all_cases['n_actual_signings'] > 0]
        row = {'K':int(k),'team_position_cases':len(all_cases),
               'cases_with_observed_in_cohort_signings':len(observed),
               'candidate_pool': 'restricted_evidence_backed_nonexhaustive',
               'baseline_type':'history_popularity'}
        for method in ('ALS','Hybrid','Control'):
            for name, source in (('Hit_Rate','hit_at_k'),('Precision','precision_at_k'),
                                 ('Recall','recall_at_k')):
                # Same as user's earlier summary: signing-based metrics conditioned
                # on >=1 observed eligible signing in this restricted cohort.
                row[f'{method}_{name}@K'] = (float(observed[f'{method}_{source}'].mean())
                                             if not observed.empty else np.nan)
        for metric in ('ALS_candidate_coverage','content_candidate_coverage',
                       'Hybrid_candidate_coverage','cold_start_rate',
                       'rank_all_latency_ms','training_seconds','matrix_density'):
            row[f'mean_{metric}'] = float(all_cases[metric].mean())
        summary.append(row)
    metrics = pd.DataFrame(summary).sort_values('K').reset_index(drop=True)
    report = {'offseason':year,'cutoff':str(cutoff),'outcome_window':'2024-03-13 to 2024-03-26',
              'candidate_count':len(cand),'recorded_signings':len(outcome),
              'teams':teams,'positions':positions,'k_values':ks,
              'feature_years':[2022,2023], 'content_weight':content_weight,
              'control':'number of historical teams per player (not expert player-quality ranks)',
              'historical_roster_seasons': sorted(history[history['season'] < year]['season'].unique().astype(int).tolist()),
              'model_backend':backend,'training_seconds_once':model.training_seconds,
              'matrix_shape':[len(model.teams),len(model.player_ids)],
              'ALS_factor_bytes':int(model.user_factors.nbytes + model.item_factors.nbytes),
              'feature_weights':{
                 'WR':'receiving_yards .40, receptions .20, receiving_tds .25, targets .15',
                 'RB':'rushing_yards .35, rushing_tds .25, receiving_yards .20, receptions .20',
                 'CB':'def_pass_defended .35, def_interceptions .30, def_tackles_solo .20, def_tackle_assists .15',
                 'S':'def_tackles_solo .30, def_tackle_assists .15, def_interceptions .30, def_pass_defended .25'},
              'method':'min-max normalize per team-position candidate pool for ALS; '
                      'min-max normalize within full position candidate cohort per nflverse feature; '
                      'weight sum, renormalize if a component is missing.',
              'limitations': ['Candidate cohort is outcome-enriched and nonexhaustive; not full-market accuracy.',
                'Observed signing labels are incomplete relative to the NFL market.',
                'K=10 approaches or exceeds some position cohort sizes, leading to saturation.',
                'Only 2024 offseason is available as a dated real-data test cohort.',
                'K variants are paired measurements on the same cases, not independent samples.',
                'Content weights are prespecified heuristics, not optimized on 2024 labels.',
                'The source is retrospective but feature seasons are strictly before 2024.']}
    return per_case, ranking_table, {'summary':metrics,'manifest':report}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', default='data/real/rosters.csv')
    p.add_argument('--stats', default='data/real/player_stats.csv')
    p.add_argument('--candidates', default='data/verified/candidates_2024.csv')
    p.add_argument('--signings', default='data/verified/signings_2024.csv')
    p.add_argument('--features', default='data/real/player_features_2024.csv')
    p.add_argument('--out-dir', default='outputs/hybrid')
    p.add_argument('--teams', nargs='+', default=DEFAULT_TEAMS)
    p.add_argument('--positions', nargs='+', default=DEFAULT_POSITIONS)
    p.add_argument('--k-values', nargs='+', type=int, default=[1,3,5,7,10])
    p.add_argument('--content-weight', type=float, default=.30)
    p.add_argument('--backend', choices=['numpy','implicit'], default='numpy')
    p.add_argument('--iterations', type=int, default=12)
    p.add_argument('--factors', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--offline', action='store_true', help='Never download real NFL historical rosters or stats')
    p.add_argument('--refresh-stats', action='store_true')
    p.add_argument('--refresh-rosters', action='store_true')
    a = p.parse_args()
    if a.history != 'data/real/rosters.csv' or a.stats != 'data/real/player_stats.csv' or a.features != 'data/real/player_features_2024.csv':
        # Supports experienced users supplying prebuilt files; doesn't silently download into alternate paths.
        if not all(Path(v).exists() for v in (a.history,a.stats,a.features)):
            raise FileNotFoundError('Custom history/stats/features paths must exist before running')
    else:
        prepare(candidates_path=a.candidates, refresh_rosters=a.refresh_rosters,
                refresh_stats=a.refresh_stats, allow_download=not a.offline)
    history = load_history(a.history)
    candidates = read_snapshots(a.candidates,'candidates')
    signings = read_snapshots(a.signings,'signings')
    features = pd.read_csv(a.features,dtype={'player_id':'string'})
    out = Path(a.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    print('Training original ALS once and ranking three methods for all K ...',flush=True)
    per_case, rankings, result = backtest(history=history,candidates=candidates,
        signings=signings,features=features,teams=a.teams,
        positions=[p.upper() for p in a.positions],ks=sorted(set(a.k_values)),
        content_weight=a.content_weight,backend=a.backend,
        iterations=a.iterations,factors=a.factors,seed=a.seed)
    per_case.to_csv(out/'per_case_results.csv',index=False)
    rankings.to_csv(out/'ranked_recommendations.csv',index=False)
    result['summary'].round(6).to_csv(out/'all_k_results.csv',index=False)
    result['manifest']['generated_utc'] = datetime.now(timezone.utc).isoformat()
    (out/'run_manifest.json').write_text(json.dumps(result['manifest'],indent=2),encoding='utf-8')
    print('\nBacktest results (signing-based metrics on cases with positive in-cohort outcomes):')
    display = ['K','team_position_cases','cases_with_observed_in_cohort_signings',
               'ALS_Hit_Rate@K','Hybrid_Hit_Rate@K','Control_Hit_Rate@K',
               'ALS_Precision@K','Hybrid_Precision@K','Control_Precision@K',
               'mean_Hybrid_candidate_coverage']
    print(result['summary'][display].round(4).to_string(index=False))
    print('\nAll results saved under:',out.resolve())
    print('WARNING: Restricted evidence-backed 40-player cohort, not league-wide 2024 free agency.')

if __name__ == '__main__':
    main()
