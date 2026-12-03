"""Position-aware, cutoff-safe content features and weighted ALS/content ranking.

2024 evaluation features use ONLY nflverse regular-season player stats from 2022-23.
NFLverse is one provider for offensive and defensive box-score features; no paid API.
No individual candidate/signing research or approval steps are needed.

Weight choices are frozen heuristics, not selected from 2024 signing outcomes.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd

from nfl_cf import ALSModel, TEAM_ALIASES, recommend

SOURCE_URL = 'https://github.com/nflverse/nflverse-data/releases/tag/stats_player'
# We deliberately use the SAME single-source nflverse feed for all four positions.
# The numeric coefficients are not tuned on the 2024 test set.
POSITION_METRICS = {
    'WR': OrderedDict([('receiving_yards', .40), ('receptions', .20),
                       ('receiving_tds', .25), ('targets', .15)]),
    'RB': OrderedDict([('rushing_yards', .35), ('rushing_tds', .25),
                       ('receiving_yards', .20), ('receptions', .20)]),
    'CB': OrderedDict([('def_pass_defended', .35), ('def_interceptions', .30),
                       ('def_tackles_solo', .20), ('def_tackle_assists', .15)]),
    'S': OrderedDict([('def_tackles_solo', .30), ('def_tackle_assists', .15),
                      ('def_interceptions', .30), ('def_pass_defended', .25)]),
}
ALL_METRICS = sorted({metric for cfg in POSITION_METRICS.values() for metric in cfg})


def _norm(series: pd.Series, *, equal_value: float = .5) -> pd.Series:
    """Scale observed scores to [0,1] without fabricating missing scores."""
    s = pd.to_numeric(series, errors='coerce').astype('float64')
    finite = s.notna() & np.isfinite(s)
    out = pd.Series(np.nan, index=s.index, dtype='float64')
    if not finite.any():
        return out
    low, high = float(s[finite].min()), float(s[finite].max())
    if high <= low:
        out.loc[finite] = equal_value if high > 0 else 0.0
    else:
        out.loc[finite] = (s.loc[finite] - low) / (high - low)
    return out


def load_stat_rows(path: str | Path, year: int, positions: list[str]) -> pd.DataFrame:
    """Reject future-season statistics and unsupported column layouts."""
    stats = pd.read_csv(path, dtype={'player_id': 'string'})
    need = {'player_id', 'season'}
    if not need.issubset(stats.columns):
        raise ValueError(f'Player-stat file needs {sorted(need)}. Got {list(stats.columns)}')
    stats['season'] = pd.to_numeric(stats['season'], errors='raise').astype(int)
    if (stats['season'] >= year).any():
        raise ValueError(f'FEATURE LEAKAGE: found season >= {year} in {path}; use prior seasons only')
    if (stats['season'] < year-2).any():
        # Older seasons are allowed in cached files, but not used by the feature builder.
        stats = stats[stats['season'].between(year-2, year-1)].copy()
    for pos in positions:
        required = list(POSITION_METRICS[pos])
        if not any(x in stats.columns for x in required):
            raise ValueError(f'{pos} content features missing in {path}. '
                             f'Need >=1 of {required}. Re-download current nflverse stats.')
    return stats


def build_features(candidates: pd.DataFrame, stats: pd.DataFrame, year: int,
                   *, prior_years: int = 2, older_season_factor: float = .65) -> pd.DataFrame:
    """Create cohort-position content scores using ONLY prior regular seasons.

    Each metric is recency-weighted over the fixed year-2..year-1 window.
    Normalization uses ONLY candidate metrics (no signing outcomes).
    Missing player stat rows remain missing; they are not assigned fabricated scores.
    """
    if not 0 < older_season_factor <= 1:
        raise ValueError('older_season_factor must be in (0,1]')
    if any(p not in POSITION_METRICS for p in candidates['position'].unique()):
        raise ValueError('Unsupported position in candidates; choose WR, RB, CB, S')
    seasons = list(range(year-prior_years, year))
    if 'season' not in stats.columns or 'player_id' not in stats.columns:
        raise ValueError('Stats require season and player_id')
    numeric_season = pd.to_numeric(stats['season'], errors='coerce')
    if numeric_season.isna().any() or (numeric_season >= year).any():
        raise ValueError(f'FEATURE LEAKAGE: stats must be for seasons strictly before {year}')
    window = stats[stats['season'].isin(seasons)].copy()
    if window.duplicated(['season', 'player_id']).any():
        raise ValueError('Expected season-level stats with one row per player-season; do not use weekly raw rows')
    for m in ALL_METRICS:
        if m not in window.columns:
            window[m] = np.nan  # Absent feature is not presumed to be zero.
        window[m] = pd.to_numeric(window[m], errors='coerce')
    c = candidates[candidates['year'] == year][['player_id', 'player_name', 'position']].copy()
    c['player_id'] = c['player_id'].astype('string').str.strip()
    c = c.drop_duplicates('player_id').reset_index(drop=True)
    result = []
    for pos, weights in POSITION_METRICS.items():
        cohort = c[c['position'] == pos].copy()
        if cohort.empty:
            continue
        columns = ['player_id'] + list(weights)
        window_pos = window[window['player_id'].astype('string').isin(cohort.player_id)].copy()
        # Player position from candidate snapshot is authoritative (avoid position name changes in feed).
        window_pos['recency'] = window_pos['season'].apply(
            lambda season: older_season_factor ** (year-1-int(season)))
        fixed_denom = sum(older_season_factor ** (year-1-y) for y in seasons)
        values = []
        for pid, rows in window_pos.groupby('player_id'):
            d = {'player_id': pid, 'seasons_observed': int(rows['season'].nunique()),
                 'newest_stat_season': int(rows['season'].max())}
            for m in weights:
                observed = rows[m].notna()
                if observed.any():
                    d[m] = float((rows.loc[observed, m] * rows.loc[observed, 'recency']).sum() / fixed_denom)
                else:
                    d[m] = np.nan
            values.append(d)
        cohort = cohort.merge(pd.DataFrame(values, columns=['player_id', 'seasons_observed',
            'newest_stat_season'] + list(weights)), on='player_id', how='left')
        # A row counts as genuinely covered only if >=1 relevant metric exists.
        metric_frame = cohort[list(weights)]
        cohort['has_stats'] = metric_frame.notna().any(axis=1)
        score = pd.Series(0., index=cohort.index)
        available_weights = pd.Series(0., index=cohort.index)
        for m, w in weights.items():
            scaled = _norm(cohort[m])
            score += w * scaled.fillna(0)
            available_weights += w * scaled.notna().astype(float)
            cohort[f'{m}_scaled'] = scaled
        cohort['content_score'] = (score / available_weights.where(available_weights > 0)).where(cohort['has_stats'])
        # No numeric values means no evidence; leave score blank instead of silently filling with zero.
        cohort['year'] = year
        cohort['source_url'] = SOURCE_URL
        cohort['feature_window'] = f'{seasons[0]}-{seasons[-1]} REG'
        result.append(cohort[['year','player_id','player_name','position','has_stats',
            'seasons_observed','newest_stat_season','feature_window','content_score','source_url']
            + list(weights)])
    if not result:
        raise ValueError('No candidate positions match content feature configuration')
    features = pd.concat(result, ignore_index=True)
    features = features.sort_values(['position','player_id']).reset_index(drop=True)
    return features


def hybrid_rank(model: ALSModel, candidates: pd.DataFrame, features: pd.DataFrame,
                team: str, position: str, content_weight: float = .30) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Return all hybrid-ranked candidates, diagnostic info, all ALS-ranked candidates.

    A player with just one score uses that score alone; no future outcome is used.
    """
    if not 0 <= content_weight <= 1:
        raise ValueError('content_weight must be between 0 and 1')
    t = TEAM_ALIASES.get(team.upper(), team.upper())
    pos = position.upper()
    year_cand = candidates[(candidates['year'] == model.year) & (candidates['position'] == pos)]
    already = set(model.team_players_last_season.get(t, []))
    eligible = year_cand[~year_cand['player_id'].isin(already)].copy()
    als, info = recommend(model, candidates, t, pos, max(1, len(eligible)))
    if eligible.empty:
        return eligible, {**info, 'hybrid_coverage': 0.0, 'content_coverage': 0.0}, als
    content = features[(features['year'] == model.year) & (features['position'] == pos)]
    df = eligible.merge(als[['player_id','als_score','prior_teams']], on='player_id', how='left')
    df = df.merge(content[['player_id', 'content_score','seasons_observed','newest_stat_season']],
                  on='player_id', how='left', validate='one_to_one')
    df['prior_teams'] = df['prior_teams'].fillna(0).astype(int)
    df['als_scaled'] = _norm(df['als_score'])
    # content_score is already 0..1 within the full year+position cohort.
    als_avail = df['als_scaled'].notna()
    cont_avail = df['content_score'].notna()
    numerator = ((1-content_weight) * df['als_scaled'].fillna(0)
                + content_weight * df['content_score'].fillna(0))
    denom = (1-content_weight) * als_avail + content_weight * cont_avail
    # If weight=0/1, pure endpoint only; otherwise single-source fallback is allowed.
    df['hybrid_score'] = (numerator / denom.replace(0, np.nan)).astype(float)
    df['score_source'] = np.select([als_avail & cont_avail, als_avail, cont_avail],
                                   ['ALS+stats', 'ALS-only', 'stats-only'], default='unscored')
    df = df[df['hybrid_score'].notna()].sort_values(
        ['hybrid_score','player_id'], ascending=[False,True]).reset_index(drop=True)
    df.insert(0, 'rank', np.arange(1, len(df)+1))
    info['hybrid_coverage'] = float((denom > 0).sum() / len(eligible))
    info['content_coverage'] = float(cont_avail.sum() / len(eligible))
    info['hybrid_stats_only_candidates'] = int((~als_avail & cont_avail).sum())
    info['hybrid_unranked_candidates'] = int((denom == 0).sum())
    return df, info, als
