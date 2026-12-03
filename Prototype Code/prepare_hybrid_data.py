"""One-command source data preparation for the 2024 historical hybrid experiment.

Single provider: nflverse via nflreadpy.
Downloads historical team rosters (for ALS) + 2022-23 regular season player
stats (for both offensive and defensive position-specific content features).
Never downloads post-2023 season statistics into the 2024 test features.

Unlike legacy 2024 review scripts, no manual approval or review step is needed.
Candidate/signing data comes prepackaged; this downloads only high-volume stats.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from nfl_cf import load_history, read_snapshots
from prepare_nfl_data import normalize_rosters, normalize_stats
from hybrid_model import ALL_METRICS, POSITION_METRICS, build_features, load_stat_rows, SOURCE_URL


def prepare(*, data_dir: str | Path = 'data/real',
            candidates_path: str | Path = 'data/verified/candidates_2024.csv',
            offseason: int = 2024, roster_start: int = 2016,
            refresh_rosters: bool = False, refresh_stats: bool = False,
            allow_download: bool = True, nfl=None) -> dict:
    if offseason != 2024:
        raise ValueError('This ZIP provides historically documented outcomes for 2024 only')
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    history_path, stats_path = data_dir / 'rosters.csv', data_dir / 'player_stats.csv'
    candidates = read_snapshots(candidates_path, 'candidates')
    pos = sorted(set(candidates['position']))
    if not set(pos).issubset(POSITION_METRICS):
        raise ValueError(f'Unsupported candidates positions {pos}')

    def provider():
        nonlocal nfl
        if nfl is None:
            if not allow_download:
                raise FileNotFoundError('Real NFL data not cached. Rerun without --offline to download nflverse.')
            try:
                import nflreadpy as nfl  # type: ignore[no-redef]
            except ImportError as exc:
                raise SystemExit('Install nflreadpy: python -m pip install -r requirements.txt') from exc
        return nfl

    need_history = refresh_rosters or not history_path.exists()
    if not need_history:
        hist = load_history(history_path)
        expected = set(range(roster_start, offseason))
        if not expected.issubset(set(hist['season'])):
            need_history = True
            print('Cached roster years incomplete; refreshing to avoid gaps.', flush=True)
    if need_history:
        seasons = list(range(roster_start, offseason))
        print(f'Downloading nflverse rosters {seasons[0]}-{seasons[-1]} ...', flush=True)
        hist = normalize_rosters(provider().load_rosters(seasons))
        if set(seasons) - set(hist['season']):
            raise ValueError('Downloaded rosters missing historical seasons: ' +
                             str(sorted(set(seasons) - set(hist['season']))))
        hist.to_csv(history_path, index=False)
    else:
        print('Using cached historical rosters:', history_path)
    if '2024' in {str(x) for x in hist.season}:
        raise ValueError('Unexpected 2024 season in history (train() excludes it, but input should be historical)')

    # nflverse stat feed is single source for WR/RB/CB/S. For defense this
    # *must* include defensive fields; older v4 files omitted those columns.
    need_stats = refresh_stats or not stats_path.exists()
    if not need_stats:
        try:
            old = load_stat_rows(stats_path, offseason, pos)
            needed_seasons = {2022, 2023}
            if not needed_seasons.issubset(set(old['season'])):
                print('Cached stats incomplete for 2022-23; downloading current data.')
                need_stats = True
            elif 'CB' in pos or 'S' in pos:
                # The old baseline normalized only offense stats. It is not suitable
                # for a defensive hybrid even though WR/RB would work.
                needed = {'def_interceptions', 'def_pass_defended', 'def_tackles_solo'}
                if not needed.issubset(old.columns):
                    print('Cached statistics lack defensive columns; re-downloading.')
                    need_stats = True
        except (ValueError, KeyError):
            need_stats = True
    if need_stats:
        print('Downloading nflverse 2022-23 regular-season player stats (offense + defense) ...', flush=True)
        data = provider().load_player_stats([2022, 2023], summary_level='reg')
        stats = normalize_stats(data)
        if not {2022,2023}.issubset(set(stats['season'])):
            raise ValueError('nflverse returned incomplete 2022-23 season data')
        missing_metrics = [p for p in pos if not any(m in stats.columns for m in POSITION_METRICS[p])]
        if missing_metrics:
            raise ValueError('No position metrics returned for '+str(missing_metrics)+'. Check nflreadpy feed schema.')
        # Some metrics can be missing in source version; preserve those as NA.
        stats.to_csv(stats_path, index=False)
    else:
        stats = load_stat_rows(stats_path, offseason, pos)
        print('Using cached 2022-23 player statistics:', stats_path)
    stats = load_stat_rows(stats_path, offseason, pos)
    features = build_features(candidates, stats, offseason)
    features_path = data_dir / 'player_features_2024.csv'
    features.to_csv(features_path, index=False)
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'main_stat_source': SOURCE_URL,
        'source_api': 'nflreadpy.load_player_stats([2022,2023], summary_level="reg")',
        'roster_source': 'nflreadpy.load_rosters(2016..2023)',
        'outcome_source': 'prepackaged record-specific dated NFL/team evidence',
        'cutoff': '2024-03-11', 'feature_seasons': [2022,2023],
        'offseason': offseason, 'candidate_records': len(candidates),
        'features_scored': int(features['content_score'].notna().sum()),
        'features_missing': int(features['content_score'].isna().sum()),
        'feature_coverage_by_position': {p: {'total': int(len(f)),
                          'with_stats': int(f['content_score'].notna().sum())}
                for p, f in features.groupby('position')},
        'files': {'rosters': str(history_path), 'stats': str(stats_path), 'features': str(features_path)},
        'warning': 'Feature completeness and backtesting cohort coverage are different. '
                   '40-player restricted cohort is NOT a complete NFL free-agent market.'
    }
    (data_dir / 'hybrid_data_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Built', features_path, '| content-scored', report['features_scored'], '/', len(features))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/real')
    p.add_argument('--candidates', default='data/verified/candidates_2024.csv')
    p.add_argument('--refresh-rosters', action='store_true')
    p.add_argument('--refresh-stats', action='store_true')
    p.add_argument('--offline', action='store_true', help='Use existing local data; fail if download required')
    a = p.parse_args()
    prepare(data_dir=a.data_dir, candidates_path=a.candidates,
            refresh_rosters=a.refresh_rosters, refresh_stats=a.refresh_stats,
            allow_download=not a.offline)

if __name__ == '__main__':
    main()
