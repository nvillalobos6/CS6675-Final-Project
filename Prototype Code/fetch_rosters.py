"""Download NFL season roster history with nflreadpy; requires Internet access.

Docs: https://nflreadpy.nflverse.com/api/load_functions/
Schema: https://nflreadr.nflverse.com/articles/dictionary_rosters.html
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=2016)
    ap.add_argument("--end", type=int, default=2023)
    ap.add_argument("--output", default="data/raw_rosters.csv")
    args = ap.parse_args()
    if args.start > args.end:
        raise ValueError("--start must not exceed --end")
    try:
        import nflreadpy as nfl
    except ImportError as exc:
        raise SystemExit("Install with: python -m pip install nflreadpy") from exc
    # nflreadpy returns a Polars DataFrame.
    rosters = nfl.load_rosters(list(range(args.start, args.end + 1)))
    fields = ["gsis_id", "full_name", "team", "position", "season"]
    missing = set(fields) - set(rosters.columns)
    if missing:
        raise ValueError(f"Roster API schema changed; missing {missing}. Columns: {rosters.columns}")
    df = pd.DataFrame(rosters.select(fields).to_dicts()).rename(columns={
        "gsis_id": "player_id", "full_name": "player_name"})
    df = df.dropna(subset=["player_id", "team", "season"])
    df = df.drop_duplicates(["season", "team", "player_id"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} season-team-player rows to {out}")
    print("Note: roster histories alone CANNOT validate free-agent candidate availability.")


if __name__ == "__main__":
    main()
