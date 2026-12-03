"""Generate a FULLY SYNTHETIC fixture; numbers must NEVER be cited as NFL results."""
from pathlib import Path
import pandas as pd

TEAMS = ["DEN", "KC", "LAC", "LV", "BUF", "MIA"]


def main():
    root = Path(__file__).resolve().parent / "data" / "demo"
    root.mkdir(parents=True, exist_ok=True)
    history = []
    for p in range(40):
        for year in range(2018, 2024):
            # Most players stay at one team; some change teams once or twice.
            offset = (1 if p % 3 == 0 and year >= 2021 else 0)
            offset += (1 if p % 7 == 0 and year >= 2023 else 0)
            history.append({
                "player_id": f"FAKE{p:03d}", "player_name": f"Synthetic Player {p:03d}",
                "team": TEAMS[(p + offset) % len(TEAMS)],
                "position": "WR" if p % 2 else "CB", "season": year,
            })
    # Prove future rows (when added later) never enter 2024 training.
    pd.DataFrame(history).to_csv(root / "rosters.csv", index=False)
    candidates = []
    for year in (2023, 2024):
        for p in list(range(40)) + [40, 41, 42, 43]:
            candidates.append({
                "year": year,
                "as_of_date": f"{year}-03-10",
                "player_id": f"FAKE{p:03d}",
                "player_name": f"Synthetic Player {p:03d}",
                "position": "WR" if p % 2 else "CB",
                "source_url": "synthetic-fixture://not-real-NFL-data",
            })
    pd.DataFrame(candidates).to_csv(root / "candidates.csv", index=False)
    signings = [
        (2023, "DEN", "FAKE011"), (2023, "KC", "FAKE017"),
        (2024, "DEN", "FAKE011"), (2024, "DEN", "FAKE017"),
        (2024, "KC", "FAKE023"), (2024, "BUF", "FAKE035"),
    ]
    df = pd.DataFrame([{
        "year": y, "signed_date": f"{y}-03-20", "team": t, "player_id": p,
        "acquisition_type": "external_free_agent", "position": "WR",
        "source_url": "synthetic-fixture://not-real-NFL-signing",
    } for y, t, p in signings])
    df.to_csv(root / "signings.csv", index=False)
    rank = []
    for year in (2023, 2024):
        for p in list(range(40)) + [40, 41, 42, 43]:
            rank.append({"year": year, "as_of_date": f"{year}-03-10",
                         "player_id": f"FAKE{p:03d}", "score": float(44 - p),
                         "source_url": "synthetic-fixture://not-real-player-ranking"})
    pd.DataFrame(rank).to_csv(root / "rankings.csv", index=False)
    print(f"Created synthetic example data in {root}")


if __name__ == "__main__":
    main()
