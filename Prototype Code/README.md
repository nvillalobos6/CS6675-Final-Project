# NFL free-agency recommender — v5 (ALS + content hybrid)

**Run the entire 2024 baseline-vs-hybrid historical backtest with ONE command.**

This version removes the v4 manual candidate/signing review workflow. It ships
**40 source-backed, pre-cutoff candidates** and **30 dated external signing outcomes**
for **WR, RB, CB, S**, and automatically downloads the historical **nflverse**
player-statistics feed (2022–2023) and roster data (2016–2023) on the first run.
The ZIP does **not** contain fake NFL statistics or fabricated signing dates.

> **Research limitation:** The evidence-backed historical candidate and outcome
> CSVs are **restricted, nonexhaustive subsets** of the March 2024 market.
> No model's scores in this experiment establish full-market prediction accuracy.
> The 30 documented signings are not complete team-level transaction ground truth.

## Fastest Mac workflow (new ZIP)

Extract `nfl_free_agency_hybrid_v5.zip` to your Downloads folder. Then:

```bash
cd "$HOME/Downloads/nfl_free_agency_hybrid_v5"
conda activate nflcf
python -m pip install -r requirements.txt
python run_hybrid_backtest.py
open outputs/hybrid/all_k_results.csv
```

**The first run needs internet access** to download historical nflverse roster and
stat data through `nflreadpy`. After that, subsequent runs use the cached CSVs.
There is **NO manual review, merge, approve, or export command**.

If your existing v4 project already has the downloaded rosters:

```bash
mkdir -p data/real
cp "$HOME/Downloads/nfl_free_agency_als_backtest_v4/data/real/rosters.csv" data/real/
python run_hybrid_backtest.py
```

If your project has another name, adjust the old path. The script checks whether
the old stats CSV contains defensive features; if not, it automatically downloads
current 2022–2023 nflverse stats. You do not need `players.csv` or contracts.

## Outputs

| Output | Content |
|---|---|
| `outputs/hybrid/all_k_results.csv` | **One row per K** with matched ALS, hybrid and history-popularity metrics; replaces the broken v4 combining script |
| `outputs/hybrid/per_case_results.csv` | One team × position × K case, including coverage, hit, precision, recall, latency |
| `outputs/hybrid/ranked_recommendations.csv` | Full ranked candidates for each model with score and whether they appear in the documented signing cohort |
| `outputs/hybrid/run_manifest.json` | Training settings, seasons, caveats, historical windows |
| `data/real/player_features_2024.csv` | Computed position-specific content scores with source URLs and missing-data indicators |
| `data/real/hybrid_data_report.json` | Coverage counts and source methods |

**Default:** 8 teams (`DEN KC BUF PHI GB TEN JAX LAC`) × 4 positions
(`WR CB RB S`) = 32 cases; K = `1 3 5 7 10` (one ALS training run).

Run a shorter test:

```bash
python run_hybrid_backtest.py --teams DEN KC BUF --positions WR RB --k-values 1 3 5
```

Use a different *prespecified* content weight (do not choose the weight to maximize
2024 historical outcomes and then describe 2024 as an untouched test):

```bash
python run_hybrid_backtest.py --content-weight 0.30 --k-values 1 3 5 7 10
```

Refresh 2022–23 source stats if needed:

```bash
python run_hybrid_backtest.py --refresh-stats
```

Once data is cached and you want a no-network run:

```bash
python run_hybrid_backtest.py --offline
```

If you want to create the content-features CSV without backtesting:

```bash
python prepare_hybrid_data.py
```

## Data sources and temporal split

**One main content source:** [nflverse data, accessed via `nflreadpy`](https://nflreadpy.nflverse.com/api/load_functions/).
Use `nflreadpy.load_player_stats([2022,2023], summary_level='reg')` for offense
and defensive box-score statistics from one provider. Rosters are also from
nflverse using `nflreadpy.load_rosters(list(range(2016,2024)))`. This source
includes GSIS player IDs so the joins do not depend on spelling player names.

- **Cutoff:** 2024-03-11, *before the 2024 negotiation window*.
- **Historical ALS roster seasons:** 2016–2023, all strictly earlier than 2024.
- **Content seasons:** **2022 and 2023 REG** only, also earlier than the cutoff.
- **Observed signing outcome window:** 2024-03-13 through 2024-03-26.
- **Free-agent candidates and signings:** Prepackaged in `data/verified/`.
  Every row has GSIS ID, calendar date, and evidence URL. See
  `evidence/candidate_evidence_2024.csv`, `evidence/signing_evidence_2024.csv`.
  The population is **not all 2024 unrestricted free agents**.

## Refinement mathematics

The existing ALS factor training in `nfl_cf.py` is **unchanged** and serves as
the baseline, allowing a controlled comparison. The new files are
`hybrid_model.py`, `prepare_hybrid_data.py`, and `run_hybrid_backtest.py`.

Content features, all sourced from nflverse, use position-specific metrics:

| Position | Metrics and weights (relative within position) |
|---|---|
| WR | receiving yards .40, receptions .20, receiving TDs .25, targets .15 |
| RB | rushing yards .35, rushing TDs .25, receiving yards .20, receptions .20 |
| CB | passes defended .35, interceptions .30, solo tackles .20, assist tackles .15 |
| S | solo tackles .30, assist tackles .15, interceptions .30, passes defended .25 |

Each statistic uses a fixed 2022-23, regular-season recency-weighted average:
2023 weight 1; 2022 weight .65; sum divided by 1.65. Missing *source rows*
remain missing. Observed metrics are min-max scaled across the candidate cohort
at that position; the content score is a normalized weighted average. ALS
predictions are min-max scaled separately for each team's eligible candidates.

**Hybrid** `score = 0.70 * ALS_scaled + 0.30 * content_score`.
If one component is unavailable, use the available score without inventing values.
If neither component is available, the player cannot be ranked. In contrast,
vanilla ALS cannot score player IDs absent from historical team interactions.
The **control** is historical player team-count popularity (not scouting quality).

All ranking is done **without the 2024 `signings_2024.csv` values**. Signing
outcomes are used only after scores have been determined, for metric evaluation.
No model is trained on future rosters or the 2024 in-cohort signings.

## Metric interpretation

Hit Rate@K and Recall@K are mean per-case values **only among the cases with
at least one recorded in-cohort signing** (14/32 in the original restricted
cohort). Precision@K is also averaged over this same group so v4 K=5 metrics
remain comparable. `hits/K` is used for precision even when fewer than K
players are returned. A blank/undefined hit or recall for zero-positive cases
is **not** a model failure in the reported average.

Candidate coverage refers to **the 40-player restricted cohort only**.
`K=10` is largely saturated because there are only 8–11 candidates per
position. Different K values are not independent sample observations.
Latency is local ranking time; ALS training is timed once, and processing time
for downloads / feature creation is not part of ranking latency.

**Historical result correctness depends on recorded signing coverage.** The
backtest will not assign a "negative" interpretation to a non-included NFL
player, and it does not claim all team-position acquisitions were recovered.
This experiment is exploratory and subject to selection bias.

## Validate installation

```bash
python -m pytest -q
```

23 tests were passing at packaging time. Tests use synthetic *internal fixtures*
for parser, numerical, cold-start, and end-to-end validation. Do **not** cite
synthetic fixture accuracy as real historical performance.

## Troubleshooting

- `ModuleNotFoundError: nflreadpy`: run `python -m pip install -r requirements.txt`
  inside the `nflcf` Conda environment (Python >= 3.10; Python 3.12 tested).
- `FileNotFoundError: data/real/rosters.csv`: run from the ZIP's **main folder**;
  don't `cd data/real` first. `run_hybrid_backtest.py` will download if needed.
- `Missing defensive features`: your old `player_stats.csv` omitted defensive
  columns. Use `python run_hybrid_backtest.py --refresh-stats`.
- Missing remote source or failed network fetch: first run needs internet; the
  bundled historical candidate and transaction CSVs are already local.
- `outputs/hybrid/all_k_results.csv` values will differ from the synthetic test
  or from old runs if source data/feature availability differs. Compare ALS
  baseline to previous v4 results for the same inputs and seed.

## Source credit

nflverse project and nflreadpy:
https://github.com/nflverse/nflverse-data
https://nflreadpy.nflverse.com/api/load_functions/

For research documentation cite nflverse and the team/NFL original
candidate/signing source URLs retained row-by-row in the bundled CSVs.
