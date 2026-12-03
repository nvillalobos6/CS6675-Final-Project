# 2024 NFL free-agency backtest: evidence-backed restricted cohort

**Files ready to run directly with the `nfl_cf.py evaluate` command. No approval or review CSVs required.**

## The data

- `data/verified/candidates_2024.csv`: **40** historically documented prospective free agents across **WR (8), CB (10), RB (11), S (11)**. Each row includes a real GSIS `player_id`, a pre-cutoff `as_of_date` and supporting source URL.
- `data/verified/signings_2024.csv`: **30** documented external free-agent acquisitions across the positions (**WR 7, CB 4, RB 10, S 9**). All outcomes are dated within **March 13–26, 2024**, with team/transaction source URLs.
- `evidence/`: supporting name-to-ID audit trail, transaction notes, a JSON manifest, and an **optional incomplete** 2024 NFL Top-101 ranking. Do not treat the partial ranking as a full external quality control.

**Cutoff**: March 11, 2024 (pre-negotiation). **Outcome window**: March 13–26, 2024. Each signing matches one of the provided candidate IDs.

Source approach: Original NFL Top 101 2024 rankings published March 5 and other pre-cutoff team sources for prospective eligibility; official NFL team transaction records / signed-contract announcements for outcomes; DynastyProcess crosswalk for GSIS IDs. Excluded franchise-tagged or pre-cutoff extended players, unsupported candidate claims, and signing events with uncertain exact dates. Candidate list is *not exhaustive*.

## Install in your existing Version 4 project (Mac)

After unzipping `nfl_2024_direct_backtest.zip` into `~/Downloads/`, open Terminal:

```bash
conda activate nflcf
cd "$HOME/Downloads/nfl_free_agency_als_backtest_v4"
# If your working project has another name, cd into the folder that has nfl_cf.py.
mkdir -p data/verified outputs
cp "$HOME/Downloads/nfl_2024_direct_backtest/data/verified/candidates_2024.csv" data/verified/
cp "$HOME/Downloads/nfl_2024_direct_backtest/data/verified/signings_2024.csv" data/verified/
```

These are the **final evaluator-input CSV filenames**. Do **not** run `build_2024_backtest_data.py prepare`, `export`, or any merge/review command for this dataset.

### Run

```bash
python nfl_cf.py evaluate \
  --history data/real/rosters.csv \
  --candidates data/verified/candidates_2024.csv \
  --signings data/verified/signings_2024.csv \
  --cutoff 2024:2024-03-11 \
  --teams DEN KC BUF PHI GB TEN JAX LAC \
  --positions WR CB RB S \
  --k 5 \
  --output outputs/backtest_2024_restricted_k5.csv

python "$HOME/Downloads/nfl_2024_direct_backtest/summarize_restricted.py" \
  --input outputs/backtest_2024_restricted_k5.csv \
  --k 5 \
  --output outputs/backtest_2024_restricted_k5_summary.csv
```

Use `--k 10` if you specifically need to exercise Hit@10; also change `--k 10` when running the summary script. The project's original `report_results.py` prints literal `@10` labels regardless of the `--k` used to evaluate; the included summary program corrects this.

### Boundaries and accuracy cautions (important for the paper)

- **Do not present this as an exhaustive 2024 league-wide candidate pool or complete signing ground truth.** It contains only the evidence-backed records retained in this dataset. A team with zero signings *in this CSV* may have made signings outside the restricted cohort; that is not proof of zero real signings.
- **The candidate pool is smaller than K=10 at WR (only eight players), and only 10–11 players for the other positions.** Hit Rate@10 and Recall@10 are thus likely inflated or nearly trivial. Even @5 can be optimistic. The cohort has 30 positive outcomes among 40 candidates, making it strongly outcome-enriched.
- For a scientifically defensible claim about league-wide recommendation accuracy or an ALS-vs-baseline effect, you'll need a much larger time-stamped candidate universe with complete team-position ground truth. This CSV is best described as an **exploratory restricted-cohort historical backtest**. Technical timings / ID-handling checks can still be useful measurements, properly labeled.
- The GSIS crosswalk is maintained over time; these IDs are stable identities but this *modern crosswalk* is not itself evidence that a player was an available free agent in 2024.
- The CSVs require your local `data/real/rosters.csv` (not packaged). The archive was tested against the evaluator with **synthetic rosters for an integration smoke test only**. Synthetic results are not included and must not be used in the paper.

## Main sources

- [NFL.com: original 2024 Top 101 free-agent ranking](https://www.nfl.com/news/top-101-nfl-free-agents-of-2024-the-original-ranking) (March 5, 2024)
- [DynastyProcess: player ID crosswalk](https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv)
- Row-specific source links in both CSVs and evidence files.
