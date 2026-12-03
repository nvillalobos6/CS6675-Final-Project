"""Summarize repeated historical backtest cases for the paper; do NOT use synthetic demo as evidence."""
from pathlib import Path
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Output of nfl_cf.py evaluate")
    p.add_argument("--output", required=True, help="Summary CSV path")
    args = p.parse_args()
    df = pd.read_csv(args.input)
    actual_cases = df[df["n_actual_signings"] > 0].copy()
    summary = [
        ("team-offseason-position cases", len(df)),
        ("cases with qualifying free-agent signings", len(actual_cases)),
        ("ALS Hit Rate@10 (nonempty ground truth)", actual_cases["hit_at_k"].mean() if len(actual_cases) else float("nan")),
        ("Control Hit Rate@10 (nonempty ground truth)", actual_cases["control_hit_at_k"].mean() if len(actual_cases) else float("nan")),
        ("ALS Precision@10 (nonempty ground truth)", actual_cases["precision_at_k"].mean() if len(actual_cases) else float("nan")),
        ("Control Precision@10 (nonempty ground truth)", actual_cases["control_precision_at_k"].mean() if len(actual_cases) else float("nan")),
        ("ALS Recall@10 (nonempty ground truth)", actual_cases["recall_at_k"].mean() if len(actual_cases) else float("nan")),
        ("Control Recall@10 (nonempty ground truth)", actual_cases["control_recall_at_k"].mean() if len(actual_cases) else float("nan")),
        ("Average candidate coverage", df["coverage"].mean()),
        ("Average candidate cold-start rate", df["cold_start_rate"].mean()),
        ("Average recommendation latency (milliseconds)", df["recommend_latency_ms"].mean()),
        ("Median recommendation latency (milliseconds)", df["recommend_latency_ms"].median()),
        ("Mean matrix density", df["matrix_density"].mean()),
    ]
    summary_df = pd.DataFrame(summary, columns=["metric", "value"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out, index=False)
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to {out}")
    if "demo" in str(args.input).lower():
        print("WARNING: DEMO DATA ARE SYNTHETIC. Do NOT report these as NFL measurements.")


if __name__ == "__main__":
    main()
