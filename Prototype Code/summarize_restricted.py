"""Summarize restricted-cohort exploratory backtest at the actual requested K."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--k',required=True,type=int)
    a=p.parse_args()
    df=pd.read_csv(a.input)
    used=df[df['n_actual_signings']>0]
    rows=[
      ('cohort_definition','Restricted evidence-backed subset; NOT complete 2024 market'),
      ('K',str(a.k)),
      ('team_position_cases',len(df)),
      ('cases_with_observed_in-cohort_signings',len(used)),
      (f'ALS_Hit_Rate@{a.k}',round(used['hit_at_k'].mean(),5) if len(used) else ''),
      (f'Control_Hit_Rate@{a.k}',round(used['control_hit_at_k'].mean(),5) if len(used) else ''),
      (f'ALS_Precision@{a.k}',round(used['precision_at_k'].mean(),5) if len(used) else ''),
      (f'Control_Precision@{a.k}',round(used['control_precision_at_k'].mean(),5) if len(used) else ''),
      (f'ALS_Recall@{a.k}',round(used['recall_at_k'].mean(),5) if len(used) else ''),
      (f'Control_Recall@{a.k}',round(used['control_recall_at_k'].mean(),5) if len(used) else ''),
      ('mean_candidate_coverage',round(df['coverage'].mean(),5)),
      ('mean_cold_start_rate',round(df['cold_start_rate'].mean(),5)),
      ('mean_latency_ms',round(df['recommend_latency_ms'].mean(),3)),
      ('IMPORTANT','Selection bias: candidate pool and signing ground truth are NOT exhaustive; do NOT interpret as league-wide accuracy.'),
    ]
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['metric','value']).to_csv(path,index=False)
    print(f'Wrote {path}; cohort limited, K={a.k}, observed positives cases={len(used)}')

if __name__=='__main__': main()
