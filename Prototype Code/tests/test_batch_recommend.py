from pathlib import Path
import json
import pandas as pd
import pytest

from nfl_cf import load_history, train
from batch_recommend import run_batch


ROOT = Path(__file__).resolve().parents[1]


def test_batch_real_mode_uses_verification_format(tmp_path):
    hist = load_history(ROOT / "data/demo/rosters.csv")
    model = train(hist, 2024, factors=4, iterations=2)
    model_path = tmp_path / "model.npz"
    model.save(model_path)
    c = pd.read_csv(ROOT / "data/demo/candidates.csv")
    cand_file = tmp_path / "candidates.csv"
    c.to_csv(cand_file, index=False)
    result = run_batch(str(model_path), str(cand_file), "verified",
                       ["DEN", "KC"], ["WR", "CB"], str(tmp_path / "out"), "2024-03-11")
    assert result["outcome_accuracy_measured"] is False
    assert (tmp_path / "out/batch_2024_technical_metrics.csv").exists()
    preds = pd.read_csv(tmp_path / "out/batch_2024_top10.csv")
    assert set(preds["candidate_evidence_status"]) == {"CANDIDATES_SUPPLIED_AS_VERIFIED_CHECK_SOURCES"} if len(preds) else True


def test_research_leads_dont_become_verified(tmp_path):
    hist = load_history(ROOT / "data/demo/rosters.csv")
    model = train(hist, 2024, factors=4, iterations=2)
    model_path = tmp_path / "model.npz"
    model.save(model_path)
    research = pd.read_csv(ROOT / "data/demo/candidates.csv")
    research = research[research.year == 2024].copy()
    research["evidence_status"] = "UNVERIFIED_INFERRED"
    research_path = tmp_path / "candidate_research_2024_NOT_VERIFIED.csv"
    research.to_csv(research_path, index=False)
    result = run_batch(str(model_path), str(research_path), "exploratory",
                       ["DEN"], ["WR"], str(tmp_path / "out"))
    assert result["evidence_status"].startswith("UNVERIFIED_")
    with pytest.raises(ValueError, match="Unverified"):
        run_batch(str(model_path), str(research_path), "verified", ["DEN"], ["WR"],
                  str(tmp_path / "wrong"), "2024-03-11")
