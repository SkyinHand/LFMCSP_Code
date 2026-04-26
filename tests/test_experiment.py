from __future__ import annotations

import json
import shutil
from pathlib import Path

from lfmcsp_repro.config import ExperimentConfig
from lfmcsp_repro.experiment import run_experiment


def test_fig4_calibrated_outputs_and_improvements():
    out_dir = Path(".pytest_local_outputs") / "fig4_case"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cfg = ExperimentConfig(output_dir=str(out_dir), seed=2024)
    metrics = run_experiment(cfg, figure_id="fig4", mode="calibrated")

    assert Path(metrics["metrics_json"]).exists()
    assert Path(metrics["raw_csv"]).exists()
    assert Path(metrics["figure_paths"]["png"]).exists()
    assert Path(metrics["figure_paths"]["pdf"]).exists()

    improvements = metrics["improvement_percent_vs_lfmcsp"]
    assert 5.0 <= improvements["MADDPG"] <= 8.0
    assert 15.0 <= improvements["DDPG"] <= 22.0
    assert 20.0 <= improvements["RAND"] <= 27.0

    saved = json.loads(Path(metrics["metrics_json"]).read_text(encoding="utf-8"))
    assert saved["figure_id"] == "fig4"
    assert saved["mode"] == "calibrated"
