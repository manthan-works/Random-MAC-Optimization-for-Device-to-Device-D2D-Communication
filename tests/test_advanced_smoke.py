import csv
import json

import torch

from advanced_study.experiment import run_experiment


def test_complete_smoke_experiment_exports_auditable_results(tmp_path):
    result = run_experiment("smoke", tmp_path)
    output = result["output"]

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["preset"] == "smoke"
    assert manifest["decoder_random_cases"] == 8
    assert len(manifest["workers"]) == 2
    with (output / "paired_overall.csv").open(newline="") as handle:
        paired = list(csv.DictReader(handle))
    assert any(row["scenario"] == "snapshot" and row["policy"] == "Delivery DNN + GNN"
               and row["reference"] == "Capacity-matched DNN" for row in paired)
    with (output / "queue_episode_counts.csv").open(newline="") as handle:
        queues = list(csv.DictReader(handle))
    assert {row["scenario"] for row in queues} >= {
        "queues", "capacity_8", "physical_deadline_10", "traffic_high", "mobility_2x"}
    expected_figures = {
        "training_method_comparison.png", "graph_ablations.png", "delivery_gain_regimes.png",
        "generalization.png", "queue_tradeoffs.png", "graph_diagnostics.png", "training_validation.png",
    }
    assert expected_figures <= {path.name for path in output.glob("*.png")}
    assert all((output / name).stat().st_size > 1000 for name in expected_figures)
    assert (output / "research_summary.md").is_file()
    checkpoints = list(output.glob("policy_*.pt"))
    assert len(checkpoints) == 24
    for checkpoint in checkpoints:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert all(torch.isfinite(value).all() for value in saved["model_state"].values())
