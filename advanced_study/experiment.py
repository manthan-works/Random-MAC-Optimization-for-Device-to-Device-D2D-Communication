"""End-to-end advanced study runner used by tests, CLI, and the notebook."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .analysis import add_oracle_rows, analyze_queue_pairs, analyze_snapshots, graph_diagnostics, summarize_queues
from .config import make_config, prepare_output
from .evaluation import fit_fixed_rules, fit_heuristics, queue_sweep, snapshot_sweep
from .policies import SNAPSHOT_POLICY_NAMES, clone_model, make_model
from .radio import BANK, BANK_NAMES, verify_decoder
from .reporting import create_figures, write_research_summary
from .training import (delivery_validation_set, fit_mse_stage, fit_policy_gradient,
                       fit_queue_policy_gradient)

PG_MODEL_MODES = {
    "delivery_dnn": "dnn", "capacity": "capacity", "gnn": "gnn", "shuffled": "shuffled",
    "no_edges": "no_edges", "peer_only": "peer_only", "neighbour_only": "neighbour_only",
}
QUEUE_MODEL_MODES = {"queue_dnn": "dnn", "queue_capacity": "capacity", "queue_gnn": "gnn"}
GENERALIZATION_POLICIES = (
    *BANK_NAMES, "Best fixed (validation)", "Contention heuristic", "Peer-activity heuristic",
    "DNN", "Original DNN + GNN", "Capacity-matched DNN", "Delivery DNN + GNN", "Shuffled-edge GNN",
)
QUEUE_EVALUATION_POLICIES = (
    "Fixed 3", "Mix 2/4", "Best fixed (validation)", "Load-adaptive fixed",
    "Contention heuristic", "Peer-activity heuristic", "DNN", "Original DNN + GNN",
    "Delivery DNN", "Capacity-matched DNN", "Delivery DNN + GNN", "Shuffled-edge GNN",
    "Queue DNN", "Queue capacity DNN", "Queue DNN + GNN",
)
CONTROLLED_QUEUE_POLICIES = (
    "Best fixed (validation)", "Contention heuristic", "Capacity-matched DNN",
    "Delivery DNN + GNN", "Queue capacity DNN", "Queue DNN + GNN",
)


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty table {path}.")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_history(target, model_key, records):
    for row in records:
        target.append(dict(model_key=model_key, **row))


def localized_fixed(fixed, device):
    return {**fixed, "table": {key: value.to(device) for key, value in fixed["table"].items()}}


def train_and_evaluate_seed(seed, device, initial, fixed, config):
    started = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    initial = initial.to(device)
    panels = delivery_validation_set(config, device, config.split("checkpoint"))
    models, histories, lambdas = {}, [], []

    base = clone_model(initial)
    records, history_lambdas = fit_mse_stage(base, "dnn", config, seed, device, panels)
    add_history(histories, "base", records)
    lambdas.extend(history_lambdas)
    models["base"] = base

    original_gnn = clone_model(base)
    records, history_lambdas = fit_mse_stage(original_gnn, "gnn", config, seed, device, panels)
    add_history(histories, "original_gnn", records)
    lambdas.extend(history_lambdas)
    models["original_gnn"] = original_gnn

    for key, mode in PG_MODEL_MODES.items():
        candidate = clone_model(base)
        if key == "gnn":
            candidate = clone_model(original_gnn)
        elif key != "delivery_dnn":
            records, history_lambdas = fit_mse_stage(candidate, mode, config, seed, device, panels)
            add_history(histories, key, records)
            lambdas.extend(history_lambdas)
        records, history_lambdas = fit_policy_gradient(candidate, mode, config, seed, device, panels)
        add_history(histories, key, records)
        lambdas.extend(history_lambdas)
        models[key] = candidate

    for key, mode in QUEUE_MODEL_MODES.items():
        source_key = {"queue_dnn": "delivery_dnn", "queue_capacity": "capacity", "queue_gnn": "gnn"}[key]
        candidate = clone_model(models[source_key])
        records, history_lambdas = fit_queue_policy_gradient(candidate, mode, config, seed, device)
        add_history(histories, key, records)
        lambdas.extend(history_lambdas)
        models[key] = candidate

    fixed_local = localized_fixed(fixed, device)
    raw = snapshot_sweep(models, fixed_local, config, seed, device, config.split("test"),
                         SNAPSHOT_POLICY_NAMES, config.test_layouts, config.test_frames)
    generalization_specs = [
        ("population", ((40, 30), (80, 40)), (.50, 1.00), config.radius_range),
        ("high_load", ((60, 50), (80, 40)), (1.10,), config.radius_range),
        ("low_radius", config.cases, (.60, 1.00), (.18, .24)),
        ("high_radius", config.cases, (.60, 1.00), (.57, .63)),
    ]
    for scenario_id, (scenario, cases, loads, radius_range) in enumerate(generalization_specs):
        raw.extend(snapshot_sweep(models, fixed_local, config, seed, device,
                                  config.split("generalization") + scenario_id,
                                  GENERALIZATION_POLICIES, config.test_layouts, config.test_frames,
                                  cases=cases, loads=loads, radius_range=radius_range, scenario=scenario))
    queue_records = queue_sweep(models, fixed_local, config, seed, device, config.split("queues"),
                                QUEUE_EVALUATION_POLICIES)
    controlled_specs = []
    for slots in (8, 10, 15, 20, 40, 50, 100):
        controlled_specs.append((f"capacity_{slots}", slots, config.deadline,
                                 (.35, .65, 1.05), 1.0))
    for slots in (10, 15, 20, 25, 50, 100):
        controlled_specs.append((f"physical_deadline_{slots}", slots, 300 // slots,
                                 (.35, .65, 1.05), 1.0))
    for name, cycle in (("traffic_low", (.20, .40, .60)),
                        ("traffic_nominal", (.35, .65, 1.05)),
                        ("traffic_high", (.45, .75, 1.10))):
        controlled_specs.append((name, 50, config.deadline, cycle, 1.0))
    controlled_specs.append(("mobility_2x", 50, config.deadline, (.35, .65, 1.05), 2.0))
    controlled_split = config.split("generalization") + 100
    for scenario, slots, deadline, cycle, velocity in controlled_specs:
        queue_records.extend(queue_sweep(
            models, fixed_local, config, seed, device, controlled_split, CONTROLLED_QUEUE_POLICIES,
            slots=slots, deadline_frames=deadline, load_cycle=cycle, velocity_scale=velocity,
            arrival_split=controlled_split + 10000, scenario=scenario,
        ))

    diagnostic_entries = [(seed, key, mode, models[key]) for key, mode in PG_MODEL_MODES.items()]
    diagnostics = graph_diagnostics(diagnostic_entries, histories, config, device)
    states = {key: {name: value.detach().cpu() for name, value in model.state_dict().items()}
              for key, model in models.items()}
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else 0
    meta = dict(seed=seed, device=device,
                device_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
                peak_cuda_mib=round(peak, 1), seconds=round(time.perf_counter() - started, 1))
    return dict(models=models, histories=histories, lambdas=lambdas, raw=raw,
                queue=queue_records, diagnostics=diagnostics, states=states, meta=meta)


def run_experiment(preset="smoke", output_root=None):
    """Run the isolated advanced study and return its output directory and summaries."""
    config = make_config(preset)
    out = prepare_output(preset, output_root)
    decoder_cases = verify_decoder(8 if preset == "smoke" else 40)
    gpu_count = min(2, torch.cuda.device_count())
    devices = [f"cuda:{index}" for index in range(gpu_count)] or ["cpu"]
    torch.set_num_threads(min(4, __import__("os").cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")
    if gpu_count:
        torch.backends.cuda.matmul.allow_tf32 = False
    print(f"Advanced D2D study | preset={preset} | devices={devices} | output={out}")

    fixed, rule_audit = fit_fixed_rules(config, "cpu")
    fixed, heuristic_audit = fit_heuristics({"base": make_model(0)}, fixed, config, "cpu")
    jobs = [(seed, make_model(seed)) for seed in config.train_seeds]

    def lane(index):
        device = devices[index]
        values = []
        for seed, initial in jobs[index::len(devices)]:
            print(f"Starting advanced seed {seed} on {device}", flush=True)
            values.append((seed, train_and_evaluate_seed(seed, device, initial, fixed, config)))
        return values

    if len(devices) == 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = dict(pair for lane_rows in pool.map(lane, range(2)) for pair in lane_rows)
    else:
        runs = dict(lane(0))
    runs = [runs[seed] for seed in config.train_seeds]

    raw = [row for run in runs for row in run["raw"]]
    raw, oracle_audit = add_oracle_rows(raw)
    snapshot_metrics, paired_conditions, paired_overall = analyze_snapshots(raw, config)
    queue_records = [row for run in runs for row in run["queue"]]
    queue_metrics = summarize_queues(queue_records)
    paired_queue = analyze_queue_pairs(queue_records, config)
    histories = [row for run in runs for row in run["histories"]]
    lambdas = [row for run in runs for row in run["lambdas"]]
    diagnostics = [row for run in runs for row in run["diagnostics"]]

    tables = {
        "snapshot_layout_counts.csv": raw,
        "snapshot_metrics.csv": snapshot_metrics,
        "paired_by_condition.csv": paired_conditions,
        "paired_overall.csv": paired_overall,
        "oracle_layout_choices.csv": oracle_audit,
        "queue_episode_counts.csv": queue_records,
        "queue_metrics.csv": queue_metrics,
        "paired_queue_effects.csv": paired_queue,
        "training_history.csv": histories,
        "lambda_training_history.csv": lambdas,
        "graph_diagnostics.csv": diagnostics,
        "fixed_rule_validation.csv": rule_audit,
        "heuristic_validation.csv": heuristic_audit,
    }
    for filename, rows in tables.items():
        write_rows(out / filename, rows)

    for run in runs:
        seed = run["meta"]["seed"]
        for key, state in run["states"].items():
            mode = PG_MODEL_MODES.get(key, QUEUE_MODEL_MODES.get(key, "gnn" if key == "original_gnn" else "dnn"))
            torch.save({"model_state": state, "seed": seed, "model_key": key, "mode": mode,
                        "bank_names": list(BANK_NAMES), "degree_bank": BANK.tolist()},
                       out / f"policy_seed_{seed}_{key}.pt")

    lock = dict(primary_comparison=["Delivery DNN + GNN", "Capacity-matched DNN"],
                global_rule=fixed["global"],
                lookup_rules=[row for row in rule_audit if row["selected"]],
                heuristics={name: asdict(rule) for name, rule in fixed["heuristics"].items()},
                final_test_split=config.split("test"), confirmation_seeds=config.train_seeds)
    (out / "locked_selection.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    manifest = dict(config=config.as_dict(), workers=[run["meta"] for run in runs],
                    decoder_random_cases=decoder_cases,
                    python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                    cuda_runtime=torch.version.cuda,
                    primary_comparison="Delivery DNN + GNN vs Capacity-matched DNN",
                    final_evaluation_split_is_independent=True,
                    notes=[
                        "The exact vectorized SIC decoder is used for every reported outcome.",
                        "Central-radius training excludes low/high topology-generalization ranges.",
                        "The oracle is a non-deployable per-layout upper bound.",
                        "Smoke results verify execution only and are not research estimates.",
                    ])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    create_figures(paired_conditions, paired_overall, queue_metrics, diagnostics, histories, out)
    write_research_summary(manifest, paired_overall, out)
    print("Primary paired snapshot comparisons:")
    for row in paired_overall:
        if row["scenario"] == "snapshot" and row["policy"] == "Delivery DNN + GNN" and row["reference"] in (
                "Capacity-matched DNN", "Original DNN + GNN", "Shuffled-edge GNN"):
            print(f"  vs {row['reference']}: {row['delivery_gain_pp']:+.3f} pp "
                  f"[{row['low_pp']:+.3f}, {row['high_pp']:+.3f}]")
    print(f"Advanced study outputs saved under {out}")
    return dict(output=out, snapshot_metrics=snapshot_metrics, paired_overall=paired_overall,
                queue_metrics=queue_metrics, diagnostics=diagnostics, manifest=manifest)
