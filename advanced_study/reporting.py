"""Publication-oriented figures and a concise, result-aware research summary."""

from pathlib import Path

import numpy as np


def _interval(row, estimate="delivery_gain_pp", low="low_pp", high="high_pp"):
    return max(0.0, row[estimate] - row[low]), max(0.0, row[high] - row[estimate])


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_training_and_ablations(overall, out):
    import matplotlib.pyplot as plt

    specifications = [
        ("training_method_comparison.png", "Whole-network delivery training", {
            ("Original DNN + GNN", "DNN"),
            ("Delivery DNN", "DNN"),
            ("Delivery DNN + GNN", "Original DNN + GNN"),
        }),
        ("graph_ablations.png", "Delivery-trained GNN against graph controls", {
            ("Delivery DNN + GNN", "Capacity-matched DNN"),
            ("Delivery DNN + GNN", "Shuffled-edge GNN"),
            ("Delivery DNN + GNN", "No-edge GNN"),
            ("Delivery DNN + GNN", "Peer-only GNN"),
            ("Delivery DNN + GNN", "Neighbour-only GNN"),
        }),
    ]
    for filename, title, pairs in specifications:
        rows = [row for row in overall if row["scenario"] == "snapshot"
                and (row["policy"], row["reference"]) in pairs]
        if not rows:
            continue
        labels = [f"{row['policy']}\nvs {row['reference']}" for row in rows]
        values = [row["delivery_gain_pp"] for row in rows]
        errors = np.array([_interval(row) for row in rows]).T
        fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(rows)), 4.8))
        colors = ["#287a55" if value >= 0 else "#b24444" for value in values]
        ax.bar(np.arange(len(rows)), values, yerr=errors, capsize=5, color=colors, alpha=.85)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks(np.arange(len(rows)), labels, rotation=20, ha="right")
        ax.set(ylabel="Delivery gain (percentage points)", title=title)
        ax.grid(axis="y", alpha=.2)
        _save(fig, Path(out) / filename)


def plot_regimes_and_generalization(paired_conditions, overall, out):
    import matplotlib.pyplot as plt

    rows = [row for row in paired_conditions if row["scenario"] == "snapshot"
            and row["policy"] == "Delivery DNN + GNN" and row["reference"] == "Capacity-matched DNN"]
    cases = sorted({(row["nodes"], row["frame_slots"]) for row in rows})
    if cases:
        fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, case in zip(axes, cases):
            selected = sorted((row for row in rows if (row["nodes"], row["frame_slots"]) == case),
                              key=lambda row: row["load"])
            loads = [row["load"] for row in selected]
            values = [row["delivery_gain_pp"] for row in selected]
            errors = np.array([_interval(row) for row in selected]).T
            ax.errorbar(loads, values, yerr=errors, marker="o", capsize=4)
            ax.axhline(0, color="black", linewidth=.7)
            ax.set(title=f"{case[0]} devices, {case[1]} slots", xlabel="Offered originals per slot",
                   ylabel="Delivery gain (pp)" if ax == axes[0] else "")
            ax.grid(alpha=.2)
        fig.suptitle("Delivery-trained GNN versus capacity-matched DNN")
        _save(fig, Path(out) / "delivery_gain_regimes.png")

    rows = [row for row in overall if row["scenario"] != "snapshot"
            and row["policy"] == "Delivery DNN + GNN" and row["reference"] == "Capacity-matched DNN"]
    if rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        values = [row["delivery_gain_pp"] for row in rows]
        errors = np.array([_interval(row) for row in rows]).T
        ax.bar(np.arange(len(rows)), values, yerr=errors, capsize=5, color="#3178a8")
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks(np.arange(len(rows)), [row["scenario"] for row in rows], rotation=20, ha="right")
        ax.set(ylabel="Delivery gain (pp)", title="Generalization beyond the original test conditions")
        ax.grid(axis="y", alpha=.2)
        _save(fig, Path(out) / "generalization.png")


def plot_queues_and_diagnostics(queue_metrics, diagnostics, histories, out):
    import matplotlib.pyplot as plt

    policies = ("Queue DNN + GNN", "Queue capacity DNN", "Delivery DNN + GNN",
                "Capacity-matched DNN", "Best fixed (validation)", "Contention heuristic")
    rows = [row for row in queue_metrics if row["scenario"] == "queues" and row["policy"] in policies]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for policy in policies:
        selected = [row for row in rows if row["policy"] == policy and np.isfinite(row["mean_delay_slots"])]
        if selected:
            axes[0].scatter([row["mean_delay_slots"] for row in selected],
                            [100 * row["loss"] for row in selected],
                            s=[35 * row["copies_per_delivery"] for row in selected], label=policy, alpha=.85)
    axes[0].set(xlabel="Mean delay among delivered originals (slots)", ylabel="Loss (%)",
                title="Moving-queue loss, delay, and copy cost")
    axes[0].legend(fontsize=8)
    for prefix, linestyle in (("capacity_", "-"), ("physical_deadline_", "--")):
        selected = sorted((row for row in queue_metrics
                           if row["scenario"].startswith(prefix) and row["policy"] == "Queue DNN + GNN"),
                          key=lambda row: row["frame_slots"])
        if selected:
            axes[1].plot([row["frame_slots"] for row in selected], [100 * row["loss"] for row in selected],
                         marker="o", linestyle=linestyle,
                         label="Fixed frame deadline" if prefix == "capacity_" else "Fixed 300-slot deadline")
    axes[1].set(xlabel="Slots per frame", ylabel="Loss (%)", title="Controlled queue sweeps · queue-trained GNN")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    _save(fig, Path(out) / "queue_tradeoffs.png")

    if diagnostics:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for row in diagnostics:
            axes[0].scatter(100 * row["schedule_changed_fraction"], row["probe_delivery_gain_pp"])
            axes[0].annotate(f"{row['model_key']} ({row['seed']})",
                             (100 * row["schedule_changed_fraction"], row["probe_delivery_gain_pp"]),
                             xytext=(3, 3), textcoords="offset points", fontsize=7)
        axes[0].axhline(0, color="black", linewidth=.7)
        axes[0].set(xlabel="Devices with changed schedules (%)", ylabel="Probe delivery gain (pp)",
                    title="Graph refinement: decisions versus outcome")
        keys = sorted({row["model_key"] for row in diagnostics})
        rates = [100 * np.mean([row["step_zero_selected"] for row in diagnostics if row["model_key"] == key])
                 for key in keys]
        axes[1].bar(np.arange(len(keys)), rates, color="#727272")
        axes[1].set_xticks(np.arange(len(keys)), keys, rotation=25, ha="right")
        axes[1].set(ylabel="Seeds selecting step zero (%)", title="Checkpoint-collapse diagnostic")
        for ax in axes:
            ax.grid(alpha=.2)
        _save(fig, Path(out) / "graph_diagnostics.png")

    if histories:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key in ("capacity", "gnn"):
            for seed in sorted({row["seed"] for row in histories}):
                rows = [row for row in histories if row["model_key"] == key and row["seed"] == seed
                        and row["method"] == "REINFORCE"]
                if rows:
                    ax.plot([row["step"] for row in rows], [100 * row["validation_delivery"] for row in rows],
                            marker="o", label=f"{key}, seed {seed}")
        ax.set(xlabel="REINFORCE step", ylabel="Validation delivery (%)",
               title="Whole-network training checkpoints")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        _save(fig, Path(out) / "training_validation.png")


def create_figures(paired_conditions, overall, queue_metrics, diagnostics, histories, out):
    plot_training_and_ablations(overall, out)
    plot_regimes_and_generalization(paired_conditions, overall, out)
    plot_queues_and_diagnostics(queue_metrics, diagnostics, histories, out)


def write_research_summary(manifest, overall, out):
    primary = [row for row in overall if row["scenario"] == "snapshot"
               and row["policy"] == "Delivery DNN + GNN"
               and row["reference"] in ("Capacity-matched DNN", "Original DNN + GNN", "Shuffled-edge GNN")]
    lines = [
        "# Network-Wide Delivery Optimization for Topology-Aware D2D IRSA", "",
        f"Preset: **{manifest['config']['preset']}**. Smoke outputs verify execution only; use the standard preset for research estimates.", "",
        "## Primary paired snapshot results", "",
        "| Comparison | Gain (pp) | 95% interval (pp) |", "| --- | ---: | ---: |",
    ]
    for row in primary:
        lines.append(f"| Delivery GNN vs {row['reference']} | {row['delivery_gain_pp']:+.4f} | "
                     f"[{row['low_pp']:+.4f}, {row['high_pp']:+.4f}] |")
    lines += ["", "Positive values favour the delivery-trained GNN. Intervals spanning zero leave the direction uncertain.",
              "The capacity-matched comparison is primary; shuffled edges test whether correct message-passing topology matters.",
              "The oracle CSV is a non-deployable upper bound, not a policy eligible for deployment.", "",
              "## Experimental safeguards", "",
              "- Exact peer-local SIC is used for all reported delivery outcomes.",
              "- Final snapshot layouts are separate from training, checkpoint, fixed-rule, and heuristic fitting splits.",
              "- Central-radius fitting leaves low- and high-radius ranges for topology-generalization tests.",
              "- Queue loss, delay, copy cost, and importance-group outcomes are reported separately.",
              "- Controlled sweeps distinguish fixed-frame and fixed-physical-slot deadlines.", "",
              "See manifest.json, paired_overall.csv, paired_queue_effects.csv, graph_diagnostics.csv, and the PNG figures for the complete evidence."]
    (Path(out) / "research_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
