"""Independent recomputation of paired estimates, uncertainty, and diagnostics."""

from collections import defaultdict

import numpy as np
import torch

from .evaluation import COUNT_NAMES
from .radio import BANK_NAMES, decode, random_frame, rng, snapshot

ORACLE = "Oracle bank (upper bound)"
SNAPSHOT_PAIRS = (
    ("Mix 2/4", "Fixed 3"),
    ("Original DNN + GNN", "DNN"),
    ("Delivery DNN + GNN", "Original DNN + GNN"),
    ("Delivery DNN + GNN", "Capacity-matched DNN"),
    ("Delivery DNN + GNN", "DNN"),
    ("Delivery DNN", "DNN"),
    ("Delivery DNN + GNN", "Shuffled-edge GNN"),
    ("Delivery DNN + GNN", "No-edge GNN"),
    ("Delivery DNN + GNN", "Peer-only GNN"),
    ("Delivery DNN + GNN", "Neighbour-only GNN"),
    ("Delivery DNN + GNN", "Best fixed (validation)"),
    ("Delivery DNN + GNN", "Load-adaptive fixed"),
    ("Delivery DNN + GNN", "Contention heuristic"),
    ("Delivery DNN + GNN", "Peer-activity heuristic"),
    ("Delivery DNN + GNN", "Published IRSA"),
    ("Delivery DNN + GNN", "Slotted CSMA/CA"),
    (ORACLE, "Delivery DNN + GNN"),
)
QUEUE_PAIRS = (
    ("Queue DNN + GNN", "Queue capacity DNN"),
    ("Queue DNN + GNN", "Queue DNN"),
    ("Queue DNN + GNN", "Delivery DNN + GNN"),
    ("Delivery DNN + GNN", "Capacity-matched DNN"),
    ("Delivery DNN + GNN", "Best fixed (validation)"),
    ("Delivery DNN + GNN", "Contention heuristic"),
)


def ratio(a, b):
    return a / b if b else float("nan")


def ci(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else [float("nan")] * 2


def add_oracle_rows(raw):
    """Add a clearly labelled, non-deployable best-bank-per-layout upper bound."""
    groups = defaultdict(list)
    for row in raw:
        if row["policy"] in BANK_NAMES:
            key = tuple(row[k] for k in ("scenario", "seed", "nodes", "frame_slots", "load", "layout"))
            groups[key].append(row)
    oracle, audit = [], []
    for key, candidates in groups.items():
        chosen = max(candidates, key=lambda row: (row["delivered"], -row["copies"], -BANK_NAMES.index(row["policy"])))
        oracle.append(dict(chosen, policy=ORACLE))
        audit.append(dict(zip(("scenario", "seed", "nodes", "frame_slots", "load", "layout"), key),
                          chosen=chosen["policy"], delivered=chosen["delivered"], copies=chosen["copies"]))
    return [*raw, *oracle], audit


def summarize_counts(rows):
    counts = {key: sum(row[key] for row in rows) for key in COUNT_NAMES}
    return dict(
        throughput=ratio(counts["delivered"], counts["slots_observed"]),
        loss=1 - ratio(counts["delivered"], counts["offered"]),
        collision_probability=ratio(counts["collided"], counts["listenable"]),
        deaf_fraction=ratio(counts["deaf"], counts["copies"]),
        copies_per_original=ratio(counts["copies"], counts["offered"]),
        copies_per_delivery=ratio(counts["copies"], counts["delivered"]),
    )


def analyze_snapshots(raw, config):
    grouped = defaultdict(list)
    for row in raw:
        assert 0 <= row["delivered"] <= row["offered"] and row["delivered"] <= row["copies"]
        assert 0 <= row["collided"] <= row["listenable"]
        assert row["listenable"] + row["deaf"] == row["copies"]
        key = tuple(row[k] for k in ("scenario", "nodes", "frame_slots", "load", "policy"))
        grouped[key].append(row)
    summary, paired, overall = [], [], []
    scenarios = sorted({row["scenario"] for row in raw})
    for scenario_id, scenario in enumerate(scenarios):
        seeds = sorted({row["seed"] for row in raw if row["scenario"] == scenario})
        conditions = sorted({(row["nodes"], row["frame_slots"], row["load"])
                             for row in raw if row["scenario"] == scenario})
        policies = sorted({row["policy"] for row in raw if row["scenario"] == scenario})
        seed_picks = rng(config.master_seed, 1780, scenario_id).integers(
            len(seeds), size=(config.bootstraps, len(seeds)))
        by_pair = defaultdict(list)
        for condition_id, (nodes, slots, load) in enumerate(conditions):
            layouts = sorted({row["layout"] for row in grouped[scenario, nodes, slots, load, policies[0]]})
            picks = rng(config.master_seed, 700, scenario_id, condition_id).integers(
                len(layouts), size=(config.bootstraps, len(layouts)))
            delivery = {}
            grouping = dict(scenario=scenario, nodes=nodes, frame_slots=slots, load=load)
            for name in policies:
                rows = sorted(grouped[scenario, nodes, slots, load, name],
                              key=lambda row: (row["seed"], row["layout"]))
                assert [(row["seed"], row["layout"]) for row in rows] == [
                    (seed, layout) for seed in seeds for layout in layouts]
                rates = np.array([ratio(row["delivered"], row["offered"]) for row in rows]).reshape(len(seeds), -1)
                delivery[name] = rates
                sampled = rates[seed_picks[:, :, None], picks[:, None, :]].mean(axis=(1, 2))
                low, high = ci(1 - sampled)
                summary.append(dict(**grouping, policy=name, **summarize_counts(rows),
                                    loss_low=low, loss_high=high))
            for first, reference in SNAPSHOT_PAIRS:
                if first not in delivery or reference not in delivery:
                    continue
                delta = 100 * (delivery[first] - delivery[reference])
                boot = delta[seed_picks[:, :, None], picks[:, None, :]].mean(axis=(1, 2))
                low, high = ci(boot)
                paired.append(dict(**grouping, policy=first, reference=reference,
                                   delivery_gain_pp=delta.mean(), low_pp=low, high_pp=high))
                by_pair[first, reference].append((delta.mean(), boot))
        for (first, reference), items in by_pair.items():
            low, high = ci(np.mean([boot for _, boot in items], axis=0))
            overall.append(dict(scenario=scenario, policy=first, reference=reference,
                                delivery_gain_pp=np.mean([value for value, _ in items]),
                                low_pp=low, high_pp=high))
    return summary, paired, overall


QUEUE_GROUP = ("scenario", "frame_slots", "deadline_frames", "velocity_scale", "load_cycle")


def summarize_queues(records):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in (*QUEUE_GROUP, "policy"))].append(row)
    output = []
    for key, rows in groups.items():
        metadata = dict(zip((*QUEUE_GROUP, "policy"), key))
        arrivals = sum(row["arrivals"] for row in rows)
        delivered = sum(row["delivered"] for row in rows)
        overflow = sum(row["overflow"] for row in rows)
        expired = sum(row["expired"] for row in rows)
        copies = sum(row["copies"] for row in rows)
        delay_columns = [key for key in rows[0] if key.startswith("delay_")]
        delay_histogram = {int(key.removeprefix("delay_").removesuffix("_slots")):
                           sum(row[key] for row in rows) for key in delay_columns}
        delay_total = sum(slots * count for slots, count in delay_histogram.items())
        p95 = float("nan")
        cumulative = 0
        if delivered:
            for slots, count in sorted(delay_histogram.items()):
                cumulative += count
                if cumulative >= .95 * delivered:
                    p95 = slots
                    break
        row = dict(**metadata, arrivals=arrivals, delivered=delivered,
                   loss=ratio(overflow + expired, arrivals), overflow_fraction=ratio(overflow, arrivals),
                   expired_fraction=ratio(expired, arrivals), copies_per_delivery=ratio(copies, delivered),
                   mean_delay_slots=ratio(delay_total, delivered), p95_delay_slots=p95)
        for importance in range(1, 4):
            group_arrivals = sum(r[f"importance_{importance}_arrivals"] for r in rows)
            group_delivered = sum(r[f"importance_{importance}_delivered"] for r in rows)
            queued = sum(r[f"importance_{importance}_queued_packets"] for r in rows)
            observations = sum(r[f"importance_{importance}_node_frames"] for r in rows)
            row[f"importance_{importance}_loss"] = 1 - ratio(group_delivered, group_arrivals)
            row[f"importance_{importance}_mean_queue"] = ratio(queued, observations)
        output.append(row)
    return output


def _queue_estimates(counts):
    offered, lost, delivered, delay, copies = counts.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack((100 * lost / offered, delay / delivered, copies / delivered), axis=-1)


def analyze_queue_pairs(records, config):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in QUEUE_GROUP)].append(row)
    output = []
    for scenario_id, (key, rows) in enumerate(sorted(groups.items(), key=lambda item: item[0])):
        metadata = dict(zip(QUEUE_GROUP, key))
        seeds = sorted({row["seed"] for row in rows})
        episodes = sorted({row["episode"] for row in rows})
        policies = sorted({row["policy"] for row in rows})
        seed_picks = rng(config.master_seed, 1780, 100 + scenario_id).integers(
            len(seeds), size=(config.bootstraps, len(seeds)))
        episode_picks = rng(config.master_seed, 1781, 100 + scenario_id).integers(
            len(episodes), size=(config.bootstraps, len(episodes)))

        def panel(name):
            selected = sorted((row for row in rows if row["policy"] == name),
                              key=lambda row: (row["seed"], row["episode"]))
            assert [(row["seed"], row["episode"]) for row in selected] == [
                (seed, episode) for seed in seeds for episode in episodes]
            return np.array([[row["arrivals"], row["overflow"] + row["expired"], row["delivered"],
                              sum(int(column.removeprefix("delay_").removesuffix("_slots")) * row[column]
                                  for column in row if column.startswith("delay_")), row["copies"]]
                             for row in selected]).reshape(len(seeds), len(episodes), 5)

        panels = {name: panel(name) for name in policies}
        for first, reference in QUEUE_PAIRS:
            if first not in panels or reference not in panels:
                continue
            np.testing.assert_array_equal(panels[first][:, :, 0], panels[reference][:, :, 0])
            sampled = {}
            point = {}
            for name, values in ((first, panels[first]), (reference, panels[reference])):
                point[name] = _queue_estimates(values.sum(axis=(0, 1))[None, :])[0]
                draws = values[seed_picks[:, :, None], episode_picks[:, None, :]].sum(axis=(1, 2))
                sampled[name] = _queue_estimates(draws)
            for index, metric in enumerate(("loss_pp", "mean_delay_slots", "copies_per_delivery")):
                differences = sampled[first][:, index] - sampled[reference][:, index]
                low, high = ci(differences)
                output.append(dict(**metadata, policy=first, reference=reference, metric=metric,
                                   difference=point[first][index] - point[reference][index], low=low, high=high))
    return output


def graph_diagnostics(model_entries, histories, config, device):
    """Measure whether refinement changes probabilities, schedules, and delivery."""
    from .radio import sample_degrees, schedule

    output = []
    for seed, key, mode, model in model_entries:
        records = [row for row in histories if row["seed"] == seed and row["model_key"] == key
                   and row["method"] == "REINFORCE"]
        selected = next(row for row in records if row["selected"])
        g = rng(config.master_seed, 601)
        x, edge, on, _ = snapshot(1, 60, 50, .8, g, device, radius_range=config.radius_range,
                                  queue_cap=config.queue_cap, deadline=config.deadline)
        draws = random_frame(1, 60, 50, g, device)
        with torch.no_grad():
            base_probability = model.probabilities(x, edge, "dnn")
            mode_probability = model.probabilities(x, edge, mode)
            base_plan = schedule(sample_degrees(base_probability, draws[1], on), draws[0], 50)
            mode_plan = schedule(sample_degrees(mode_probability, draws[1], on), draws[0], 50)
            base_good = decode(base_plan, edge)[0]
            mode_good = decode(mode_plan, edge)[0]
            changed = (base_plan != mode_plan).any(-1)[on].float().mean().item()
            total_variation = (.5 * (base_probability - mode_probability).abs().sum(-1))[on].mean().item()
            mean_absolute = (base_probability - mode_probability).abs()[on].mean().item()
            gain = 100 * (mode_good.float().sum() - base_good.float().sum()) / on.sum().clamp_min(1)
        output.append(dict(seed=seed, model_key=key, mode=mode,
                           selected_step=selected["step"], step_zero_selected=int(selected["step"] == 0),
                           refinement_weight_norm=model.refine.weight.norm().item(),
                           residual_parameters=model.residual_parameter_count(),
                           mean_absolute_probability_change=mean_absolute,
                           total_variation_distance=total_variation,
                           schedule_changed_fraction=changed,
                           probe_delivery_gain_pp=gain.item()))
    return output
