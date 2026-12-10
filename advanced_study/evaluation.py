"""Matched snapshot evaluation, baseline fitting, and moving-queue simulation."""

from collections import defaultdict

import torch

from .policies import HEURISTIC_NAMES, HeuristicRule, policy_plan
from .radio import BANK_NAMES, features, geometry, radio, random_frame, rng, snapshot, tensor

COUNT_NAMES = ("offered", "delivered", "slots_observed", "copies", "collided", "listenable", "deaf")


@torch.no_grad()
def snapshot_sweep(models, fixed, config, seed, device, split, names, layouts, frames,
                   *, cases=None, loads=None, radius_range=None, scenario="snapshot"):
    records = []
    cases = config.cases if cases is None else cases
    loads = config.loads if loads is None else loads
    radius_range = config.radius_range if radius_range is None else radius_range
    for case_id, (nodes, slots) in enumerate(cases):
        for load_id, load in enumerate(loads):
            for start in range(0, layouts, 20):
                batch = min(20, layouts - start)
                g = rng(config.master_seed, split, case_id, load_id, start)
                x, edge, on, _ = snapshot(batch, nodes, slots, load, g, device,
                                          radius_range=radius_range, queue_cap=config.queue_cap,
                                          deadline=config.deadline)
                offset = tensor(g.integers(nodes, size=batch), device)
                counts = torch.zeros((len(names), batch, len(COUNT_NAMES)), device=device, dtype=torch.long)
                offered = on.sum(1)
                for frame in range(frames):
                    draws = random_frame(batch, nodes, slots, g, device)
                    for index, name in enumerate(names):
                        tx = policy_plan(name, models, fixed, x, edge, on, slots, draws, offset + frame * slots)
                        good, hits, observed, deaf = decode_policy(tx, edge, name)
                        copies = tx.sum((1, 2))
                        counts[index] += torch.stack((offered, good.sum(1), torch.full_like(offered, slots),
                                                      copies, hits, observed, deaf), dim=1)
                for name, results in zip(names, counts.cpu().tolist()):
                    for layout_index, values in enumerate(results):
                        row = dict(scenario=scenario, seed=seed, nodes=nodes, frame_slots=slots,
                                   load=load, layout=start + layout_index, policy=name,
                                   radius_min=radius_range[0], radius_max=radius_range[1])
                        records.append(dict(row, **dict(zip(COUNT_NAMES, values))))
    return records


def decode_policy(tx, edge, name):
    from .radio import decode
    return decode(tx, edge, name == "FDMA")


def condition_delivery_scores(rows):
    condition_scores = defaultdict(list)
    for row in rows:
        condition_scores[row["nodes"], row["frame_slots"], row["load"], row["policy"]].append(
            row["delivered"] / row["offered"] if row["offered"] else 0.0)
    per_policy = defaultdict(list)
    for (_, _, _, policy), values in condition_scores.items():
        per_policy[policy].append(sum(values) / len(values))
    return {policy: sum(values) / len(values) for policy, values in per_policy.items()}


def fit_fixed_rules(config, device):
    rows = snapshot_sweep({}, {}, config, 0, device, config.split("rules"), BANK_NAMES,
                          config.validation_layouts, config.validation_frames)
    global_scores = condition_delivery_scores(rows)
    global_rule = max(BANK_NAMES, key=lambda name: global_scores[name])
    table, audit = {}, []
    for nodes, slots in config.cases:
        indices = []
        for load in config.loads:
            group = [row for row in rows if (row["nodes"], row["frame_slots"], row["load"]) == (nodes, slots, load)]
            scores = condition_delivery_scores(group)
            best = BANK_NAMES.index(max(BANK_NAMES, key=lambda name: scores[name]))
            indices.append(best)
            for name in BANK_NAMES:
                audit.append(dict(nodes=nodes, frame_slots=slots, load=load, policy=name,
                                  delivery=scores[name], selected=int(name == BANK_NAMES[best])))
        table[nodes, slots] = torch.tensor(indices, device=device)
    return {"global": global_rule, "table": table, "heuristics": {}}, audit


def fit_heuristics(models, fixed, config, device):
    candidates = []
    for kind in ("contention", "peer_activity"):
        thresholds = (.15, .25, .35, .45, .55, .65, .75, .85) if kind == "contention" else (.5,)
        for threshold in thresholds:
            for low, high in (("Fixed 3", "Mix 2/4"), ("Mix 2/4", "Fixed 3")):
                candidates.append(HeuristicRule(kind, threshold, low, high))
    audit = []
    for kind, public_name in zip(("contention", "peer_activity"), HEURISTIC_NAMES):
        best_score, best_rule = -1.0, None
        for rule in (candidate for candidate in candidates if candidate.kind == kind):
            fixed["heuristics"][public_name] = rule
            rows = snapshot_sweep(models, fixed, config, 0, device, config.split("heuristics"),
                                  (public_name,), config.validation_layouts, config.validation_frames)
            score = condition_delivery_scores(rows)[public_name]
            audit.append(dict(kind=kind, threshold=rule.threshold, low_rule=rule.low_rule,
                              high_rule=rule.high_rule, delivery=score))
            if score > best_score:
                best_score, best_rule = score, rule
        fixed["heuristics"][public_name] = best_rule
    for row in audit:
        public_name = HEURISTIC_NAMES[0] if row["kind"] == "contention" else HEURISTIC_NAMES[1]
        rule = fixed["heuristics"][public_name]
        row["selected"] = int((row["threshold"], row["low_rule"], row["high_rule"]) ==
                              (rule.threshold, rule.low_rule, rule.high_rule))
    return fixed, audit


@torch.no_grad()
def queue_sweep(models, fixed, config, seed, device, split, names, *, slots=50,
                deadline_frames=None, arrival_frames=None, episodes=None,
                load_cycle=(.35, .65, 1.05), velocity_scale=1.0,
                radius_range=None, arrival_split=None, scenario="queues"):
    """Finite-arrival, oldest-first queue simulation with complete packet accounting."""
    deadline_frames = config.deadline if deadline_frames is None else deadline_frames
    arrival_frames = config.arrival_frames if arrival_frames is None else arrival_frames
    episodes = config.episodes if episodes is None else episodes
    radius_range = config.radius_range if radius_range is None else radius_range
    arrival_split = split + 10000 if arrival_split is None else arrival_split
    if min(deadline_frames, arrival_frames, episodes) < 1:
        raise ValueError("Deadline, arrival frames, and episodes must be positive.")
    nodes, policies = 60, tuple(names)
    records = []
    for start in range(0, episodes, 16):
        batch = min(16, episodes - start)
        g = rng(config.master_seed, split, start)
        arrival_rng = rng(config.master_seed, arrival_split, start)
        geo = geometry(batch, nodes, g, radius_range, velocity_scale)
        priority = tensor(geo.priority, device)
        in_group = priority[..., None] == torch.arange(1, 4, device=device)
        rotation = tensor(g.integers(nodes, size=batch), device)
        q = torch.zeros((len(policies), batch, nodes, deadline_frames), dtype=torch.bool, device=device)
        hist = torch.zeros((len(policies), batch, deadline_frames), dtype=torch.long, device=device)
        overflow = torch.zeros((len(policies), batch), dtype=torch.long, device=device)
        expired, copies = torch.zeros_like(overflow), torch.zeros_like(overflow)
        delivered_group = torch.zeros((len(policies), batch, 3), dtype=torch.long, device=device)
        overflow_group, expired_group = torch.zeros_like(delivered_group), torch.zeros_like(delivered_group)
        queue_sum = torch.zeros_like(delivered_group)
        offered = torch.zeros(batch, dtype=torch.long, device=device)
        offered_group = torch.zeros((batch, 3), dtype=torch.long, device=device)
        node_frames = arrival_frames * in_group.sum(1)
        ages = torch.arange(deadline_frames, device=device)
        for t in range(arrival_frames + deadline_frames - 1):
            edge = radio(geo, t, device)
            load = load_cycle[(t // 3) % len(load_cycle)]
            if t < arrival_frames:
                arr = tensor(arrival_rng.random((batch, nodes)) < load * 50 / nodes, device)
                offered += arr.sum(1)
                offered_group += (arr[..., None] * in_group).sum(1)
            else:
                arr = torch.zeros((batch, nodes), dtype=torch.bool, device=device)
            draws = random_frame(batch, nodes, slots, g, device)
            for index, name in enumerate(policies):
                full = q[index].sum(-1) >= config.queue_cap
                dropped = arr & full
                overflow[index] += dropped.sum(1)
                overflow_group[index] += (dropped[..., None] * in_group).sum(1)
                q[index, :, :, 0] = arr & ~full
                backlog = q[index].sum(-1)
                on = backlog > 0
                oldest = (q[index].long() * ages).amax(-1)
                x = features(on, priority, backlog, oldest, edge, slots,
                             config.queue_cap, deadline_frames)
                tx = policy_plan(name, models, fixed, x, edge, on, slots, draws, rotation + t * slots)
                copies[index] += tx.sum((1, 2))
                good = decode_policy(tx, edge, name)[0]
                if t < arrival_frames:
                    queue_sum[index] += (backlog[..., None] * in_group).sum(1)
                completed = good[..., None] & (oldest[..., None] == ages)
                hist[index] += completed.sum(1)
                delivered_group[index] += (completed.sum(-1)[..., None] * in_group).sum(1)
                q[index] &= ~completed
                expiring = q[index, :, :, -1]
                expired[index] += expiring.sum(1)
                expired_group[index] += (expiring[..., None] * in_group).sum(1)
            q = torch.cat((torch.zeros_like(q[..., :1]), q[..., :-1]), dim=-1)
        assert not q.any().item()
        assert torch.all(hist.sum(-1) + overflow + expired == offered[None]).item()
        assert torch.all(delivered_group + overflow_group + expired_group == offered_group[None]).item()
        for index, name in enumerate(policies):
            for episode_index, bins in enumerate(hist[index].cpu().tolist()):
                row = dict(scenario=scenario, seed=seed, episode=start + episode_index, policy=name,
                           frame_slots=slots, deadline_frames=deadline_frames,
                           deadline_slots=deadline_frames * slots, velocity_scale=velocity_scale,
                           arrival_frames=arrival_frames, load_cycle="/".join(map(str, load_cycle)),
                           arrivals=int(offered[episode_index]), delivered=sum(bins),
                           copies=int(copies[index, episode_index]),
                           overflow=int(overflow[index, episode_index]),
                           expired=int(expired[index, episode_index]))
                for age, count in enumerate(bins, 1):
                    row[f"delay_{age * slots}_slots"] = count
                for importance in range(1, 4):
                    group = importance - 1
                    queued = int(queue_sum[index, episode_index, group])
                    observations = int(node_frames[episode_index, group])
                    row.update({
                        f"importance_{importance}_arrivals": int(offered_group[episode_index, group]),
                        f"importance_{importance}_delivered": int(delivered_group[index, episode_index, group]),
                        f"importance_{importance}_overflow": int(overflow_group[index, episode_index, group]),
                        f"importance_{importance}_expired": int(expired_group[index, episode_index, group]),
                        f"importance_{importance}_queued_packets": queued,
                        f"importance_{importance}_node_frames": observations,
                        f"importance_{importance}_mean_queue": queued / observations if observations else 0.0,
                    })
                records.append(row)
    return records
