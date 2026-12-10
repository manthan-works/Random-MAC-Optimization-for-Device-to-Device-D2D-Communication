"""Local counterfactual pretraining and whole-network policy-gradient fitting."""

from dataclasses import dataclass
import math

import torch

from .policies import ALL_MODES, set_mode_trainable
from .radio import decode, features, geometry, radio, random_frame, rng, sample_degrees, schedule, snapshot, tensor


@dataclass
class ReinforceBatch:
    loss: torch.Tensor
    reward: torch.Tensor
    degrees: torch.Tensor
    delivered: torch.Tensor
    advantage: torch.Tensor


@dataclass
class QueueReinforceBatch:
    loss: torch.Tensor
    reward: torch.Tensor
    arrivals: torch.Tensor
    delivered: torch.Tensor
    overflow: torch.Tensor
    expired: torch.Tensor


def reinforce_batch(model, mode, x, edge, on, slots, draws):
    """One exact-SIC REINFORCE loss using leave-one-out layout baselines."""
    probability = model.probabilities(x, edge, mode)
    degrees = sample_degrees(probability.detach(), draws[1], on)
    plan = schedule(degrees, draws[0], slots)
    delivered = decode(plan, edge)[0]
    reward = delivered.float().sum(1) / on.sum(1).clamp_min(1)
    indices = (degrees - 1).clamp(0, 7).unsqueeze(-1)
    selected = probability.gather(-1, indices).squeeze(-1).clamp_min(1e-12)
    log_score = (selected.log() * on.float()).sum(1)
    if len(reward) > 1:
        baseline = (reward.sum() - reward) / (len(reward) - 1)
    else:
        baseline = reward.detach()
    advantage = (reward - baseline).detach()
    loss = -(log_score * advantage).mean()
    return ReinforceBatch(loss, reward.detach(), degrees, delivered.detach(), advantage)


def delivery_validation_set(config, device, split, *, cases=None, loads=None, radius_range=None):
    panels = []
    cases = config.cases if cases is None else cases
    loads = config.loads if loads is None else loads
    radius_range = config.radius_range if radius_range is None else radius_range
    for case_id, (nodes, slots) in enumerate(cases):
        for load_id, load in enumerate(loads):
            g = rng(config.master_seed, split, case_id, load_id)
            x, edge, on, _ = snapshot(
                config.validation_layouts, nodes, slots, load, g, device,
                radius_range=radius_range, queue_cap=config.queue_cap, deadline=config.deadline,
            )
            draws = [random_frame(config.validation_layouts, nodes, slots, g, device)[:2]
                     for _ in range(config.validation_frames)]
            panels.append((x, edge, on, slots, draws))
    return panels


@torch.no_grad()
def validation_delivery(model, mode, panels):
    fractions = []
    for x, edge, on, slots, draws in panels:
        probability = model.probabilities(x, edge, mode)
        delivered = torch.zeros((), device=x.device)
        for order, uniform in draws:
            plan = schedule(sample_degrees(probability, uniform, on), order, slots)
            delivered += decode(plan, edge)[0].sum()
        fractions.append(delivered / (on.sum() * len(draws)).clamp_min(1))
    return torch.stack(fractions).mean().item()


def _record_lambda(model, mode, config, seed, method, step, device):
    with torch.no_grad():
        x, edge, on, _ = snapshot(1, 60, 50, .8, rng(config.master_seed, 780), device,
                                  radius_range=config.radius_range,
                                  queue_cap=config.queue_cap, deadline=config.deadline)
        probability = model.probabilities(x, edge, mode)[on].mean(0).cpu().tolist()
    return dict(seed=seed, method=method, mode=mode, step=step,
                **{f"p_degree_{degree}": value for degree, value in enumerate(probability, 1)})


@torch.no_grad()
def training_example(model, mode, config, seed, case_id, load_id, device, split=200, draw_id=0):
    nodes, slots = config.cases[case_id]
    load = config.loads[load_id]
    g = rng(config.master_seed, split, seed, ALL_MODES.index(mode) + 1, case_id, load_id, draw_id)
    x, edge, on, weight = snapshot(config.batch, nodes, slots, load, g, device,
                                   radius_range=config.radius_range,
                                   queue_cap=config.queue_cap, deadline=config.deadline)
    order, uniform, _ = random_frame(config.batch, nodes, slots, g, device)
    if mode == "dnn":
        bank_indices = tensor(g.integers(0, len(model.bank), (config.batch, nodes)), device)
        probability = model.bank[bank_indices]
    else:
        probability = model.probabilities(x, edge, "dnn")
    degree = sample_degrees(probability, uniform, on)
    chooser = tensor(g.random((config.batch, nodes)), device).masked_fill(~on, -1)
    focal = chooser.argmax(1)
    arms = degree[:, None, :].expand(-1, 8, -1).clone()
    row = torch.arange(config.batch, device=device)
    arm = torch.arange(8, device=device)
    arms[row[:, None], arm[None, :], focal[:, None]] = arm + 1
    tx = schedule(arms.reshape(-1, nodes), order.repeat_interleave(8, 0), slots)
    good = decode(tx, edge.repeat_interleave(8, 0))[0].reshape(config.batch, 8, nodes)
    value = good.float().sum(-1) if model.recipe.unweighted else (good * weight[:, None]).sum(-1)
    utility = value @ model.bank.T
    target = utility - utility.mean(-1, keepdim=True)
    return x, edge, focal, target


def fit_mse_stage(model, mode, config, seed, device, panels):
    """Fit local counterfactual utilities with delivery-based checkpoint selection."""
    import copy

    parameters = set_mode_trainable(model, mode)
    optimizer = torch.optim.AdamW(parameters, lr=.002, weight_decay=.0003)
    validation = [training_example(model, mode, config, seed, ci, li, device)
                  for ci in range(len(config.cases)) for li in range(len(config.loads))]

    def loss_for(example):
        x, edge, focal, target = example
        scores = model(x, edge, mode)[torch.arange(len(x), device=device), focal]
        return torch.nn.functional.mse_loss(scores - scores.mean(-1, keepdim=True), target)

    history, lambdas = [], []
    best_score, best_step = -math.inf, 0
    accumulated = 0.0
    for step in range(config.mse_steps + 1):
        if step:
            g = rng(config.master_seed, 100, seed, ALL_MODES.index(mode) + 1, step)
            case_id = int(g.integers(len(config.cases)))
            load_id = int(g.integers(len(config.loads)))
            example = training_example(model, mode, config, seed, case_id, load_id, device,
                                       split=100, draw_id=step)
            loss = loss_for(example)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()
            accumulated += loss.item()
        lambdas.append(_record_lambda(model, mode, config, seed, "MSE", step, device))
        if step % config.mse_check_every and step != config.mse_steps:
            continue
        with torch.no_grad():
            mse = torch.stack([loss_for(example) for example in validation]).mean().item()
        delivery = validation_delivery(model, mode, panels)
        if delivery > best_score:
            best_score, best_step = delivery, step
            best_state = copy.deepcopy(model.state_dict())
        history.append(dict(seed=seed, method="MSE", mode=mode, step=step,
                            train_mse=accumulated / (step - history[-1]["step"]) if step else None,
                            train_reward=None, validation_mse=mse, validation_delivery=delivery))
        accumulated = 0.0
    for row in history:
        row["selected"] = int(row["step"] == best_step)
    model.load_state_dict(best_state)
    return history, lambdas


def fit_policy_gradient(model, mode, config, seed, device, panels):
    """Fine-tune against whole-network original-packet delivery after exact SIC."""
    import copy

    parameters = set_mode_trainable(model, mode)
    optimizer = torch.optim.AdamW(parameters, lr=.001, weight_decay=.0001)
    history, lambdas = [], []
    best_score, best_step = -math.inf, 0
    reward_total, reward_steps = 0.0, 0
    for step in range(config.pg_steps + 1):
        if step:
            g = rng(config.master_seed, 300, seed, ALL_MODES.index(mode) + 1, step)
            case_id = int(g.integers(len(config.cases)))
            load_id = int(g.integers(len(config.loads)))
            nodes, slots = config.cases[case_id]
            load = config.loads[load_id]
            x, edge, on, _ = snapshot(config.batch, nodes, slots, load, g, device,
                                      radius_range=config.radius_range,
                                      queue_cap=config.queue_cap, deadline=config.deadline)
            draws = random_frame(config.batch, nodes, slots, g, device)
            batch = reinforce_batch(model, mode, x, edge, on, slots, draws)
            optimizer.zero_grad(set_to_none=True)
            batch.loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()
            reward_total += batch.reward.mean().item()
            reward_steps += 1
        lambdas.append(_record_lambda(model, mode, config, seed, "REINFORCE", step, device))
        if step % config.pg_check_every and step != config.pg_steps:
            continue
        delivery = validation_delivery(model, mode, panels)
        if delivery > best_score:
            best_score, best_step = delivery, step
            best_state = copy.deepcopy(model.state_dict())
        history.append(dict(seed=seed, method="REINFORCE", mode=mode, step=step,
                            train_mse=None, train_reward=reward_total / max(1, reward_steps),
                            validation_mse=None, validation_delivery=delivery))
        reward_total, reward_steps = 0.0, 0
    for row in history:
        row["selected"] = int(row["step"] == best_step)
    model.load_state_dict(best_state)
    return history, lambdas


def queue_reinforce_batch(model, mode, config, seed, step, device, split):
    """Episodic REINFORCE against originals delivered before overflow or expiry."""
    batch, nodes, slots = config.queue_train_episodes, 60, 50
    deadline = config.deadline
    arrival_frames = config.queue_train_arrival_frames
    g = rng(config.master_seed, split, seed, step)
    arrival_rng = rng(config.master_seed, split + 10000, seed, step)
    geo = geometry(batch, nodes, g, config.radius_range)
    priority = tensor(geo.priority, device)
    rotation = tensor(g.integers(nodes, size=batch), device)
    q = torch.zeros((batch, nodes, deadline), dtype=torch.bool, device=device)
    hist = torch.zeros((batch, deadline), dtype=torch.long, device=device)
    overflow = torch.zeros(batch, dtype=torch.long, device=device)
    expired = torch.zeros_like(overflow)
    arrivals = torch.zeros_like(overflow)
    ages = torch.arange(deadline, device=device)
    log_score = None
    for t in range(arrival_frames + deadline - 1):
        edge = radio(geo, t, device)
        load = (.35, .65, 1.05)[(t // 3) % 3]
        if t < arrival_frames:
            arr = tensor(arrival_rng.random((batch, nodes)) < load * 50 / nodes, device)
            arrivals += arr.sum(1)
        else:
            arr = torch.zeros((batch, nodes), dtype=torch.bool, device=device)
        draws = random_frame(batch, nodes, slots, g, device)
        full = q.sum(-1) >= config.queue_cap
        overflow += (arr & full).sum(1)
        q[:, :, 0] = arr & ~full
        backlog = q.sum(-1)
        on = backlog > 0
        oldest = (q.long() * ages).amax(-1)
        x = features(on, priority, backlog, oldest, edge, slots, config.queue_cap, deadline)
        probability = model.probabilities(x, edge, mode)
        degrees = sample_degrees(probability.detach(), draws[1], on)
        selected = probability.gather(-1, (degrees - 1).clamp(0, 7).unsqueeze(-1)).squeeze(-1)
        frame_score = (selected.clamp_min(1e-12).log() * on.float()).sum(1)
        log_score = frame_score if log_score is None else log_score + frame_score
        tx = schedule(degrees, draws[0], slots)
        good = decode(tx, edge)[0]
        completed = good[..., None] & (oldest[..., None] == ages)
        hist += completed.sum(1)
        q &= ~completed
        expired += q[:, :, -1].sum(1)
        q = torch.cat((torch.zeros_like(q[..., :1]), q[..., :-1]), dim=-1)
    assert not q.any().item()
    delivered = hist.sum(1)
    assert torch.equal(delivered + overflow + expired, arrivals)
    reward = delivered.float() / arrivals.clamp_min(1)
    if batch > 1:
        baseline = (reward.sum() - reward) / (batch - 1)
    else:
        baseline = reward.detach()
    advantage = (reward - baseline).detach()
    loss = -(log_score * advantage).mean()
    return QueueReinforceBatch(loss, reward.detach(), arrivals, delivered, overflow, expired)


def fit_queue_policy_gradient(model, mode, config, seed, device):
    """Deadline-aware episodic fitting with fixed validation queue episodes."""
    import copy

    parameters = set_mode_trainable(model, mode)
    optimizer = torch.optim.AdamW(parameters, lr=.0005, weight_decay=.0001)
    history, lambdas = [], []
    best_score, best_step = -math.inf, 0
    reward_total, reward_steps = 0.0, 0
    for step in range(config.queue_pg_steps + 1):
        if step:
            batch = queue_reinforce_batch(model, mode, config, seed, step, device,
                                          config.split("queue_training"))
            optimizer.zero_grad(set_to_none=True)
            batch.loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()
            reward_total += batch.reward.mean().item()
            reward_steps += 1
        lambdas.append(_record_lambda(model, mode, config, seed, "QUEUE_REINFORCE", step, device))
        if step % config.queue_pg_check_every and step != config.queue_pg_steps:
            continue
        with torch.no_grad():
            validation = queue_reinforce_batch(model, mode, config, seed, 0, device,
                                               config.split("queue_validation"))
            delivery = validation.reward.mean().item()
        if delivery > best_score:
            best_score, best_step = delivery, step
            best_state = copy.deepcopy(model.state_dict())
        history.append(dict(seed=seed, method="QUEUE_REINFORCE", mode=mode, step=step,
                            train_mse=None, train_reward=reward_total / max(1, reward_steps),
                            validation_mse=None, validation_delivery=delivery))
        reward_total, reward_steps = 0.0, 0
    for row in history:
        row["selected"] = int(row["step"] == best_step)
    model.load_state_dict(best_state)
    return history, lambdas
