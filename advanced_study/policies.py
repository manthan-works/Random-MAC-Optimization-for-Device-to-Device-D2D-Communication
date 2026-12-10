"""Receiver-aware local and graph policies with matched-capacity ablations."""

import copy
from dataclasses import dataclass
import math

import torch
from torch import nn

from .radio import BANK, BANK_NAMES, PUBLISHED, conventional, sample_degrees, schedule

TEMPERATURE = .15
WIDTH = 48
GRAPH_MODES = ("capacity", "gnn", "shuffled", "no_edges", "peer_only", "neighbour_only")
ALL_MODES = ("dnn", *GRAPH_MODES)


@dataclass(frozen=True)
class Recipe:
    name: str = "Peer active"
    interferers: bool = True
    peer_active: bool = True
    unweighted: bool = False


DEFAULT_RECIPE = Recipe()


def receiver_inputs(x, edge, recipe=DEFAULT_RECIPE):
    active = x[..., 0]
    sender = torch.arange(active.shape[1], device=x.device)
    peer = sender ^ 1
    if recipe.interferers:
        audible = edge[:, peer] > 0
        count = torch.bmm(audible.float(), active.unsqueeze(-1)).squeeze(-1)
        count -= active * audible[:, sender, sender]
        contention = torch.log1p(count) / math.log1p(60)
    else:
        contention = torch.zeros_like(active)
    busy = active[:, peer] if recipe.peer_active else torch.zeros_like(active)
    return torch.stack((contention, busy), dim=-1)


def append_inputs(layer):
    extended = nn.Linear(layer.in_features + 2, layer.out_features)
    with torch.no_grad():
        extended.weight.zero_()
        extended.weight[:, :layer.in_features].copy_(layer.weight)
        extended.bias.copy_(layer.bias)
    return extended


class AccessPolicy(nn.Module):
    """One architecture; modes alter only information flow, not tensor sizes."""

    def __init__(self, recipe=DEFAULT_RECIPE):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(7, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH),
            nn.ReLU(), nn.Linear(WIDTH, len(BANK)),
        )
        self.recipe = recipe
        self.embed = nn.Linear(7 + len(BANK), WIDTH)
        self.messages = nn.ModuleList([nn.Linear(2 * WIDTH, WIDTH) for _ in range(2)])
        self.refine = nn.Linear(2 * WIDTH, len(BANK))
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)
        self.local[0] = append_inputs(self.local[0])
        self.embed = append_inputs(self.embed)
        self.register_buffer("bank", torch.tensor(BANK.copy()))

    def forward(self, x, edge, mode="dnn"):
        if mode not in ALL_MODES:
            raise ValueError(f"Unknown policy mode {mode!r}; choose from {ALL_MODES}.")
        extra = receiver_inputs(x, edge, self.recipe)
        base = self.local(torch.cat((x, extra), dim=-1))
        if mode == "dnn":
            return base
        h = torch.relu(self.embed(torch.cat((x, base, extra), dim=-1)))
        if mode == "shuffled":
            # Deterministic node-label permutation preserves the degree sequence
            # while supplying incorrect adjacency to message passing.
            permutation = torch.roll(torch.arange(edge.shape[1], device=edge.device), 1)
            message_edge = edge[:, permutation][:, :, permutation]
        else:
            message_edge = edge
        if mode in ("gnn", "shuffled", "neighbour_only"):
            weights = message_edge / message_edge.sum(-1, keepdim=True).clamp_min(1e-8)
        else:
            weights = torch.zeros_like(message_edge)
        for layer in self.messages:
            if mode in ("capacity", "peer_only"):
                neighbour = h
            else:
                neighbour = torch.bmm(weights, h)
            h = torch.relu(layer(torch.cat((h, neighbour), dim=-1))) + h
        peer = torch.arange(h.shape[1], device=h.device) ^ 1
        target = h if mode in ("capacity", "neighbour_only") else h[:, peer]
        return base + self.refine(torch.cat((h, target), dim=-1))

    def probabilities(self, x, edge, mode="dnn"):
        return torch.softmax(self(x, edge, mode) / TEMPERATURE, dim=-1) @ self.bank

    def residual_parameter_count(self):
        modules = [self.embed, *self.messages, self.refine]
        return sum(parameter.numel() for module in modules for parameter in module.parameters())


def make_model(seed, recipe=DEFAULT_RECIPE):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return AccessPolicy(recipe)


def clone_model(model):
    return copy.deepcopy(model)


def mode_parameters(model, mode):
    if mode == "dnn":
        return list(model.local.parameters())
    if mode in GRAPH_MODES:
        return [parameter for name, parameter in model.named_parameters() if not name.startswith("local.")]
    raise ValueError(mode)


def set_mode_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameters = mode_parameters(model, mode)
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


@dataclass(frozen=True)
class HeuristicRule:
    kind: str
    threshold: float
    low_rule: str = "Fixed 3"
    high_rule: str = "Mix 2/4"


LEARNED_POLICY_MODES = {
    "DNN": ("base", "dnn"),
    "Original DNN + GNN": ("original_gnn", "gnn"),
    "Delivery DNN": ("delivery_dnn", "dnn"),
    "Capacity-matched DNN": ("capacity", "capacity"),
    "Delivery DNN + GNN": ("gnn", "gnn"),
    "Shuffled-edge GNN": ("shuffled", "shuffled"),
    "No-edge GNN": ("no_edges", "no_edges"),
    "Peer-only GNN": ("peer_only", "peer_only"),
    "Neighbour-only GNN": ("neighbour_only", "neighbour_only"),
    "Queue DNN": ("queue_dnn", "dnn"),
    "Queue capacity DNN": ("queue_capacity", "capacity"),
    "Queue DNN + GNN": ("queue_gnn", "gnn"),
}
HEURISTIC_NAMES = ("Contention heuristic", "Peer-activity heuristic")
SNAPSHOT_LEARNED_NAMES = tuple(LEARNED_POLICY_MODES)[:9]
BASE_POLICY_NAMES = (
    "Slotted ALOHA", *BANK_NAMES, "Published IRSA", "Slotted CSMA/CA", "TDMA", "FDMA",
    "Best fixed (validation)", "Load-adaptive fixed", *HEURISTIC_NAMES,
)
SNAPSHOT_POLICY_NAMES = (*BASE_POLICY_NAMES, *SNAPSHOT_LEARNED_NAMES)


def policy_plan(name, models, fixed, x, edge, on, slots, draws, rotation):
    """Schedule any fixed, learned, heuristic, or conventional access policy."""
    if name in ("Slotted ALOHA", "Slotted CSMA/CA", "TDMA", "FDMA"):
        return conventional(name, on, edge, draws, slots, rotation)
    bank = torch.as_tensor(BANK, device=x.device)
    if name == "Best fixed (validation)":
        name = fixed["global"]
    if name == "Load-adaptive fixed":
        indices = fixed["table"][on.shape[1], slots]
        loads = x.new_tensor((.30, .60, .80, 1.00))
        closest = (on.sum(1)[:, None] / slots - loads).abs().argmin(1)
        probability = bank[indices[closest]][:, None, :]
        return schedule(sample_degrees(probability, draws[1], on), draws[0], slots)
    if name in HEURISTIC_NAMES:
        rule = fixed["heuristics"][name]
        if rule.kind == "contention":
            metric = receiver_inputs(x, edge, DEFAULT_RECIPE)[..., 0]
        elif rule.kind == "peer_activity":
            peer = torch.arange(on.shape[1], device=on.device) ^ 1
            metric = on[:, peer].float()
        else:
            raise ValueError(f"Unknown heuristic kind: {rule.kind}")
        high = metric >= rule.threshold
        choices = torch.full(on.shape, BANK_NAMES.index(rule.low_rule), device=on.device)
        choices[high] = BANK_NAMES.index(rule.high_rule)
        probability = bank[choices]
        return schedule(sample_degrees(probability, draws[1], on), draws[0], slots)
    if name in LEARNED_POLICY_MODES:
        model_key, mode = LEARNED_POLICY_MODES[name]
        probability = models[model_key].probabilities(x, edge, mode)
    elif name == "Published IRSA":
        probability = torch.as_tensor(PUBLISHED, device=x.device)
    elif name in BANK_NAMES:
        probability = bank[BANK_NAMES.index(name)]
    else:
        raise ValueError(f"Unknown policy: {name}")
    return schedule(sample_degrees(probability, draws[1], on), draws[0], slots)
