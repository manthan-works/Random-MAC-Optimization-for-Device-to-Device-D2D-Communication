"""Radio geometry, replica scheduling, and peer-local SIC decoding."""

from dataclasses import dataclass

import numpy as np
import torch

BANK_NAMES = ("Fixed 3", "Mix 2/4", "Mix 2/5", "Mix 1/6", "Mix 2/7", "Mix 1/8")
BANK = np.zeros((len(BANK_NAMES), 8), np.float32)
for _k, _entries in enumerate([
    [(3, 1)], [(2, .5), (4, .5)], [(2, 2/3), (5, 1/3)],
    [(1, .6), (6, .4)], [(2, .8), (7, .2)], [(1, 5/7), (8, 2/7)],
]):
    for _degree, _probability in _entries:
        BANK[_k, _degree - 1] = _probability
PUBLISHED = np.array([0, .5, .28, 0, 0, 0, 0, .22], np.float32)
np.testing.assert_allclose(BANK @ np.arange(1, 9), 3, atol=1e-6)
np.testing.assert_allclose(BANK.sum(1), 1)


def rng(master_seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([master_seed, *map(int, keys)]))


def tensor(x, device):
    return torch.as_tensor(x, device=device)


@dataclass
class Geometry:
    anchor: np.ndarray
    offset: np.ndarray
    velocity: np.ndarray
    radius: np.ndarray
    priority: np.ndarray


def geometry(batch, nodes, g, radius_range=(.18, .63), velocity_scale=1.0):
    if nodes < 2 or nodes % 2:
        raise ValueError("The paired-peer model needs an even population of at least two.")
    if not 0 <= radius_range[0] <= radius_range[1]:
        raise ValueError("Invalid hearing-radius range.")
    if velocity_scale < 0:
        raise ValueError("velocity_scale must be non-negative.")
    shape = (batch, nodes // 2, 2)
    anchor = g.random(shape)
    offset = g.uniform(-.06, .06, shape)
    velocity = g.uniform(-.035, .035, shape) * velocity_scale
    radius = g.uniform(*radius_range, (batch, 1, 1))
    priority = g.integers(1, 4, (batch, nodes))
    return Geometry(anchor, offset, velocity, radius, priority)


def positions_at(geo, t):
    anchor = (geo.anchor + t * geo.velocity) % 1
    return np.stack((anchor, (anchor + geo.offset) % 1), axis=2).reshape(len(anchor), -1, 2)


def radio(geo, t, device):
    xy = positions_at(geo, t)
    delta = np.abs(xy[:, :, None] - xy[:, None, :])
    distance = np.sqrt((np.minimum(delta, 1 - delta) ** 2).sum(-1))
    margin = np.maximum(0, 1 - distance / geo.radius).astype(np.float32)
    ids = np.arange(xy.shape[1])
    margin[:, ids, ids] = 0
    return tensor(margin, device)


def active_set(batch, nodes, count, g, device):
    if not 0 <= count <= nodes:
        raise ValueError(f"Active count {count} must be between zero and {nodes}.")
    mask = np.zeros((batch, nodes), bool)
    np.put_along_axis(mask, g.random((batch, nodes)).argsort(1)[:, :count], True, axis=1)
    return tensor(mask, device)


def features(active, priority, queue, age, edge, slots, queue_cap=5, deadline=6):
    ids = torch.arange(active.shape[1], device=active.device)
    peer_margin = edge[:, ids ^ 1, ids]
    load = active.float().sum(1, keepdim=True).expand_as(active) / slots
    return torch.stack((active.float(), (priority.float() - 1) / 2,
                        queue.float() / queue_cap, age.float() / deadline,
                        peer_margin, load, torch.full_like(load, slots / 50)), dim=-1)


def random_frame(batch, nodes, slots, g, device):
    if slots < 8:
        raise ValueError("At least eight slots are required for replica degrees one through eight.")
    keys = g.random((batch, nodes, slots))
    slot_order = np.argsort(keys, axis=-1)[..., :8].copy()
    uniform = g.random((batch, nodes)).astype(np.float64)
    mini = g.integers(0, 4, (batch, nodes))
    return tensor(slot_order, device), tensor(uniform, device), tensor(mini, device)


def sample_degrees(prob, uniform, active):
    cdf = prob.double().cumsum(-1)
    cdf = cdf / cdf[..., -1:]
    return ((uniform[..., None] >= cdf).sum(-1) + 1) * active.long()


def schedule(degrees, order, slots):
    plan = torch.zeros((*degrees.shape, slots), dtype=torch.bool, device=degrees.device)
    use = torch.arange(8, device=degrees.device) < degrees[..., None]
    return plan.scatter_(2, order, use)


def snapshot(batch, nodes, slots, load, g, device, *, radius_range=(.18, .63),
             velocity_scale=1.0, queue_cap=5, deadline=6):
    geo = geometry(batch, nodes, g, radius_range, velocity_scale)
    edge = radio(geo, 0, device)
    on = active_set(batch, nodes, round(load * slots), g, device)
    priority = tensor(geo.priority, device)
    age = tensor(g.integers(0, deadline, (batch, nodes)), device) * on
    max_queue = torch.minimum(age + 1, torch.full_like(age, queue_cap))
    queue = (tensor(g.random((batch, nodes)), device) * max_queue).long().add(1) * on
    x = features(on, priority, queue, age, edge, slots, queue_cap, deadline)
    weight = 1 + .25 * (priority - 1) + .10 * age
    return x, edge, on, weight


def decode(tx, edge, framewide_deaf=False, *, capture_states=None):
    """Vectorized peer-local SIC; this is the final, exact evaluation receiver."""
    t = tx.float()
    pending = (edge > 0) & tx.any(2)[:, None, :]
    listen = ~tx.any(2, keepdim=True) if framewide_deaf else ~tx
    heard = torch.bmm(pending.float(), t)
    ids = torch.arange(tx.shape[1], device=tx.device)
    listen_peer = listen[:, ids ^ 1].expand_as(tx)
    reachable = edge[:, ids ^ 1, ids] > 0
    observable = tx & listen_peer & reachable[:, :, None]
    collisions = observable & (heard[:, ids ^ 1] > 1)
    deaf_replicas = tx & ~listen_peer
    collided = collisions.sum((1, 2))
    deaf = deaf_replicas.sum((1, 2))
    if capture_states is not None:
        states = torch.zeros_like(tx[0], dtype=torch.uint8)
        states[tx[0]] = 4
        states[observable[0]] = 1
        states[collisions[0]] = 2
        states[deaf_replicas[0]] = 3
        capture_states.append(states.cpu().numpy())
    initial = pending
    for _ in range(tx.shape[1]):
        single = (heard == 1) & listen
        new = pending & (torch.bmm(single.float(), t.transpose(1, 2)) > 0)
        if not new.any().item():
            break
        pending = pending & ~new
        heard = heard - torch.bmm(new.float(), t)
    delivered = (initial & ~pending)[:, ids ^ 1, ids]
    return delivered, collided, observable.sum((1, 2)), deaf


def reference_decode(tx, edge, framewide_deaf=False):
    """Independent set-based SIC used only to verify the vectorized receiver."""
    single_input = tx.ndim == 2
    tx_batch = tx.detach().cpu().numpy()[None] if single_input else tx.detach().cpu().numpy()
    edge_batch = edge.detach().cpu().numpy()[None] if single_input else edge.detach().cpu().numpy()
    if tx_batch.shape[0] != edge_batch.shape[0]:
        raise ValueError("Transmission and edge batches must have matching dimensions.")
    output = np.zeros(tx_batch.shape[:2], dtype=bool)
    for b, (plan, links) in enumerate(zip(tx_batch, edge_batch)):
        nodes, slots = plan.shape
        decoded_by_receiver = []
        for receiver in range(nodes):
            if framewide_deaf:
                deaf_slots = set(range(slots)) if plan[receiver].any() else set()
            else:
                deaf_slots = set(np.flatnonzero(plan[receiver]))
            residual = [
                {sender for sender in range(nodes)
                 if links[receiver, sender] > 0 and plan[sender, slot] and slot not in deaf_slots}
                for slot in range(slots)
            ]
            decoded = set()
            while True:
                singletons = {next(iter(cell)) for cell in residual if len(cell) == 1}
                new = singletons - decoded
                if not new:
                    break
                decoded.update(new)
                for cell in residual:
                    cell.difference_update(new)
            decoded_by_receiver.append(decoded)
        for sender in range(nodes):
            output[b, sender] = sender in decoded_by_receiver[sender ^ 1]
    return output[0] if single_input else output


def conventional(name, active, edge, draws, slots, rotation):
    order, _, mini = draws
    batch, nodes = active.shape
    if name in ("Slotted ALOHA", "Slotted CSMA/CA"):
        base = schedule(active.long(), order, slots)
        if name == "Slotted ALOHA":
            return base
        granted = torch.zeros_like(base)
        for tick in range(4):
            busy = torch.bmm((edge > 0).float(), granted.float()) > 0
            granted |= base & (mini == tick)[..., None] & ~busy
        return granted
    if name not in ("TDMA", "FDMA"):
        raise ValueError(f"Unknown conventional protocol: {name}")
    phase = rotation.reshape(-1, 1) if isinstance(rotation, torch.Tensor) else rotation
    resource = (torch.arange(nodes, device=active.device)[None] - phase) % nodes
    resource = resource.expand(batch, -1)
    tx = torch.zeros((batch, nodes, slots), dtype=torch.bool, device=active.device)
    return tx.scatter_(2, resource.clamp_max(slots - 1)[..., None],
                       (active & (resource < slots))[..., None])


def verify_decoder(random_cases=40):
    """Check known outcomes and randomized agreement with the independent receiver."""
    edge = torch.ones(1, 4, 4) - torch.eye(4)[None]
    tx = torch.zeros(1, 4, 3, dtype=torch.bool)
    tx[0, 0, 0] = True
    tx[0, 2, [0, 1]] = True
    good, hits, heard, _ = decode(tx, edge)
    assert good.tolist() == [[True, False, True, False]] and hits.item() == 2 and heard.item() == 3
    np.testing.assert_array_equal(good[0].numpy(), reference_decode(tx[0], edge[0]))
    assert not decode(torch.zeros(1, 4, 8, dtype=torch.bool), edge)[0].any()
    disconnected = torch.zeros_like(edge)
    assert not decode(tx, disconnected)[0].any()
    g = rng(918273, 77)
    for case in range(random_cases):
        nodes, slots, batch = 6, 8, 2
        links = (g.random((batch, nodes, nodes)) > .35).astype(np.float32)
        links = np.maximum(links, links.transpose(0, 2, 1))
        ids = np.arange(nodes)
        links[:, ids, ids] = 0
        links[:, ids ^ 1, ids] = 1
        plan = torch.tensor(g.random((batch, nodes, slots)) < .25)
        links_t = torch.tensor(links, dtype=torch.float32)
        for framewide in (False, True):
            actual = decode(plan, links_t, framewide)[0].cpu().numpy()
            expected = reference_decode(plan, links_t, framewide)
            np.testing.assert_array_equal(actual, expected, err_msg=f"Random decoder case {case}")
    return random_cases
