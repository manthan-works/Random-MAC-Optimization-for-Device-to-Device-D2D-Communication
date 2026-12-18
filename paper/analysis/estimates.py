"""Rebuild manuscript estimates from layout and episode counts. Only NumPy is needed."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

B = 2000
G, C, Q, K = "Delivery DNN + GNN", "Capacity-matched DNN", "Queue DNN + GNN", "Queue capacity DNN"
SWAP = "Full GNN with message edges permuted at test"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def draws(n, *keys):
    return np.random.default_rng(np.random.SeedSequence([2312226, *keys])).integers(n, size=(B, n))


def estimate(panel, metric, policy, ref, value, bootstrap):
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return dict(
        panel=panel,
        metric=metric,
        policy=policy,
        reference=ref,
        difference=value,
        low=low,
        high=high,
    )


def snapshots(path, label, swap=None):
    cells = {}
    for r in read(path):
        if r["scenario"] != "snapshot":
            continue
        key = tuple(int(r[k]) for k in ("seed", "nodes", "frame_slots")) + (
            float(r["load"]),
            int(r["layout"]),
        )
        assert r["policy"] not in cells.setdefault(key, {})
        cells[key][r["policy"]] = int(r["delivered"]) / int(r["offered"])
    if swap:
        for r in read(swap):
            key = tuple(int(r[k]) for k in ("seed", "nodes", "frame_slots")) + (
                float(r["load"]),
                int(r["layout"]),
            )
            assert cells[key][G] == int(r["delivered"]) / int(r["offered"])
            cells[key][SWAP] = int(r["permuted"]) / int(r["offered"])
    policies = sorted(next(iter(cells.values())))
    n = len({k[-1] for k in cells})
    assert len(cells) == 6 * 12 * n
    rates = (
        np.array([[r[p] for p in policies] for _, r in sorted(cells.items())]).reshape(6, 12, n, -1)
        * 100
    )
    index = policies.index(G)
    seeds = draws(6, 1780, 4) if label == "original" else draws(6, 33104)
    # Multiplicities give exactly the crossed seed x environment resampling weights.
    weights = np.eye(6)[seeds].mean(1)
    boot = np.zeros((B, len(policies)))
    for j in range(12):
        picks = draws(n, 700, 4, j) if label == "original" else draws(n, 33105, j)
        mult = np.zeros((B, n))
        np.add.at(mult, (np.arange(B)[:, None], picks), 1 / n)
        boot += np.einsum("bs,bl,slp->bp", weights, mult, rates[:, j], optimize=True) / 12
    point = rates.mean((0, 1, 2))
    effects = [
        estimate(label, "delivery_pp", G, p, point[index] - point[i], boot[:, index] - boot[:, i])
        for i, p in enumerate(policies)
        if i != index
    ]
    means = [dict(panel=label, policy=p, delivery_pct=point[i]) for i, p in enumerate(policies)]
    return means, effects


def queues(path, label, selection, original_index=None):
    rows = [r for r in read(path) if r["scenario"] == "queues"]
    panel = {}
    for r in rows:
        key = (int(r["seed"]), int(r["episode"]))
        p = r["policy"]
        n, g, o, e, c = [
            int(r[k]) for k in ("arrivals", "delivered", "overflow", "expired", "copies")
        ]
        hist = [int(r[f"delay_{j*50}_slots"]) for j in range(1, 7)]
        assert sum(hist) == g and g + o + e == n
        assert key not in panel.setdefault(p, {})
        panel[p][key] = [
            n,
            g,
            o,
            e,
            c,
            sum(t * 50 * v for t, v in enumerate(hist, 1)),
            *np.cumsum(hist),
        ]
    nseeds = len({k[0] for k in next(iter(panel.values()))})
    episodes = len(rows) // len(panel) // nseeds
    if original_index is not None:
        s = draws(nseeds, 1780, 100 + original_index)
        ep = draws(episodes, 1781, 100 + original_index)
    else:
        s, ep = draws(nseeds, 33106), draws(episodes, 33107)
    sw = np.eye(nseeds)[s].mean(1)
    ew = np.zeros((B, episodes))
    np.add.at(ew, (np.arange(B)[:, None], ep), 1 / episodes)

    def metric(z):
        n, g, o, e, c, time = z[:6]
        return np.array(
            [
                100 * (o + e) / n,
                time / g,
                c / g,
                100 * o / n,
                100 * e / n,
                *[100 * t / n for t in z[6:]],
            ]
        )

    fields = [
        "loss_pp",
        "mean_delay_slots",
        "copies_per_delivery",
        "overflow_pp",
        "expiry_pp",
        *[f"by_{i*50}_pp" for i in range(1, 7)],
    ]
    means, effects, stats = [], [], {}
    offer = None
    for p, values in panel.items():
        x = np.array([values[k] for k in sorted(values)]).reshape(nseeds, episodes, -1)
        if offer is None:
            offer = x[:, :, 0]
        assert np.array_equal(x[:, :, 0], offer)
        point = metric(x.sum(axis=(0, 1)))
        boot = metric(np.einsum("bs,be,sek->bk", sw, ew, x, optimize=True).T)
        stats[p] = (point, boot)
        means.append(
            dict(
                panel=label,
                policy=p,
                arrivals_per_fit=int(offer[0].sum()),
                **dict(zip(fields, point)),
            )
        )
    if Q in stats:
        for other in [K, "Queue DNN", G, "Load-adaptive fixed", selection]:
            if other not in stats:
                continue
            d = stats[Q][0] - stats[other][0]
            db = stats[Q][1] - stats[other][1]
            effects.extend(estimate(label, m, Q, other, d[i], db[i]) for i, m in enumerate(fields))
    return means, effects


def main(orig, repeat, out):
    out.mkdir(parents=True, exist_ok=True)
    design = json.loads((repeat / "design.json").read_text())
    winner = design["queue_rule"]
    a, b = snapshots(orig / "snapshot_layout_counts.csv", "original")
    c, d = snapshots(repeat / "snapshots.csv", "follow-up", repeat / "permutation.csv")
    save(out / "snapshot_rates.csv", a + c)
    save(out / "snapshot_effects.csv", b + d)
    checks = {
        r["reference"]: r
        for r in read(orig / "paired_overall.csv")
        if r["scenario"] == "snapshot" and r["policy"] == G
    }
    for r in b:
        if r["reference"] in checks:
            old = checks[r["reference"]]
            np.testing.assert_allclose(
                [r[k] for k in ("difference", "low", "high")],
                [float(old[k]) for k in ("delivery_gain_pp", "low_pp", "high_pp")],
                atol=1e-10,
                rtol=0,
            )
    q = orig / "queue_episode_counts.csv"
    ix = sorted({r["scenario"] for r in read(q)}).index("queues")
    a, b = queues(q, "original", winner, ix)
    c, d = queues(repeat / "queues.csv", "follow-up", winner)
    v, _ = queues(repeat / "queue_validation.csv", "validation", winner)
    assert min(v, key=lambda r: r["loss_pp"])["policy"] == winner
    save(out / "queue_rates.csv", a + v + c)
    save(out / "queue_effects.csv", b + d)
    for r in read(orig / "paired_queue_effects.csv"):
        if r["scenario"] == "queues" and r["policy"] == Q:
            match = next(
                e for e in b if e["metric"] == r["metric"] and e["reference"] == r["reference"]
            )
            for k in ("difference", "low", "high"):
                np.testing.assert_allclose(match[k], float(r[k]), atol=1e-10, rtol=0)
    print("Original paired comparisons match the archived values.")
    probe = read(repeat / "permutation.csv")
    print(
        {
            k: sum(int(r[k]) for r in probe)
            for k in ("offered", "delivered", "permuted", "changed_outcomes", "changed_degrees")
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "repeat", "output"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    main(args.original, args.repeat, args.output)
