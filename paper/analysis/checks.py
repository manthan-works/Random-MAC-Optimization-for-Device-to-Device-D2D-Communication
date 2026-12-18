"""Verify additional numbers in the paper from the archived observations and fitted models."""

import argparse
from collections import defaultdict
import csv
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from advanced_study.radio import BANK, BANK_NAMES
from advanced_study.policies import make_model

GNN = "Delivery DNN + GNN"
LOCAL = "Capacity-matched DNN"


def records(path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle)


def table_one():
    deg = np.arange(1, 9)
    rows = BANK.astype(float)
    np.testing.assert_allclose(rows @ deg, 3, atol=1e-6)
    np.testing.assert_allclose(rows @ (deg - 3) ** 2, [0, 1, 2, 6, 4, 10], atol=1e-6)
    for slots, reference in [
        (20, [0.088, 0.926, 1.404, 9, 2.105, 10.714]),
        (50, [0.005, 0.143, 0.218, 3.6, 0.327, 4.286]),
    ]:
        # Row d, column e is the chance that an e-slot peer masks all d copies.
        mask = np.array([[comb(e, d) / comb(slots, d) for e in deg] for d in deg])
        pct = 100 * np.diag(rows @ mask @ rows.T)
        np.testing.assert_array_equal(pct.round(3), reference)
        print(slots, "slots, complete masking (%)", pct.round(3))


def training(original, seeds):
    model = make_model(seeds[0])
    assert model.residual_parameter_count() == 10662
    assert sum(p.numel() for p in model.local.parameters()) == 3126
    history = list(records(original / "training_history.csv"))
    for key, expected in [("original_gnn", [0] * 6), ("gnn", [50, 100, 25, 100, 50, 75])]:
        selected = {
            int(r["seed"]): int(r["step"])
            for r in history
            if r["selected"] == "1" and r["model_key"] == key
        }
        assert [selected[s] for s in seeds] == expected
        print(key, "selected steps", expected)
    for seed in seeds:

        def load(key):
            path = original / f"policy_seed_{seed}_{key}.pt"
            return torch.load(path, map_location="cpu", weights_only=True)["model_state"]

        base, regression = load("base"), load("original_gnn")
        assert base.keys() == regression.keys()
        assert all(torch.equal(t, regression[k]) for k, t in base.items())


def snapshots(original, seeds):
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    rates = defaultdict(list)
    for r in records(original / "snapshot_layout_counts.csv"):
        if r["scenario"] != "snapshot":
            continue
        name = r["policy"]
        totals[name] += [int(r[k]) for k in ("collided", "listenable", "copies", "offered")]
        rates[name, int(r["seed"])].append(100 * int(r["delivered"]) / int(r["offered"]))
    for name, expected in (("Fixed 3", 61.17), ("Mix 1/8", 61.21)):
        hit, heard = totals[name][:2]
        assert round(100 * hit / heard, 2) == expected
        print(name, "initial collisions", hit, "/", heard, f"({expected}%)")
    for name, expected in ((GNN, 2.9994), (LOCAL, 2.9986)):
        copies, offered = totals[name][2:]
        print(name, "copies per offer", copies / offered)
        assert round(copies / offered, 4) == expected
    gain = [np.mean(rates[GNN, s]) - np.mean(rates[LOCAL, s]) for s in seeds]
    print("Seed effects in pp", np.round(gain, 4))
    np.testing.assert_array_equal(np.round([min(gain), max(gain)], 3), [-0.140, 0.386])
    panel = [
        r
        for r in records(original / "paired_by_condition.csv")
        if (r["scenario"], r["policy"], r["reference"]) == ("snapshot", GNN, LOCAL)
    ]
    assert len(panel) == 12 and all(float(r["low_pp"]) <= 0 <= float(r["high_pp"]) for r in panel)
    for r in records(original / "paired_overall.csv"):
        if r["policy"] == GNN and r["reference"] == LOCAL:
            print(
                r["scenario"],
                *[round(float(r[k]), 3) for k in ("delivery_gain_pp", "low_pp", "high_pp")],
            )


def queues(original, repeat):
    for path, episode_count, total in [
        (original / "queue_episode_counts.csv", 24, 31361),
        (repeat / "queue_validation.csv", 64, 84076),
        (repeat / "queues.csv", 192, 252795),
    ]:
        traffic = {}
        by_policy = defaultdict(int)
        for r in records(path):
            if r["scenario"] != "queues":
                continue
            a = int(r["arrivals"])
            assert traffic.setdefault(r["episode"], a) == a
            for prefix in ["", "importance_1_", "importance_2_", "importance_3_"]:
                assert int(r[prefix + "arrivals"]) == sum(
                    int(r[prefix + k]) for k in ("overflow", "expired", "delivered")
                )
            by_policy[r["seed"], r["policy"]] += a
        assert len(traffic) == episode_count and sum(traffic.values()) == total
        assert set(by_policy.values()) == {total}
        if path.parent == repeat:
            assert set(BANK_NAMES) <= {p for s, p in by_policy}
        print(path.name, len(traffic), "distinct episodes,", total, "arrivals per policy and fit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    seeds = json.loads((args.repeat / "design.json").read_text())["seeds"]
    table_one()
    training(args.original, seeds)
    snapshots(args.original, seeds)
    queues(args.original, args.repeat)
