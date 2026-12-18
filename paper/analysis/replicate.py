"""Evaluate frozen policies on new random panels. Run from the project root."""

from pathlib import Path
import argparse
import json
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from advanced_study.analysis import summarize_queues
from advanced_study.config import make_config
from advanced_study.evaluation import queue_sweep, snapshot_sweep
from advanced_study.experiment import write_rows
from advanced_study.policies import HeuristicRule, make_model
from advanced_study.radio import (
    BANK_NAMES,
    rng,
    snapshot,
    random_frame,
    sample_degrees,
    schedule,
    decode,
)

# Fixed follow-up design. The original experiment used other generator keys.
VALIDATION, TEST, SNAPSHOT = 33101, 33102, 33103
QVAL, QTEST, LAYOUTS, DRAWS = 64, 192, 120, 8
GNN = "Delivery DNN + GNN"
CAP = "Capacity-matched DNN"
QGNN = "Queue DNN + GNN"
QCAP = "Queue capacity DNN"
MODES = ("gnn", "delivery_dnn", "shuffled", "capacity", "queue_gnn", "queue_capacity", "queue_dnn")
cfg = make_config("standard")


@torch.no_grad()
def same_weights(model, seed):
    """Keep physical channels, features and weights fixed. Only permute message edges."""
    rows = []
    for ci, (n, m) in enumerate(cfg.cases):
        for gi, load in enumerate(cfg.loads):
            for start in range(0, LAYOUTS, 20):
                gen = rng(cfg.master_seed, SNAPSHOT, ci, gi, start)
                x, edge, active, _ = snapshot(
                    20, n, m, load, gen, "cpu", radius_range=cfg.radius_range
                )
                gen.integers(n, size=20)  # match the rotation draw in snapshot_sweep
                probs = [model.probabilities(x, edge, mode) for mode in ("gnn", "shuffled")]
                counts = torch.zeros((20, 4), dtype=torch.long)
                for _ in range(DRAWS):
                    order, uniform, _ = random_frame(20, n, m, gen, "cpu")
                    d, alt = [sample_degrees(p, uniform, active) for p in probs]
                    a, b = [decode(schedule(deg, order, m), edge)[0] for deg in (d, alt)]
                    counts += torch.stack(
                        [a.sum(1), b.sum(1), (a != b).sum(1), (d != alt).sum(1)], dim=1
                    )
                for j, (good, other, changed, decisions) in enumerate(counts.tolist()):
                    rows.append(
                        dict(
                            seed=seed,
                            nodes=n,
                            frame_slots=m,
                            load=load,
                            layout=start + j,
                            offered=int(active[j].sum()) * DRAWS,
                            delivered=good,
                            permuted=other,
                            changed_outcomes=changed,
                            changed_degrees=decisions,
                        )
                    )
    return rows


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    lock = json.loads((source / "locked_selection.json").read_text())
    meta = json.loads((source / "manifest.json").read_text())
    assert meta["config"] == json.loads(json.dumps(cfg.as_dict()))
    fixed = {
        "global": lock["global_rule"],
        "table": {},
        "heuristics": {k: HeuristicRule(**v) for k, v in lock["heuristics"].items()},
    }
    for n, m in cfg.cases:
        look = {
            r["load"]: r["policy"]
            for r in lock["lookup_rules"]
            if (r["nodes"], r["frame_slots"]) == (n, m)
        }
        fixed["table"][n, m] = torch.tensor([BANK_NAMES.index(look[g]) for g in cfg.loads])
    seed0 = cfg.train_seeds[0]
    val = queue_sweep({}, {}, cfg, seed0, "cpu", VALIDATION, BANK_NAMES, episodes=QVAL)
    write_rows(out / "queue_validation.csv", val)
    scores = summarize_queues(val)
    winner = min(scores, key=lambda r: r["loss"])["policy"]
    protocol = dict(
        queue_rule=winner,
        selection="minimum pooled loss, bank order breaks ties",
        validation_split=VALIDATION,
        validation_episodes=QVAL,
        test_split=TEST,
        test_episodes=QTEST,
        snapshot_split=SNAPSHOT,
        layouts_per_condition=LAYOUTS,
        draws=DRAWS,
        seeds=cfg.train_seeds,
    )
    (out / "design.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Queue selection", winner, flush=True)
    fixed_q = queue_sweep(
        {}, fixed, cfg, seed0, "cpu", TEST, (*BANK_NAMES, "Load-adaptive fixed"), episodes=QTEST
    )
    fixed_s = snapshot_sweep(
        {},
        fixed,
        cfg,
        seed0,
        "cpu",
        SNAPSHOT,
        ("Mix 2/4", "Contention heuristic", "Load-adaptive fixed"),
        LAYOUTS,
        DRAWS,
    )
    q, s, probes = [], [], []
    for seed in cfg.train_seeds:
        print("Evaluating seed", seed, flush=True)
        models = {}
        for mode in MODES:
            state = torch.load(
                source / f"policy_seed_{seed}_{mode}.pt", map_location="cpu", weights_only=True
            )
            assert (state["model_key"], state["seed"]) == (mode, seed)
            model = make_model(seed)
            model.load_state_dict(state["model_state"])
            models[mode] = model.eval()
        q.extend(dict(r, seed=seed) for r in fixed_q)
        q.extend(
            queue_sweep(
                models,
                fixed,
                cfg,
                seed,
                "cpu",
                TEST,
                (QGNN, QCAP, "Queue DNN", GNN),
                episodes=QTEST,
            )
        )
        s.extend(dict(r, seed=seed) for r in fixed_s)
        fit = snapshot_sweep(
            models,
            fixed,
            cfg,
            seed,
            "cpu",
            SNAPSHOT,
            (GNN, CAP, "Shuffled-edge GNN", "Delivery DNN"),
            LAYOUTS,
            DRAWS,
        )
        s.extend(fit)
        check = same_weights(models["gnn"], seed)
        fields = ("nodes", "frame_slots", "load", "layout", "delivered", "offered")
        assert [[r[k] for k in fields] for r in check] == [
            [r[k] for k in fields] for r in fit if r["policy"] == GNN
        ]
        probes.extend(check)
    write_rows(out / "snapshots.csv", s)
    write_rows(out / "queues.csv", q)
    write_rows(out / "permutation.csv", probes)
    print("Completed", len(s), len(q), len(probes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.source, args.out)
