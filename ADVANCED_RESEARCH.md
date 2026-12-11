# Advanced D2D IRSA Research Extension

## Purpose

This extension implements **Network-Wide Delivery Optimization for Topology-Aware D2D IRSA** without changing the existing notebooks, dissertation, archived material, published results, or checkpoints.

It investigates whether training against actual network-wide original-packet delivery can make topology-aware refinement useful under the same expected three-copy budget. It is a research implementation, not a claim that the new method necessarily wins.

## Run

From the project root:

```bash
python -m advanced_study --preset smoke
```

For the full six-seed research experiment:

```bash
python -m advanced_study --preset standard --output-root results/advanced
```

Alternatively open `notebooks/D2D_MAC_IRSA_Advanced_Study.ipynb`. The notebook is **fully self-contained**: every implementation cell is embedded, so it can be uploaded directly to Kaggle or another GPU notebook environment without copying the `advanced_study` package. It automatically uses up to two visible GPUs and falls back to one GPU or CPU. The package remains available for local development, CLI execution, and tests.

The only runtime dependencies are those already used by the revised project: Python, NumPy, PyTorch, and Matplotlib. Tests use pytest. Each run creates a fresh output directory; no existing result is overwritten.

## Implemented research contributions

### Whole-network delivery learning

`advanced_study/training.py` retains local counterfactual MSE pretraining and adds REINFORCE fine-tuning. The reward is the fraction of offered originals recovered at intended peers after exact SIC. A leave-one-out layout baseline reduces variance. Degrees are sampled from the existing mean-three bank, and all final outcomes use the exact vectorized receiver.

A separate episodic queue trainer optimizes originals delivered before overflow or expiry over complete moving-network episodes. It does not convert the problem into classifier accuracy or a relaxed decoder.

### Fair topology and capacity controls

`advanced_study/policies.py` exposes one architecture with controlled information flow:

- Local DNN.
- Capacity-matched DNN using self-message transformations and no neighbourhood or peer embedding.
- Full receiver-aware GNN.
- Cyclically node-label-shuffled edges, preserving degree sequence while corrupting adjacency.
- No-edge message aggregation.
- Peer-only refinement.
- Neighbour-only refinement.

Local receiver inputs are held constant across these modes so the comparisons isolate the residual message-passing pathway. The primary comparison is delivery-trained GNN versus capacity-matched DNN.

### Stronger non-learned comparisons

The runner fits the global fixed bank rule and condition-specific lookup rules on separate validation data. It also fits contention-threshold and peer-activity heuristics from the same candidate bank. A best-bank-per-layout oracle is exported separately and clearly labelled as non-deployable.

### Fresh evaluation and generalization

The original twelve population/frame/load conditions are retained for comparison. Independent splits separate checkpoint selection, fixed-rule fitting, heuristic fitting, final snapshots, queues, generalization, and queue training.

Central-radius training excludes the low and high ranges used for topology-generalization tests. Additional scenarios cover unseen populations, higher load, and doubled queue mobility.

### Queue experiments

The generalized queue simulator exports arrivals, deliveries, copies, overflow, expiry, delay counts, and importance-group outcomes. Controlled scenarios distinguish:

- Fixed six-frame deadlines while frame capacity changes.
- A fixed 300-physical-slot deadline while frame length changes.
- Low, nominal, and high traffic at fixed frame settings.
- Nominal and doubled mobility.

Loss, delivered-packet delay, copy cost, and importance-group metrics remain separate rather than being hidden in one weighted score.

## Outputs

Each run exports:

- Raw snapshot and queue observations.
- Snapshot metrics and paired seed/layout bootstrap intervals.
- Queue metrics and paired seed/episode bootstrap effects.
- Training and lambda histories.
- Graph probability, schedule, checkpoint, and delivery diagnostics.
- Fixed-rule and heuristic validation audits.
- CPU checkpoints for every seed and policy mode.
- `manifest.json`, `locked_selection.json`, and `research_summary.md`.
- Training-method, ablation, regime, generalization, queue, diagnostic, and validation figures.

Smoke outputs verify execution only. Use the standard preset for research estimates. Intervals spanning zero leave the direction uncertain.

## Verification

Run:

```bash
python -m pytest -q
```

The tests cover decoder equivalence, policy probability/copy-budget invariants, exact-delivery REINFORCE gradients, checkpoint restoration, queue conservation, and a complete two-seed smoke experiment including all exports and figures.

## Limitations

The work remains within the project's synthetic assumptions: synchronized slots, known pre-frame state, binary in-range reception, half-duplex radios, ideal SIC, and idealized conventional baselines. It does not measure hardware energy, signalling airtime, fading, cancellation residue, or real-device performance. Two smoke seeds are not adequate evidence; standard runs and literature comparison are required before making stronger research claims.
