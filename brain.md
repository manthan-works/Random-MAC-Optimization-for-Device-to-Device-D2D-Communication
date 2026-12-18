# Random MAC for device-to-device communication

**Project guide, code audit and research paper notes**

Based on the University of Essex MSc project by Manthan J Mittal.

Reviewed 12 December 2026 · Local Git revision `591a9d74cb1c79828f132131679f24db34bcf633` · Advanced package version `0.1.0`

## 1. The result in one page

**Research question.** When a sender already knows the activity of its intended receiver and how much competition that receiver hears, does exchanging learned messages over the radio graph improve finite-frame delivery at an expected three transmissions per active sender?

**Six-seed result.** The graph policy delivered **93.093%** of originals on average across 12 equally weighted conditions. The capacity-matched DNN delivered **92.972%**. The paired difference was **+0.121 percentage points (pp)** with a 95% bootstrap interval of **[−0.080, +0.329] pp**. The interval allows a small loss or gain. No equivalence margin was specified.

| What a reviewer will ask | What this project shows |
|---|---|
| Did the graph actually change decisions? | Yes for the delivery-trained model. On a fixed probe, 17.5–87.5% of active senders changed schedules across the six fits relative to their local branches. The earlier MSE graph stage selected the unchanged starting state in all six fits. |
| Did correct adjacency matter? | The delivery-trained graph scored −0.005 pp against a separately trained shuffled graph, interval [−0.133, +0.131]. A further same-weights check in §8 also found little sensitivity to that permutation. Both controls retain real receiver information. |
| What is the strongest simple snapshot baseline? | A validation-selected rule used Fixed 3 with fewer than 14 competing senders audible at the peer and Mix 2/4 otherwise. It delivered 93.436%. The graph trailed by 0.343 pp, interval [−0.552, −0.112] for graph minus rule. This is a secondary comparison. |
| Did training on queues solve the problem? | Main queue loss was 10.838% for the queue GNN and 10.513% for its capacity control. The difference was +0.325 pp [−1.491, +2.423]. Mean delay among delivered originals differed by −0.681 slots [−2.849, +1.617]. |
| Is there a research paper here? | A controlled simulation of the **incremental value of graph messages** is defensible. The key evidence concerns baseline strength, checkpoint selection and the loss–delay trade-off. A general GNN advantage, deployment readiness and priority guarantees remain unsupported. |

**Suggested paper title**

*Do Graph Messages Improve Finite-Frame D2D Random Access? A Matched Evaluation of Receiver-Aware IRSA*

**Where to go next**

- [Evidence and project history](#2-evidence-and-project-history) separates four generations of experiments.
- [Code map](#3-code-map), [radio model](#4-radio-model-and-packet-accounting), [policies](#5-policies-and-controls) and [training](#6-training-and-checkpoint-selection) support the methods section.
- [Design and uncertainty](#7-design-and-uncertainty), [snapshots](#8-snapshot-results) and [queues](#9-moving-queues) support the results section.
- [Review findings](#10-review-findings-and-priorities), [reproduction](#11-reproduction-and-audit-record) and [additional analysis code](#12-reproduce-the-exploratory-checks) explain what to verify before submission.
- [Paper plan](#13-paper-plan-and-draft-abstract) and [literature](#14-literature-and-positioning) provide a starting draft and primary sources.

## 2. Evidence and project history

### Choose the correct run

The term **standard** occurs in multiple experiments. Cite the matching manifest, model and output tables together. Everything from §3 onward concerns the advanced study unless explicitly identified as historical or exploratory.

| Evidence | Location | How to use it |
|---|---|---|
| Advanced standard, primary | `results/advanced/d2d_advanced_standard_hqqh_ix5/` | Six fitted seeds on CPU. All advanced estimates below, except explicitly marked new checks, trace to this directory. The log is `results/advanced/standard_run.log`. |
| Advanced smoke | `results/advanced/d2d_advanced_results/` and `results/advanced/d2d_advanced_results.zip` | The generic name is misleading. The manifest says **smoke**, seeds 101 and 211 on two Tesla T4 GPUs. Use for execution verification only. |
| Revised dissertation | [PDF](dissertation/Revised_Dissertation.pdf) · [editable Word file](dissertation/Revised_Dissertation.docx) · [Kaggle notebook](notebooks/D2D_MAC_IRSA_Kaggle.ipynb) · [standard manifest](results/standard/manifest.json) | The 28-page edition dated 3 December 2026 reports the earlier CPU run with seeds 17 and 73. Its tables belong to [results/standard](results/standard/). |
| Intermediate study | [Performance Study notebook](notebooks/D2D_MAC_IRSA_Performance_Study.ipynb) | Contains executed GPU results, seven recipe variants, development seeds 17 and 73, then six confirmation seeds. Its separate Kaggle output folder is absent from this checkout. Treat displayed figures as notebook evidence. |
| Advanced implementation | [Advanced research overview](ADVANCED_RESEARCH.md) · [Python package](advanced_study/) · [standalone notebook](notebooks/D2D_MAC_IRSA_Advanced_Study.ipynb) · [tests](tests/) | Prefer the package for source review. The notebook embeds equivalent implementation cells, has no stored execution outputs and defaults to smoke. |
| Distribution archive | [D2D_MAC_Project.zip](D2D_MAC_Project.zip) | 35 files, including the revised dissertation, earlier code, Kaggle notebook and earlier standard outputs. The bundled README differs from the current one. It omits both later notebooks, the package, tests and advanced evidence. |

**Availability warning.** [The ignore rules](.gitignore) exclude `results/advanced/` and generated `d2d_advanced_*/` folders. A fresh clone will lack the advanced CSVs, plots and weights. The local branch was two commits ahead of its tracking reference at review. A local run is usable evidence for drafting, but external readers need the corresponding versioned code and data. No upload or publication was performed.

### From proposal to experiment

1. **2024 proposal and dissertation.** The [proposal PDF](archive/original_documents/destination%20proposal-231222s6.pdf), [editable proposal](archive/original_documents/Random%20MAC%20Optimization%20for%20Device.docx) and [original dissertation](archive/original_documents/Dissertation_project_2312226.pdf) motivate finite-length irregular repetition slotted ALOHA (IRSA), topology awareness and adaptation. The revised dissertation, Appendix B, maps these goals to later tests. Claims about cities, vehicles or physical deployments in the historical discussion need independent evidence.
2. **Original TensorFlow prototype.** In [Untitled91.ipynb](archive/earlier_code/Untitled91.ipynb), the DNN fits a repeated input distribution. The class called `GNN` uses dense layers and random slot targets. It writes `slot_allocation`, while `collect_transmissions` still draws slots randomly, allowing repeats. `evaluate` counts singleton or collided slots, and transmission does not remove a delivered head packet. These counts cannot establish peer-local packet delivery, queue delay or a benefit from message passing. [kaggel.py](archive/earlier_code/kaggel.py) is empty.
3. **Earlier NumPy experiment.** [IRSA_D2D_Experiment.ipynb](archive/earlier_code/IRSA_D2D_Experiment.ipynb) uses seed 2024, frames of 20, 50 and 100 slots, four candidate rules, bit-mask SIC, a reference decoder and a learned rule choice at network level. It is a useful bridge to the per-sender implementation.
4. **Revised Kaggle study.** The PyTorch model selects a repetition distribution per sender, with a learned residual graph correction. Both stages fit weighted counterfactual utilities and select by validation MSE. Radii range from 0.18 to 0.63. The paired intervals resample layouts conditional on two fits.
5. **Performance study.** The executed screen chose `Peer active` (91.277% development delivery). The displayed confirmation results give +0.31 pp [+0.04, +0.67] for its hybrid against the notebook's original hybrid, and 0.00 pp [0.00, 0.00] against its own DNN. The first contrast includes recipe changes. It cannot isolate graph messages. The notebook uses splits 1100–1502 and the broader radius range.
6. **Advanced study.** The package adds delivery-based checkpoint selection, network and episode rewards, matched residual controls, separate baseline fitting, held-out geometry ranges and paired seed resampling. Its default recipe is named `Peer active` but actually enables **both** receiver inputs. Its `Original DNN + GNN` is refitted inside this new pipeline. Neither label identifies the exact earlier model.

### Earlier numbers worth keeping separate

| Revised two-seed result | Estimate | Paired 95% interval |
|---|---:|---:|
| Mix 2/4 − Fixed 3 | +0.258 pp | [−0.065, +0.599] |
| DNN + GNN − DNN | −0.345 pp | [−0.509, −0.177] |
| DNN + GNN − validation-selected Mix 2/4 | −0.519 pp | [−0.865, −0.175] |
| DNN + GNN − published 2/3/8 distribution | +0.627 pp | [+0.251, +1.035] |

[Earlier paired table](results/standard/paired_overall.csv) · [Earlier queue metrics](results/standard/queue_metrics.csv) · [Seven plot families](results/standard/D2D_Simulation_Plots.pdf)

Earlier queue loss went from 13.392% for DNN to 12.169% for DNN + GNN. Mean delivered delay rose from 89.61 to 90.48 slots. Those are descriptive pooled results. The earlier Mix 1/8 result of 4.711% loss at 110.23 slots is one reason to check the full rule bank in queues. Comparing the old and new absolute rates directly would mix changes in geometry, splits, seeds, features, optimisation and model selection.

## 3. Code map

Read the functions below in execution order. Line references refer to the reviewed package revision. Notebook cell numbers are zero-based positions in the JSON file.

| File | Key entry points | What to inspect | Notebook cell |
|---|---|---|---:|
| [__init__.py](advanced_study/__init__.py) and [__main__.py](advanced_study/__main__.py) | `__version__`, `main` | Package identifier, preset and output directory CLI | — |
| [config.py](advanced_study/config.py) | `StudyConfig`, `make_config`, `prepare_output` | Frozen settings, seed lists, split IDs, fresh temporary directory under the output root | 4 |
| [experiment.py](advanced_study/experiment.py) | `run_experiment` (153–250), `train_and_evaluate_seed` (63–150) | Runs decoder checks, fits rules, builds model branches, evaluates workloads, writes outputs | 16 |
| [radio.py](advanced_study/radio.py) | `geometry`, `radio`, `features`, `snapshot`, `random_frame`, `sample_degrees`, `schedule` | Geometry, activity, node state, degree bank and slot draws | 2 |
| [radio.py](advanced_study/radio.py) | `decode` (122–152), `reference_decode`, `conventional`, `verify_decoder` | Half-duplex masks, singleton peeling, count definitions and conventional policies | 2 |
| [policies.py](advanced_study/policies.py) | `receiver_inputs`, `AccessPolicy.forward`, `probabilities`, `set_mode_trainable`, `policy_plan` | Information available to each model, trainable weights and mapping from policy labels to schedules | 6 |
| [training.py](advanced_study/training.py) | `training_example`, `fit_mse_stage`, `reinforce_batch`, `fit_policy_gradient`, `queue_reinforce_batch`, `fit_queue_policy_gradient` | Counterfactual targets, policy gradients, validation and selected state | 8 |
| [evaluation.py](advanced_study/evaluation.py) | `fit_fixed_rules`, `fit_heuristics`, `snapshot_sweep`, `queue_sweep` | Baseline search, matching of random draws and packet accounting | 10 |
| [analysis.py](advanced_study/analysis.py) | `add_oracle_rows`, `analyze_snapshots`, `summarize_queues`, `analyze_queue_pairs`, `graph_diagnostics` | Aggregation, comparison lists, paired intervals and diagnostic probe | 12 |
| [reporting.py](advanced_study/reporting.py) | `create_figures`, `write_research_summary` | Seven PNGs and a short summary covering three snapshot contrasts | 14 |

The standalone notebook runs the experiment in cell 18. Its summary omits several important baselines. Always inspect the CSVs before choosing the interpretation.

```text
Geometry + traffic + common random draws
    → pre-frame state and radio margins
    → rule or model scores → degree distribution → integer degree
    → distinct slot assignments → each receiver's listening mask
    → local SIC → original recovered at the intended peer?
    → snapshot counts or queue update → paired estimates
```

## 4. Radio model and packet accounting

**Definitions.** D2D means device-to-device communication. The medium access control (MAC) decision is how many replicas to send. A deep neural network (DNN) scores choices per sender. A graph neural network (GNN) can adjust those scores using neighbouring devices. Successive interference cancellation (SIC) is the receiver algorithm. The learned model never decodes a packet or selects a specific slot.

### Geometry and offered traffic

- Each layout places an even number of nodes `N` in a wrapping unit square. The zero-based partner of sender `i` is `i ^ 1`, so pairs are (0,1), (2,3) and so on. Both members can be active.
- Each pair starts at a uniform anchor. Its second member has independent coordinate offsets uniform in [−0.06, 0.06]. The pair shares a constant per-frame velocity, independent per coordinate in [−0.035, 0.035], multiplied by the mobility factor. Members move together.
- For coordinate difference `u = abs(x_i − x_j)`, use `min(u, 1 − u)` before taking Euclidean distance. Each layout draws a single hearing radius `r`. For distinct nodes the edge margin is `max(0, 1 − distance/r)`. Self edges are zero. The graph uses margins as weights. The decoder uses only positive versus zero margin.
- Maximum paired distance is about 0.0849, below even the smallest tested radius of 0.18. Every intended peer stays in range. Radius shifts primarily change the interferers. There is no independent peer separation, obstruction or link outage.
- In snapshots select exactly `round(G × M)` active senders uniformly without replacement, where `M` is slots per frame and `G` is offered originals per slot. Each active sender offers one original. The same layout, active set and features persist over eight independent scheduling draws per test layout.
- Importance is a device label sampled uniformly from 1, 2 and 3. Active snapshot age is uniform from 0 to 5 frames. The synthetic queue length is uniform from 1 to `min(age + 1, 5)`. In moving queues the backlog and age come from actual packet histories.

### Repetition budget

An active sender samples one integer degree from 1 through 8. It then takes that many entries from a uniformly random permutation of the frame slots. Each copy occupies a different slot. Inactive senders use degree zero. Shared uniform degree draws and slot orderings couple decisions across policies. The minimum frame length is eight.

| Bank row | Nonzero degree probabilities | Mean | Variance of degree |
|---|---|---:|---:|
| Fixed 3 | 3 with probability 1 | 3 | 0 |
| Mix 2/4 | 2 with 1/2, 4 with 1/2 | 3 | 1 |
| Mix 2/5 | 2 with 2/3, 5 with 1/3 | 3 | 2 |
| Mix 1/6 | 1 with 3/5, 6 with 2/5 | 3 | 6 |
| Mix 2/7 | 2 with 4/5, 7 with 1/5 | 3 | 4 |
| Mix 1/8 | 1 with 5/7, 8 with 2/7 | 3 | 10 |
| Published IRSA, external comparator | 2 with 0.50, 3 with 0.28, 8 with 0.22 | **3.6** | 5.64 |

For scores `z_i` and the six-by-eight bank `B`, the network computes

```text
w_i = softmax(z_i / 0.15)
p_i(d) = Σ_k w_i(k) B[k,d]
E[D_i | active, state] = Σ_k w_i(k) × 3 = 3
```

The plots use **lambda** for the eight-element degree distribution. The action space is restricted to mixtures of six distributions. Adaptation changes the shape of the distribution while keeping its conditional mean fixed. A policy cannot choose silence for an active node or allocate a larger expected degree to a high-priority node. The realised average can fluctuate. With retries, **three copies per attempt** does not imply three transmissions per generated or delivered queue packet.

### Receiver operation

1. Build the transmission tensor `[batch, sender, slot]` and the edge tensor `[batch, receiver, sender]`. At each receiver count the audible pending senders in every slot.
2. Suppress slots in which that receiver is transmitting. The simplified FDMA comparator suppresses the entire frame for a transmitting receiver.
3. At each listening receiver independently, decode any slot containing one unresolved sender. Remove that sender's replicas from all of that receiver's slots. Repeat until no new singleton remains or the node-count iteration limit is reached.
4. Count one delivery for sender `i` only if receiver `i ^ 1` recovered the original. Decoding another sender can help cancellation without earning an additional delivery for that receiver.

**Example.** Sender 0 uses slot 0. Sender 2 uses slots 0 and 1. A listening peer that hears both can decode sender 2 in slot 1, cancel it from slot 0 and recover sender 0. If that peer was transmitting in slot 1, this path disappears. Two peers can reach different conclusions about the same physical slot. The chain is exercised in [the radio test](tests/test_advanced_radio.py).

“Exact SIC” here means agreement with the model's ideal singleton-peeling rule. It assumes perfect cancellation and replica association. The simulation omits capture, thermal noise, fading, residual interference, channel estimation errors and signalling time.

### Metrics and denominators

| Reported quantity | Definition | Interpretation |
|---|---|---|
| Snapshot delivery | delivered / offered | Each original counts once, including offered devices denied a resource in the denominator. |
| Snapshot loss | 1 − delivery | Separate from initial collisions and deafness. |
| Throughput | delivered / slots observed | Network originals per physical slot. Within a condition it equals actual offered load times delivery. |
| Initial collision probability | collided / listenable | Fraction of observable replicas sharing a slot at their intended receiver before SIC. |
| Deaf fraction | deaf / copies | Replicas whose peer was transmitting. |
| Copies per original or delivery | copies / offered or copies / delivered | Transmission counts. They exclude listening, control, computation and RF energy. |
| Queue loss | (overflow + expired) / arrivals | All arrivals remain in the denominator, including rejected ones. |
| Mean and p95 queue delay | mean or 95th percentile of completed-packet delay bins | Conditional on delivery, in physical slots measured at frame completion. |
| Group backlog | accumulated pre-service backlog / device-frames in group | Arrival frames only. The drain period is excluded. |

In the tested geometry `listenable + deaf = copies`. A future out-of-range peer experiment would require an additional unreachable count and a revised assertion in `analyze_snapshots`. Zero-denominator ratios can be undefined. Preserve those missing values.

## 5. Policies and controls

### What each sender knows

The local network receives nine numbers. The first seven are activity, `(importance − 1)/2`, backlog divided by capacity, oldest age divided by deadline, margin to the peer, active senders divided by slots, and `M/50`. The last two are

- `log(1 + C_i) / log(61)`, where `C_i` counts other active senders audible at the intended receiver. The desired sender is subtracted and the radio diagonal excludes the receiver itself.
- Whether the intended peer is active in this frame. Active means it has a packet to offer. Its eventual transmission slots are still random.

These features include receiver and global information. Any distributed implementation would have to acquire, communicate or estimate them before scheduling. At 80 nodes the normalised count can exceed one. At 100 slots the frame feature is two. These tests can extrapolate beyond fitted input ranges.

### Network architecture

The local branch is `9 → 48 → 48 → 6` with ReLU after the first two layers. A residual branch embeds 7 state values, 6 base scores and 2 receiver features through `15 → 48`. For two successive layers, the full graph computes

```text
a_ij = margin_ij / max(Σ_k margin_ik, 1e−8)
m_i = Σ_j a_ij h_j
h_i ← h_i + ReLU(W [h_i, m_i] + b)
z_i = local_scores_i + W_out [h_i, h_peer(i)] + b_out
```

The two message layers have separate weights. The output correction starts at zero. All devices, including idle ones, can contribute embeddings. There are **3,126 local parameters** and **10,662 residual parameters**, 13,788 total stored per model. A local-only forward pass bypasses the residual branch. The matched control has the same stored tensor sizes, but duplicated self inputs reduce its effective flexibility. Matching parameter counts alone does not establish equal expressive power or runtime.

| CSV label | Checkpoint key | Message input | Final companion embedding |
|---|---|---|---|
| DNN | `base` | Local MSE only | None |
| Original DNN + GNN | `original_gnn` | True weighted neighbours, MSE only | True peer |
| Delivery DNN | `delivery_dnn` | Local delivery fine-tuning | None |
| Capacity-matched DNN | `capacity` | Self | Self |
| Delivery DNN + GNN | `gnn` | True weighted neighbours | True peer |
| Shuffled-edge GNN | `shuffled` | Both graph axes cyclically relabelled by one node | True peer |
| No-edge GNN | `no_edges` | Zeros | **True peer** |
| Peer-only GNN | `peer_only` | Self | True peer |
| Neighbour-only GNN | `neighbour_only` | True weighted neighbours | Self |
| Queue DNN | `queue_dnn` | Episode-trained local branch | None |
| Queue capacity DNN | `queue_capacity` | Episode-trained self | Self |
| Queue DNN + GNN | `queue_gnn` | Episode-trained true neighbours | True peer |

All graph controls use the same **real** receiver inputs and physical decoder. Shuffling preserves the graph's degree multiset, while assigning neighbourhoods to different nodes. The experiment uses a single deterministic cyclic shift by one index. The neighbour-only mode still receives the peer through ordinary adjacency. No-edge and peer-only differ in their second message input. These details constrain causal claims about topology.

### Fixed, adaptive and conventional controls

- **Global fixed.** Select the largest equally weighted validation delivery across all six bank rows. Mix 2/4 won with 92.071% on the rule-validation split. The exported `Best fixed (validation)` and `Mix 2/4` represent the same rule.
- **Load-adaptive fixed.** Select a bank row per population, frame size and load on validation. At evaluation, use the nearest of the four load grid values given the current active count. The table has no entries for unseen population/frame pairs.
- **Contention heuristic.** Search eight thresholds from 0.15 through 0.85 in increments of 0.10, with both assignments of Fixed 3 and Mix 2/4. The chosen threshold, 0.65, means `C_i ≥ ceil(61^0.65 − 1) = 14`. Use Mix 2/4 at or above that count, Fixed 3 below it. Applying it requires a pre-frame estimate of the count.
- **Peer-activity heuristic.** Two assignments at threshold 0.5. The winner uses Mix 2/4 when the peer is idle and Fixed 3 when it is active. Both heuristic families search only these two rows.
- **Oracle.** After observing all eight test draws for a layout, choose the fixed bank row with most deliveries, then fewer copies, then earliest bank index. This is a hindsight envelope for six uniform bank choices on those draws. It cannot bound all per-device policies, and its decisions require test outcomes.
- **Conventional comparisons.** Slotted ALOHA takes one random slot. Slotted CSMA/CA uses a single candidate slot and four contention ticks, deferring to earlier audible grants. Same-tick transmissions can collide. TDMA and FDMA use rotating distinct assignments with at most one resource per device. FDMA imposes whole-frame deafness on transmitters. They differ in cost and service opportunities. The simplified protocols support context only.

| Validation lookup | G = 0.30 | G = 0.60 | G = 0.80 | G = 1.00 |
|---|---|---|---|---|
| 20 nodes, 20 slots | Fixed 3 | Fixed 3 | Mix 2/5 | Mix 2/5 |
| 60 nodes, 20 slots | Fixed 3 | Fixed 3 | Mix 2/4 | Mix 2/7 |
| 60 nodes, 50 slots | Mix 2/4 | Fixed 3 | Fixed 3 | Mix 2/5 |

Source files are `locked_selection.json`, `fixed_rule_validation.csv` and `heuristic_validation.csv` in the advanced standard run.

## 6. Training and checkpoint selection

### Stage A · Counterfactual regression

For each of 16 sampled layouts, pick one active focal sender. Hold other senders' actions and slot rankings fixed. Try each degree 1–8 at the focal sender and run the actual decoder eight times. The utility for intervention `d` is the sum over all recovered originals of

```text
weight_j = 1 + 0.25 × (importance_j − 1) + 0.10 × age_j
utility_k = Σ_d B[k,d] × weighted_network_deliveries(d)
target_k = utility_k − mean(utility)
```

Regress the centred six scores at the focal sender on this target with mean squared error (MSE). The local stage draws the background from random bank rows. Residual stages use the fitted local policy as background and freeze its parameters. The intervention is local, but the utility already counts network outcomes. The rank of importance increases the weight in this implementation. The historical prototype used a different convention.

### Stage B · Network delivery with REINFORCE

For each training step, sample a case and load, then a batch of layouts. Draw all active degrees using detached probabilities, allocate distinct slots and run SIC. Let `R_b` be recovered originals divided by offered originals on layout `b`. The leave-one-out baseline is the mean reward of the other layouts in the batch.

```text
log_score_b = Σ_active i log(max(p_i(sampled_degree_i), 1e−12))
advantage_b = stop_gradient(R_b − mean(R_other layouts))
loss = −mean_b(advantage_b × log_score_b)
```

The gradient flows through the selected degree probabilities. The discrete decoder supplies the reward. This objective removes the priority and age weights from the reward. It does not directly penalise delay, energy or unfairness. A batch size of one makes the implemented advantage zero. Both supplied presets avoid that case.

### Stage C · Queue delivery with REINFORCE

Initialise from the selected `delivery_dnn`, `capacity` or `gnn` checkpoint. Accumulate log probabilities across all active decisions in an episode. Use total deliveries divided by all arrivals for the episode reward, with a leave-one-out baseline over eight episodes. Each training episode has 10 arrival frames and five drain frames. Validation uses a separate fixed panel per seed. The test horizon has 40 arrival frames and five drain frames. The fitting objective averages episode ratios, whereas the reported queue table pools counts.

| Standard setting | MSE | Snapshot REINFORCE | Queue REINFORCE |
|---|---:|---:|---:|
| Steps per fitted stage | 100 | 100 | 50 |
| Batch | 16 layouts | 16 layouts | 8 episodes |
| AdamW learning rate | 0.002 | 0.001 | 0.0005 |
| AdamW weight decay | 0.0003 | 0.0001 | 0.0001 |
| Gradient norm clip | 2 | 2 | 2 |
| Validation steps | 0, 25, 50, 75, 100 | 0, 25, 50, 75, 100 | 0, 25, 50 |

All advanced stages select the largest validation **delivery**, including MSE training. Strict improvement is required. A tie retains the earlier state. Training continues to the final step before restoring the best state. The local branch updates only in `dnn` mode. All other modes update only residual parameters. The full delivery graph starts at `original_gnn`, while capacity and the other graph controls have their own MSE stage. The seven snapshot fine-tunes are separate fits.

### What the saved checkpoints actually did

| Stage and key | 101 | 211 | 307 | 401 | 503 | 601 |
|---|---:|---:|---:|---:|---:|---:|
| MSE base | 100 | 75 | 100 | 25 | 75 | 75 |
| MSE original_gnn | 0 | 0 | 0 | 0 | 0 | 0 |
| MSE capacity | 0 | 0 | 0 | 0 | 0 | 0 |
| REINFORCE delivery_dnn | 50 | 75 | 100 | 75 | 100 | 100 |
| REINFORCE capacity | 25 | 100 | 25 | 25 | 25 | 50 |
| REINFORCE gnn | 50 | 100 | 25 | 100 | 50 | 75 |
| Episodic queue_dnn | 25 | 0 | 50 | 50 | 0 | 0 |
| Episodic queue_capacity | 50 | 0 | 50 | 50 | 50 | 0 |
| Episodic queue_gnn | 50 | 25 | 50 | 25 | 0 | 25 |

The selected steps come from `training_history.csv`, filtering `selected == 1`. For each seed the entire saved `original_gnn` state equals the `base` state tensor by tensor. The zero-initialised residual explains the exact zero contrast. The graph MSE stage ran, but its updates did not survive checkpoint selection. All six delivery GNNs selected positive steps. Seed 503 retained its delivery model for the queue GNN. Step zero means the starting state of **that particular stage**.

The diagnostics use one fixed 60-node, 50-slot, 0.8-load example with 40 active senders, random key 601. The GNN's probe gain relative to its own local branch ranged from −12.5 to +12.5 pp. Its mean total variation across active nodes ranged from 0.097 to 0.737 across seeds. The lambda history uses a different fixed example, key 780. Neither diagnostic is a held-out performance interval. For `delivery_dnn`, the diagnostic compares the same mode with itself.

## 7. Design and uncertainty

### What was held out

The master seed is `2312226`. The advanced standard preset fits seeds `101, 211, 307, 401, 503, 601`. NumPy generators are keyed by purpose and indices. The PyTorch model is initialised per seed. The final test generators omit the fitting seed, so all fits see the same test panel.

| Stream key | Use |
|---|---|
| 100, 200, 300 | MSE training, MSE diagnostic validation, snapshot policy-gradient training. The training mode enters the key, so different modes see different training draws. |
| 2100 | Snapshot checkpoint selection. 16 layouts × 4 draws per condition. |
| 2200, 2300 | Fixed/lookup fitting and heuristic fitting, respectively, each with the same panel dimensions. |
| 2400 | Main test. 12 conditions × 40 layouts × 8 scheduling draws. |
| 2500, 12500 | Main moving queues, separate geometry/scheduling and arrival streams. |
| 2600–2603 | Population, high load, low radius and high radius, in order. |
| 2700, 12700 | Queue training and its arrivals, keyed additionally by seed and step. Also the numeric keys for controlled queue evaluation, there keyed by batch start. |
| 2800, 12800 | Queue checkpoint validation and arrivals, keyed by seed and step zero. |
| 601, 780 | Graph diagnostics and probability-history probes, respectively. |

The source computes the controlled split as `2600 + 100`. Queue training uses keys like `[2312226, 2700, 101, 1]` and the controls use `[2312226, 2700, 0]` or `[..., 16]`. The full keys keep these streams distinct, although the shared numeric prefix could cause confusion in future modifications. Assign a separate named range before changing the design.

| Scenario | (N devices, M slots) | G values | Radius range | Conditions |
|---|---|---|---|---:|
| Main snapshot | (20,20), (60,20), (60,50) | 0.30, 0.60, 0.80, 1.00 | 0.24–0.57 | 12 |
| Population | (40,30), (80,40) | 0.50, 1.00 | 0.24–0.57 | 4 |
| High load | (60,50), (80,40) | 1.10 | 0.24–0.57 | 2 |
| Low radius | All three main pairs | 0.60, 1.00 | 0.18–0.24 | 6 |
| High radius | All three main pairs | 0.60, 1.00 | 0.57–0.63 | 6 |

The main comparison has 480 distinct condition-layout combinations and 3,840 frame draws per policy per fit. It contains 77,760 offered-original observations per fit. Six passes evaluate 466,560 offers per policy, with common traffic and scheduling randomness. Across all five scenarios the snapshot file has 30 conditions, 1,200 distinct condition-layout combinations and 136,800 rows including hindsight selections. There are 24 evaluated main policies plus the oracle, and 14 evaluated policies plus the oracle on shifted scenarios.

### How to compute a paired result

1. For each seed, condition and layout, sum the eight frame counts and compute `r = delivered/offered`. Pair by scenario, seed, N, M, G and layout.
2. Form `100 × (r_first − r_reference)`. Average over fits and layouts within each condition. Give the 12 main conditions **equal weight**. This estimates the average gain across the chosen settings.
3. For each of 2,000 replicates, sample six fit indices with replacement, shared across all conditions in the scenario. Independently resample 40 layout indices within each condition. Cross the chosen seeds with those layouts, using the same selections for both policies. Average within and then across conditions. The 2.5th and 97.5th percentiles give the displayed bounds.
4. For queues, resample fits and 24 episode indices as crossed factors. Pool the counts with the sampled multiplicities, form each policy's loss, mean delivered delay and copies per delivery, then subtract. Never average the delays of only the fastest episodes or count each retry as a new arrival.

**Arithmetic check.** The main graph and capacity policies respectively delivered 427,228 and 426,587 of 466,560 offers. Pooling all originals gives +0.137 pp. This weights busy and long frames more heavily. The study's equally weighted result is +0.120663 pp. Their realised copies per offer were 2.99936 and 2.99864. Both fit the expected budget.

The intervals reflect variability over the sampled fits and environments under this design. Baseline and checkpoint selection are held fixed in resampling. With six fits and 24 queue episodes, tail estimates deserve caution. The intervals are pointwise and have no multiple-comparison adjustment. Treat subgroup, control and shifted-scenario findings as secondary. A zero-crossing interval cannot establish equality. A zero-width interval can arise when two policies produce identical observations.

## 8. Snapshot results

**Primary contrast.** `Delivery DNN + GNN` minus `Capacity-matched DNN` is specified in the source and manifest. Positive differences mean higher delivery for the first policy. The six seed-specific gains in order were +0.122, +0.107, +0.190, −0.140, +0.386 and +0.058 pp. The paired interval includes zero.

### All saved main comparisons

Source is `paired_overall.csv`, filtered to `scenario == "snapshot"`. Values use percentage points. Rounded table entries may differ slightly from differences between rounded percentages.

| First policy | Reference | Delivery difference, pp [95% interval] |
| --- | ---: | ---: |
| Mix 2/4 | Fixed 3 | +0.003 [−0.327, +0.316] |
| Original DNN + GNN | DNN | 0.000 [0.000, 0.000] |
| Delivery DNN + GNN | Original DNN + GNN | +0.110 [−0.089, +0.297] |
| Delivery DNN + GNN | Capacity-matched DNN | +0.121 [−0.080, +0.329] |
| Delivery DNN + GNN | DNN | +0.110 [−0.089, +0.297] |
| Delivery DNN | DNN | +0.138 [−0.044, +0.344] |
| Delivery DNN + GNN | Shuffled-edge GNN | −0.005 [−0.133, +0.131] |
| Delivery DNN + GNN | No-edge GNN | +0.078 [−0.062, +0.216] |
| Delivery DNN + GNN | Peer-only GNN | +0.021 [−0.140, +0.181] |
| Delivery DNN + GNN | Neighbour-only GNN | +0.048 [−0.143, +0.262] |
| Delivery DNN + GNN | Best fixed (validation) | +0.074 [−0.147, +0.298] |
| Delivery DNN + GNN | Load-adaptive fixed | −0.212 [−0.488, +0.053] |
| Delivery DNN + GNN | Contention heuristic | −0.343 [−0.552, −0.112] |
| Delivery DNN + GNN | Peer-activity heuristic | +0.108 [−0.160, +0.387] |
| Delivery DNN + GNN | Published IRSA | +1.283 [+1.004, +1.580] |
| Delivery DNN + GNN | Slotted CSMA/CA | +11.825 [+11.099, +12.533] |
| Oracle bank (upper bound) | Delivery DNN + GNN | +2.043 [+1.729, +2.376] |

The graph's advantage over the published distribution is conditional on this D2D simulation and the unequal expected copy budgets. The contention rule had the highest average delivery among the 24 evaluated main policies. It was selected on separate data, but the comparison remains secondary. The oracle reached 95.135% using outcomes from the test draws.

### All 12 main conditions

In the table, Graph means the delivery-trained GNN. Capacity means its matched DNN. Contention means the validation-selected threshold rule. Sources are `snapshot_metrics.csv` and `paired_by_condition.csv`.

| N / M | G | Graph % | Capacity % | Contention % | Graph − capacity, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 / 20 | 0.3 | 99.401 | 99.375 | 99.792 | +0.026 [−0.373, +0.434] |
| 20 / 20 | 0.6 | 96.445 | 96.549 | 97.917 | −0.104 [−1.389, +1.241] |
| 20 / 20 | 0.8 | 88.024 | 87.816 | 87.910 | +0.208 [−0.736, +1.227] |
| 20 / 20 | 1.0 | 81.203 | 81.003 | 81.453 | +0.201 [−0.732, +1.201] |
| 60 / 20 | 0.3 | 99.583 | 99.531 | 99.896 | +0.052 [−0.365, +0.521] |
| 60 / 20 | 0.6 | 96.944 | 96.784 | 97.604 | +0.161 [−0.942, +1.159] |
| 60 / 20 | 0.8 | 90.957 | 90.739 | 90.723 | +0.218 [−0.869, +1.338] |
| 60 / 20 | 1.0 | 84.346 | 83.958 | 84.359 | +0.388 [−0.586, +1.451] |
| 60 / 50 | 0.3 | 99.611 | 99.597 | 99.958 | +0.014 [−0.278, +0.319] |
| 60 / 50 | 0.6 | 99.378 | 99.299 | 99.594 | +0.080 [−0.359, +0.641] |
| 60 / 50 | 0.8 | 97.421 | 97.501 | 97.836 | −0.081 [−0.625, +0.585] |
| 60 / 50 | 1.0 | 83.797 | 83.511 | 84.188 | +0.285 [−1.557, +2.205] |

Every primary condition interval spans zero. For 60 devices, 50 slots and G = 0.8, the graph delivered 97.421% and achieved 0.7794 originals per slot. The initial collision probability was 63.352% of listenable replicas, deafness was 3.979% of copies and cost was 3.086 copies per delivery. Multiple copies and SIC explain how collision exposure can be high while final loss is 2.579%. A separate no-SIC experiment would be needed to attribute the gain to cancellation alone.

### Generalisation

Each column subtracts the named comparator from the delivery-trained graph. Values are pp with paired 95% intervals.

| Scenario | vs capacity | vs shuffled | vs base DNN | vs contention rule |
| --- | ---: | ---: | ---: | ---: |
| population | −0.003 [−0.279, +0.269] | +0.013 [−0.166, +0.176] | +0.147 [−0.149, +0.414] | −0.238 [−0.488, +0.011] |
| high_load | +0.151 [−1.816, +1.894] | −0.231 [−1.510, +0.863] | −1.360 [−2.460, −0.546] | −0.039 [−0.994, +0.837] |
| low_radius | −0.027 [−0.514, +0.478] | +0.058 [−0.299, +0.412] | +0.473 [+0.239, +0.753] | −0.527 [−0.767, −0.284] |
| high_radius | +0.166 [−1.362, +1.662] | −0.093 [−1.110, +0.854] | −1.021 [−1.971, −0.212] | +0.418 [−0.406, +1.210] |

The capacity and shuffled comparisons span zero in all four scenarios. The base DNN comparison changes direction between sparse and dense hearing ranges. The population panel also changes frame size and one load. One of the two high-load cases uses an unseen population/frame pair. These scenarios test joint distribution shifts and cannot identify an isolated population effect.

### Exploratory checks added during this review

The following contrasts were computed on the existing test panel after inspecting the run. They are absent from the saved comparison list. §12 reproduces them without modifying the package.

| First policy minus reference | Delivery difference, pp | 95% interval, pp |
|---|---:|---:|
| Delivery GNN − Delivery DNN | −0.0281 | [−0.1588, +0.1069] |
| Delivery GNN − same GNN weights with shuffled message edges at inference | −0.0025 | [−0.0092, +0.0030] |
| Contention rule − global Mix 2/4 | +0.4172 | [+0.1394, +0.6835] |
| Contention rule − load-adaptive fixed | +0.1307 | [−0.1724, +0.4209] |
| Contention rule − Delivery DNN | +0.3150 | [+0.0438, +0.5739] |

**Why the second row matters.** The exported shuffled control was trained separately, so its comparison includes different optimisation paths. Here the same saved full-GNN weights were evaluated with just the cyclic permutation at inference. Only **34 of 2,880 seed–condition–layout cells** changed their total number of deliveries over eight draws. Equal totals can still hide changes to which packets arrived. This check leaves true peer readout and contention features intact. It suggests testing whether those features already contain most of the useful information. It cannot show that topology is irrelevant.

## 9. Moving queues

### Service model

There are 60 devices and one finite queue per device, capacity five. During 40 arrival frames, each device receives at most one new original per frame with probability `load × 50/60`. The nominal load cycles through 0.35, 0.65 and 1.05, changing every three frames. Its expected arrivals per frame are 17.5, 32.5 and 52.5 in the respective phases. This load drives arrivals. A backlogged sender's decision uses the actual active count divided by the current frame length.

1. Move pairs, draw arrivals and drop an arrival if its queue is already full. Admission precedes service.
2. Compute the pre-service state. Each nonempty queue offers only its oldest original. All policies share the environmental draws, but service outcomes can change later activity.
3. Schedule replicas and decode. Remove a successful oldest packet. A failed original stays eligible until its deadline.
4. Expire remaining packets at maximum age, then increment ages. A six-frame deadline permits service in the arrival frame and five subsequent frames. With 50 slots, delay bins are 50, 100, 150, 200, 250 and 300.
5. Stop arrivals and drain for `deadline_frames − 1` frames. Require empty queues and `arrivals = delivered + overflow + expired`, overall and by importance.

### Main queue table

The main panel uses **24 unique episodes**, totalling 31,361 arrivals. Each policy sees those arrivals across six fits, giving 188,166 arrival observations per policy. Fixed rules repeat identically across fit indices. All 15 policies had a pooled delivered-delay p95 of 250 slots. Source is `queue_metrics.csv`, scenario `queues`.

| Policy | Loss % | Overflow % | Expiry % | Mean slots | Copies/delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 3 | 12.869 | 0.383 | 12.487 | 81.45 | 4.336 |
| Mix 2/4 | 11.097 | 0.300 | 10.797 | 79.84 | 4.197 |
| Best fixed (validation) | 11.097 | 0.300 | 10.797 | 79.84 | 4.197 |
| Load-adaptive fixed | 9.898 | 0.303 | 9.595 | 79.01 | 4.084 |
| Contention heuristic | 11.097 | 0.300 | 10.797 | 79.68 | 4.194 |
| Peer-activity heuristic | 12.318 | 0.360 | 11.958 | 80.90 | 4.305 |
| DNN | 9.938 | 0.277 | 9.661 | 78.23 | 4.101 |
| Original DNN + GNN | 9.938 | 0.277 | 9.661 | 78.23 | 4.101 |
| Delivery DNN | 10.644 | 0.295 | 10.348 | 78.17 | 4.150 |
| Capacity-matched DNN | 11.122 | 0.317 | 10.805 | 79.04 | 4.193 |
| Delivery DNN + GNN | 11.127 | 0.314 | 10.813 | 78.69 | 4.187 |
| Shuffled-edge GNN | 10.755 | 0.309 | 10.446 | 78.92 | 4.166 |
| Queue DNN | 10.648 | 0.299 | 10.349 | 78.10 | 4.150 |
| Queue capacity DNN | 10.513 | 0.303 | 10.210 | 79.74 | 4.166 |
| Queue DNN + GNN | 10.838 | 0.308 | 10.530 | 79.06 | 4.173 |

Among these 15 rows the load-adaptive fixed policy had the lowest observed pooled loss. The graph trained on queues delivered 167,773 of 188,166, with most losses due to expiry. Its loss by importance group 1, 2 and 3 was 11.175%, 10.043% and 11.305%. Those point estimates do not demonstrate priority ordering or service fairness. The base DNN and MSE hybrid match because their selected weights match.

### All main paired queue effects

Differences are first minus reference. **Negative is favourable** for these three costs in isolation. Shorter delay can also reflect loss of slow packets. Read delay alongside loss and copy cost. Source is `paired_queue_effects.csv`.

| First policy | Reference | Loss, pp | Mean delay, slots | Copies/delivery |
| --- | ---: | ---: | ---: | ---: |
| Queue DNN + GNN | Queue capacity DNN | +0.325 [−1.491, +2.423] | −0.681 [−2.849, +1.617] | +0.007 [−0.129, +0.175] |
| Queue DNN + GNN | Queue DNN | +0.190 [−0.585, +1.363] | +0.964 [−0.148, +2.830] | +0.022 [−0.036, +0.119] |
| Queue DNN + GNN | Delivery DNN + GNN | −0.290 [−1.015, +0.144] | +0.368 [−0.457, +1.205] | −0.014 [−0.065, +0.014] |
| Delivery DNN + GNN | Capacity-matched DNN | +0.006 [−1.793, +2.077] | −0.347 [−2.424, +2.116] | −0.006 [−0.151, +0.158] |
| Delivery DNN + GNN | Best fixed (validation) | +0.031 [−0.732, +0.935] | −1.145 [−4.067, +0.521] | −0.010 [−0.094, +0.072] |
| Delivery DNN + GNN | Contention heuristic | +0.031 [−0.732, +0.935] | −0.989 [−3.951, +0.692] | −0.007 [−0.090, +0.075] |

All 18 intervals in this main table include zero. In particular, queue fine-tuning reduced the graph's observed loss by 0.290 pp while increasing mean delivered delay by 0.368 slots. The uncertainty permits the opposite directions.

### Controlled sweeps

The table shows the queue GNN and its paired loss difference from the queue capacity DNN. Each controlled scenario evaluates six policies on a shared set of environment draws. `capacity_M` keeps six frames. `physical_deadline_M` uses `300/M` frames. The traffic cycles for low, nominal and high are (0.20, 0.40, 0.60), (0.35, 0.65, 1.05) and (0.45, 0.75, 1.10). Mobility doubles the per-frame velocities.

| Control | Deadline, frames | Loss % | Mean slots | Copies/delivery | Loss vs queue capacity, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `capacity_8` | 6 | 96.379 | 29.06 | 156.244 | +0.052 [−0.307, +0.424] |
| `capacity_10` | 6 | 92.248 | 37.30 | 72.485 | +0.096 [−0.364, +0.616] |
| `capacity_15` | 6 | 76.784 | 45.82 | 23.225 | +0.014 [−0.899, +0.988] |
| `capacity_20` | 6 | 63.574 | 42.71 | 13.811 | +0.064 [−0.797, +1.040] |
| `capacity_40` | 6 | 16.795 | 70.59 | 4.746 | +0.377 [−1.963, +2.803] |
| `capacity_50` | 6 | 5.605 | 64.95 | 3.581 | +0.073 [−0.970, +1.091] |
| `capacity_100` | 6 | 0.000 | 100.52 | 3.008 | 0.000 [0.000, 0.000] |
| `physical_deadline_10` | 30 | 89.892 | 135.03 | 82.789 | +0.128 [−0.307, +0.674] |
| `physical_deadline_15` | 20 | 73.440 | 103.16 | 23.876 | −0.004 [−0.844, +0.967] |
| `physical_deadline_20` | 15 | 61.973 | 68.23 | 15.164 | +0.022 [−0.854, +0.961] |
| `physical_deadline_25` | 12 | 52.093 | 77.61 | 10.948 | +0.101 [−1.113, +1.437] |
| `physical_deadline_50` | 6 | 5.605 | 64.95 | 3.581 | +0.073 [−0.888, +0.960] |
| `physical_deadline_100` | 3 | 0.000 | 100.52 | 3.008 | −0.001 [−0.005, 0.000] |
| `traffic_low` | 6 | 0.000 | 50.58 | 3.019 | 0.000 [0.000, 0.000] |
| `traffic_nominal` | 6 | 5.605 | 64.95 | 3.581 | +0.073 [−0.856, +1.106] |
| `traffic_high` | 6 | 6.837 | 68.82 | 3.634 | −0.106 [−1.236, +0.910] |
| `mobility_2x` | 6 | 5.570 | 66.20 | 3.603 | +0.216 [−0.566, +1.243] |

Three details materially affect interpretation.

- **Repeated controls.** `capacity_50`, `physical_deadline_50` and `traffic_nominal` contain identical raw records after removing the scenario label. Their bootstrap intervals can vary slightly because the resampling keys depend on the label's sorted position. Count this as one panel. Compare `mobility_2x` to `traffic_nominal` on the same split.
- **Panel sensitivity.** The same queue GNN setting yielded 10.838% loss on main split 2500 and 5.605% on controlled split 2700. Only the sampled panel changed. This is a reason to replicate with more independent episodes.
- **Physical time.** The arrival formula retains 50 even as the frame length changes. Arrivals per frame are matched, so arrivals per physical slot, movement per slot and total experiment duration change. At 10 slots the nominal busiest phase offers 5.25 new originals per slot on average. At 100 slots it offers 0.525. A fixed 300-slot deadline alone cannot isolate a pure frame-size effect. At 10 slots the longer deadline also shifts loss from expiry toward overflow. Near-zero losses in a small sample do not guarantee reliability.

### Exploratory full-bank queue replay

The runner includes only Fixed 3 and Mix 2/4 as explicit fixed bank policies in main queues. The global and lookup baselines were chosen for **snapshot delivery**. I evaluated all six bank rules on the identical main queue split with the current implementation. One pass suffices because a fixed rule has no fitted seed dependence. The first two rows reproduce the exported metrics. The other four are additional descriptive checks, separate from the saved results.

| Fixed policy | Delivered / 31,361 | Loss % | Mean delivered slots | Copies/delivery |
|---|---:|---:|---:|---:|
| Fixed 3 | 27,325 | 12.869 | 81.45 | 4.336 |
| Mix 2/4 | 27,881 | 11.097 | 79.84 | 4.197 |
| Mix 2/5 | 28,281 | 9.821 | 79.63 | 4.100 |
| Mix 1/6 | 30,542 | 2.612 | 91.20 | 3.904 |
| Mix 2/7 | 29,139 | 7.085 | 80.07 | 3.957 |
| Mix 1/8 | 30,478 | 2.816 | 103.80 | 4.116 |

**Interpretation.** Mix 1/6 delivered only 85.135% in the main snapshot average, yet it lost just 2.612% in this queue replay. Retries, changing activity and repeated chances to draw a different degree make the queue objective distinct. The replay does not identify which mechanism caused the difference. The 91.20-slot mean also exceeds the queue GNN's 79.06. Avoid choosing a winner after inspecting the final episodes. Select a queue baseline on fresh validation episodes, then compare loss, delay and cost on an untouched panel.

## 10. Review findings and priorities

**Assessment.** The checked data support a paper on controlled comparisons in a specified simulator. The main numerical tables reconcile with the code and saved weights. Interpretation, validation design and the availability of supporting files are the main risks. These are recommendations for a future revision. The simulator and saved experiments are unchanged.

| Priority | Finding and location | Consequence and recommended action |
|---|---|---|
| Before submission | Advanced evidence is ignored by Git. `experiment.py:221–240` writes the selection record and manifest at the end. | Archive the six-seed raw tables, settings, software versions, source revision and checksums together. The JSON documents the chosen comparison but cannot prove prospective registration. Save a dated design before any new confirmation run. |
| Before submission | `policies.py:18–41` calls the recipe “Peer active” with both receiver flags enabled. `experiment.py:72–95` refits the “original” model. | Include the full feature list in the paper. Record recipe flags, width and temperature with future advanced checkpoints. State clearly that the old baseline is reconstructed. |
| Before submission | `training.py:120–166` selects delivery even for MSE stages. The original graph restores step zero in all six runs. | Explain the tie and show selected steps. For a direct comparison to the dissertation, refit its validation-MSE rule and original input set on the same new panels. |
| Before submission | `experiment.py:32–41` omits several bank rows from queues. `analysis.py:12–38` omits direct graph vs Delivery DNN and queue graph vs load-adaptive comparisons. | Add all six rules, a queue-validated baseline, and direct paired contrasts on an untouched queue set. Publish both favourable and unfavourable outcomes. |
| High | `policies.py:80–99` uses one cyclic shuffle and keeps receiver information. `training.py:95,139,180` keys snapshot training by mode. | Separate training effects from inference effects. Share training panels where feasible, vary permutations, remove contention and peer activity factorially, and repeat the same-weights test. Retain the true physical decoder in every variant. |
| High | `evaluation.py:149–151` fixes arrival probability relative to 50 slots. `radio.py:54–56` moves by frame. | For physical-time claims, match offered traffic, velocity and duration per slot, using a process that supports multiple arrivals per device if required. Update the age-bin queue representation accordingly. |
| High | Six fits, 24 episodes, fixed validation panels and many secondary outcomes. | Define a practical effect threshold before new tests. Increase independent fits and especially queue environments. Show per-seed and episode distributions, sensitivity to validation panels and a multiplicity plan for confirmatory secondary claims. |
| High | Per-frame state includes exact contention, global load and peer activity. Links are ideal with perfect SIC. | Measure performance with delayed or missing receiver inputs, finite signalling space, imperfect cancellation and a physical channel model. Quantify cost before making energy or decentralisation claims. |
| Engineering | `analysis.py:222–254` uses one probe. `reporting.py:163–185` prints only three selected contrasts. | Add full-panel schedule change rates, command-line provenance, loss-tail plots and a table including contention, lookup and local delivery baselines. |
| Engineering | The output tree lacks a machine-readable dependency lock and a permanent notebook parity test. Queue training and testing implement similar loops separately. | Pin the environment, compare embedded cell syntax in CI, enforce distinct stream IDs, and test both loops against a small hand-calculated queue trace. |

### Additional tests worth adding

- Assert every selected checkpoint reproduces its recorded validation delivery after reload. Confirm ties choose the earliest checkpoint. The current selection test checks the history flags.
- On a constructed nonzero-advantage batch, verify the summed gradient norm is positive in the intended branch. A finite zero gradient passes a finiteness test.
- Check exact-age delivery on the deadline, admission to a full queue, overflow before same-frame service, empty arrivals and complete draining. Explicitly test a new out-of-range peer design before relaxing the geometry.
- Test the lookup rule at load boundaries, the contention switch at 13 versus 14 competitors and preservation of the physical listening mask under message shuffling.
- Add tests for the paired estimators with known zero effects, differing denominators and duplicate/missing cells. Verify oracle tie breaks. Record and test controlled scenario aliases.
- At scale, benchmark wall time, memory and state exchange. The dense radio matrix has order `N²` entries per layout. Each SIC round performs dense products involving the slot dimension. Population tests up to 80 nodes do not establish large-network scalability.

## 11. Reproduction and audit record

### Commands from the repository root

Use a Python interpreter with NumPy, PyTorch and Matplotlib, plus pytest for tests. Here `python` resolved to the working Python 3.12.4 environment, while the separate `python3` command lacked the packages. The advanced manifest records NumPy 2.2.6 and PyTorch 2.10.0 on CPU. The review environment had Matplotlib 3.9.4 and pytest 9.1.1.

```bash
python -c "import sys, numpy, torch, matplotlib; print(sys.version, numpy.__version__, torch.__version__, matplotlib.__version__)"
python -m pytest -q
python -m advanced_study --preset smoke --output-root results/advanced
python -m advanced_study --preset standard --output-root results/advanced
```

The last command trains models for all six seeds and takes the most time. Each run creates a distinct directory. Read its printed path and confirm `manifest.json → config → preset`. CPU or up to two visible CUDA GPUs are used automatically. The runner does not choose Apple MPS. The saved standard workers recorded about 46 minutes of summed CPU worker time, excluding shared setup and reporting. Timing is machine-dependent.

For Kaggle, upload [the standalone notebook](notebooks/D2D_MAC_IRSA_Advanced_Study.ipynb), set `PRESET = "standard"` in its final code cell, and run all cells. It uses `/kaggle/working` when present. Preserve the complete folder before ending the session. Hardware, library or branching changes may affect selected checkpoints. A two-GPU smoke run does not validate a full two-GPU confirmation.

| Preset | Seeds | MSE / snapshot PG / queue PG steps | Batch | Validation | Test | Queue test | Bootstrap |
|---|---:|---|---:|---|---|---|---:|
| smoke | 2 | 2 / 2 / 2 | 3 | 2 × 2 | 3 × 2 | 2 episodes × 10 arrival frames | 200 |
| standard | 6 | 100 / 100 / 50 | 16 | 16 × 4 | 40 × 8 | 24 episodes × 40 arrival frames | 2,000 |

Validation and test dimensions are layouts × frame draws per condition. Queue training uses 4 episodes in smoke and 8 in standard with 10 arrival frames in both.

### What each output contains

All paths in this table are relative to `results/advanced/d2d_advanced_standard_hqqh_ix5/`. Row counts exclude CSV headers.

| File | Rows | Use and join keys |
|---|---:|---|
| `manifest.json`, `locked_selection.json`, `research_summary.md` | — | Configuration, selected baselines, workers, software and a short result narrative |
| `snapshot_layout_counts.csv` | 136,800 | Scenario, seed, nodes, frame_slots, load, layout, policy. Counts accumulate the frame draws. |
| `snapshot_metrics.csv` | 570 | Scenario, nodes, frame_slots, load, policy. The interval columns refer to loss. |
| `paired_by_condition.csv` | 384 | Scenario and condition plus policy and reference. Delivery differences in pp. |
| `paired_overall.csv` | 57 | Scenario plus policy and reference. Equal condition weights. |
| `oracle_layout_choices.csv` | 7,200 | Chosen bank row, copies and deliveries by layout and fit, including the repeated seed-independent oracle. |
| `queue_episode_counts.csv` | 16,848 | Scenario, seed, episode, policy. Arrivals, deliveries, drops, copies, delay histogram and group counts. Blank delay cells indicate bins absent from that frame/deadline setting. |
| `queue_metrics.csv` | 117 | Pooled outcomes by scenario and policy. |
| `paired_queue_effects.csv` | 273 | Scenario, policy, reference and metric. Only loss differences use pp. |
| `training_history.csv` | 474 | Seed, model_key, method, mode and step. Use the selected flag. A step-zero training reward has no completed update. |
| `lambda_training_history.csv` | 9,402 | Seed, method, mode and step with eight mean degree probabilities on the probe. Map modes to model keys using §5 and the training stage. |
| `graph_diagnostics.csv` | 42 | Seven snapshot fine-tuned modes × six fits. Probability, schedule and delivery differences on one probe. |
| `fixed_rule_validation.csv` | 72 | Six candidates × 12 conditions. Selected flag is condition-specific. Global winner is in the JSON. |
| `heuristic_validation.csv` | 18 | Sixteen contention candidates and two peer-activity candidates. |
| `policy_seed_<seed>_<key>.pt` | 72 files | CPU state, mode, model key, seed, bank names and probabilities. Recreate the exact model and pass the saved mode during inference. |

For the revised study, the [raw snapshots](results/standard/snapshot_layout_counts.csv) contain 13,440 rows and the [queue episodes](results/standard/queue_episode_counts.csv) contain 672. [Training](results/standard/training_history.csv), [degree histories](results/standard/lambda_training_history.csv), [example decisions](results/standard/example_node_lambdas.csv), [slot traces](results/standard/slot_trace.csv), [episode arrays](results/standard/example_episode_plots.npz) and the [importance sweep](results/standard/queue_by_frame_size_and_importance.csv) belong to that earlier pipeline. Its episode archive contains 40 × 60 × 50 transmission states, positions, delivery flags and metadata. The two earlier checkpoints have a different architecture and metadata schema.

### Verification completed in this review

- **8 pytest tests passed** on CPU. The 14 warnings came from Matplotlib's use of deprecated Pyparsing calls. [Radio](tests/test_advanced_radio.py), [policy](tests/test_advanced_policies.py), [training](tests/test_advanced_training.py), [queue](tests/test_advanced_evaluation.py) and [end-to-end smoke](tests/test_advanced_smoke.py) tests cover the basic pipeline and exports.
- Ran `verify_decoder(100)` in addition to the test suite, checking random batches against the set-based reference for both listening modes. This validates agreement under the coded model.
- Compared all eight implementation cells to the package as Python syntax trees after excluding package-relative imports. They matched. Ran the concatenated standalone code cells in a temporary folder on CPU with the smoke preset. The notebook file remains unexecuted on disk.
- Loaded all 72 standard advanced checkpoints on CPU with `weights_only=True`, checked finite state, bank, seed, mode and key, and restored each into the reviewed architecture. Refit both validation searches. Their candidate records matched.
- Replayed the saved models on **all 129,600 non-oracle snapshot rows** and **all 16,848 queue rows**, including the shifted scenarios and controlled sweeps. The regenerated rows matched the stored counts. Rebuilt the 7,200 oracle selections and all summary and paired tables using the package. Recalculated the main effect separately from raw rates and bootstrap indices in §12.
- Checked queue conservation, delay-bin totals and importance-group sums. Recomputed main queue loss and mean delay and main snapshot differences from counts for both the advanced and revised runs. Confirmed each selected history row is the first maximum for its stage and fit. Across the advanced probability history, maximum deviations from total probability one and expected degree three were below 0.000001.
- Checked both ZIP archives, both Word containers, the PDF text, saved notebook outputs, PNG integrity, earlier checkpoint finiteness and episode array shapes. The smoke ZIP matches its extracted files. The project ZIP differs from the corresponding workspace files only in the README among its 35 members.

**Boundary of verification.** The standard replay used existing trained weights. This review did not repeat all six optimisation runs from random initialisation, independently implement the whole simulator, run a fresh GPU job or test field radios. The manifest lacks a source commit and dependency lock. The revision at the top identifies the reviewed code. The raw replay establishes compatibility with that code.

### Identify the reviewed data

Use `shasum -a 256` on the files in the local run. A newly generated manifest will generally have a different hash because it records timings.

```text
944713a4261564013ba9b6520323fdf46825ea89f928ef4d29097e6def076a6c  manifest.json
0e61387ec39598dd79e704da360b32a912e4206dba6bc4ad0fc7aca2bbc55387  snapshot_layout_counts.csv
a8186ffe0aa812a11350fc27b893bb5c7b2bbdd1fc813cdd7c2f6f7d1247e4b7  queue_episode_counts.csv
d5fbf1d52f4cf8b382d45686ad9a8bd944f8ac933d48aa914501e36e6bf5d998  paired_overall.csv
50473123a577e9b5bd4a859e956bbc2da5dd64e3b70a387e8104d78aeab4cb8e  paired_queue_effects.csv
```

## 12. Reproduce the exploratory checks

Run this Python block from the repository root with the reviewed advanced standard folder available. Change `root` only if using another **standard** run of the same design. It reads saved data, runs inference and prints results without writing to the evidence directory. The final integer on each snapshot line counts cells where the number of deliveries differs.

```python
import csv
from pathlib import Path
import numpy as np
import torch
from advanced_study.config import make_config
from advanced_study.policies import make_model
from advanced_study.radio import BANK_NAMES, rng
from advanced_study.evaluation import queue_sweep, snapshot_sweep
from advanced_study.analysis import summarize_queues

root = Path("results/advanced/d2d_advanced_standard_hqqh_ix5")
cfg = make_config("standard")
torch.set_num_threads(2)
def read(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))

# One fitted policy, two message graphs. The actual receiver is unchanged.
cells = {}
for r in read("snapshot_layout_counts.csv"):
    if r["scenario"] == "snapshot":
        key = tuple(int(r[k]) for k in ("seed", "nodes", "frame_slots"))
        key += (float(r["load"]), int(r["layout"]))
        cells.setdefault(key, {})[r["policy"]] = int(r["delivered"]) / int(r["offered"])
for seed in cfg.train_seeds:
    m = make_model(seed)
    saved = torch.load(root / f"policy_seed_{seed}_gnn.pt",
                       map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model_state"])
    rows = snapshot_sweep({"shuffled": m.eval()}, {}, cfg, seed, "cpu",
                          cfg.split("test"), ("Shuffled-edge GNN",), 40, 8)
    for r in rows:
        key = (seed, r["nodes"], r["frame_slots"], r["load"], r["layout"])
        cells[key]["rewired"] = r["delivered"] / r["offered"]

# Scenario index 4 is 'snapshot' in the original sorted list of five scenarios.
S = rng(cfg.master_seed, 1780, 4).integers(6, size=(2000, 6))
def difference(first, ref):
    d = np.array([100 * (v[first] - v[ref]) for k, v in sorted(cells.items())])
    d = d.reshape(6, 12, 40)
    draws = []
    for j in range(12):
        L = rng(cfg.master_seed, 700, 4, j).integers(40, size=(2000, 40))
        draws.append(d[:, j, :][S[:, :, None], L[:, None, :]].mean((1, 2)))
    interval = np.quantile(np.mean(draws, axis=0), [.025, .975])
    print(first, ref, d.mean(), interval, np.count_nonzero(d))

for ref in ("Capacity-matched DNN", "Delivery DNN", "rewired"):
    difference("Delivery DNN + GNN", ref)
for ref in ("Best fixed (validation)", "Load-adaptive fixed", "Delivery DNN"):
    difference("Contention heuristic", ref)

# All six rules are seed-independent. Use the same 24 main episodes once.
fixed = queue_sweep({}, {}, cfg, 101, "cpu", cfg.split("queues"), BANK_NAMES)
for r in summarize_queues(fixed):
    print(r["policy"], r["loss"], r["mean_delay_slots"], r["copies_per_delivery"])
```

The first printed contrast should reproduce +0.120663 pp [−0.080488, +0.329084] on this run. The queue block intentionally evaluates the six fixed rules only. It does not perform queue model selection.

## 13. Paper plan and draft abstract

### Draft abstract

In finite-frame device-to-device random access, packet repetition gives a receiver more opportunities to recover an original while increasing interference and reducing opportunities to listen. We investigate whether graph message passing improves irregular repetition slotted ALOHA when a local neural policy already observes receiver activity and contention. We constrain each active sender to three expected transmissions per attempt and evaluate original-packet recovery at the intended half-duplex peer under ideal successive interference cancellation. We compare counterfactual regression and network delivery training with a capacity-matched control, graph ablations and validation-selected rules. Across six fitted seeds and 12 equally weighted test conditions, the delivery-trained graph policy achieved 93.093% delivery versus 92.972% for its capacity control, a difference of +0.121 percentage points (paired 95% bootstrap interval −0.080 to +0.329). Its difference from a separately trained shuffled graph was −0.005 points. A contention-threshold rule achieved 93.436% delivery. In moving queues, the queue-trained graph and capacity control lost 10.838% and 10.513% of arrivals, respectively. Within this synthetic model, we found no clear additional delivery benefit from learned graph messages over receiver-aware controls. The results motivate explicit evaluation of the information cost and queue behaviour of simple receiver-based rules.

**Keywords** · device-to-device communication · irregular repetition slotted ALOHA · finite frames · successive interference cancellation · graph neural networks · policy gradients · queueing delay

### Recommended structure

| Section | Argument and evidence |
|---|---|
| Introduction | Start with the conflict between a sender's extra replica and its peer's lost listening opportunity. Ask how much graph messages add after a sender already knows the receiver's state. Give the primary result and its uncertainty early. |
| Related work | Distinguish the packet–slot graph used for SIC from the physical device graph used for prediction. Contrast broadcast, common-receiver uplink and paired-peer delivery. Position finite-length learning and message passing with the sources in §14. |
| System model | Define the torus, paired movement, hearing margins, activity, finite slots, queue timing, ideal receiver and information assumptions in §4. Include a small worked SIC example. |
| Methods | Show the six-row bank and expected-budget proof, input vector, two message updates, training losses, branch freezing and selection rule. Explain how the matched and shuffled controls differ. |
| Experimental design | Declare the capacity comparison as primary. Describe the shared draws, crossed resampling, equal condition weights and separate validation/test streams. Give a compact parameter table from §§6–7. |
| Results | Present absolute rates with paired differences. Show capacity, shuffled, Delivery DNN, contention rule, lookup and global fixed comparisons together. Explain the MSE zero-step result before interpreting network training. |
| Queue and shift analyses | Show the main episodes separately from the controlled sweeps. Pair loss with delay and transmissions. Label post-hoc evidence, including the full fixed bank, or confirm it on fresh episodes first. |
| Discussion | Discuss possible redundancy of receiver features, limits of a single permutation, the restricted degree bank, uncertainty across simulation panels and unmeasured signalling costs. Present these as possible explanations requiring tests. |
| Conclusion | State that the added value of graph messages was unresolved in this model. Recommend comparing simpler receiver rules under limited information and realistic reception. |
| Supplement | Release configuration, data dictionary, audit scripts, all per-condition results, selection history, checksums and the exact code revision used for the final run. |

### Figure and table plan

| Item | Material | Caption guidance |
|---|---|---|
| Figure 1 | New schematic from §§3–4 | Draw two peer pairs, a deaf slot and a singleton cancellation. Distinguish decision-time graph edges from receiver-time packet–slot edges. |
| Figure 2 | `graph_ablations.png` and `training_method_comparison.png` | Use a common pp scale with zero line. Add the contention and lookup contrasts from `paired_overall.csv`. Identify the primary row. |
| Figure 3 | `delivery_gain_regimes.png` | Twelve graph-minus-capacity differences, paired pointwise intervals and the frame/population legend. |
| Figure 4 | `generalization.png` | Give the actual changes to population, frame size, load and hearing radius. |
| Figure 5 | `queue_tradeoffs.png` and queue tables | Show all relevant simple baselines. Explain the fixed-frame and fixed-slot deadlines. Use separate panels for the two evaluation streams. |
| Supplement | `training_validation.png`, [refinement diagnostics (PDF)](figures/graph_diagnostics.pdf) · [PNG](figures/graph_diagnostics.png) | The revised figure aligns schedules and delivery by seed. Panel C covers snapshot REINFORCE. The original GNN's six step-zero selections in §6 belong to the earlier MSE stage. |

**Suggested diagnostic caption.** Each cell compares one fitted policy with its own local branch on the same 40-sender frame. For seed 503 the full GNN changed 35 of 40 schedules and delivered one fewer original. For seed 101 it changed 11 schedules and delivered five more. This single frame illustrates why schedule changes alone cannot establish a delivery benefit. Use §8 for the across-layout estimates.

The [figure script](figures/plot_graph_diagnostics.py) reads the saved CSV independently of the simulator. To regenerate the supplementary figure from the repository root, run

```bash
python figures/plot_graph_diagnostics.py results/advanced/d2d_advanced_standard_hqqh_ix5/graph_diagnostics.csv
```
| Tables | §§5–9 | Use one settings table, one principal comparison table with absolute rates and paired intervals, and one queue table with both causes of loss. Put the complete grids in a supplement. |

The earlier topology and slot traces can be labelled as historical illustrations. For a figure claiming to show an advanced episode, export that episode from the advanced simulator. Its saved count tables lack the positions and slot-level state needed to reconstruct the illustration directly.

### Questions a reviewer may raise

**Why does a matched DNN already know the topology?** Its count and peer indicators are topology-derived summaries. The primary question is the extra value of exchanging embeddings conditional on these summaries. A separate experiment must remove receiver summaries to measure the value of topology access itself.

**Why do the historical and advanced graph comparisons differ?** Input features, radius support, validation criteria and panels changed. The older graph used MSE-based selection. The advanced MSE residual never displaced its starting state. The delivery-trained comparison then tests a different optimisation objective and a different reference.

**Could a weak graph result reflect training rather than a lack of information?** Yes. The reward is shared among many decisions, settings are finite, and only a restricted mixture is available. Longer training, matched training draws, multiple shuffles, richer actions and per-step variance diagnostics would distinguish these explanations. The present result concerns the tested policies.

**Is the paper ready for a superiority or deployment claim?** No. A defensible conclusion is that these experiments do not resolve a positive incremental graph effect. An engineering recommendation would also need state-acquisition cost, compute and energy measurements, real channel uncertainty and absolute service requirements.

## 14. Literature and positioning

The following primary papers and research records support the background and method choices. The numerical results in this guide come from project data. A systematic review would be needed to assess novelty.

| Source | How to use it |
|---|---|
| G. Liva (2011), [Graph-Based Analysis and Optimization of Contention Resolution Diversity Slotted ALOHA](https://elib.dlr.de/68990/1/IRSA_TCOM.pdf) | Source for graph-based random access analysis and the 0.50, 0.28, 0.22 distribution on degrees 2, 3 and 8. Its mean is 3.6. Distinguish packet–slot decoding graphs from learned device graphs. |
| A. Graell i Amat and G. Liva, [Finite Length Analysis of Irregular Repetition Slotted ALOHA in the Waterfall Region](https://arxiv.org/abs/1803.01368) | Motivate finite-frame performance and load-dependent losses. Common collision-channel analysis does not directly predict paired-peer performance. |
| M. Ivanov, F. Brännström, A. Graell i Amat and P. Popovski, [Broadcast Coded Slotted ALOHA — A Finite Frame Length Analysis](https://arxiv.org/abs/1511.00418) | Explain the half-duplex tension between repeating and listening. Their traffic is all-to-all broadcast. Here one designated receiver determines each sender's success. |
| E. Nisioti and N. Thomos (2020), [Fast Q-learning for Improved Finite Length Performance of Irregular Repetition Slotted ALOHA](https://repository.essex.ac.uk/26157/) | Closely related prior work on learning degree distributions for finite frames with partial observability. Compare the state, action, observation model and reward explicitly. |
| J. Gilmer et al. (2017), [Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html) | Methodological origin for message and update functions. Use for architecture terminology. |
| Y. Shen, Y. Shi, J. Zhang and K. B. Letaief, [Graph Neural Networks for Scalable Radio Resource Management](https://arxiv.org/abs/2007.07632) | Wireless motivation for graph-structured decisions. Its scalability arguments need separate evaluation in the present implementation. |
| R. J. Williams (1992), [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://link.springer.com/article/10.1007/BF00992696) | Cite for the REINFORCE score-function estimator. Describe the actual leave-one-out baseline and checkpoint rule used here. |
| A. B. Owen, [The pigeonhole bootstrap](https://arxiv.org/abs/0712.1111) | Statistical context for separately resampling crossed rows and columns. Describe the exact project estimator instead of assuming guaranteed coverage for six fits. |
| S. Alsabbagh et al. (2025), [Optimization of Irregular Repetition Slotted ALOHA with Imperfect SIC in 5G CIoT](https://doi.org/10.1109/ICC52391.2025.11161616) and the [Inria TRIBE research summary, §8.1.3](https://radar.inria.fr/report/2025/tribe/index.html) | Motivate sensitivity to imperfect cancellation and physical-layer impairments. This is a different channel setting. |

**Positioning.** Prior work already covers finite-length IRSA optimisation, learning and wireless message passing. A credible contribution to investigate is the combination of intended-peer delivery, a fixed conditional mean, receiver-informed controls, checkpoint diagnostics and matched queue evaluations in one reproducible study. Claims of being first would require a wider literature search.

### Final submission checklist

- [ ] Confirm the title, author list, affiliations, target venue and acknowledgement of the original MSc work.
- [ ] Freeze the claim, primary comparison, practically important effect size and analysis plan before collecting new confirmation data.
- [ ] Include the strongest simple baselines, selected separately for snapshot and queue goals. Repeat the exploratory checks on untouched evaluation data before calling them confirmatory.
- [ ] Report the exact receiver information, budget unit, queue clock, delay conditioning, shared panels and seed counts. Label simulations and separate all historical runs.
- [ ] Add a schematic showing what the model can observe and include the revised diagnostic figure with its numerical source table.
- [ ] Make the intended code revision, environment and actual six-seed evidence accessible to reviewers. Verify a clean run and record any differences.
- [ ] Check references against the venue's required bibliographic format, distinguish author manuscripts from journal versions and avoid claims beyond the reported conditions.
