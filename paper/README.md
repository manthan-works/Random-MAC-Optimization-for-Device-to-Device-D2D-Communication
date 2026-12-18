# Replication materials for “Do graph messages improve finite-frame random access between paired devices?”

The manuscript reports a six-seed simulation of paired half-duplex devices. The follow-up reuses the original fitted models on new layouts and queue episodes. It also changes the graph at inference while holding the physical channel and trained parameters fixed. The follow-up was designed after reviewing the original results.

## Quick start

Run these commands from the extracted archive root, the directory containing `advanced_study`, `paper`, `tests` and `results`. Use a fresh directory to keep the archived outputs intact.

The original run and the follow-up used Python 3.12.4, NumPy 2.2.6 and PyTorch 2.10.0 on CPU. The plots and package tests used Matplotlib 3.9.4 and pytest 9.1.1. The archive includes `requirements.txt` for a fresh Python environment. To rebuild the estimate tables alone, only NumPy is needed.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
A=results/advanced/d2d_advanced_standard_hqqh_ix5
python paper/analysis/estimates.py "$A" paper/replication regenerated/estimates
python paper/analysis/checks.py "$A" paper/replication
python paper/analysis/figures.py "$A" regenerated/estimates regenerated/figures
python -m pytest -q tests
```

The estimate script recalculates the original paired effects for the main comparisons from the counts, checks them against archived values and computes the follow-up estimates. It checks packet conservation and counts changed decisions. The checks script verifies the half-duplex calculation, model sizes, selected checkpoints, initial collisions, seed effects, condition intervals and traffic totals. Run Python with assertions enabled. To check the extracted files before analysis, run `shasum -a 256 -c SHA256SUMS` at the archive root.

The two headline differences in delivery for the full graph model relative to the matched local model should round to +0.121 and +0.101 percentage points. In the queue follow-up, the full queue model minus Mix 1/8 should give +22.78 percentage points at 50 slots and −6.87 at 300 slots. The latter equals the negative of the loss difference. Small differences in floating-point output may arise across software builds.

## Run the simulations

The following commands reproduce the follow-up from the saved checkpoints and then recompute the estimates from the newly generated counts. The program checks that the original manifest matches the standard configuration. It writes all outputs to the specified directory.

```sh
A=results/advanced/d2d_advanced_standard_hqqh_ix5
python paper/analysis/replicate.py "$A" regenerated/replication
python paper/analysis/estimates.py "$A" regenerated/replication regenerated/new-estimates
python paper/analysis/checks.py "$A" regenerated/replication
```

For a new run that also fits the models, use `python -m advanced_study --preset standard --output-root regenerated/training`. The program creates a new directory under that root. Use the new run directory as the first argument to `replicate.py` to study a refit. Some checks compare against specific archived values and may differ after refitting. The separate smoke preset runs a short pipeline test.

## Files and correspondence with the paper

| Location relative to the archive root | Contents |
| --- | --- |
| `advanced_study/`, `tests/` | Simulator, learning and analysis code, tests and the original experiment runner. |
| `results/advanced/d2d_advanced_standard_hqqh_ix5/` | The original standard run. It includes 72 PyTorch checkpoints, 13 CSV files, the configuration manifest and the validation choices. |
| `paper/replication/design.json` | New stream identifiers, sample sizes, seeds and selected fixed queue rule. |
| `paper/replication/snapshots.csv` | New layout-level counts for seven policies, with eight scheduling draws aggregated within a row. |
| `paper/replication/permutation.csv` | The same full GNN under true and permuted message edges. Physical links and peer identities stay fixed. |
| `paper/replication/queue_validation.csv`, `queues.csv` | All six fixed distributions on 64 validation episodes and all eleven comparison policies on 192 test episodes, respectively. |
| `paper/estimates/` | Snapshot and queue rates, paired differences and percentile intervals. |
| `paper/analysis/` | Follow-up experiment, estimation, numerical checks and figure generation. |
| `paper/figures/` | Figures 1 to 4 in order are `receiver`, `paired`, `conditions` and `queues`. Each has a vector PDF and a PNG. |
| `figures/` | Supplemental graph diagnostic for a single probe frame and its plotting code. It is descriptive and does not estimate test performance. |

Table 1 follows from equation (4) and `BANK` in `radio.py`. Table 2 uses `config.py` and `training.py`. For Table 3, filter the original `paired_overall.csv` to the full delivery GNN and the matched DNN, excluding the main snapshot scenario. Table 4 uses the follow-up rows of `paper/estimates/queue_rates.csv`. The original `training_history.csv` records model selection. The original `paired_by_condition.csv` supplies Figure 3. The first figure is a constructed example of the decoder.

To redraw the optional diagnostic, run `python figures/plot_graph_diagnostics.py "$A/graph_diagnostics.csv" --out regenerated/probe`.

## Interpreting the rows

* The full snapshot GNN, matched DNN and smaller local DNN appear as `Delivery DNN + GNN`, `Capacity-matched DNN` and `Delivery DNN`. The queue versions are `Queue DNN + GNN`, `Queue capacity DNN` and `Queue DNN`. The load lookup is `Load-adaptive fixed`.
* Each snapshot identifies a scenario, fit seed, device count, frame size, load, layout and policy. Within each condition, average the layout ratios of deliveries to offers. The headline average weights all 12 conditions equally. Pooled delivery totals need not yield that same percentage.
* Each queue row describes one episode for a policy and fit. Traffic is shared across fits. Fixed policies repeat identically for each fit. Use 252,795 distinct arrivals for the new test panel. The 192 episodes, not the repeated traffic rows, are the environmental sampling units.
* Delay bins count deliveries in each frame. Cumulative sums divided by all arrivals give the fractions delivered by each age. Averages of delay and copy cost use delivered originals as the denominator. Percentage fields in the rate files are on a 0 to 100 scale. Differences between percentages are in percentage points. Effects always subtract the reference from the named policy.
* The master seed is 2312226. The fit seeds are 101, 211, 307, 401, 503 and 601. The three follow-up panels use keys 33101 through 33103, with an offset of 10000 for queue arrivals. Bootstrap keys 33104 through 33107 control the crossed draws. The analysis uses 2,000 resamples. It keeps fitted model and rule selection fixed.
* The original experiment contains auxiliary scenarios, conventional baselines and a hindsight choice marked `Oracle bank (upper bound)`. The latter uses evaluated outcomes to choose a rule and cannot serve as a deployable baseline.

## Provenance

The simulator and its tests come from Git revision `591a9d74cb1c79828f132131679f24db34bcf633102ea0f0d8f6e53259ecfeb8` of the D2D project. The paper directory adds the follow-up and its analysis. All observations are simulated. The archive's checksum list covers the included source, counts, checkpoints, plots and instructions. No external data download is needed once the dependencies are installed.

