# Random MAC Optimization for Device-to-Device Communication

Research edition prepared on 3 December 2026 from the MSc project by Manthan J Mittal, University of Essex. The experiment asks whether changing the number of transmissions per original packet helps its intended peer recover it in a finite frame. For the main comparison, both policies use three transmissions per original on average.

[Download the complete project ZIP](D2D_MAC_Project.zip)

## Start here

| To do this | Open |
| --- | --- |
| Read the research question, methods, results and limits | [Revised dissertation (PDF)](dissertation/Revised_Dissertation.pdf) |
| Edit the revised dissertation | [Revised dissertation (Word)](dissertation/Revised_Dissertation.docx) |
| Run the experiment and inspect the saved outputs | [Executed Kaggle notebook](notebooks/D2D_MAC_IRSA_Kaggle.ipynb) |
| Browse the seven plot types from the original project | [Simulation figures (PDF)](results/standard/D2D_Simulation_Plots.pdf) |
| Compare repetition patterns at a particular load | [Paired results by condition](results/standard/paired_by_condition.csv) |
| Check the original plan or historical submission | [Proposal](archive/original_documents/destination%20proposal-231222s6.pdf) · [2024 dissertation](archive/original_documents/Dissertation_project_2312226.pdf) · [Original notebook](archive/earlier_code/Untitled91.ipynb) |

The revised dissertation is a condensed research edition with a new experimental chapter. Appendix B maps the original proposal objectives to the implemented tests. The 2024 documents and earlier implementations are preserved in the archive, including the editable proposal.

## Run on Kaggle

1. Import `notebooks/D2D_MAC_IRSA_Kaggle.ipynb` into a Kaggle notebook. The experiment generates its own traffic and network layouts. It uses PyTorch, NumPy and Matplotlib.
2. Select the two-GPU accelerator if available. Keep `PRESET = "standard"` to reproduce the study design. The `smoke` preset provides a short execution check and `extended` increases replication.
3. Choose **Run All**. The first code cell prints the detected devices. Two visible CUDA devices run seeds 17 and 73 concurrently, one seed per GPU. With a single device the two seeds run sequentially.
4. Open the directory printed by the notebook. Each run writes a fresh `d2d_irsa_<preset>_*` folder in `/kaggle/working` on Kaggle, or the current working directory locally. The manifest records the actual devices, software versions and experiment parameters.
5. To inspect a different frame of the recorded episode, change `FRAME_TO_VIEW` in the simulation plots section and rerun its two plotting cells.

The bundled standard run used Python 3.12.10, PyTorch 2.7.1+cpu and NumPy 2.5.5. A complete CPU rerun reproduced the earlier notebook’s displayed result tables. The two-GPU execution path is implemented. It has not been tested on physical Kaggle GPUs in this edition. [Run manifest](results/standard/manifest.json)

## What the experiment found

The DNN assigns repetition probabilities from device and frame features. The GNN refines the probabilities using neighbouring links and the intended peer. Each receiver applies ideal successive interference cancellation (SIC) to its audible slots. Delivery counts a recovered original once at its intended peer.

| Comparison | Measured result |
| --- | --- |
| Mix 2/4 versus Fixed 3 | Across 12 snapshot conditions, randomly sending two or four copies gained 0.26 percentage points of delivery over always sending three. The paired 95% interval ranged from −0.07 to +0.60, leaving the overall order uncertain. |
| DNN + GNN versus DNN | The graph refinement lowered average snapshot delivery by 0.34 percentage points (95% interval −0.51 to −0.18). |
| DNN + GNN versus published IRSA | The hybrid gained 0.63 points (95% interval +0.25 to +1.04). The published 2/3/8 rule uses 3.6 expected transmissions per original, compared with three for the neural policies. |
| DNN + GNN versus validation-selected fixed rule | The hybrid delivered 0.52 points fewer originals. The validation sweep selected Mix 2/4. |
| Moving queues, DNN to DNN + GNN | Loss fell from 13.39% to 12.17%. Mean delay among delivered originals rose from 89.6 to 90.5 slots. These are descriptive episode-pooled results. |

Each snapshot comparison uses the same traffic, random draws and layouts for its policies. The reported intervals resample layouts and are conditional on the two fitted seeds. The queue experiment measures overflow and expiry separately. The simulated peers use a binary hearing threshold, half-duplex radios and ideal cancellation. [Paired estimates](results/standard/paired_overall.csv) · [Queue outcomes](results/standard/queue_metrics.csv)

## Find the evidence

| Contents in `results/standard/` | Purpose |
| --- | --- |
| [Snapshot metrics](results/standard/snapshot_metrics.csv) and [layout counts](results/standard/snapshot_layout_counts.csv) | Throughput, loss, initial collisions, half-duplex losses and transmissions per delivery. The counts retain seed, condition, layout and policy. |
| [Queue counts](results/standard/queue_episode_counts.csv) and [frame-size sweep](results/standard/queue_by_frame_size_and_importance.csv) | Arrivals, deliveries, drops and delay counts by episode, plus queue sizes by importance for the separate sweep. |
| [Training history](results/standard/training_history.csv), [lambda history](results/standard/lambda_training_history.csv) and [node probabilities](results/standard/example_node_lambdas.csv) | Training and validation error, probability changes during training, and example decisions from the DNN and graph refinement. |
| [Seed 17 weights](results/standard/policy_seed_17.pt) and [seed 73 weights](results/standard/policy_seed_73.pt) | Trained models from the saved run. Their architecture is defined in the notebook. |
| [Episode arrays](results/standard/example_episode_plots.npz) and [slot trace](results/standard/slot_trace.csv) | Observations underlying the transmission, activity and collision views. |
| [Delivery and throughput](results/standard/delivery_and_throughput.png), [training and slot trace](results/standard/training_and_slot_trace.png) and [simulation figures](results/standard/D2D_Simulation_Plots.pdf) | The main study charts and the seven plot families from the original notebook. Each figure also has an individual PNG. |
