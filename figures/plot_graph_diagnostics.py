"""Draw a paper figure from the six-seed graph_diagnostics.csv without retraining."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

LABELS = {
    "gnn": "Full GNN",
    "capacity": "Capacity-matched DNN",
    "shuffled": "Shuffled edges",
    "no_edges": "No edges",
    "peer_only": "Peer only",
    "neighbour_only": "Neighbour only",
    "delivery_dnn": "Delivery DNN",
}


def load_panel(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    panel = {(r["model_key"], int(r["seed"])): r for r in rows}
    seeds = sorted({s for _, s in panel})
    expected = {(model, seed) for model in LABELS for seed in seeds}
    if len(seeds) != 6 or set(panel) != expected or len(rows) != len(expected):
        raise ValueError("Expected one row per policy and seed from the six-seed standard run.")
    for row in rows:
        if int(row["step_zero_selected"]) != int(int(row["selected_step"]) == 0):
            raise ValueError("Inconsistent checkpoint fields")
    return panel, seeds


def draw(panel, seeds):
    ink, muted, rule = "#142c40", "#4f6376", "#ced9e1"
    blues = LinearSegmentedColormap.from_list("schedules", ["#f2f6fb", "#9fc7eb", "#164e89"])
    gains = LinearSegmentedColormap.from_list("delivery", ["#95360b", "#f5c699", "#f4f6f7",
                                                          "#8cd1c4", "#00594e"])
    limit = max(abs(float(r["probe_delivery_gain_pp"])) for r in panel.values()) or 1
    fig = plt.figure(figsize=(12, 5.65), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(565, 0))
    ax.axis("off")

    def text(x, y, label, size=10, color=ink, bold=False, align="left"):
        ax.text(x, y, label, ha=align, va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def line(x0, x1, y):
        ax.plot([x0, x1], [y, y], color=rule, lw=.7)

    def cell(x, y, value, color):
        ax.add_patch(Rectangle((x - 30, y - 19), 60, 38, color=color, lw=0))
        # Choose dark or white text using the relative luminance of the tile.
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in color[:3]]
        lum = sum(v * w for v, w in zip(linear, (.2126, .7152, .0722)))
        text(x, y, value, 10, "white" if lum < .18 else "#030a11", align="center")

    text(24, 34, "Graph refinement across six training seeds", 17, bold=True)
    text(25, 67, "One fixed frame   ·   60 devices   ·   40 active senders   ·   50 slots", 10.5, muted)
    line(25, 1175, 91)
    x_a, x_b, x_c = 215, 610, 1005
    for x, label in [(x_a, "A   Schedules changed (%)"), (x_b, "B   Delivery change (pp)"),
                     (x_c, "C   Step 0 selected")]:
        text(x, 119, label, 11, bold=True)
    text(25, 149, "Policy", 9.5, muted, True)
    text(196, 149, "Seed", 9, muted, align="right")
    for start in (x_a, x_b):
        for col, seed in enumerate(seeds):
            text(start + 31 + 62 * col, 149, str(seed), 9, muted, align="center")
    for x, label in [(1044, "Runs"), (1131, "Seed")]:
        text(x, 149, label, 9, muted, align="center")

    for i, (key, label) in enumerate(LABELS.items()):
        y = 185 + 40 * i
        text(25, y, label, 9.5, bold=(key == "gnn"))
        zeros = []
        for j, seed in enumerate(seeds):
            row = panel[key, seed]
            changed = float(row["schedule_changed_fraction"])
            gain = float(row["probe_delivery_gain_pp"])
            cell(x_a + 31 + 62 * j, y, f"{100 * changed:.1f}", blues(changed))
            signed = f"{gain:+.1f}".replace("-", "−") if gain else "0.0"
            cell(x_b + 31 + 62 * j, y, signed, gains(.5 + gain / (2 * limit)))
            if int(row["step_zero_selected"]):
                zeros.append(seed)
        if zeros:
            ax.add_patch(Rectangle((x_c, y - 19), 170, 38, color="#fff0d5", lw=0))
        color = "#853e09" if zeros else muted
        text(1044, y, f"{len(zeros)} / {len(seeds)}", 10, color, bool(zeros), "center")
        zero_label = ", ".join(map(str, zeros)) if len(zeros) <= 2 else "Multiple"
        text(1131, y, zero_label or "—", 9.5, color, bool(zeros), "center")

    line(25, 1175, 465)
    text(25, 489, "A–B", 9.5, bold=True)
    text(73, 489, "Compare each policy with its own local DNN on this frame. The Delivery DNN is its own reference.", 9.5, muted)
    text(73, 513, "Column A counts active senders whose schedules changed. In B, one extra delivery adds 2.5 percentage points (pp).", 9.5, muted)
    text(25, 538, "C", 9.5, bold=True)
    text(73, 538, "Step 0 means validation retained the weights from before snapshot REINFORCE training.", 9.5, muted)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the standard graph_diagnostics.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        figure = draw(*load_panel(args.csv))
        for ext in ("png", "pdf"):
            figure.savefig(args.out / f"graph_diagnostics.{ext}", dpi=300)
        plt.close(figure)
