"""Regenerate the manuscript figures from the paired estimates and the original run."""

from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9DAEB7",
        "axes.labelcolor": "#193449",
        "text.color": "#193449",
        "xtick.color": "#344C5C",
        "ytick.color": "#344C5C",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.55,
        "axes.labelsize": 9.2,
    }
)
teal, navy, rust, slate, grid = "#00786F", "#173A55", "#B0471F", "#51677A", "#D9E0E4"
G = "Delivery DNN + GNN"
C = "Capacity-matched DNN"
Q = "Queue DNN + GNN"
K = "Queue capacity DNN"


def data(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def export(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(
            out / (name + "." + ext),
            dpi=350,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.045,
        )
    plt.close(fig)


def radio_example():
    # R misses S in slot 3. I is a singleton in slot 2 and can be cancelled in slot 1.
    fig, ax = plt.subplots(figsize=(6.4, 1.85))
    ax.set(xlim=(-1.85, 8.45), ylim=(-0.85, 3.88))
    ax.set_axis_off()
    for j in range(8):
        ax.text(j + 0.5, 3.53, str(j + 1), ha="center", va="center", color=slate)
    for i, name in enumerate(("Sender S", "Interferer I", "Receiver R")):
        ax.text(-0.17, 2.6 - i, name, ha="right", va="center", weight="bold")
        for j in range(8):
            ax.add_patch(Rectangle((j + 0.025, 2.21 - i), 0.95, 0.78, facecolor="#F1F4F5", lw=0))
    for i, cols, colour, ch in [
        (0, [0, 2], teal, "S"),
        (1, [0, 1], navy, "I"),
        (2, [2, 5], rust, "R"),
    ]:
        for col in cols:
            ax.add_patch(Rectangle((col + 0.025, 2.21 - i), 0.95, 0.78, facecolor=colour, lw=0))
            ax.text(col + 0.5, 2.6 - i, ch, color="white", ha="center", va="center", weight="bold")
    ax.text(-0.17, 3.53, "Slot", ha="right", va="center", color=slate)
    ax.text(-0.17, -0.28, "Heard at R", ha="right", va="center", color=slate)
    for j, ch in enumerate(["S + I", "I", "Deaf", "Idle", "Idle", "Deaf", "Idle", "Idle"]):
        ax.text(
            j + 0.5,
            -0.28,
            ch,
            ha="center",
            va="center",
            fontsize=8.8,
            color=rust if ch == "Deaf" else (slate if ch == "Idle" else navy),
        )
    export(fig, "receiver")


def paired():
    records = data(summary / "snapshot_effects.csv")
    labels = {
        C: "Matched DNN",
        "Delivery DNN": "Local DNN",
        "Shuffled-edge GNN": "Shuffled GNN",
        "Mix 2/4": "Mix 2/4",
        "Load-adaptive fixed": "Load lookup",
        "Contention heuristic": "Contention rule",
    }
    fig, ax = plt.subplots(figsize=(5.65, 2.93))
    ax.axvline(0, color=slate, lw=0.9)
    y = np.arange(len(labels))[::-1]
    for group, offset, marker, color, tag in [
        ("original", 0.145, "o", navy, "Original (480 layouts)"),
        ("follow-up", -0.145, "D", teal, "Follow-up (1,440 layouts)"),
    ]:
        r = {x["reference"]: x for x in records if x["panel"] == group}
        val, lo, hi = [
            np.array([float(r[k][f]) for k in labels]) for f in ("difference", "low", "high")
        ]
        ax.errorbar(
            val,
            y + offset,
            xerr=[val - lo, hi - val],
            fmt=marker,
            ms=4.6,
            capsize=2.25,
            elinewidth=1.35,
            color=color,
            mfc=color if marker == "o" else "white",
            mew=1.05,
            label=tag,
        )
    ax.grid(axis="x", color=grid, lw=0.55)
    ax.set_yticks(y, labels.values())
    ax.set_xlabel("Full GNN minus comparator (percentage points)", labelpad=6)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_ylim(-0.57, len(labels) - 0.43)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.47, 1.005), fontsize=8.6)
    export(fig, "paired")


def regimes():
    rows = [
        r
        for r in data(source / "paired_by_condition.csv")
        if r["policy"] == G and r["reference"] == C and r["scenario"] == "snapshot"
    ]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.4, 2.18))
    for ax, (n, m) in zip(axes, ((20, 20), (60, 20), (60, 50))):
        sub = [r for r in rows if (int(r["nodes"]), int(r["frame_slots"])) == (n, m)]
        v, l, h = [
            np.array([float(r[k]) for r in sub]) for k in ("delivery_gain_pp", "low_pp", "high_pp")
        ]
        ax.axhline(0, color=slate, lw=0.8)
        ax.errorbar(
            range(4), v, yerr=[v - l, h - v], color=navy, fmt="o", ms=4, elinewidth=1.1, capsize=3
        )
        ax.set_xticks(range(4), ["0.3", "0.6", "0.8", "1.0"])
        ax.set_xlim(-0.52, 3.52)
        ax.set_title(f"{n} devices, {m} slots", fontsize=9.2, weight="bold", pad=7)
        ax.grid(axis="y", color=grid, lw=0.5)
        ax.tick_params(axis="both", labelsize=8)
    axes[0].set_ylabel("Delivery difference (pp)")
    fig.supxlabel("Offered originals per slot", fontsize=9.3, y=-0.12)
    export(fig, "conditions")


def queues():
    r = {
        row["policy"]: row
        for row in data(summary / "queue_rates.csv")
        if row["panel"] == "follow-up"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.42, 2.72), gridspec_kw={"wspace": 0.34})
    t = np.arange(50, 301, 50)
    for name, label, col, marker in [
        (Q, "Queue GNN", navy, "o"),
        ("Mix 1/8", "Mix 1/8", rust, "s"),
        ("Mix 2/4", "Mix 2/4", teal, "^"),
    ]:
        y = [float(r[name][f"by_{k}_pp"]) for k in t]
        a.plot(t, y, marker=marker, color=col, label=label, ms=4.3, mfc="white", mew=1.1)
    a.set(xlabel="Elapsed slots", ylabel="All arrivals delivered (%)", xticks=t, ylim=(20, 101))
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("(a) Delivery by age", loc="left", weight="bold", fontsize=9.5, pad=7)
    rows = [
        r
        for r in data(summary / "queue_effects.csv")
        if r["panel"] == "follow-up"
        and r["reference"] == "Mix 1/8"
        and r["metric"].startswith("by_")
    ]
    v, l, h = [np.array([float(r[k]) for r in rows]) for k in ("difference", "low", "high")]
    b.axhline(0, color=slate, lw=0.8)
    b.errorbar(t, v, yerr=[v - l, h - v], color=navy, fmt="o", capsize=3, ms=4, elinewidth=1.2)
    b.set(xlabel="Elapsed slots", ylabel="Difference (pp)", xticks=t)
    b.set_title("(b) Queue GNN minus Mix 1/8", loc="left", weight="bold", fontsize=9.5, pad=7)
    for ax in (a, b):
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color=grid, lw=0.6)
    export(fig, "queues")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    p = parser.parse_args()
    source, summary, out = p.source, p.summary, p.out
    out.mkdir(parents=True, exist_ok=True)
    radio_example()
    paired()
    regimes()
    queues()
