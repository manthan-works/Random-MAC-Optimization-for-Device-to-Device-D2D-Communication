"""Build the two-column paper's black-and-white vector figures.

Run from the repository root with
    python paper/analysis/column_figures.py results/advanced/d2d_advanced_standard_hqqh_ix5

The two conceptual drawings illustrate the receiver and the model in
advanced_study/{radio,policies}.py. All numeric plots use the original
estimate files. Coordinates in the drawings are typographical points.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
GNN, MATCHED, QUEUE = "Delivery DNN + GNN", "Capacity-matched DNN", "Queue DNN + GNN"
INK, PAPER_WHITE = "black", "white"
# Use the STIX fonts packaged with Matplotlib for reproducible serif labels.
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 9,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.facecolor": PAPER_WHITE,
        "savefig.facecolor": PAPER_WHITE,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "lines.solid_capstyle": "butt",
        "lines.scale_dashes": False,
    }
)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def values(rows, fields=("difference", "low", "high")):
    mid, low, high = np.array([[float(row[k]) for row in rows] for k in fields])
    assert np.all((low <= mid) & (mid <= high))
    return mid, low, high


def canvas(w, h):
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, size=9, bold=False, ha="center", **kwargs):
    return ax.text(
        x, y, s, size=size, ha=ha, va="center",
        weight="bold" if bold else "normal", **kwargs,
    )


def line(ax, x, y, lw=0.6, **kwargs):
    ax.plot(x, y, color=INK, lw=lw, **kwargs)


def arrow(ax, a, b):
    ax.add_patch(
        FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=7.8, lw=0.8, color=INK,
            shrinkA=0, shrinkB=0, zorder=4,
        )
    )


def box(ax, x, y, w, h, fill=False, lw=0.7):
    ax.add_patch(
        Rectangle(
            (x, y), w, h, facecolor=INK if fill else PAPER_WHITE,
            edgecolor=INK, linewidth=lw,
        )
    )


def receiver():
    fig, ax = canvas(252, 105)
    # Eight equal-width slots. Letters keep device identities explicit in print.
    left, step, top, height = 51, 25, 13, 15
    x = left + step * (np.arange(8) + 0.5)
    label(ax, 1, 6, "Slot", 9, True, "left")
    for j, xx in enumerate(x, start=1):
        label(ax, xx, 6, str(j), 9)
    for row, (name, ch, slots) in enumerate(
        [("Sender", "S", [1, 3]), ("Interferer", "I", [1, 2]), ("Receiver", "R", [3, 6])]
    ):
        y = top + (row + 0.5) * height
        label(ax, 1, y, name, 9, False, "left")
        for j in slots:
            # Keep a white gutter where adjacent transmissions share a boundary.
            xx = x[j - 1]
            box(ax, xx - step / 2 + 0.9, y - height / 2 + 0.9, step - 1.8, height - 1.8, True, 0)
            label(ax, xx, y, ch, 9, True, color=PAPER_WHITE)
    for j in range(9):
        xx = left + step * j
        line(ax, [xx, xx], [top, top + 3 * height], 0.5)
    for j in range(4):
        y = top + j * height
        line(ax, [left, 251], [y, y], 0.5)
    label(ax, 1, 67, "Heard at R", 8.9, True, "left")
    for xx, heard in zip(x, ("S + I", "I", "Miss", "Idle", "Idle", "Miss", "Idle", "Idle")):
        label(ax, xx, 67, heard, 8.4, heard in ("I", "S + I"),
              style="italic" if heard == "Miss" else "normal")
    line(ax, [1, 251], [76, 76], 0.7)
    for x0, action, slot in [(36, "Decode I", 2), (126, "Subtract I", 1), (216, "Recover S", 1)]:
        label(ax, x0, 86, action, 9.2, True)
        label(ax, x0, 98, f"Slot {slot}", 8.5)
    arrow(ax, (61, 91), (97, 91))
    arrow(ax, (154, 91), (188, 91))
    return fig


def policy():
    # The graph correction is added to the local scores before sampling.
    fig, ax = canvas(252, 129)

    def stage(x, y, w, title, sub):
        box(ax, x, y, w, 28)
        label(ax, x + w / 2, y + 8.5, title, 8.9, True)
        label(ax, x + w / 2, y + 20, sub, 8.6)

    stage(1, 2, 55, "Inputs", r"9 features $x_i$")
    stage(73, 2, 59, "Local DNN", r"6 scores $s_i$")
    arrow(ax, (56, 16), (72, 16))
    arrow(ax, (132, 16), (165, 16))
    ax.add_patch(Circle((174, 16), 7.8, ec=INK, fc=PAPER_WHITE, lw=0.8))
    line(ax, [170, 178], [16, 16], 0.9)
    line(ax, [174, 174], [12, 20], 0.9)
    arrow(ax, (182, 16), (197, 16))
    stage(198, 2, 53, "Rule mix", r"$\alpha_i B$")
    for xx in (28.5, 102.5):
        arrow(ax, (xx, 30), (xx, 46))
    stage(1, 47, 131, "Device embedding", r"$[x_i,s_i]\,\rightarrow\, h_i^{(0)}$    (48 units)")
    arrow(ax, (66.5, 75), (66.5, 87))
    box(ax, 1, 88, 131, 39)
    pts = [(10, 107), (28, 108), (43, 99), (43, 118), (22, 96), (14, 119)]
    for u, v in [(0, 1), (1, 2), (1, 3), (1, 4), (1, 5), (0, 4), (0, 5), (2, 3), (4, 2)]:
        line(ax, *zip(pts[u], pts[v]), lw=1.5 if (u, v) == (1, 2) else 0.6)
    for k, (a, b) in enumerate(pts):
        peer_pair = k in (1, 2)
        ax.add_patch(
            Circle((a, b), 5.6 if peer_pair else 2.5,
                   fc=INK if peer_pair else PAPER_WHITE, ec=INK, lw=0.7, zorder=3)
        )
    label(ax, 28, 108, "i", 8.7, True, color=PAPER_WHITE, zorder=5)
    label(ax, 43, 99, "r", 8.7, True, color=PAPER_WHITE, zorder=5)
    label(ax, 90, 101, "Two rounds", 8.9, True)
    label(ax, 90, 114, "Weighted mean", 8.6)
    arrow(ax, (132, 107), (146, 107))
    stage(147, 93, 54, "Readout", r"$h_i^{(2)}, h_r^{(2)}$")
    arrow(ax, (174, 93), (174, 24.5))
    label(ax, 166, 58, "Correction", 8.7, rotation=90)
    arrow(ax, (224.5, 30), (224.5, 46))
    stage(198, 47, 53, "Draw", r"Copies $D_i$")
    arrow(ax, (224.5, 75), (224.5, 88))
    # A single example draw. Each black cell denotes one occupied slot.
    for j in range(20):
        box(ax, 211 + 7 * (j % 4), 91 + 7 * (j // 4), 5.4, 5.4, j in (0, 7, 17), 0.48)
    label(ax, 245, 107.5, "20 slots", 8.5, rotation=90)
    return fig


def signed(x, places=3):
    return f"{x:+.{places}f}".replace("-", "−")


def paired(summary):
    rows = records(summary / "snapshot_effects.csv")
    methods = {
        MATCHED: "Matched DNN",
        "Delivery DNN": "Local DNN",
        "Shuffled-edge GNN": "Shuffled GNN",
        "Mix 2/4": "Mix 2/4",
        "Load-adaptive fixed": "Load lookup",
        "Contention heuristic": "Contention rule",
    }
    fig, ax = canvas(252, 156)
    left, right = 69, 181

    def xpos(pp):
        return left + (pp + 0.6) * (right - left)

    for j, method in enumerate(methods.values()):
        label(ax, 1, 27 + 18 * j, method, 8.8, j == 0, "left")
    label(ax, 1, 9, "Comparator", 9.1, True, "left")
    label(ax, 125, 9, "Difference (pp)", 9.1, True)
    line(ax, [0, 252], [17, 17], 0.7)
    line(ax, [0, 252], [126, 126], 0.7)
    line(ax, [xpos(0)] * 2, [17, 126], 0.6, ls=(0, (3, 2)))
    for tick in (-0.6, -0.3, 0, 0.3):
        x = xpos(tick)
        line(ax, [x, x], [126, 128.5], 0.6)
        label(ax, x, 134, "0" if tick == 0 else f"{tick:.1f}".replace("-", "−"), 8.3)
    for group, offset, marker, numx, head in [
        ("original", -3.5, "o", 201, "480"),
        ("follow-up", 3.5, "D", 235, "1,440"),
    ]:
        data = {
            r["reference"]: r
            for r in rows
            if r["panel"] == group and r["policy"] == GNN and r["metric"] == "delivery_pp"
        }
        v, lo, hi = values([data[k] for k in methods])
        assert min(lo) > -0.6 and max(hi) < 0.4

        def dot(x, y):
            ax.plot(
                x, y, marker=marker, ms=4.2 if marker == "o" else 3.7,
                mfc=INK if marker == "o" else PAPER_WHITE, mec=INK,
                mew=0.9, linestyle="none", zorder=4,
            )

        dot(numx - 11, 9)
        label(ax, numx + 4.5, 9, head, 8.7, True)
        for j, (m, a, b) in enumerate(zip(v, lo, hi)):
            y = 27 + j * 18 + offset
            line(ax, [xpos(a), xpos(b)], [y, y], 0.85)
            for xx in (xpos(a), xpos(b)):
                line(ax, [xx, xx], [y - 1.85, y + 1.85], 0.8)
            dot(xpos(m), y)
            label(ax, numx, 27 + j * 18, signed(m), 8.6, j == 0)
    label(ax, 81, 148, "Favours comparator", 8.5, ha="right")
    arrow(ax, (132, 148), (86, 148))
    arrow(ax, (140, 148), (189, 148))
    label(ax, 194, 148, "Favours GNN", 8.5, ha="left")
    return fig


def conditions(source):
    rows = [
        r
        for r in records(source / "paired_by_condition.csv")
        if r["policy"] == GNN and r["reference"] == MATCHED and r["scenario"] == "snapshot"
    ]
    assert len(rows) == 12
    fig, base = canvas(252, 122)
    for i, (n, m) in enumerate([(20, 20), (60, 20), (60, 50)]):
        sub = sorted(
            [r for r in rows if (int(r["nodes"]), int(r["frame_slots"])) == (n, m)],
            key=lambda r: float(r["load"]),
        )
        loads = [float(r["load"]) for r in sub]
        assert loads == [0.3, 0.6, 0.8, 1.0]
        v, lo, hi = values(sub, ("delivery_gain_pp", "low_pp", "high_pp"))
        assert min(lo) > -2 and max(hi) < 2.4 and np.all((lo < 0) & (hi > 0))
        x = 28 + 76 * i
        label(base, x + 35, 6, f"{n} devices", 9, True)
        label(base, x + 35, 16.5, f"{m} slots", 8.7)
        ax = fig.add_axes([x / 252, 29 / 122, 70 / 252, 70 / 122])
        ax.set(ylim=(-2, 2.4), xlim=(-0.48, 3.48), yticks=[-2, -1, 0, 1, 2])
        ax.set_xticks(range(4), [f"{g:.1f}" for g in loads])
        ax.axhline(0, color=INK, lw=0.6, ls=(0, (3, 2)))
        ax.errorbar(
            range(4), v, yerr=(v - lo, hi - v), fmt="o", capsize=2.7,
            color=INK, ms=4.2, elinewidth=0.95, mew=0.85,
        )
        ax.tick_params(labelsize=8.4, labelleft=i == 0)
        if i:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False)
    label(base, 5, 58, "Difference (pp)", 9, rotation=90)
    label(base, 139, 116, "Offered packets per slot", 9)
    return fig


def queues(summary):
    rates = {
        r["policy"]: r for r in records(summary / "queue_rates.csv") if r["panel"] == "follow-up"
    }
    t = np.arange(50, 301, 50)
    keys = [f"by_{k}_pp" for k in t]
    data = {
        name: np.array([float(rates[name][k]) for k in keys])
        for name in (QUEUE, "Mix 1/8", "Mix 2/4")
    }
    assert all(np.all(np.diff(y) >= 0) for y in data.values())
    effects = {
        r["metric"]: r
        for r in records(summary / "queue_effects.csv")
        if r["panel"] == "follow-up" and r["policy"] == QUEUE and r["reference"] == "Mix 1/8"
    }
    v, lo, hi = values([effects[k] for k in keys])
    np.testing.assert_allclose(v, data[QUEUE] - data["Mix 1/8"], atol=1e-10)
    fig, base = canvas(516, 148)
    a = fig.add_axes([26 / 516, 29 / 148, 219 / 516, 96 / 148])
    b = fig.add_axes([290 / 516, 29 / 148, 221 / 516, 96 / 148])
    for j, (ax, title) in enumerate(
        [(a, "(a)  Arrivals delivered (%)"), (b, "(b)  Queue GNN minus Mix 1/8 (pp)")]
    ):
        label(base, 135 + j * 265, 7, title, 10.2, True)
        ax.set(xlim=(30, 320), xticks=t, xlabel="Elapsed slots")
        ax.tick_params(labelsize=8.8)
    a.set(ylim=(45, 101), yticks=[50, 60, 70, 80, 90, 100])
    # The hollow square surrounds the smaller GNN point where the rates coincide.
    # Draw the traces first so that no line obscures the nested markers.
    styles = [
        (QUEUE, "Queue GNN", "o", "-", 3.1, INK),
        ("Mix 2/4", "Mix 2/4", "s", (0, (1.5, 1.8)), 6.4, PAPER_WHITE),
        ("Mix 1/8", "Mix 1/8", "^", (0, (5.4, 2.5)), 5.6, INK),
    ]
    for name, _, _, style, _, _ in styles:
        a.plot(t, data[name], ls=style, lw=0.95, color=INK)
    for name, _, mark, _, size, fill in reversed(styles):
        a.plot(t, data[name], marker=mark, ms=size, mew=0.9, mfc=fill,
               color=INK, ls="none", zorder=3)
    # The three curves meet within 1.2 pp at the third observation. Print
    # those values in the key so they remain legible without shifting points.
    label(a, 193, 70.8, "Policy", 8.7, True, "left")
    label(a, 309, 70.8, "By 150 slots", 8.7, True, "right")
    line(a, [155, 310], [67.7, 67.7], 0.55)
    for y, (name, legend, mark, style, size, fill) in zip((63, 56.4, 49.8), styles):
        line(a, [156, 185], [y, y], 0.95, ls=style)
        a.plot(170.5, y, marker=mark, ms=size, mew=0.9, mfc=fill,
               color=INK, ls="none", zorder=3)
        label(a, 193, y, legend, 8.7, ha="left")
        label(a, 309, y, f"{float(rates[name]['by_150_pp']):.2f}%", 8.7, ha="right")
    b.set(ylim=(-15, 31), yticks=[-10, 0, 10, 20, 30])
    b.axhline(0, color=INK, lw=0.65, ls=(0, (3, 2)))
    assert min(lo) > -11 and max(hi) < 26
    for x, mid, low, high in zip(t, v, lo, hi):
        b.errorbar(
            x, mid, yerr=[[mid - low], [high - mid]], fmt="o", ms=4.3,
            capsize=3.5, elinewidth=1.05, mew=0.95, color=INK,
        )
        y = high + 3.2 if mid >= 0 else low - 3.2
        label(b, x, y, signed(mid, 2), 8.6, True)
    label(b, 311, 24, "Favours queue GNN", 8.6, ha="right")
    label(b, 40, -8.1, "Favours Mix 1/8", 8.6, ha="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--summary", type=Path, default=PAPER / "estimates")
    parser.add_argument("--out", type=Path, default=PAPER / "overleaf/figures")
    parser.add_argument(
        "--preview", type=Path, help="Optional directory for high-resolution PNG copies"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    charts = {
        "receiver": receiver(),
        "policy": policy(),
        "paired": paired(args.summary),
        "conditions": conditions(args.source),
        "queues": queues(args.summary),
    }
    for name, fig in charts.items():
        fig.savefig(args.out / (name + ".pdf"), metadata={"Title": name, "CreationDate": None})
        if args.preview:
            fig.savefig(args.preview / (name + ".png"), dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
