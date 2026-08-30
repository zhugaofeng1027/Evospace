from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

BLUE = "#DCEEFF"
BLUE_EDGE = "#1769AA"
BLUE_DARK = "#0D3B66"
PURPLE = "#E8D8FF"
PURPLE_2 = "#D8BCFF"
PURPLE_EDGE = "#7135B8"
ORANGE = "#FFE0BF"
ORANGE_2 = "#FFC98F"
ORANGE_EDGE = "#E66A00"
GREEN = "#D9F3DF"
GREEN_EDGE = "#16823B"
GRAY = "#F2F5F7"
GRAY_EDGE = "#718292"
WHITE = "#FFFFFF"
INK = "#17324D"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "svg.fonttype": "none",
    }
)

fig, ax = plt.subplots(figsize=(17.2, 8.8), dpi=220)
ax.set_xlim(0, 17.2)
ax.set_ylim(0, 8.8)
ax.axis("off")


def rounded(x, y, w, h, fc, ec, lw=2.0, radius=0.13, alpha=1.0, z=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def panel(x, y, w, h, label, fc, ec, label_w):
    rounded(x, y, w, h, fc, ec, lw=2.4, radius=0.19, alpha=0.58, z=0)
    rounded(x + 0.18, y + h - 0.28, label_w, 0.45, ec, ec, lw=0, radius=0.19, z=4)
    ax.text(
        x + 0.18 + label_w / 2,
        y + h - 0.055,
        label,
        ha="center",
        va="center",
        color=WHITE,
        fontsize=14.2,
        fontweight="bold",
        zorder=5,
    )


def box(x, y, w, h, title, body, fc, ec, title_fs=10.5, body_fs=9.0, lw=2.0):
    rounded(x, y, w, h, fc, ec, lw=lw, radius=0.11, z=3)
    ax.text(
        x + w / 2,
        y + h - 0.23,
        title,
        ha="center",
        va="top",
        color=ec,
        fontsize=title_fs,
        fontweight="bold",
        linespacing=1.04,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.42,
        body,
        ha="center",
        va="center",
        color=INK,
        fontsize=body_fs,
        linespacing=1.18,
        zorder=4,
    )


def mini(x, y, w, h, text, fc, ec, fs=8.4, weight="bold", lw=1.4):
    rounded(x, y, w, h, fc, ec, lw=lw, radius=0.07, z=5)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color=INK,
        fontsize=fs,
        fontweight=weight,
        linespacing=1.06,
        zorder=6,
    )


def arrow(x1, y1, x2, y2, color=BLUE_DARK, rad=0.0, lw=2.1, scale=14, z=2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            zorder=z,
        )
    )


def pill(x, y, w, text, fc, ec, fs=8.5):
    rounded(x, y, w, 0.34, fc, ec, lw=1.25, radius=0.16, z=7)
    ax.text(
        x + w / 2,
        y + 0.17,
        text,
        ha="center",
        va="center",
        color=ec,
        fontsize=fs,
        fontweight="bold",
        zorder=8,
    )


# Two directly comparable scopes.
panel(0.35, 0.50, 6.25, 7.72, "EvolveMem", BLUE, BLUE_EDGE, 1.90)
panel(6.92, 0.50, 9.93, 7.72, "Our Method", PURPLE, PURPLE_EDGE, 2.25)

pill(1.54, 7.47, 3.86, "Fixed global action scope", BLUE, BLUE_EDGE, 9.3)
pill(9.42, 7.47, 4.94, "Self-evolving cluster action scope", PURPLE, PURPLE_EDGE, 9.3)

# Left: intentionally compact EvolveMem baseline.
box(0.75, 5.80, 1.50, 1.12, "Memory + Queries", "current state", BLUE, BLUE_EDGE, 9.5, 8.5)
box(2.55, 5.80, 1.50, 1.12, "Evaluate", "retrieve / answer\nToken-F1", BLUE, BLUE_EDGE, 9.5, 8.2)
box(4.35, 5.80, 1.78, 1.12, "Failure Diagnosis", "state + errors", BLUE, BLUE_EDGE, 9.5, 8.4)
arrow(2.25, 6.36, 2.55, 6.36)
arrow(4.05, 6.36, 4.35, 6.36)

box(
    1.10,
    3.56,
    4.75,
    1.55,
    "TODO + Cookbook Recipe Selector",
    "native opportunity / capability priority\nselect one action for the whole query set",
    BLUE,
    BLUE_EDGE,
    11.0,
    9.1,
    2.4,
)
arrow(5.24, 5.80, 4.72, 5.11, BLUE_DARK, rad=0.10)

mini(1.27, 2.40, 1.33, 0.62, "Query 1", GRAY, GRAY_EDGE, 8.6)
mini(2.83, 2.40, 1.33, 0.62, "Query 2", GRAY, GRAY_EDGE, 8.6)
mini(4.39, 2.40, 1.33, 0.62, "Query N", GRAY, GRAY_EDGE, 8.6)
mini(2.03, 1.36, 2.95, 0.62, "one global memory / config", BLUE, BLUE_EDGE, 9.0)
arrow(3.47, 3.56, 3.47, 3.07, BLUE_DARK)
arrow(1.94, 3.07, 2.75, 1.98, BLUE_DARK, rad=-0.07, lw=1.6, scale=11)
arrow(3.49, 3.07, 3.49, 1.98, BLUE_DARK, lw=1.6, scale=11)
arrow(5.05, 3.07, 4.22, 1.98, BLUE_DARK, rad=0.07, lw=1.6, scale=11)
pill(1.35, 0.76, 4.25, "cluster heterogeneity is averaged out", GRAY, GRAY_EDGE, 8.7)

# Right: shared backbone is deliberately quiet.
box(7.30, 5.92, 1.62, 1.02, "Memory + Queries", "same initial state", BLUE, BLUE_EDGE, 9.3, 8.0)
box(9.17, 5.92, 1.62, 1.02, "Evaluate", "same feedback", BLUE, BLUE_EDGE, 9.3, 8.0)
box(11.04, 5.92, 1.80, 1.02, "Native Selector", "TODO + cookbook", BLUE, BLUE_EDGE, 9.3, 8.0)
arrow(8.92, 6.43, 9.17, 6.43)
arrow(10.79, 6.43, 11.04, 6.43)

# Cluster mechanism: the visual and conceptual center of the comparison.
rounded(7.28, 2.13, 9.14, 3.28, ORANGE, ORANGE_EDGE, lw=2.8, radius=0.15, z=2)
ax.text(
    11.85,
    5.14,
    "Core: Cluster-Routed Action and Configuration",
    ha="center",
    va="top",
    color=ORANGE_EDGE,
    fontsize=12.0,
    fontweight="bold",
    zorder=4,
)

box(
    7.55,
    3.02,
    2.18,
    1.62,
    "1. Self-Evolving\nCluster Bank",
    "start from global\naction-response split / merge\nobservable query posterior",
    PURPLE,
    PURPLE_EDGE,
    9.8,
    7.9,
    2.2,
)
box(
    9.94,
    3.02,
    2.48,
    1.62,
    "2. Cluster-Conditional\nPriority",
    "native priority + effect(c, a)\nLCB / shrinkage\nnew-action feature transfer",
    ORANGE_2,
    ORANGE_EDGE,
    9.8,
    7.9,
    2.2,
)
box(
    12.63,
    3.02,
    3.50,
    1.62,
    "3. Query Router + Override Bank",
    "C_q = C_global + override(cluster)\nhigh confidence: routed config\nlow confidence: global fallback",
    PURPLE,
    PURPLE_EDGE,
    9.8,
    7.9,
    2.2,
)
arrow(9.73, 3.83, 9.94, 3.83, PURPLE_EDGE, lw=1.8, scale=12, z=5)
arrow(12.42, 3.83, 12.63, 3.83, ORANGE_EDGE, lw=1.8, scale=12, z=5)

pill(7.64, 2.42, 2.28, "dynamic cluster structure", PURPLE, PURPLE_EDGE, 7.9)
pill(10.10, 2.42, 2.44, "explore + causal control", GREEN, GREEN_EDGE, 7.9)
pill(12.72, 2.42, 3.30, "per-cluster keep-best rollback", ORANGE, ORANGE_EDGE, 7.9)

# Native evidence enters the cluster priority model instead of being replaced.
arrow(11.94, 5.92, 11.18, 4.64, BLUE_EDGE, rad=0.10, lw=2.2)
arrow(8.11, 5.92, 8.55, 4.64, PURPLE_EDGE, rad=-0.05, lw=2.2)

# Show differentiated execution, the key change in decision granularity.
mini(7.78, 1.18, 2.42, 0.62, "Cluster A queries  ->  Config A", PURPLE, PURPLE_EDGE, 8.0)
mini(10.56, 1.18, 2.42, 0.62, "Cluster B queries  ->  Config B", PURPLE, PURPLE_EDGE, 8.0)
mini(13.34, 1.18, 2.62, 0.62, "Uncertain  ->  Global fallback", BLUE, BLUE_EDGE, 8.0)
arrow(8.99, 2.13, 8.99, 1.80, PURPLE_EDGE, lw=1.7, scale=11)
arrow(11.77, 2.13, 11.77, 1.80, PURPLE_EDGE, lw=1.7, scale=11)
arrow(14.65, 2.13, 14.65, 1.80, BLUE_EDGE, lw=1.7, scale=11)

pill(9.12, 0.73, 5.64, "conditional information changes per-query execution", GREEN, GREEN_EDGE, 8.7)

# Compact legend.
mini(0.60, 8.35, 1.62, 0.30, "blue: shared / reused", BLUE, BLUE_EDGE, 7.5)
mini(2.38, 8.35, 1.92, 0.30, "purple / orange: ours", PURPLE, PURPLE_EDGE, 7.5)
mini(4.46, 8.35, 1.50, 0.30, "green: safeguards", GREEN, GREEN_EDGE, 7.5)

for ext in ("png", "pdf", "svg"):
    fig.savefig(
        OUT / f"evolvemem_vs_cluster_framework.{ext}",
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

print(OUT / "evolvemem_vs_cluster_framework.png")
