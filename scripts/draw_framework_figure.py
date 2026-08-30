from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath


OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

BLUE = "#DCEEFF"
BLUE_2 = "#C9E4FF"
BLUE_EDGE = "#1769AA"
BLUE_DARK = "#0D3B66"
PURPLE = "#E8D8FF"
PURPLE_EDGE = "#7135B8"
ORANGE = "#FFE0BF"
ORANGE_2 = "#FFC98F"
ORANGE_EDGE = "#E66A00"
GREEN = "#D9F3DF"
GREEN_2 = "#C5EDCF"
GREEN_EDGE = "#16823B"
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

fig, ax = plt.subplots(figsize=(17.2, 10.2), dpi=220)
ax.set_xlim(0, 17.2)
ax.set_ylim(0, 10.2)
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


def panel(x, y, w, h, label, fc, ec, label_w, z=0):
    rounded(x, y, w, h, fc, ec, lw=2.2, radius=0.19, alpha=0.66, z=z)
    rounded(x + 0.12, y + h - 0.29, label_w, 0.43, ec, ec, lw=0, radius=0.19, z=z + 2)
    ax.text(
        x + 0.12 + label_w / 2,
        y + h - 0.075,
        label,
        ha="center",
        va="center",
        color=WHITE,
        fontsize=13.4,
        fontweight="bold",
        zorder=z + 3,
    )


def box(x, y, w, h, title, body, fc, ec, title_fs=10.4, body_fs=9.3, lw=2.0):
    rounded(x, y, w, h, fc, ec, lw=lw, radius=0.11, z=3)
    ax.text(
        x + w / 2,
        y + h - 0.25,
        title,
        ha="center",
        va="top",
        color=ec,
        fontsize=title_fs,
        fontweight="bold",
        linespacing=1.05,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.43,
        body,
        ha="center",
        va="center",
        color=INK,
        fontsize=body_fs,
        linespacing=1.22,
        zorder=4,
    )


def mini_box(x, y, w, h, text, fc, ec, fs=8.4, weight="bold"):
    rounded(x, y, w, h, fc, ec, lw=1.25, radius=0.07, z=5)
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


def arrow(x1, y1, x2, y2, color=BLUE_DARK, rad=0.0, lw=2.2, scale=15, z=2):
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


def path_arrow(points, color=BLUE_DARK, lw=2.2, scale=15, z=2):
    path = MplPath(
        points,
        [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1),
    )
    ax.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            joinstyle="round",
            capstyle="round",
            zorder=z,
        )
    )


def pill(x, y, w, text, fc, ec, fs=8.4):
    rounded(x, y, w, 0.32, fc, ec, lw=1.2, radius=0.15, z=6)
    ax.text(
        x + w / 2,
        y + 0.16,
        text,
        ha="center",
        va="center",
        color=ec,
        fontsize=fs,
        fontweight="bold",
        zorder=7,
    )


# Top: contribution modules.
panel(
    3.05,
    7.43,
    11.20,
    2.48,
    "Our Method: Cluster-Routed Self-Evolution",
    PURPLE,
    PURPLE_EDGE,
    4.95,
)
box(
    3.36,
    7.78,
    3.02,
    1.58,
    "Response-Based Cluster Bank",
    "Initialize as one global cluster\n(no teacher-cluster prior)\nfeedback-driven split / merge",
    PURPLE,
    PURPLE_EDGE,
    10.0,
    8.9,
)
box(
    6.58,
    7.78,
    3.28,
    1.58,
    "Cluster Action-Priority Model",
    "native TODO + cookbook priority\n+ cluster-conditional effect\nshrinkage, LCB, action features",
    ORANGE,
    ORANGE_EDGE,
    10.0,
    8.8,
)
box(
    10.06,
    7.78,
    3.87,
    1.58,
    "Cluster Override Bank",
    "C_c = C_global + override(c)\nwhitelisted retrieval / planning /\nverification axes; per-cluster rollback",
    PURPLE,
    PURPLE_EDGE,
    10.0,
    8.7,
)

# Middle: original EvolveMem path and the new routed execution block.
panel(0.38, 3.44, 16.42, 3.55, "Reused EvolveMem Backbone", BLUE, BLUE_EDGE, 3.42)

box(0.70, 4.46, 1.75, 1.45, "Memory State", "memory index\n+ query set", BLUE, BLUE_EDGE, 9.9, 9.0)
box(2.66, 4.46, 1.75, 1.45, "Round Evaluation", "retrieve + answer\nToken-F1", BLUE, BLUE_EDGE, 9.7, 9.0)
box(4.62, 4.46, 1.84, 1.45, "Failure Diagnosis", "state + failure\nsignals", BLUE, BLUE_EDGE, 9.7, 9.0)
box(
    6.68,
    4.29,
    2.42,
    1.80,
    "Native Action Selector",
    "TODO opportunities\n+ cookbook recipes\n-> ranked actions",
    BLUE_2,
    BLUE_EDGE,
    10.1,
    8.9,
    2.4,
)
pill(6.99, 4.40, 1.80, "updates C_global", BLUE, BLUE_EDGE, 8.1)

# New routing block sits inside the backbone because it intervenes at execution time.
rounded(9.33, 3.83, 4.62, 2.75, ORANGE, ORANGE_EDGE, lw=2.7, radius=0.14, z=3)
ax.text(
    11.64,
    6.29,
    "Cluster-Routed Configuration",
    ha="center",
    va="top",
    color=ORANGE_EDGE,
    fontsize=11.3,
    fontweight="bold",
    zorder=4,
)
mini_box(9.62, 5.38, 1.24, 0.55, "Query\nposterior", PURPLE, PURPLE_EDGE, 8.1)
mini_box(11.02, 5.38, 1.24, 0.55, "Confidence\ngate", PURPLE, PURPLE_EDGE, 8.1)
mini_box(12.42, 5.38, 1.24, 0.55, "Override\nselection", ORANGE_2, ORANGE_EDGE, 8.1)
arrow(10.86, 5.655, 11.02, 5.655, PURPLE_EDGE, lw=1.5, scale=11, z=6)
arrow(12.26, 5.655, 12.42, 5.655, ORANGE_EDGE, lw=1.5, scale=11, z=6)

mini_box(9.62, 4.54, 1.72, 0.53, "high confidence\nC_global + override(c)", PURPLE, PURPLE_EDGE, 7.7)
mini_box(11.55, 4.54, 1.72, 0.53, "low confidence\nfallback C_global", BLUE, BLUE_EDGE, 7.7)
mini_box(10.13, 3.99, 2.65, 0.35, "10% control + stratified exploration", GREEN, GREEN_EDGE, 7.7)
arrow(11.64, 5.38, 10.50, 5.07, PURPLE_EDGE, rad=0.05, lw=1.45, scale=10, z=6)
arrow(11.64, 5.38, 12.40, 5.07, BLUE_EDGE, rad=-0.05, lw=1.45, scale=10, z=6)

box(14.20, 4.46, 1.30, 1.45, "Execute", "one routed\nconfig / query", BLUE, BLUE_EDGE, 9.5, 8.4)
box(15.70, 4.46, 0.82, 1.45, "Next", "updated\nstate", BLUE, BLUE_EDGE, 9.2, 7.9)

arrow(2.45, 5.18, 2.66, 5.18)
arrow(4.41, 5.18, 4.62, 5.18)
arrow(6.46, 5.18, 6.68, 5.18)
arrow(9.10, 5.18, 9.33, 5.18, ORANGE_EDGE, lw=2.7)
arrow(13.95, 5.18, 14.20, 5.18, ORANGE_EDGE, lw=2.7)
arrow(15.50, 5.18, 15.70, 5.18)

# Contribution links into the routed execution block.
arrow(4.88, 7.78, 10.20, 5.94, PURPLE_EDGE, rad=-0.16, lw=2.2)
arrow(8.22, 7.78, 12.98, 5.94, ORANGE_EDGE, rad=-0.13, lw=2.2)
arrow(11.98, 7.78, 12.97, 6.57, PURPLE_EDGE, rad=0.08, lw=2.2)

# Bottom: a taller, non-overlapping feedback/evolution loop.
panel(0.38, 0.34, 14.64, 2.58, "Round Feedback and Cluster Evolution", GREEN, GREEN_EDGE, 4.30)
box(0.70, 0.82, 2.15, 1.40, "Per-Query Feedback", "score / response\nby routed snapshot", GREEN, GREEN_EDGE, 9.6, 8.7)
box(3.08, 0.82, 2.27, 1.40, "Outcome Ledger", "cluster + config + arm\naction + cache telemetry", GREEN, GREEN_EDGE, 9.6, 8.4)
box(5.58, 0.82, 2.48, 1.40, "Causal Uplift", "routed vs randomized control\nbootstrap CI by cluster", GREEN_2, GREEN_EDGE, 9.6, 8.3)
box(8.29, 0.82, 2.62, 1.40, "Cluster Evolution", "update profiles / posterior\npredictable split or merge", PURPLE, PURPLE_EDGE, 9.6, 8.3, 2.3)
box(11.14, 0.82, 3.50, 1.40, "Priority, Override and Rollback", "update conditional action priority\nkeep or revert each cluster override", ORANGE, ORANGE_EDGE, 9.5, 8.3, 2.3)

arrow(2.85, 1.52, 3.08, 1.52, GREEN_EDGE, lw=2.0)
arrow(5.35, 1.52, 5.58, 1.52, GREEN_EDGE, lw=2.0)
arrow(8.06, 1.52, 8.29, 1.52, GREEN_EDGE, lw=2.0)
arrow(10.91, 1.52, 11.14, 1.52, ORANGE_EDGE, lw=2.0)

# Feedback sources and the outer evolution loop. Routing these through the
# whitespace keeps the backbone readable at two-column paper scale.
path_arrow([(3.54, 4.46), (3.54, 3.15), (1.78, 3.15), (1.78, 2.22)], GREEN_EDGE, lw=2.0)
path_arrow([(14.85, 4.46), (14.85, 3.16), (4.22, 3.16), (4.22, 2.22)], GREEN_EDGE, lw=2.0)
path_arrow(
    [
        (14.64, 1.52),
        (14.90, 1.52),
        (14.90, 3.18),
        (17.02, 3.18),
        (17.02, 7.56),
        (13.20, 7.56),
        (13.20, 7.78),
    ],
    GREEN_EDGE,
    lw=2.35,
    scale=16,
)
ax.text(
    16.88,
    7.16,
    "evolve clusters, priorities, overrides",
    ha="left",
    va="top",
    rotation=90,
    color=GREEN_EDGE,
    fontsize=8.2,
    fontweight="bold",
    zorder=5,
)

# Legend, following the compact visual language of the reference figure.
rounded(15.28, 0.34, 1.52, 2.58, WHITE, BLUE_DARK, lw=1.8, radius=0.11, z=2)
ax.text(15.47, 2.65, "Legend", ha="left", va="top", color=BLUE_DARK, fontsize=10.5, fontweight="bold")
legend_rows = [
    (2.10, BLUE, BLUE_EDGE, "reused\nEvolveMem"),
    (1.45, PURPLE, PURPLE_EDGE, "our cluster\nmechanism"),
    (0.80, GREEN, GREEN_EDGE, "feedback /\nevolution"),
]
for y, fc, ec, label in legend_rows:
    rounded(15.48, y, 0.38, 0.35, fc, ec, lw=1.2, radius=0.06, z=3)
    ax.text(15.96, y + 0.175, label, ha="left", va="center", color=INK, fontsize=7.8, linespacing=1.08, zorder=4)

# Small callouts emphasize the method's invariants without adding a separate title.
pill(0.55, 9.75, 2.70, "same prior as EvolveMem", BLUE, BLUE_EDGE, 8.5)
pill(14.37, 9.75, 2.35, "one execution per query", GREEN, GREEN_EDGE, 8.5)

for ext in ("png", "pdf", "svg"):
    fig.savefig(
        OUT / f"cluster_framework_figure.{ext}",
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

print(OUT / "cluster_framework_figure.png")
