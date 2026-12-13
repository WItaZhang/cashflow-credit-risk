"""Render the README architecture in light/dark SVG and a PNG preview.

Only fixed architecture labels are used. No records or fitted models are read.
Run from any directory with matplotlib installed.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1200, 830
PALETTES = {
    "light": {
        "background": "#F6F8FC", "panel": "#FFFFFF", "ink": "#17243B",
        "muted": "#526179", "line": "#DCE3EE", "wire": "#98A7BB",
        "blue": "#315EDB", "blue_fill": "#EDF2FF",
        "purple": "#7450C6", "purple_fill": "#F2EEFC",
        "teal": "#087C74", "teal_fill": "#EAF7F3", "chip": "#EDF1F7",
    },
    "dark": {
        "background": "#101722", "panel": "#182231", "ink": "#EFF3FC",
        "muted": "#AFBDD2", "line": "#314155", "wire": "#75879F",
        "blue": "#9AB5FF", "blue_fill": "#1B2B4B",
        "purple": "#C4A7FF", "purple_fill": "#2B2443",
        "teal": "#82DFCC", "teal_fill": "#163731", "chip": "#263345",
    },
}


def render(theme):
    c = PALETTES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                         "svg.hashsalt": "cashflow-shared-residual-architecture"})
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100,
                     facecolor=c["background"])
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def text(x, y, label, size=16, color=None, weight="normal", align="left"):
        return ax.text(x, y, label, ha=align, va="center", fontsize=size * 72 / 100,
                       color=color or c["ink"], weight=weight)

    def box(x, y, width, height, fill, stroke=None, radius=18):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle=f"round,pad=0,rounding_size={radius}",
                     facecolor=fill, edgecolor=stroke or "none", linewidth=.8))

    def arrow(start, end, color=None):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                     linewidth=1.5, color=color or c["wire"],
                     shrinkA=0, shrinkB=0, capstyle="round"))

    text(48, 36, "CASHFLOW CREDIT RISK  /  MODEL ARCHITECTURE", 12, c["muted"], "bold")
    text(48, 83, "Shared XGBoost + task residuals", 34, weight="bold")
    text(48, 119, "One shared backbone. One task-specific correction per consumer.", 18, c["muted"])

    # Shared input context: numeric history features plus the known task identity.
    box(48, 158, 1104, 100, c["panel"], c["line"])
    text(72, 182, "01  /  ELIGIBLE HISTORY", 11, c["muted"], "bold")
    text(72, 211, "4,670 cashflow features", 25, weight="bold")
    text(72, 239, "Transactions strictly before the evaluation date", 15, c["muted"])
    box(842, 181, 286, 54, c["chip"], radius=12)
    text(985, 196, "TASK IDENTITY", 10, c["muted"], "bold", "center")
    text(985, 218, "C01  ·  C02  ·  C03", 19, weight="bold", align="center")

    arrow((253, 258), (253, 330))
    arrow((881, 258), (881, 330))
    text(273, 294, "+ fixed task one-hot", 14, c["muted"])
    text(901, 283, "4,670 features", 14, c["muted"])
    text(901, 305, "+ task routing", 14, c["muted"])

    # Backbone. Its output is a raw logit, not a probability.
    box(48, 338, 410, 240, c["blue_fill"])
    text(72, 366, "02  /  SHARED LEARNING", 11, c["blue"], "bold")
    text(72, 406, "Shared XGBoost", 27, weight="bold")
    text(72, 445, "600 trees  ·  depth ≤ 3", 19, c["blue"], "bold")
    text(72, 487, "4,670 features + 3 task indicators", 16, c["muted"])
    box(72, 520, 362, 34, c["panel"], radius=8)
    text(253, 537, "All three tasks · one shared model", 14, align="center")

    # Native total margin passes to the selected task booster once.
    arrow((458, 458), (610, 458), c["blue"])
    text(534, 428, "base_margin", 15, c["blue"], "bold", "center")
    text(534, 485, "raw logit", 14, c["muted"], align="center")

    box(610, 338, 542, 240, c["purple_fill"])
    text(634, 366, "03  /  TASK CORRECTION", 11, c["purple"], "bold")
    text(634, 405, "Task residuals", 27, weight="bold")
    text(1128, 406, "Select exactly one", 15, c["purple"], "bold", "right")
    for x, task in zip((632, 804, 976), ("C01", "C02", "C03")):
        box(x, 430, 154, 123, c["panel"], radius=12)
        text(x + 77, 457, task, 22, c["purple"], "bold", "center")
        text(x + 77, 494, "50 trees", 17, align="center")
        text(x + 77, 525, "depth ≤ 2", 15, c["muted"], align="center")

    arrow((881, 578), (881, 648), c["purple"])
    text(901, 604, "total raw logit", 14, c["muted"])
    text(901, 626, "matching task only", 14, c["muted"])

    box(48, 656, 1104, 110, c["teal_fill"])
    text(72, 682, "04  /  FINAL OUTPUT", 11, c["teal"], "bold")
    text(72, 720, "Risk score", 27, weight="bold")
    text(326, 693, "ONE SIGMOID", 11, c["teal"], "bold")
    text(326, 723, "σ( shared logit + selected correction )", 24, weight="bold")
    box(1028, 691, 100, 48, c["panel"], radius=12)
    text(1078, 715, "0 to 1", 19, c["teal"], "bold", "center")

    text(48, 801, "Native base_margin is included once in the residual model’s total logit.", 14, c["muted"])
    metadata = {"Date": None, "Creator": "Cashflow Credit Risk architecture renderer"}
    path = OUT / f"architecture-{theme}.svg"
    fig.savefig(path, facecolor=c["background"], metadata=metadata)
    # Text is outlined for identical GitHub rendering; retain accessible content.
    svg = path.read_text()
    anchor = svg.index(">", svg.index("<svg")) + 1
    accessible = ("\n <title>Shared XGBoost plus one task-specific residual</title>\n"
                  " <desc>4670 cashflow features feed a shared 600-tree XGBoost model and a "
                  "task-routed correction. C01, C02 and C03 each have a 50-tree residual. "
                  "Only the matching task is used for a consumer. The shared raw logit is "
                  "passed as native base_margin, included once, then one sigmoid gives a risk score.</desc>")
    svg = svg[:anchor] + accessible + svg[anchor:]
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
    if theme == "light":
        fig.savefig(OUT / "architecture.png", dpi=160, facecolor=c["background"],
                    metadata={"Software": "Cashflow Credit Risk architecture renderer"})
    else:
        # Dark preview is useful locally; only the vector is required in README.
        fig.savefig(OUT / "architecture-dark-preview.png", dpi=100,
                    facecolor=c["background"])
    plt.close(fig)


if __name__ == "__main__":
    for theme in PALETTES:
        render(theme)
    print("Rendered architecture-light.svg, architecture-dark.svg and PNG previews.")
