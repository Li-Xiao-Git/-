"""
Fig 6: Read benchmark_results.json and export the figure in vector and raster formats.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import LogLocator, StrMethodFormatter
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

# Display name, color, line style, marker
METHODS_STYLE = {
    "Full diffusion":    ("Full diffusion",            "#0072BD", "--", "o"),
    "Gossip":            ("Gossip",                    "#D95319", "--", "s"),
    "SCP":               ("SCP",                       "#EDB120", "--", "^"),
    "STC":               ("STC",                       "#7E2F8E", "--", "D"),
    "Event-triggered":   ("Event-triggered",           "#77AC30", "--", "v"),
    "Neighbor-subset":   ("Neighbor-subset",           "#4DBEEE", "--", "P"),
    "Quantized":         ("Quantized",                 "#A2142F", "--", "X"),
    "Accelerated":       ("Accelerated",               "#00B3A4", "--", "*"),
    "Partial diffusion": ("Partial diffusion",         "#A0CF49", "--", "h"),
    "Flooding":          ("Flooding",                  "#9A6A2F", "--", "p"),
}
METHODS = list(METHODS_STYLE.keys())

EXTS = ("pdf", "eps", "svg", "png")
DPI = 1000
FONT = "Times New Roman"

def make_figure(results, path_stub):
    cfg = results["config"]
    curves_db = results["mse_db_curves"]
    metrics = results["metrics"]
    horizon = int(cfg["T"])
    target = float(cfg["mse_target_db"])
    steady_fraction = float(cfg["steady_frac"])
    iterations = np.arange(1, horizon + 1)

    rates = np.array([float(metrics[m]["bit_normalized_rate"]) for m in METHODS])
    steady_mse = np.array([float(metrics[m]["steady_mse_db"]) for m in METHODS])
    t_conv = [metrics[m]["convergence_rounds"] for m in METHODS]
    round_colors = [v if v is not None else horizon for v in t_conv]

    rate_label = r"Rate $R_{\mathrm{comm}}$"
    rate_scale = "log" if np.all(rates > 0) else "symlog"

    # ========= Font settings =========
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT],
        "font.size": 15,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 5))

    # ========= Panel (a) Learning curves =========
    for m in METHODS:
        lab, c, ls, _ = METHODS_STYLE[m]
        ax1.plot(iterations, curves_db[m], label=lab, color=c, linestyle=ls, linewidth=2)
    ax1.axhline(target, c="0.5", ls="--", label=f"Target ({target:g} dB)")
    ax1.set(xlabel=r"Iteration $k$", ylabel="Network MSE (dB)")
    ax1.set_title("(a) Learning Curves", y=-0.32, fontsize=15)
    ax1.set_xlim(0, horizon)

    # ========= Panel (b) Rate vs. accuracy with a discrete colorbar =========
    round_min = min(round_colors)
    round_max = max(max(round_colors), round_min + 1)
    round_bounds = [round_min, *(t for t in (90, 115, 130, 150, 200, 400)
                                 if round_min < t < round_max), round_max]
    round_cmap = plt.get_cmap("viridis", len(round_bounds) - 1)
    norm = BoundaryNorm(round_bounds, round_cmap.N, clip=True)

    for m, r, mse, rc in zip(METHODS, rates, steady_mse, round_colors):
        lab, _, _, mk = METHODS_STYLE[m]
        s = ax2.scatter(r, mse, s=54, marker=mk, c=[rc], cmap=round_cmap, norm=norm,
                        edgecolors="black", linewidth=0.55, label=lab)

    # Pareto frontier
    idx_sort = np.lexsort((steady_mse, rates))
    front = []
    best = np.inf
    for i in idx_sort:
        if steady_mse[i] < best:
            front.append(i)
            best = steady_mse[i]
    ax2.plot(rates[front], steady_mse[front], "--", c="0.55", label="Pareto frontier", zorder=0)

    ax2.set(xscale=rate_scale, xlabel=rate_label, ylabel="Terminal-Window MSE (dB)")
    ax2.set_title("(b) Rate vs. Accuracy", y=-0.32, fontsize=15)
    fig.colorbar(s, ax=ax2, ticks=round_bounds, spacing="uniform", label=r"Convergence rounds $T_{\mathrm{conv}}$")

    # ========= Panel (c) Rate vs. convergence =========
    for m, r, tc in zip(METHODS, rates, t_conv):
        lab, c, _, mk = METHODS_STYLE[m]
        yv = tc if tc is not None else horizon
        ax3.scatter(r, yv, s=54, marker=mk, facecolors=c, edgecolors="k", label=lab)
    ax3.axhline(1e3, c="0.5", ls="--", label=f"1000-round horizon")
    if None in t_conv:
        ax3.axhline(horizon, c="0.5", ls="--", label="Horizon (open: not reached)")

    ax3.set(xscale=rate_scale, yscale="log", xlabel=rate_label,
            ylabel="LMS Iterations to Target")
    ax3.set_title("(c) Rate vs. Convergence", y=-0.32, fontsize=15)
    ax3.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax3.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))

# ========= Grid settings =========
    for ax in (ax1, ax2, ax3):
        ax.grid(c="#dedede")
        ax.set_axisbelow(True)

# ========= Shared protocol legend above the panels =========
    legend_elements = []
    for m in METHODS:
        lab, c, ls, mk = METHODS_STYLE[m]
        elem = Line2D([0], [0], color=c, linestyle=ls, marker=mk,
                      markersize=9, linewidth=2, label=lab)
        legend_elements.append(elem)

    fig.legend(handles=legend_elements,
               loc="upper center",
               bbox_to_anchor=(0.5, 1.05),
               ncol=5,
               fontsize=15,
               edgecolor="black",
               columnspacing=1.2,
               handletextpad=0.5,
               framealpha=0)

    # ========= Leave room for the legend at the top =========
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    stub = Path(path_stub)
    for ext in EXTS:
        fig.savefig(str(stub) + "." + ext, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved figure.")

def main():
    src = HERE / "benchmark_results.json"
    results = json.loads(src.read_text(encoding="utf-8"))
    make_figure(results, HERE / "BenchmarkResults")
    print("Generated BenchmarkResults.pdf/.eps/.svg/.png from", src.name)

if __name__ == "__main__":
    main()
