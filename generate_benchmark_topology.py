"""Fig. 5. Save one PNG and one PDF next to this script."""
from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle

# Original 20-node network and Metropolis weights. Rows are receivers, columns are senders.
n = 20
points = np.random.default_rng(20261204).random((n, 2))
dist = np.linalg.norm(points[:, None] - points[None, :], axis=2)
adj = (dist < 0.42) & ~np.eye(n, dtype=bool)
degree = adj.sum(axis=1)
W = adj / (1 + np.maximum.outer(degree, degree))
np.fill_diagonal(W, 1 - W.sum(axis=1))

xy = np.array([
    (39.4, 6.1), (41.7, 67.9), (22.1, 21.4), (94.9, 48.1), (95.1, 82.5),
    (39.6, 37.2), (27.3, 56.9), (90.2, 65.4), (82.9, 95.1), (90.8, 24.2),
    (58.8, 7.1), (69.6, 23.8), (65.6, 90.3), (43.9, 92.8), (74.2, 53.8),
    (19.8, 4.9), (64.6, 40.4), (13.0, 77.5), (4.9, 20.1), (60.9, 73.0),
])
rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                 "font.size": 8, "pdf.fonttype": 42, "text.usetex": False})
fig = Figure(figsize=(551 / 72, 273 / 72), facecolor="white")

ax = fig.add_axes([8 / 551, 34 / 273, 230 / 551, 230 / 273])
ax.set(xlim=(0, 100), ylim=(100, 0), aspect="equal")
ax.set_axis_off()
edges = np.argwhere(np.triu(adj, 1))
ax.add_collection(LineCollection(xy[edges], colors="#B7B7B7", linewidths=0.74))
for node, (x, y) in enumerate(xy, 1):
    ax.add_patch(Circle((x, y), 4.18, fc="#00008B", lw=0.68, zorder=3))
    ax.text(x, y + 0.418, str(node), ha="center", va="center",
            color="white", fontsize=10.85, zorder=4)

mat = fig.add_axes([274 / 551, 49 / 273, 214 / 551, 214 / 273])
# Draw only nonzero weights. All other positions show the opaque white background.
mat.set_facecolor("#FFFFFF")
mat.grid(False)
visible = np.ma.masked_equal(W, 0.0)
cmap = LinearSegmentedColormap.from_list("weights", [
    (0, "#F5F5F6"), (0.15, "#C0CBE8"), (0.35, "#8C9EDB"),
    (0.55, "#5169C2"), (0.80, "#212EA7"), (1, "#00008B")], N=512)
# Start the colorbar at pure white without changing any nonzero weight color.
colors = cmap(np.arange(cmap.N))
vmax = 0.7
first = int(visible.min() / vmax * cmap.N)
colors[:first] = np.linspace([1, 1, 1, 1], colors[first], first, endpoint=False)
cmap = ListedColormap(colors, name="weights")
grid = np.arange(n + 1) + 0.5
heat = mat.pcolor(grid, grid, visible, cmap=cmap, vmin=0, vmax=vmax,
                      edgecolors="white", linewidth=0.36, antialiased=False, shading="flat")
ids = np.arange(1, n + 1)
mat.set(xlim=(0.5, n + 0.5), ylim=(n + 0.5, 0.5), aspect="equal", xticks=ids, yticks=ids)
mat.tick_params(length=0, pad=4.1, labelsize=7.25)
mat.tick_params(axis="y", pad=7.1)
for tick in mat.get_yticklabels():
    tick.set_ha("center")
mat.set_xlabel(r"Sender ${j}$", fontsize=10.2, labelpad=5)
mat.set_ylabel(r"Receiver ${i}$", fontsize=10.2, labelpad=5)
for spine in mat.spines.values():
    spine.set(color="#C7C7C7", linewidth=0.45)

bar = fig.add_axes([497 / 551, 49 / 273, 8 / 551, 214 / 273])
cb = fig.colorbar(heat, cax=bar, ticks=np.arange(0, 0.71, 0.1), format="%.1f")
cb.outline.set(linewidth=0.35, edgecolor="#ABABAB")
cb.solids.set_rasterized(False)
cb.solids.set_edgecolor("face")
bar.tick_params(labelsize=8.4, length=2.3, width=0.5, pad=2.4)
cb.set_label(r"Weight ${w_{ij}}$", fontsize=10.2, labelpad=4.7)

for x, title in [(123, "(a)  Communication graph"),
                 (381, r"(b)  Metropolis weight matrix $\mathbf{W}$")]:
    fig.text(x / 551, 12 / 273, title, ha="center", va="center", fontsize=12)

out = Path(__file__).resolve().parent
fig.savefig(out / "BenchmarkTopology.png", dpi=1000, facecolor="#FFFFFF", transparent=False)
fig.savefig(out / "BenchmarkTopology.pdf", facecolor="#FFFFFF", transparent=False)
