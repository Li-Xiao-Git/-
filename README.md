# Diffusion LMS benchmark (Appendix B)

Run the benchmark from this directory to reproduce Table VI and Fig. 5.

```sh
python3 -m pip install numpy matplotlib
python3 benchmark_lightcomm.py
```

The script requires Python 3 and generates its own data. A full run takes
about 30 seconds and overwrites the files below.

- [benchmark_table.tex](benchmark_table.tex) contains the ten rows of Table VI.
  The paper abbreviates `Event-triggered` as `ET`.
- [benchmark_metrics.csv](benchmark_metrics.csv) gives the numerical results
  and the variation across trials.
- [benchmark_results.json](benchmark_results.json) stores the settings,
  network topology, graph spectrum, MSE curves and summary statistics.

The script exports [Fig. 5](BenchmarkResults.pdf) as `BenchmarkResults.pdf`,
with EPS, SVG and PNG copies. To redraw the figure from the saved JSON, run

```sh
python3 generate_benchmark_figure.py
```

## Simulation settings

The default `CONFIG` uses one 20-node graph for 30 trials of 1,000 rounds each.
Within a trial, all ten protocols share the same regression vectors and
measurement noise.

With `seed = 20261204`, trial `r` uses `default_rng(seed + 1000*r)` for the
data. Protocol `m` uses `default_rng(seed + 10000*r + 100*m)` for its
communication decisions. Both indices start at zero. Reordering `METHODS`
changes the protocol seeds. Two runs on the same machine gave identical
SHA-256 hashes for `benchmark_results.json`.

## MATLAB cross-check

Run `benchmark_lightcomm` in MATLAB R2016b or later with
`benchmark_results.json` in the same directory as the script. No additional
toolboxes are required.

MATLAB reads the graph, weights and momentum coefficient from the JSON,
draws its own samples and writes `benchmark_results_matlab.csv`. It checks
`lambda2`, `lambdaN` and `eps_star` against the Python values with an absolute tolerance of 10⁻⁶.

In the 30-trial comparison reported in Appendix B, the two implementations
gave identical deterministic packet rates. For each of the ten protocols,
terminal-window MSE differed by at most 0.9 dB and convergence time by at
most seven rounds.
