# Reproducing Table VI and Figure 4

This guide accompanies Appendix B, “Reproducible Benchmark,” of *Communication-Efficient Approaches and Strategies for Distributed Estimation: A Unified Review* by Tiancheng Li, Xiao Li, and Guchong Li. It covers the reproduction procedure on pages 16–17.

The paper compares **eight communication protocols** under the same adapt-then-combine (ATC) diffusion LMS estimator. The current scripts also run **Partial diffusion** and **Flooding**. The first eight rows of the output correspond to Table VI. The commands below export those rows and redraw Figure 4 without changing the simulation.

[Table VI rows](TableVI.tex) · [Redrawn Figure 4](Figure4.pdf) · [All ten protocols (CSV)](benchmark_metrics.csv) · [Full results (JSON)](benchmark_results.json)

## 1. Run the benchmark

Open a terminal in the extracted `code/` directory. The benchmark requires Python 3, NumPy, and Matplotlib. It generates the observations locally and needs no external dataset, compilation step, display server, or TeX installation.

```bash
python3 -m pip install numpy matplotlib
python3 benchmark_lightcomm.py
```

A default run takes about 30 seconds on a laptop-class CPU. The script prints a summary containing `Seed 20261204 | N=20, |E|=58, T=1000, R=30` followed by ten rows of metrics. It overwrites files of the same name in the script directory. Copy any results you want to keep before rerunning.

| Output | Contents |
| --- | --- |
| [benchmark_results.json](benchmark_results.json) | Configuration, node coordinates, adjacency matrix, edge list, Metropolis weights, graph spectrum, mean MSE curves, and summary statistics |
| [benchmark_metrics.csv](benchmark_metrics.csv) | One row per protocol, including communication rates, terminal-window MSE, convergence time, and variability across trials |
| [benchmark_table.tex](benchmark_table.tex) | Ten LaTeX table rows, ready to insert into a six-column table |
| [PDF](BenchmarkResults.pdf) · [EPS](BenchmarkResults.eps) · [SVG](BenchmarkResults.svg) · [PNG](BenchmarkResults.png) | Three-panel figure for all ten protocols |

## 2. Export the eight protocols in the paper

You can skip the simulation if you use the supplied results. Run this block in Bash from `code/` with `benchmark_results.json` and `benchmark_table.tex` from the same run.

```bash
python3 - <<'PY'
import json
from pathlib import Path
import generate_benchmark_figure as plot

data = json.loads(Path("benchmark_results.json").read_text(encoding="utf-8"))
rows = Path("benchmark_table.tex").read_text(encoding="utf-8").splitlines()
plot.METHODS = [name for name in plot.METHODS
                if name not in {"Partial diffusion", "Flooding"}]
paper_rows = [row for row in rows if row.split("&", 1)[0].strip() in plot.METHODS]
assert len(paper_rows) == len(plot.METHODS) == 8
Path("TableVI.tex").write_text("\n".join(paper_rows) + "\n", encoding="utf-8")
plot.make_figure(data, Path("Figure4"))
PY
```

The block writes the eight LaTeX rows to `TableVI.tex` and saves `Figure4` in PDF, EPS, SVG, and PNG formats. The three panels show the learning curves, communication rate versus terminal-window MSE, and communication rate versus convergence time. The redraw uses the current plotting script, so colors, ticks, and legend placement differ from the layout in the paper.

To redraw **all ten protocols** from the saved JSON, run the following command.

```bash
python3 generate_benchmark_figure.py
```

Edit [generate_benchmark_figure.py](generate_benchmark_figure.py) to change the plot style. If Times New Roman is unavailable, set `FONT = "DejaVu Serif"` to avoid font warnings.

## 3. Check the results against Table VI

These values use the precision shown in the paper. Both rates are per node per round. `R_pkt` counts directed transmissions. `R_comm` divides the transmitted payload in bits by the size of one full-precision vector, 4 × 32 = 128 bits.

| Protocol | R_pkt | R_comm | Terminal-window MSE (dB) | T_conv (rounds) |
| --- | ---: | ---: | ---: | ---: |
| Full diffusion | 5.80 | 5.800 | −42.3 | 120 |
| Gossip | 0.10 | 0.100 | −20.9 | 819 |
| SCP | 1.74 | 1.739 | −38.0 | 309 |
| STC | 1.53 | 1.532 | −39.8 | 178 |
| Event-triggered | 3.32 | 3.325 | −40.3 | 104 |
| Neighbor-subset | 3.00 | 3.000 | −41.2 | 132 |
| Quantized | 5.80 | 0.725 | −28.9 | 127 |
| Accelerated | 5.80 | 5.800 | −40.0 | 73 |

### Terminal-window MSE

The script averages the squared Euclidean estimation error across nodes and trials. It then averages the last 200 rounds on the linear scale and converts the result to decibels.

### Convergence time

The script smooths the mean linear MSE curve with a trailing 10-round window. It reports the first round of a sequence of 10 smoothed values at or below 0.01 (−20 dB). At the end of the run, it checks only the rounds remaining. Use the CSV column `convergence_rounds` for Table VI. For Gossip, this value is 819 rounds, while the median across individual trials (`t_conv_median`) is 811.5 rounds.

### Trial variability

The JSON field `per_trial` contains summary statistics. These include the sample standard deviation and 95% confidence interval half-width for terminal-window MSE in dB, plus the median, quartiles, and 5th and 95th percentiles of convergence times among trials that reached the target. SciPy is optional. Without it, the code uses a critical value of 2.04523 for 30 trials and 1.96 for other trial counts.

## 4. Verify repeatability

The `CONFIG` dictionary at the top of [benchmark_lightcomm.py](benchmark_lightcomm.py) defines the experiment. All 30 trials use the same graph of 20 nodes and 58 undirected edges. Each node observes one component of a four-dimensional parameter vector. Within each trial, all protocols start from zero and share the same regressors and measurement noise for 1,000 rounds.

The base seed is `20261204`. Trial index `r` and protocol index `m` start at zero. Keep the order of `METHODS` unchanged because it determines the communication seeds.

| Random draws | NumPy generator |
| --- | --- |
| Node coordinates | `np.random.default_rng(seed)` |
| Regressors and noise for trial r | `np.random.default_rng(seed + 1000*r)` |
| Communication and quantization for protocol m in trial r | `np.random.default_rng(seed + 10000*r + 100*m)` |

After completing step 1, compare the SHA-256 hashes of two runs in the same environment.

```bash
shasum -a 256 benchmark_results.json
python3 benchmark_lightcomm.py
shasum -a 256 benchmark_results.json
```

Two consecutive runs with the default configuration produced identical hashes in the same environment. Different platforms or numerical libraries can change the last digits of floating-point values. For cross-platform comparisons, use the precision in Table VI.

## 5. Cross-check with MATLAB (optional)

Use MATLAB R2016b or later. No additional toolboxes are required. Set the current folder to `code/` and keep the full ten-protocol `benchmark_results.json` beside [benchmark_lightcomm.m](benchmark_lightcomm.m).

```matlab
benchmark_lightcomm
```

MATLAB reads the configuration, adjacency matrix, Metropolis weights, and edge list from the JSON. It independently runs the estimator and communication rules, prints a side-by-side comparison, and writes `benchmark_results_matlab.csv`.

The graph and weights are shared inputs. Deterministic communication rates should agree. NumPy uses PCG64 and MATLAB uses Mersenne Twister, so compare aggregate MSE and convergence times across trials. For the eight protocols in the paper, the authors reported differences of at most **0.7 dB** and **7 rounds**. These figures describe the reported experiment and do not define universal acceptance thresholds.

To test only Partial diffusion and Flooding on a three-node path, run `benchmark_lightcomm('selftest')`. This check requires no JSON file.
