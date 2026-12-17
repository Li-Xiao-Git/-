# Reproduction

The network used in all ten protocols is shown in [Figure 5](#figure-5). The simulation results in [Table VI](#table-vi) and [Figure 6](#figure-6) are obtained using [`benchmark_lightcomm.py`](benchmark_lightcomm.py), which requires only **Python 3**, **NumPy**, and **Matplotlib**.

## Python

```sh
python3 -m pip install numpy matplotlib
python3 benchmark_lightcomm.py
```

All simulation data are generated internally based on the parameters specified in the `CONFIG` dictionary at the beginning of the script. To ensure a consistent basis for comparison, all **ten protocols** share the same regression vectors and measurement noise within each trial.

With the base seed fixed at `20261204`, the shared data for trial `r` are generated using `default_rng(seed+1000*r)`, while protocol `m` uses `default_rng(seed+10000*r+100*m)` for its communication decisions.

> In addition, a full simulation takes **approximately 30 s** on a laptop-class CPU. Two consecutive runs on the same machine produced **byte-identical JSON files**, as confirmed by matching SHA-256 hashes.

## Table VI

Under this configuration, running `python3 benchmark_lightcomm.py` generates [`benchmark_results.json`](benchmark_results.json), [`benchmark_metrics.csv`](benchmark_metrics.csv), and [`benchmark_table.tex`](benchmark_table.tex), with the JSON file containing the simulation settings, graph spectral properties, MSE curves, and performance metrics.

For ease of comparison, the corresponding metrics are summarized in the CSV file and formatted as table entries for Table VI.

| Protocol | R<sub>pkt</sub> | R<sub>comm</sub> | MSE (dB) | T<sub>conv</sub> (rounds) |
| :--- | ---: | ---: | ---: | ---: |
| Full diffusion | 5.80 | 5.800 | −42.3 | 120 |
| Gossip | 0.10 | 0.100 | −20.9 | 819 |
| SCP | 1.74 | 1.739 | −38.0 | 309 |
| STC | 1.53 | 1.532 | −39.8 | 178 |
| ET | 3.32 | 3.325 | −40.3 | 104 |
| Neighbor-subset | 3.00 | 3.000 | −41.2 | 132 |
| Quantized | 5.80 | 0.725 | −28.9 | 127 |
| Accelerated | 5.80 | 5.800 | −40.0 | 73 |
| Partial diffusion | 5.80 | 2.900 | −41.3 | 131 |
| Flooding | 111.80 | 111.800 | −43.0 | 110 |

## Figure 5

Figure 5(a) shows the communication graph with 20 nodes and 58 undirected edges. Each row of the weight matrix in Figure 5(b) represents a receiver and each column a sender.

[![Figure 5. Communication graph and weight matrix for the 20-node network.](BenchmarkTopology-preview.png)](BenchmarkTopology.pdf)

Run [`generate_benchmark_topology.py`](generate_benchmark_topology.py) separately to rebuild the graph with seed `20261204` and radius `0.42`. It saves `BenchmarkTopology` in [PDF](BenchmarkTopology.pdf) and [PNG](BenchmarkTopology.png) formats.

```sh
python3 generate_benchmark_topology.py
```

## Figure 6

Based on these results, Figure 6 is automatically generated and exported in [PDF](BenchmarkResults.pdf), [EPS](BenchmarkResults.eps), [SVG](BenchmarkResults.svg), and [PNG](BenchmarkResults.png) formats under the common filename `BenchmarkResults`.

[![Figure 6. Learning curves, rate vs. accuracy, and rate vs. convergence for the ten protocols.](BenchmarkResults-preview.png)](BenchmarkResults.pdf)

The figure can also be regenerated directly from the saved JSON file using [`generate_benchmark_figure.py`](generate_benchmark_figure.py) without repeating the simulations.

```sh
python3 generate_benchmark_figure.py
```

## MATLAB cross-check

To further verify the simulation results, the MATLAB implementation [`benchmark_lightcomm.m`](benchmark_lightcomm.m) (no toolboxes, R2016b or later) reproduces the estimator recursion and all ten communication rules.

```matlab
benchmark_lightcomm
```

It reads the adjacency matrix, combination weights, edge list, and momentum coefficient β<sub>hb</sub> directly from [`benchmark_results.json`](benchmark_results.json) and regenerates the data and communication decisions using its own `twister` streams. The resulting metrics are saved in `benchmark_results_matlab.csv`.

Since both implementations share the same network topology and communication rules, their deterministic packet rates are identical. The script also checks the consistency of the Laplacian eigenvalues λ<sub>2</sub> and λ<sub>N</sub> and the parameter η<sup>∗</sup> against the Python results using an absolute tolerance of 10<sup>−6</sup>.

Since NumPy and MATLAB use different random number generators (`PCG64` and `MT19937`, respectively), the comparison is based on the ensemble statistics across the **30 trials**.

> For all ten protocols, the absolute differences in the terminal-window MSE and T<sub>conv</sub> between the two implementations are within **0.9 dB** and **seven rounds**, respectively.

---

To facilitate reproducibility, the source code, graph data (node coordinates and adjacency matrix), simulation parameters, and result files are provided as supplementary material.
