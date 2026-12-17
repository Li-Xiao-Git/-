"""
Reproducible benchmark of communication rate, mean squared error (MSE),
and rounds to convergence.

Run with
    python3 benchmark_lightcomm.py

Dependencies
    NumPy and Matplotlib (Agg backend, no TeX installation required)

Output files in the script directory
    benchmark_results.json    Configuration, graph statistics, MSE curves, and metrics
    benchmark_metrics.csv     Flat table of metrics
    benchmark_table.tex       LaTeX table rows for the paper
    BenchmarkResults.pdf, .eps, .svg, .png
        Three-panel figure in vector and raster formats.
        Edit generate_benchmark_figure.py to change the figure.

All protocols use the same ATC diffusion LMS estimator on the same graph,
with identical regressors, measurement noise, and initial estimates. Only the
communication layer varies. A single generator produces the shared data for
each Monte Carlo trial. For protocol index m in trial r, np.random.default_rng
uses a seed offset of 10000 * r + 100 * m from the base seed for communication.
This makes the comparisons paired and reproducible.

For protocols that renormalize rows, the weight of a silent link moves to
the receiver's self-loop. A full-vector transmission sends one M-dimensional
vector over one directed edge. Each unquantized component uses a 32-bit float,
and each quantized component uses B bits. The bit-normalized rate R_comm
measures equivalent full-precision packets per node per round.
"""
from __future__ import annotations
import csv                
import json               
import time               
from pathlib import Path  
import numpy as np
        
HERE = Path(__file__).resolve().parent
# ===========================================================================
# Global simulation settings
# All protocols share the network, observations, and LMS step size. Each uses its
# own rules to exchange estimates.
# ===========================================================================
CONFIG = {
    "seed": 20261204,                     # Base random seed for graph generation and trials
    "N": 20,                              # Number of network nodes
    "M": 4,                               # Dimension of the parameter vector to estimate
    "T": 1000,                            # Rounds per trial
    "R": 30,                              # Number of Monte Carlo trials
    "mu": 0.05,                           # Step size for local LMS updates
    "sigma_v": 0.10,                      # Standard deviation of the measurement noise
    "rgg_radius": 0.42,                   # Connection radius for the random geometric graph
    "x_true": [0.20, -0.15, 0.25, 0.10],  # True parameter vector estimated by all nodes
    # With rank-deficient local observations, node k observes only coordinate k % M.
    # Nodes combine their neighbors' estimates to recover information about the missing coordinates.
    "local_rank_deficient": True,         # Enable single-coordinate local observations
    "p_scp": 0.30,                        # Fixed transmission probability for SCP
    "p_min_stc": 0.05,                    # Minimum STC transmission probability
    "p_max_stc": 0.80,                    # Maximum STC transmission probability
    "kappa_stc": 2.0e-5,                  # Energy scale for the STC probability function
    "delta_et": 2.0e-6,                   # Update energy threshold for event-triggered transmission
    "keepalive_et": 10,                   # Maximum rounds between transmissions
    "neighbor_subset_frac": 0.50,         # Fraction of neighbors sampled by each receiver
    "quant_B": 4,                         # Bits per quantized component
    "quant_delta": 0.05,                  # Spacing between adjacent quantization levels
    "bits_per_real": 32,                  # Bits per component in the full-precision reference payload
    "mse_target_db": -20.0,               # MSE threshold for convergence (dB)
    "steady_frac": 0.20,                  # Final fraction of each trial used to measure steady-state error
    "smooth_win": 10,                     # MSE moving-average window length in rounds
    "partial_components": 2,              # Maximum coordinates sent per round in partial diffusion
    "flood_max_hops": None,               # Hop limit for flooding (None for full network coverage)
}
# Protocol order sets the row order in reports and affects each protocol's communication seed.
METHODS = [
    "Full diffusion",     # Exchange full estimates with all neighbors every round.
    "Gossip",             # Exchange estimates across one randomly selected undirected edge per round.
    "SCP",                # Stochastic Communication Protocol. Each node sends to all neighbors with fixed probability.
    "STC",                # Stochastic Triggered Communication. Higher update energy makes a node more likely to send.
    "Event-triggered",    # Send when the update energy exceeds the threshold or the keepalive interval expires.
    "Neighbor-subset",    # Each receiver combines its own estimate with those of a random subset of neighbors.
    "Quantized",          # Send quantized estimates to all neighbors each round. Keep local estimates at full precision.
    "Accelerated",        # Use all links each round. Derive momentum from the change in combined estimates.
    "Partial diffusion",  # Cycle through coordinate blocks, exchanging and combining one per round.
    "Flooding",           # Forward each message on first receipt only. Average estimates from all sources reached.
]

# Protocol abbreviations for figure and table labels.
SHORT = {
    "Full diffusion": "FD",
    "Gossip": "Gossip",
    "SCP": "SCP",
    "STC": "STC",
    "Event-triggered": "ET",
    "Neighbor-subset": "NS",
    "Quantized": "QD",
    "Accelerated": "ACC",
    "Partial diffusion": "PD",
    "Flooding": "FL",
}
# Use the following protocol parameter descriptions verbatim in the LaTeX table.
KEY_PARAMETERS = {
    "Full diffusion": "all links; 32-bit payload",
    "Gossip": "one edge/round; 32-bit payload",
    "SCP": "$p=0.30$; cached default",
    "STC": "$p_{\\min}=0.05$, $p_{\\max}=0.80$, $\\kappa=2\\times10^{-5}$; cached default",
    "Event-triggered": "$s_i>2\\times10^{-6}$; keep-alive $10$ rounds",
    "Neighbor-subset": "$m_i=\\lceil0.5d_i^{\\mathrm{out}}\\rceil$; 32-bit payload",
    "Quantized": "$B=4$ bits/component; $\\Delta=0.05$",
    "Accelerated": "$\\beta_{\\mathrm{hb}}=0.413$; full activation",
    "Partial diffusion": "Up to $2/4$ coordinates per round",
    "Flooding": "DSIF; full-hop flooding per iteration",
}

# ---------------------------------------------------------------------------
# DSIF flooding plan
# Use the adjacency matrix adj of a connected undirected graph and an optional hop limit max_hops.
# Return the combination weights, packet count across all hops, and hop count for one flood.
# ---------------------------------------------------------------------------
def flooding_plan(adj, max_hops=None):
    """Plan DSIF flooding. Each node forwards only the first copy of each message.

    Count actual packet transmissions at each hop. Return the averaging weight
    matrix, total packets sent in one flooding round, and number of hops.
    """
    links = adj.astype(int)     # Integer adjacency matrix for propagating each source's message one hop
    degree = links.sum(axis=1)  # Number of neighbors per node
    N = len(adj)                # Each node is a message source
    # Track message arrivals by receiver (row) and original source (column).
    seen = np.eye(N, dtype=bool)  # Each node starts with only its own message
    frontier = seen.copy()        # Node-source pairs ready to forward at this hop
    packets = hops = 0
    while not seen.all() and (max_hops is None or hops < max_hops):
        # Send each new message to all neighbors. Count copies sent along different paths separately.
        packets += int(degree @ frontier.sum(axis=1))
        # Keep only new receiver-source pairs among those reachable at this hop for the next hop.
        frontier = (links @ frontier > 0) & ~seen
        seen |= frontier  # Record messages that first arrived at this hop
        hops += 1         # Count the completed hop
    # Each receiver gives equal weight to all sources it has heard from, including itself.
    weights = seen / seen.sum(axis=1, keepdims=True)
    return weights, packets, hops

# ---------------------------------------------------------------------------
# Network topology and combination weights
# Build a connected random geometric graph and compute the Metropolis weights, acceleration
# coefficient, and flooding plan.
# All protocols and trials share this graph.
# ---------------------------------------------------------------------------
def build_graph(cfg):
    N = cfg["N"]
    rng = np.random.default_rng(cfg["seed"])
    # 1. Sample nodes in the unit square. Link distinct nodes less than one radius apart.
    pts = rng.random((N, 2))
    # Broadcast pts[:, None, :] - pts[None, :, :] to compute pairwise coordinate differences.
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    adj = (dist < cfg["rgg_radius"]) & (~np.eye(N, dtype=bool))
    # 2. Find connected components by depth-first search and add edges until the graph is connected.
    while True:
        seen = np.zeros(N, dtype=bool)
        comps = []
        for k in range(N):
            if seen[k]:
                continue
            stack, comp = [k], []
            seen[k] = True
            while stack:
                v = stack.pop()
                comp.append(v)
                for j in np.where(adj[v])[0]:
                    if not seen[j]:
                        seen[j] = True
                        stack.append(int(j))
            comps.append(comp)
        if len(comps) == 1:
            break
        # Connect the closest pair spanning the first component and any other
        # component. Set both adjacency entries.
        base, best = comps[0], None
        for c in comps[1:]:
            for i in base:
                for j in c:
                    if best is None or dist[i, j] < dist[best[0], best[1]]:
                        best = (i, j)
        adj[best[0], best[1]] = True
        adj[best[1], best[0]] = True
    # 3. Build the graph Laplacian and compute connectivity and spectral parameters.
    deg = adj.sum(axis=1).astype(float)         # Node degree vector
    A = adj.astype(float)                       # Binary adjacency matrix
    Lap = np.diag(deg) - A                      # Graph Laplacian L = D - A
    eig = np.sort(np.linalg.eigvalsh(Lap))      # Eigenvalues of the symmetric matrix in ascending order
    lam2, lamN = float(eig[1]), float(eig[-1])  # Second-smallest and largest eigenvalues
    eps_star = 2.0 / (lam2 + lamN)              # Parameter from the spectral bounds, exported with the graph
    # 4. Assign Metropolis weights to neighbors and keep the remaining weight in each row at the local node.
    Wm = np.zeros((N, N))
    for k in range(N):
        for j in np.where(adj[k])[0]:
            Wm[k, j] = 1.0 / max(deg[k] + 1.0, deg[j] + 1.0)
        Wm[k, k] = 1.0 - Wm[k].sum()
    # 5. Compute the momentum coefficient from the second-largest eigenvalue
    # magnitude of the Metropolis matrix.
    rho_m = float(np.sort(np.abs(np.linalg.eigvalsh(Wm)))[::-1][1])
    beta_acc = float((1.0 - np.sqrt(1.0 - rho_m ** 2)) ** 2 / rho_m ** 2)
    # 6. Store each undirected edge once so Gossip can sample edges uniformly.
    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if adj[i, j]]
    
    # 7. Precompute flooding weights, packet count, and hop count for reuse in every round.
    flood_weights, flood_packets, flood_hops = flooding_plan(adj, cfg["flood_max_hops"])
    
    return {
        "adj": adj,
        "A": A,
        "Wm": Wm,
        "pts": pts,
        "edges": edges,
        "rho_metropolis": rho_m,
        "beta_acc": beta_acc,
        "deg": deg,
        "lam2": lam2,
        "lamN": lamN,
        "eps_star": eps_star,
        "n_edges": len(edges),
        "d_max": float(deg.max()),
        "d_mean": float(deg.mean()),
        "flood_weights": flood_weights,
        "flood_packets_per_iter": flood_packets,
        "flood_hops": flood_hops,
    }

# ---------------------------------------------------------------------------
# Stochastic quantization of transmitted payloads
# Randomly round each component to a neighboring grid point. Rounding is unbiased within
# range and saturates outside it.
# Given input v, random generator rng, bit width B, and step size delta, return an
# array with the same shape as v.
# ---------------------------------------------------------------------------
def quantize(v, rng, B, delta):
    dither = rng.random(v.shape)                # Draw independent uniform dither in [0, 1) for each component
    idx = np.floor(v / delta + dither)          # Round down after dithering to obtain a random grid index
    lo, hi = -(2 ** (B - 1)), 2 ** (B - 1) - 1  # Bounds for a signed B-bit index
    return np.clip(idx, lo, hi) * delta         # Clip the indices and restore the original scale

# ---------------------------------------------------------------------------
# One Monte Carlo trial for a single protocol
# Follow the ATC order. Apply local LMS updates, then combine estimates using the
# protocol's active links and payloads.
# U has shape (T, N, M) and V has shape (T, N). Use comm_rng for link sampling and stochastic quantization.
# Return network MSE per round, total packets and payload bits, and mean innovation over
# the first and last ten rounds.
# ---------------------------------------------------------------------------
def simulate(method, U, V, comm_rng, g, cfg, x_true):
    N, M, T = cfg["N"], cfg["M"], cfg["T"]
    mu = cfg["mu"]
    adj = g["adj"]
    Wbase = g["Wm"]              # Base combination weights
    beta = g["beta_acc"]         # Momentum coefficient for accelerated diffusion
    diag = np.diag_indices(N)    # Diagonal indices of self-loops
    eye = np.eye(N, dtype=bool)  # Boolean mask for self-loops
    B, delta = cfg["quant_B"], cfg["quant_delta"]
    bits_real = cfg["bits_per_real"] * M  # Reference bit count for one full-precision vector
    bits_q = B * M                        # Payload bits in one quantized vector
    
    # Split the partial diffusion payload into coordinate blocks. The last block
    # holds the remaining coordinates.
    partial_comps = cfg.get("partial_components", M)
    blocks = [slice(i, min(i + partial_comps, M)) for i in range(0, M, partial_comps)]
    n_blocks = len(blocks)
    
    # ========== Node states and communication counters ==========
    X = np.zeros((N, M))  # Each row holds one node's M-dimensional estimate
    comb_prev = None      # Previous round's combined estimate before adding momentum
    # Set the last transmission time to minus the keepalive interval so every node
    # triggers a keepalive in round 0.
    last_tx = np.full(N, -cfg["keepalive_et"], dtype=int)
    mse = np.zeros(T)         # Network MSE for each round
    packets = 0               # Total packets sent in this trial
    bits = 0                  # Total payload bits sent in this trial
    s_first, s_last = [], []  # Mean innovation across nodes in the first and last ten rounds
    
    for t in range(T):
        # ========== 1. Local LMS update ==========
        # Each node predicts its observation from its regressor and estimate, then uses the prediction error
        # to update the estimate along the regressor.
        u = U[t]                                    # Regressors for all nodes in this round
        y = np.einsum("nm,m->n", u, x_true) + V[t]  # Noiseless observations plus measurement noise
        err = y - np.einsum("nm,nm->n", u, X)       # Observed minus predicted values at each node
        PSI = X + mu * u * err[:, None]             # Intermediate estimates after the local update
        s = np.sum((PSI - X) ** 2, axis=1)          # Squared norm of each node's local update
        # ========== 2. Select active links for this round ==========
        # off[i, j] is true when node j sends to node i. Rows index receivers and columns index senders.
        off = np.zeros((N, N), dtype=bool)
        
        if method in ("Full diffusion", "Accelerated", "Quantized", "Partial diffusion"):
            # Full, accelerated, quantized, and partial diffusion activate all neighbor links.
            off = adj.copy()
        elif method == "Gossip":
            # Pick a random undirected edge. Each endpoint sends one packet to the other.
            i, j = g["edges"][comm_rng.integers(len(g["edges"]))]
            off[i, j] = True
            off[j, i] = True
        elif method == "SCP":
            # Each node transmits with a fixed probability. Broadcasting gamma across rows applies the same
            # decision to all of a node's outgoing links.
            gamma = comm_rng.random(N) < cfg["p_scp"]
            off = adj & gamma[None, :]
        elif method == "STC":
            # The transmission probability approaches its upper bound as update energy grows. At s =
            # kappa_stc, it is halfway between the bounds.
            p = cfg["p_min_stc"] + (cfg["p_max_stc"] - cfg["p_min_stc"]) * s / (s + cfg["kappa_stc"])
            gamma = comm_rng.random(N) < p
            off = adj & gamma[None, :]
        elif method == "Event-triggered":
            # Send if the update energy exceeds the threshold or the keepalive interval has
            # elapsed since the last transmission.
            keepalive = (t - last_tx) >= cfg["keepalive_et"]
            gamma = (s > cfg["delta_et"]) | keepalive
            last_tx[gamma] = t
            off = adj & gamma[None, :]
        elif method == "Neighbor-subset":
            # Each receiver samples neighbors without replacement. Round the sample size up
            # and select at least one neighbor.
            for k in range(N):
                nbrs = np.where(adj[k])[0]
                m_k = max(1, int(np.ceil(cfg["neighbor_subset_frac"] * len(nbrs))))
                sel = comm_rng.choice(nbrs, size=m_k, replace=False)
                off[k, sel] = True
        elif method == "Flooding":
            # Use an empty one-hop mask because graph construction already accounted
            # for multihop flooding traffic.
            off = np.zeros((N, N), dtype=bool)
        else:
            raise ValueError(method)
        
        # ========== 3. Prepare the reception mask and payload ==========
        # Always retain self-loops. Z holds the outgoing intermediate estimates.
        # Quantized diffusion quantizes PSI here.
        mask = eye | off
        Z = quantize(PSI, comm_rng, B, delta) if method == "Quantized" else PSI
        
        # ========== 4. Combine intermediate estimates according to the protocol ==========
        if method in ("SCP", "STC"):
            # Xhat[i, j, :] stores the latest vector that i received from j, or
            # zero before the first reception.
            if t == 0:
                Xhat = np.zeros((N, N, M))
            ij = np.arange(N)
            # Broadcast sender vectors across receivers and refresh only the cache entries for active links.
            Zfull = np.broadcast_to(Z[None, :, :], (N, N, M))
            Xhat[off] = Zfull[off]
            Zuse = np.where(off[:, :, None], Zfull, Xhat)
            # Use the current local estimate on the self-loop. Keep the original weights and use cached
            # estimates for silent neighbors.
            Zuse[ij, ij, :] = PSI
            comb_raw = np.einsum('ij,ijm->im', Wbase, Zuse)
        elif method == "Partial diffusion":
            # Cycle through blocks and combine only the selected coordinates. Keep the
            # current local updates for the rest.
            block = blocks[t % n_blocks]
            comb_raw = PSI.copy()
            comb_raw[:, block] = Wbase @ PSI[:, block]
        elif method == "Flooding":
            # Average equally over the sources that reached each receiver. The weights
            # already account for the hop limit.
            comb_raw = g["flood_weights"] @ PSI
        else:
            # Transfer the weights of silent links to the self-loop so each row sums to one.
            A = Wbase * mask
            A[diag] += 1.0 - A.sum(axis=1)
            # Combine the transmitted values Z, then add the diagonal correction for PSI
            # - Z to preserve local precision.
            comb_raw = A @ Z + A[diag][:, None] * (PSI - Z)
        
        # ========== 5. Accelerate the combination step ==========
        if method == "Accelerated":
            # Use the combined estimate directly in the first round. Then compute momentum from the difference
            # between successive combined estimates before acceleration.
            comb = comb_raw if comb_prev is None else comb_raw + beta * (comb_raw - comb_prev)
            comb_prev = comb_raw
        else:
            comb = comb_raw
        
        # ========== 6. Update node states and count communication costs for this round ==========
        X = comb
        
        # Count each packet at every hop for flooding. Other protocols count one packet per active
        # directed link, excluding self-loops.
        if method == "Flooding":
            n_pkt = g["flood_packets_per_iter"]
            bits_per_pkt = bits_real
        elif method == "Partial diffusion":
            n_pkt = int(off.sum())
            block = blocks[t % n_blocks]
            # Use the actual number of coordinates in this block because the last block may be shorter.
            bits_per_pkt = cfg["bits_per_real"] * (block.stop - block.start)
        elif method == "Quantized":
            n_pkt = int(off.sum())
            bits_per_pkt = bits_q
        else:
            n_pkt = int(off.sum())
            bits_per_pkt = bits_real
        packets += n_pkt
        bits += n_pkt * bits_per_pkt
        
        # Compute network MSE by summing squared errors over M coordinates at each
        # node, then averaging over N nodes.
        mse[t] = float(np.mean(np.sum((X - x_true) ** 2, axis=1)))
        # Track mean update energy across nodes for the first and last ten rounds to assess
        # protocols that depend on innovation.
        if t < 10:
            s_first.append(float(s.mean()))
        if t >= T - 10:
            s_last.append(float(s.mean()))
    
    return {
        "mse": mse,
        "packets": packets,
        "bits": bits,
        "s_first": float(np.mean(s_first)),
        "s_last": float(np.mean(s_last)),
    }

# ---------------------------------------------------------------------------
# Rounds to convergence and trial statistics
# Test the smoothed MSE against the target on a linear scale for both the mean curve and individual trials.
# ---------------------------------------------------------------------------
def convergence_round(mse_lin, cfg):
    w = cfg["smooth_win"]
    target = 10.0 ** (cfg["mse_target_db"] / 10.0)  # Convert the dB threshold to a linear scale
    # Compute a trailing moving average. Pad missing history at the start with the first round's MSE.
    sm = np.convolve(np.pad(mse_lin, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
    ok = sm <= target
    # Find the first window that stays at or below the target. For a shorter final window,
    # check only the remaining samples.
    for t in range(len(sm)):
        if ok[t] and bool(ok[t:min(t + w, len(sm))].all()):
            return t + 1  # Count rounds starting at 1
    return None           # The curve never met the convergence criterion

def run_benchmark(cfg):
    # ========== Build the graph and initialize statistics ==========
    g = build_graph(cfg)
    N, M, T, R = cfg["N"], cfg["M"], cfg["T"], cfg["R"]
    x_true = np.asarray(cfg["x_true"], dtype=float)
    assert x_true.shape == (M,)
    mse_sum = {m: np.zeros(T) for m in METHODS}  # Mean MSE curves across trials
    trial_mse = {m: [] for m in METHODS}         # Raw MSE curves for individual trials
    packets = {m: 0 for m in METHODS}            # Total packets sent by each protocol
    bits = {m: 0 for m in METHODS}               # Total payload bits sent by each protocol
    s_diag = {m: {} for m in METHODS}            # Innovation diagnostics for the start and end of a trial
    # ========== Paired Monte Carlo trials ==========
    for r in range(R):
        # Generate one set of regressors and noise per trial so all protocols see the same observations.
        data_rng = np.random.default_rng(cfg["seed"] + 1000 * r)
        if cfg["local_rank_deficient"]:
            # With local rank deficiency, only coordinate k % M of node k has standard normal input.
            U = np.zeros((T, N, M))
            for k in range(N):
                U[:, k, k % M] = data_rng.standard_normal(T)
        else:
            U = data_rng.standard_normal((T, N, M))
        V = data_rng.standard_normal((T, N)) * cfg["sigma_v"]
        for mi, m in enumerate(METHODS):
            # The communication seed combines the base seed, trial index, and protocol index.
            comm_rng = np.random.default_rng(cfg["seed"] + 10000 * r + 100 * mi)
            out = simulate(m, U, V, comm_rng, g, cfg, x_true)
            # Weight each curve by 1/R in the mean and retain the raw curve for per-trial statistics.
            mse_sum[m] += out["mse"] / R
            trial_mse[m].append(out["mse"])
            packets[m] += out["packets"]
            bits[m] += out["bits"]
            # Use trial 0 for the initial and final innovation diagnostics.
            if r == 0:
                s_diag[m] = {"s_first": out["s_first"], "s_last": out["s_last"]}
    # ========== Mean curves and communication metrics ==========
    denom = R * T * N               # Total node-rounds across all trials
    ref = cfg["bits_per_real"] * M  # Bits in one full-precision M-dimensional reference packet
    metrics, curves = {}, {}
    for m in METHODS:
        mse_lin = mse_sum[m]
        # Average across trials on a linear scale before converting to dB. Apply a positive floor
        # to avoid taking the log of zero.
        db = 10.0 * np.log10(np.maximum(mse_lin, 1e-300))
        t0 = int((1.0 - cfg["steady_frac"]) * T)       # Start index of the steady-state window
        steady = 10.0 * np.log10(mse_lin[t0:].mean())  # Mean linear steady-state MSE converted to dB
        r_pkt = packets[m] / denom                # Actual packets per node per round
        r_comm = bits[m] / (denom * ref)          # Equivalent full-precision packets per node per round
        t_conv = convergence_round(mse_lin, cfg)  # First round in which the mean curve meets the convergence criterion
        metrics[m] = {
            "packets_per_node_round": r_pkt,
            "bit_normalized_rate": r_comm,
            "steady_mse_db": steady,
            "convergence_rounds": t_conv,
            # Report the quantized packet size for quantized diffusion and the reference size otherwise.
            # R_comm uses actual bit totals.
            "bits_per_packet": (cfg["quant_B"] * M if m == "Quantized" else ref),
            "innovation_first10": s_diag[m]["s_first"],
            "innovation_last10": s_diag[m]["s_last"],
        }
        curves[m] = [round(float(v), 4) for v in db]
    # ========== Variability across trials and confidence intervals ==========
    per_trial = {}
    for m in METHODS:
        t0 = int((1.0 - cfg["steady_frac"]) * T)
        # For each trial, average the linear MSE over the steady-state window and convert to
        # dB to obtain R samples in total.
        sd = np.array([10.0 * np.log10(max(float(v[t0:].mean()), 1e-300))
                       for v in trial_mse[m]])
        tc = [convergence_round(v, cfg) for v in trial_mse[m]]
        # Count trials that reached the target. Use only those trials for the median and
        # quantiles of convergence time.
        reached = [x for x in tc if x is not None]
        from math import sqrt
        # Use the critical t value for a two-sided 95% confidence interval. Fall back to a fixed approximation
        # if SciPy fails to load or compute it.
        try:
            from scipy.stats import t as t_dist
            tcrit = float(t_dist.ppf(0.975, R - 1))
        except Exception:
            tcrit = 2.04523 if R == 30 else 1.96
        per_trial[m] = {
            "steady_mse_db_std": float(sd.std(ddof=1)),
            # Store the confidence interval half-width for the mean as the critical value times
            # the standard error of the mean.
            "steady_mse_db_ci95": float(tcrit * sd.std(ddof=1) / sqrt(R)),
            "steady_mse_db_min": float(sd.min()),
            "steady_mse_db_max": float(sd.max()),
            "ci95_critical_value": tcrit,
            "t_conv_trials_reaching_target": len(reached),
            "t_conv_median_reached": (float(np.median(reached)) if reached else None),
            "t_conv_q1_reached": (float(np.percentile(reached, 25)) if reached else None),
            "t_conv_q3_reached": (float(np.percentile(reached, 75)) if reached else None),
            "t_conv_p05_reached": (float(np.percentile(reached, 5)) if reached else None),
            "t_conv_p95_reached": (float(np.percentile(reached, 95)) if reached else None),
        }
    # ========== Export network topology ==========
    # Convert NumPy arrays and scalars to Python lists and numbers for JSON serialization.
    graph = {
        "N": N, "edges": g["n_edges"], "d_mean": g["d_mean"], "d_max": g["d_max"],
        "lambda2": g["lam2"], "lambdaN": g["lamN"],
        "eps_star": g["eps_star"],
        "rho_metropolis": g["rho_metropolis"], "beta_acc": g["beta_acc"],
        "two_edges_over_N": 2 * g["n_edges"] / N,  # Mean degree, also packets per node per round when all links are active
        "flood_hops": g["flood_hops"],
        "adj": [[int(v) for v in row] for row in g["adj"]],
        "Wm": [[float(v) for v in row] for row in g["Wm"]],
        "flood_weights": [[float(v) for v in row] for row in g["flood_weights"]],
        "edge_list": [[int(i), int(j)] for (i, j) in g["edges"]],
        "deg": [float(v) for v in g["deg"]],
        "node_coordinates": [[float(v) for v in row] for row in g["pts"]],
    }
    return {"config": cfg, "graph": graph, "metrics": metrics, "mse_db_curves": curves, "per_trial": per_trial}

# ---------------------------------------------------------------------------
# Results and output files
# Write full results to JSON and summary metrics to CSV and LaTeX. A separate
# plotting module generates the figure.
# ---------------------------------------------------------------------------
def fmt_num(x):
    # Show up to two decimal places and strip trailing zeros and any dangling decimal point.
    return ("%.2f" % x).rstrip("0").rstrip(".") if x else "0"

def write_table(results, path):
    # Generate LaTeX rows in protocol order, using KEY_PARAMETERS for the final column.
    lines = []
    for m in METHODS:
        d = results["metrics"][m]
        t = d["convergence_rounds"]
        # Show the convergence time as greater than T if the target was never reached within the trial.
        t_s = str(t) if t is not None else "$>%d$" % results["config"]["T"]
        mse_db = d["steady_mse_db"]
        mse_s = ("$-$%.1f" % abs(mse_db)) if mse_db < 0 else "%.1f" % mse_db
        lines.append(
            "%s & %.2f & %.3f & %s & %s & %s \\\\" %
            (m, d["packets_per_node_round"], d["bit_normalized_rate"],
             mse_s, t_s, KEY_PARAMETERS[m])
        )
    # Write UTF-8 text with LF line endings.
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

def write_csv(results, path):
    # Write one row per protocol with metrics from the mean curve and statistics across trials.
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["protocol", "packets_per_node_round", "bit_normalized_rate",
                    "steady_mse_db", "convergence_rounds", "bits_per_packet",
                    "innovation_first10", "innovation_last10",
                    "steady_mse_db_std", "steady_mse_db_ci95",
                    "t_conv_trials_reaching", "t_conv_median", "t_conv_q1",
                    "t_conv_q3", "t_conv_p05", "t_conv_p95"])
        for m in METHODS:
            d = results["metrics"][m]
            pt = results["per_trial"][m]
            # Leave missing convergence statistics blank and omit decimal places for whole round counts.
            def cv(x):
                return "" if x is None else ("%.1f" % x if isinstance(x, float) and x != int(x) else str(int(x)))
            w.writerow([m, "%.6f" % d["packets_per_node_round"],
                        "%.6f" % d["bit_normalized_rate"],
                        "%.4f" % d["steady_mse_db"],
                        "" if d["convergence_rounds"] is None else d["convergence_rounds"],
                        d["bits_per_packet"],
                        "%.3e" % d["innovation_first10"],
                        "%.3e" % d["innovation_last10"],
                        "%.4f" % pt["steady_mse_db_std"],
                        "%.4f" % pt["steady_mse_db_ci95"],
                        pt["t_conv_trials_reaching_target"],
                        cv(pt["t_conv_median_reached"]), cv(pt["t_conv_q1_reached"]),
                        cv(pt["t_conv_q3_reached"]), cv(pt["t_conv_p05_reached"]),
                        cv(pt["t_conv_p95_reached"])])

def write_figure(results, path_stub):
    """Delegate to generate_benchmark_figure.py, the editable figure source."""
    # Pass the results and output path prefix to the plotting module so the
    # figure and tables use the same data.
    from generate_benchmark_figure import make_figure
    make_figure(results, Path(path_stub))

def main():
    # ========== Run the benchmark and write the results ==========
    t_start = time.time()
    results = run_benchmark(CONFIG)
    (HERE / "benchmark_results.json").write_bytes(
        (json.dumps(results, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    write_csv(results, HERE / "benchmark_metrics.csv")
    write_table(results, HERE / "benchmark_table.tex")
    write_figure(results, HERE / "BenchmarkResults")
    # Print graph size, elapsed time, and each protocol's packet rate, normalized communication rate,
    # steady-state MSE, and rounds to convergence.
    print("Seed %d | N=%d, |E|=%d, T=%d, R=%d | %.1f s" %
          (CONFIG["seed"], CONFIG["N"], results["graph"]["edges"],
           CONFIG["T"], CONFIG["R"], time.time() - t_start))
    print("%-19s %9s %9s %11s %8s" %
          ("protocol", "R_pkt", "R_comm", "MSE(dB)", "T_conv"))
    for m in METHODS:
        d = results["metrics"][m]
        print("%-19s %9.2f %9.3f %11.1f %8s" %
              (m, d["packets_per_node_round"], d["bit_normalized_rate"],
               d["steady_mse_db"],
               "-" if d["convergence_rounds"] is None else d["convergence_rounds"]))
    # List initial and final innovation values for STC and event-triggered communication to compare the scale
    # of their transmission criteria over time.
    print("Innovation scale (first / last 10 rounds):")
    for m in ("STC", "Event-triggered"):
        d = results["metrics"][m]
        print("  %-17s %.3e / %.3e" % (m, d["innovation_first10"], d["innovation_last10"]))

if __name__ == "__main__":
    main()
