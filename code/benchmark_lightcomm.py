"""
可重复基准测试：通信速率 vs 均方误差(MSE) vs 收敛轮次
运行命令：
    python3 benchmark_lightcomm.py
依赖项：numpy, matplotlib（Agg 后端；无需安装 TeX）
输出文件（写在此文件旁）：
    benchmark_results.json    配置、图统计、MSE 曲线、指标
    benchmark_metrics.csv     扁平指标表
    benchmark_table.tex       论文中使用的 LaTeX 表行
    BenchmarkResults.pdf, .eps, .svg, .png   三面板矢量图
                                          （可编辑源文件：
                                           generate_benchmark_figure.py）
设计：每个协议都应用于 *相同* 的 ATC 扩散 LMS 估计器，
在 *相同* 的图上，使用 *相同* 的回归向量、测量噪声和初始估计值。仅改变通信层。每次蒙特卡洛试验的数据都由一个生成器生成，
协议 m 在试验 r 的通信随机性使用 np.random 默认 RNG（种子 = 10000 * r + 100 * m），
因此比较是成对且可重复的。
对于静默链路，通过将其组合权重移至自环（行重新归一化）来处理。一条传输是沿单个有向边发送的一个 M 向量。非量化负载每个分量为 32 位浮点；量化负载每个分量携带 B 位。因此，经过位归一化的速率 R_comm 以每节点每轮的等效全精度数据包数来衡量。"
"""
from __future__ import annotations
import csv                # CSV 指标表读写
import json               # JSON 序列化
import time               # 运行计时
from pathlib import Path  # 输出路径处理
import numpy as np        # 数组运算与随机采样
# 以脚本所在目录为输出目录，从其他目录启动时也能定位结果文件。
HERE = Path(__file__).resolve().parent
# ===========================================================================
# 全局仿真配置
# 所有协议共用网络、观测数据和 LMS 步长，分别按各自的通信规则交换估计值。
# ===========================================================================
CONFIG = {
    "seed": 20261204,                     # 构图和试验的基础随机种子
    "N": 20,                              # 网络节点数
    "M": 4,                               # 待估计参数的维数
    "T": 1000,                            # 每次试验的迭代轮数
    "R": 30,                              # 蒙特卡洛试验次数
    "mu": 0.05,                           # 本地 LMS 更新步长
    "sigma_v": 0.10,                      # 测量噪声的标准差
    "rgg_radius": 0.42,                   # 随机几何图的连接半径
    "x_true": [0.20, -0.15, 0.25, 0.10],  # 所有节点共同估计的参数真值
    # 启用局部秩亏时，节点 k 只观测第 k % M 个坐标。
    # 各节点通过融合邻居的估计，补足本地观测缺少的坐标信息。
    "local_rank_deficient": True,         # 启用单坐标局部观测
    "p_scp": 0.30,                        # SCP 的固定发送概率
    "p_min_stc": 0.05,                    # STC 的发送概率下限
    "p_max_stc": 0.80,                    # STC 的发送概率上限
    "kappa_stc": 2.0e-5,                  # STC 概率映射的能量尺度
    "delta_et": 2.0e-6,                   # 事件触发的更新能量阈值
    "keepalive_et": 10,                   # 两次发送之间允许的最大轮数
    "neighbor_subset_frac": 0.50,         # 每个接收方抽取的邻居比例
    "quant_B": 4,                         # 每个量化分量的位数
    "quant_delta": 0.05,                  # 相邻量化网格点的间距
    "bits_per_real": 32,                  # 全精度参考负载的每分量位数
    "mse_target_db": -20.0,               # 收敛判定的 MSE 门限（dB）
    "steady_frac": 0.20,                  # 用于统计稳态误差的末段比例
    "smooth_win": 10,                     # MSE 滑动平均的窗口长度（轮）
    "partial_components": 2,              # 部分扩散每轮最多发送的坐标数
    "flood_max_hops": None,               # 泛洪跳数上限，None 表示持续到全网覆盖
}
# 参与比较的通信协议。列表顺序决定报表中的行序，也用于计算各协议的通信随机种子。
METHODS = [
    "Full diffusion",     # 全扩散协议 —— 每轮与全部邻居交换完整估计向量。
    "Gossip",             # 成对流言传播协议 —— 每轮随机选一条无向边，两端节点交换估计向量。
    "SCP",                # 随机通信协议（Stochastic Communication Protocol）—— 各节点以固定概率决定是否向全部邻居发送。
    "STC",                # 随机触发通信（Stochastic Triggered Communication）—— 本地更新能量越大，节点发送的概率越高。
    "Event-triggered",    # 事件触发通信协议 —— 更新能量超过阈值或距上次发送达到保活间隔时发送。
    "Neighbor-subset",    # 邻居子集协议 —— 每个接收节点随机选取部分邻居，融合这些邻居与自身的估计。
    "Quantized",          # 量化扩散协议 —— 每轮向全部邻居发送量化后的向量，本地融合时保留自身估计的原始精度。
    "Accelerated",        # 加速扩散协议 —— 每轮与全部邻居通信，再用相邻两轮融合结果之差构造动量项。
    "Partial diffusion",  # 部分扩散协议 —— 每轮只交换并融合一个坐标块，各坐标块按顺序轮换。
    "Flooding",           # 泛洪协议 —— 节点将首次收到的各源消息逐跳转发，再对收到的各源估计取平均。
]

# 协议简称，供图表标签使用。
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
# LaTeX 表格中的协议参数说明，按下列固定文本输出。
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
# DSIF 泛洪规划
# 输入为连通无向图的邻接矩阵 adj，以及可选的跳数上限 max_hops。
# 输出为融合权重、完成一次泛洪的逐跳发包总数，以及实际传播跳数。
# ---------------------------------------------------------------------------
def flooding_plan(adj, max_hops=None):
    """DSIF：每个节点只转发首次收到的消息，按实际逐跳发包量计费。
    返回：泛洪平均权重矩阵、单轮泛洪总包数、所需跳数
    """
    links = adj.astype(int)     # 整数邻接矩阵，用于计算各源消息的下一跳
    degree = links.sum(axis=1)  # 每个节点的邻居数
    N = len(adj)                # 消息源总数与节点数相同
    # 对每一对节点分别记录消息的到达状态。行对应接收节点，列对应原始消息源。
    seen = np.eye(N, dtype=bool)  # 初始时每个节点只持有自己的消息
    frontier = seen.copy()        # 本跳待转发的节点与消息源组合
    packets = hops = 0
    while not seen.all() and (max_hops is None or hops < max_hops):
        # 本跳每条新消息都发给本节点的全部邻居。沿不同路径发出的副本分别计包。
        packets += int(degree @ frontier.sum(axis=1))
        # 先找出本跳可到达的节点与消息源组合，再筛出首次到达的组合，供下一跳转发。
        frontier = (links @ frontier > 0) & ~seen
        seen |= frontier  # 登记本跳首次到达的消息
        hops += 1         # 完成一跳传播
    # 每行在已收到的消息源之间均分权重，包含节点自己的消息。
    weights = seen / seen.sum(axis=1, keepdims=True)
    return weights, packets, hops

# ---------------------------------------------------------------------------
# 网络拓扑与融合权重
# 按配置生成一张连通的随机几何图，计算 Metropolis 权重、加速系数和泛洪方案。
# 所有协议和重复试验共用这张图。
# ---------------------------------------------------------------------------
def build_graph(cfg):
    N = cfg["N"]
    rng = np.random.default_rng(cfg["seed"])
    # 1. 在单位正方形内采样节点位置，连接距离小于给定半径的不同节点。
    pts = rng.random((N, 2))
    # pts[:, None, :] 与 pts[None, :, :] 广播相减，得到每对节点的坐标差。
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    adj = (dist < cfg["rgg_radius"]) & (~np.eye(N, dtype=bool))
    # 2. 用深度优先搜索找出连通分量，逐次补边，直到所有节点连通。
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
        # 在第一个分量和其余分量之间寻找距离最小的点对，并双向写入邻接矩阵。
        base, best = comps[0], None
        for c in comps[1:]:
            for i in base:
                for j in c:
                    if best is None or dist[i, j] < dist[best[0], best[1]]:
                        best = (i, j)
        adj[best[0], best[1]] = True
        adj[best[1], best[0]] = True
    # 3. 构造图拉普拉斯矩阵，计算连通性和谱参数。
    deg = adj.sum(axis=1).astype(float)         # 节点度向量
    A = adj.astype(float)                       # 取值为 0 或 1 的邻接矩阵
    Lap = np.diag(deg) - A                      # 拉普拉斯矩阵 L = D − A
    eig = np.sort(np.linalg.eigvalsh(Lap))      # 对称矩阵的特征值按升序排列
    lam2, lamN = float(eig[1]), float(eig[-1])  # 第二小特征值与最大特征值
    eps_star = 2.0 / (lam2 + lamN)              # 由谱端点计算的图参数，随拓扑导出
    # 4. 按 Metropolis 规则分配邻边权重，再将每行剩余权重留给本地节点。
    Wm = np.zeros((N, N))
    for k in range(N):
        for j in np.where(adj[k])[0]:
            Wm[k, j] = 1.0 / max(deg[k] + 1.0, deg[j] + 1.0)
        Wm[k, k] = 1.0 - Wm[k].sum()
    # 5. 取 Metropolis 矩阵特征值的第二大绝对值，据此确定加速融合的动量系数。
    rho_m = float(np.sort(np.abs(np.linalg.eigvalsh(Wm)))[::-1][1])
    beta_acc = float((1.0 - np.sqrt(1.0 - rho_m ** 2)) ** 2 / rho_m ** 2)
    # 6. 每条无向边只记录一次，供 Gossip 均匀抽样。
    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if adj[i, j]]
    
    # 7. 预计算一次泛洪所需的权重、包数和跳数，供每轮仿真复用。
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
# 传输负载的随机量化
# 对每个分量随机舍入到相邻网格点。可表示范围内的舍入是无偏的，越界值会饱和。
# 输入为待发送的数组 v、随机生成器 rng、分量位宽 B 和步长 delta，输出与 v 形状相同。
# ---------------------------------------------------------------------------
def quantize(v, rng, B, delta):
    dither = rng.random(v.shape)                # 每个分量独立采样 [0, 1) 内的扰动
    idx = np.floor(v / delta + dither)          # 向下取整得到随机网格索引
    lo, hi = -(2 ** (B - 1)), 2 ** (B - 1) - 1  # B 位有符号索引的上下界
    return np.clip(idx, lo, hi) * delta         # 将索引限幅并还原到原数值尺度

# ---------------------------------------------------------------------------
# 单个协议的一次蒙特卡洛试验
# 按 ATC 顺序先执行本地 LMS 更新，再按协议选择的链路和负载融合估计。
# U 的形状为 (T, N, M)，V 的形状为 (T, N)，comm_rng 用于链路抽样和随机量化。
# 返回每轮网络 MSE、累计包数、累计负载位数及首尾十轮的平均创新量。
# ---------------------------------------------------------------------------
def simulate(method, U, V, comm_rng, g, cfg, x_true):
    N, M, T = cfg["N"], cfg["M"], cfg["T"]
    mu = cfg["mu"]
    adj = g["adj"]
    Wbase = g["Wm"]              # 基础融合权重
    beta = g["beta_acc"]         # 加速融合的动量系数
    diag = np.diag_indices(N)    # 自环对应的对角索引
    eye = np.eye(N, dtype=bool)  # 布尔型自环掩码
    B, delta = cfg["quant_B"], cfg["quant_delta"]
    bits_real = cfg["bits_per_real"] * M  # 一个全精度向量的参考位数
    bits_q = B * M                        # 一个量化向量的负载位数
    
    # 按坐标切分部分扩散协议的负载。末块的宽度由剩余坐标数决定。
    partial_comps = cfg.get("partial_components", M)
    blocks = [slice(i, min(i + partial_comps, M)) for i in range(0, M, partial_comps)]
    n_blocks = len(blocks)
    
    # ========== 节点状态与通信计数器 ==========
    X = np.zeros((N, M))  # 每行保存一个节点的 M 维估计
    comb_prev = None      # 上一轮加入动量前的融合结果
    # 将上次发送轮次设为负的保活间隔，使所有节点在第 0 轮满足保活条件。
    last_tx = np.full(N, -cfg["keepalive_et"], dtype=int)
    mse = np.zeros(T)         # 逐轮记录网络 MSE
    packets = 0               # 本次试验累计发包数
    bits = 0                  # 本次试验累计负载位数
    s_first, s_last = [], []  # 首尾十轮的节点平均创新量
    
    for t in range(T):
        # ========== 1. 本地 LMS 更新 ==========
        # 每个节点用自己的回归向量和参数估计预测观测，再沿回归向量方向修正预测误差。
        u = U[t]                                    # 本轮所有节点的回归向量
        y = np.einsum("nm,m->n", u, x_true) + V[t]  # 无噪观测加上测量噪声
        err = y - np.einsum("nm,nm->n", u, X)       # 各节点的观测值减去预测值
        PSI = X + mu * u * err[:, None]             # 进行本地更新后的中间估计
        s = np.sum((PSI - X) ** 2, axis=1)          # 各节点本地更新向量的平方范数
        # ========== 2. 选择本轮激活的链路 ==========
        # off[i, j] 为真表示节点 j 向节点 i 发送，矩阵的行对应接收方，列对应发送方。
        off = np.zeros((N, N), dtype=bool)
        
        if method in ("Full diffusion", "Accelerated", "Quantized", "Partial diffusion"):
            # 全扩散、加速、量化和部分扩散协议均激活全部邻边。
            off = adj.copy()
        elif method == "Gossip":
            # 随机选一条无向边，两端各向对方发送一包。
            i, j = g["edges"][comm_rng.integers(len(g["edges"]))]
            off[i, j] = True
            off[j, i] = True
        elif method == "SCP":
            # 每个节点以固定概率决定是否发送。gamma 沿列广播，一次决定该节点的所有外发链路。
            gamma = comm_rng.random(N) < cfg["p_scp"]
            off = adj & gamma[None, :]
        elif method == "STC":
            # 更新能量越大，发送概率越接近上限。s 等于 kappa_stc 时，概率位于上下限的中点。
            p = cfg["p_min_stc"] + (cfg["p_max_stc"] - cfg["p_min_stc"]) * s / (s + cfg["kappa_stc"])
            gamma = comm_rng.random(N) < p
            off = adj & gamma[None, :]
        elif method == "Event-triggered":
            # 更新能量超过阈值或发送间隔达到保活周期，任一条件都可触发发送。
            keepalive = (t - last_tx) >= cfg["keepalive_et"]
            gamma = (s > cfg["delta_et"]) | keepalive
            last_tx[gamma] = t
            off = adj & gamma[None, :]
        elif method == "Neighbor-subset":
            # 每个接收节点从邻居中不放回抽样，样本数按比例向上取整，且至少为 1。
            for k in range(N):
                nbrs = np.where(adj[k])[0]
                m_k = max(1, int(np.ceil(cfg["neighbor_subset_frac"] * len(nbrs))))
                sel = comm_rng.choice(nbrs, size=m_k, replace=False)
                off[k, sel] = True
        elif method == "Flooding":
            # 泛洪的多跳通信量已在构图时算出，此处使用空的单跳链路掩码。
            off = np.zeros((N, N), dtype=bool)
        else:
            raise ValueError(method)
        
        # ========== 3. 准备接收掩码和传输负载 ==========
        # 自环始终保留。Z 表示对外发送的中间估计，量化协议在此处对 PSI 进行量化。
        mask = eye | off
        Z = quantize(PSI, comm_rng, B, delta) if method == "Quantized" else PSI
        
        # ========== 4. 按协议融合中间估计 ==========
        if method in ("SCP", "STC"):
            # Xhat[i, j, :] 缓存接收方 i 最近一次从发送方 j 收到的向量，首次接收前取零。
            if t == 0:
                Xhat = np.zeros((N, N, M))
            ij = np.arange(N)
            # 将各发送方的向量广播到接收方维度，只刷新本轮有传输的缓存项。
            Zfull = np.broadcast_to(Z[None, :, :], (N, N, M))
            Xhat[off] = Zfull[off]
            Zuse = np.where(off[:, :, None], Zfull, Xhat)
            # 自环使用本轮本地估计，其他项按原始权重融合。静默邻居仍通过缓存参与融合。
            Zuse[ij, ij, :] = PSI
            comb_raw = np.einsum('ij,ijm->im', Wbase, Zuse)
        elif method == "Partial diffusion":
            # 按轮次循环选取坐标块，仅对该块融合，其他坐标保留本轮本地更新值。
            block = blocks[t % n_blocks]
            comb_raw = PSI.copy()
            comb_raw[:, block] = Wbase @ PSI[:, block]
        elif method == "Flooding":
            # 按泛洪实际覆盖的消息源等权平均，权重已经包含跳数上限的影响。
            comb_raw = g["flood_weights"] @ PSI
        else:
            # 将静默邻边的权重补到自环，使每行权重之和为 1。
            A = Wbase * mask
            A[diag] += 1.0 - A.sum(axis=1)
            # 先融合传输值 Z，再用对角项补回本地 PSI 与 Z 的差，保留本地估计的精度。
            comb_raw = A @ Z + A[diag][:, None] * (PSI - Z)
        
        # ========== 5. 加速融合 ==========
        if method == "Accelerated":
            # 首轮直接采用融合结果。此后，用相邻两轮原始融合结果之差构造动量项。
            comb = comb_raw if comb_prev is None else comb_raw + beta * (comb_raw - comb_prev)
            comb_prev = comb_raw
        else:
            comb = comb_raw
        
        # ========== 6. 更新节点状态并统计本轮开销 ==========
        X = comb
        
        # 泛洪按实际逐跳发包数计费。其余协议按有向链路计包，自环不产生传输。
        if method == "Flooding":
            n_pkt = g["flood_packets_per_iter"]
            bits_per_pkt = bits_real
        elif method == "Partial diffusion":
            n_pkt = int(off.sum())
            block = blocks[t % n_blocks]
            # 用当前块的实际坐标数计算负载，末块可以短于其他块。
            bits_per_pkt = cfg["bits_per_real"] * (block.stop - block.start)
        elif method == "Quantized":
            n_pkt = int(off.sum())
            bits_per_pkt = bits_q
        else:
            n_pkt = int(off.sum())
            bits_per_pkt = bits_real
        packets += n_pkt
        bits += n_pkt * bits_per_pkt
        
        # 先对每个节点求 M 维估计误差的平方和，再对 N 个节点取平均，得到本轮网络 MSE。
        mse[t] = float(np.mean(np.sum((X - x_true) ** 2, axis=1)))
        # 保留首尾各十轮的节点平均更新能量，用于观察依赖创新量的协议。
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
# 收敛轮次与试验统计
# 用平滑后的线性 MSE 判断是否达到目标，分别统计平均曲线与各次试验的表现。
# ---------------------------------------------------------------------------
def convergence_round(mse_lin, cfg):
    w = cfg["smooth_win"]
    target = 10.0 ** (cfg["mse_target_db"] / 10.0)  # 将 dB 门限换算到线性尺度
    # 用当前轮及之前的样本做滑动平均。开头缺少的历史样本以首轮 MSE 填充。
    sm = np.convolve(np.pad(mse_lin, (w - 1, 0), mode="edge"), np.ones(w) / w, mode="valid")
    ok = sm <= target
    # 查找首次持续达标的窗口。末尾剩余轮数少于窗口长度时，只检查剩余样本。
    for t in range(len(sm)):
        if ok[t] and bool(ok[t:min(t + w, len(sm))].all()):
            return t + 1  # 轮次从 1 开始计数
    return None           # 整条曲线均未达到收敛条件

def run_benchmark(cfg):
    # ========== 构图与统计量初始化 ==========
    g = build_graph(cfg)
    N, M, T, R = cfg["N"], cfg["M"], cfg["T"], cfg["R"]
    x_true = np.asarray(cfg["x_true"], dtype=float)
    assert x_true.shape == (M,)
    mse_sum = {m: np.zeros(T) for m in METHODS}  # 跨试验平均曲线
    trial_mse = {m: [] for m in METHODS}         # 逐试验的原始 MSE 曲线
    packets = {m: 0 for m in METHODS}            # 各协议累计发包数
    bits = {m: 0 for m in METHODS}               # 各协议累计负载位数
    s_diag = {m: {} for m in METHODS}            # 首尾创新量诊断
    # ========== 成对的蒙特卡洛试验 ==========
    for r in range(R):
        # 每次试验生成一组回归向量和噪声，同次试验中的所有协议共用这组观测数据。
        data_rng = np.random.default_rng(cfg["seed"] + 1000 * r)
        if cfg["local_rank_deficient"]:
            # 局部秩亏时，节点 k 只在第 k % M 个分量上产生标准正态输入。
            U = np.zeros((T, N, M))
            for k in range(N):
                U[:, k, k % M] = data_rng.standard_normal(T)
        else:
            U = data_rng.standard_normal((T, N, M))
        V = data_rng.standard_normal((T, N)) * cfg["sigma_v"]
        for mi, m in enumerate(METHODS):
            # 通信随机流的种子包含基础种子、试验编号和协议编号。
            comm_rng = np.random.default_rng(cfg["seed"] + 10000 * r + 100 * mi)
            out = simulate(m, U, V, comm_rng, g, cfg, x_true)
            # 每条曲线按 1/R 计入跨试验平均，同时保留原始曲线，供后续逐试验统计。
            mse_sum[m] += out["mse"] / R
            trial_mse[m].append(out["mse"])
            packets[m] += out["packets"]
            bits[m] += out["bits"]
            # 首尾创新量诊断取自第 0 次试验。
            if r == 0:
                s_diag[m] = {"s_first": out["s_first"], "s_last": out["s_last"]}
    # ========== 平均曲线与通信指标 ==========
    denom = R * T * N               # 全部试验中的节点轮次总数
    ref = cfg["bits_per_real"] * M  # 一个 M 维全精度参考包的位数
    metrics, curves = {}, {}
    for m in METHODS:
        mse_lin = mse_sum[m]
        # 先在线性尺度上求跨试验平均，再转换为 dB。对逐轮曲线设正数下限以处理零值。
        db = 10.0 * np.log10(np.maximum(mse_lin, 1e-300))
        t0 = int((1.0 - cfg["steady_frac"]) * T)       # 稳态区间的起始下标
        steady = 10.0 * np.log10(mse_lin[t0:].mean())  # 稳态线性 MSE 均值换算为 dB
        r_pkt = packets[m] / denom                # 每节点每轮的实际包数
        r_comm = bits[m] / (denom * ref)          # 每节点每轮的等效全精度包数
        t_conv = convergence_round(mse_lin, cfg)  # 跨试验平均曲线首次达标的轮次
        metrics[m] = {
            "packets_per_node_round": r_pkt,
            "bit_normalized_rate": r_comm,
            "steady_mse_db": steady,
            "convergence_rounds": t_conv,
            # 此字段对量化协议记录量化包长，其余记录参考包长。R_comm 使用累计实际位数。
            "bits_per_packet": (cfg["quant_B"] * M if m == "Quantized" else ref),
            "innovation_first10": s_diag[m]["s_first"],
            "innovation_last10": s_diag[m]["s_last"],
        }
        curves[m] = [round(float(v), 4) for v in db]
    # ========== 逐试验的离散程度与置信区间 ==========
    per_trial = {}
    for m in METHODS:
        t0 = int((1.0 - cfg["steady_frac"]) * T)
        # 先在每次试验内对稳态区间取线性均值，再换算为 dB，得到 R 个稳态误差样本。
        sd = np.array([10.0 * np.log10(max(float(v[t0:].mean()), 1e-300))
                       for v in trial_mse[m]])
        tc = [convergence_round(v, cfg) for v in trial_mse[m]]
        # 记录达标的试验次数。收敛时间的中位数和分位数只使用这些试验。
        reached = [x for x in tc if x is not None]
        from math import sqrt
        # 使用双侧 95% 置信区间的 t 临界值。SciPy 加载或计算失败时使用固定近似值。
        try:
            from scipy.stats import t as t_dist
            tcrit = float(t_dist.ppf(0.975, R - 1))
        except Exception:
            tcrit = 2.04523 if R == 30 else 1.96
        per_trial[m] = {
            "steady_mse_db_std": float(sd.std(ddof=1)),
            # 这里保存均值置信区间的半宽，即临界值乘以样本均值的标准误。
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
    # ========== 导出拓扑信息 ==========
    # 将 NumPy 数组和标量转为 Python 列表与数值，以便写入 JSON。
    graph = {
        "N": N, "edges": g["n_edges"], "d_mean": g["d_mean"], "d_max": g["d_max"],
        "lambda2": g["lam2"], "lambdaN": g["lamN"],
        "eps_star": g["eps_star"],
        "rho_metropolis": g["rho_metropolis"], "beta_acc": g["beta_acc"],
        "two_edges_over_N": 2 * g["n_edges"] / N,  # 无向图的平均度，也等于全链路激活时的每节点包数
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
# 结果输出
# 完整结果写入 JSON，汇总指标写入 CSV 和 LaTeX 表格，图件由独立绘图模块生成。
# ---------------------------------------------------------------------------
def fmt_num(x):
    # 最多显示两位小数，去掉多余的尾零和小数点。
    return ("%.2f" % x).rstrip("0").rstrip(".") if x else "0"

def write_table(results, path):
    # 按协议顺序生成 LaTeX 表格行，最后一列取自 KEY_PARAMETERS。
    lines = []
    for m in METHODS:
        d = results["metrics"][m]
        t = d["convergence_rounds"]
        # 在试验时限内未达标时，表中显示收敛轮次大于 T。
        t_s = str(t) if t is not None else "$>%d$" % results["config"]["T"]
        mse_db = d["steady_mse_db"]
        mse_s = ("$-$%.1f" % abs(mse_db)) if mse_db < 0 else "%.1f" % mse_db
        lines.append(
            "%s & %.2f & %.3f & %s & %s & %s \\\\" %
            (m, d["packets_per_node_round"], d["bit_normalized_rate"],
             mse_s, t_s, KEY_PARAMETERS[m])
        )
    # 以 UTF-8 写出，并给每行保留 LF 换行符。
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

def write_csv(results, path):
    # 每个协议占一行，包含平均曲线的指标以及逐试验统计。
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
            # 缺失的收敛统计写为空单元格，整数形式的轮次省略小数位。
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
    # 将结果和输出路径前缀传给绘图模块，图件与指标表使用同一份数据。
    from generate_benchmark_figure import make_figure
    make_figure(results, Path(path_stub))

def main():
    # ========== 运行基准测试并写出结果 ==========
    t_start = time.time()
    results = run_benchmark(CONFIG)
    (HERE / "benchmark_results.json").write_bytes(
        (json.dumps(results, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    write_csv(results, HERE / "benchmark_metrics.csv")
    write_table(results, HERE / "benchmark_table.tex")
    write_figure(results, HERE / "BenchmarkResults")
    # 在终端显示拓扑规模、运行耗时及各协议的包率、归一化通信率、稳态 MSE 和收敛轮次。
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
    # 单独列出 STC 和事件触发协议的首尾创新量，以便比较发送判据在试验前后的尺度。
    print("Innovation scale (first / last 10 rounds):")
    for m in ("STC", "Event-triggered"):
        d = results["metrics"][m]
        print("  %-17s %.3e / %.3e" % (m, d["innovation_first10"], d["innovation_last10"]))

if __name__ == "__main__":
    main()
