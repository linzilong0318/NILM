"""A/B/C/D 与 C+B+A 融合事件检测器。

输入均为 common.extract_features 产生的逐 0.1 s 特征：
    rms[ch]  电流 RMS
    y[ch]    50 Hz 复导纳 I1/V1
输出：{channel: [(t_on, t_off), ...]}

事件判停采用 common.state_machine 的三级判停：
    背景快速 + 相对快速 + 相对运行水平慢速判停，
使洗衣机的洗涤/漂洗/脱水、洗碗机的加热/漂洗等间歇启停阶段
分裂为独立事件（静默期电流未回背景时也能判停）。
"""
import numpy as np

from common import state_machine


def normalize(x, q=70):
    """用直方图众数估计背景中心，用众数所在簇的宽度估计背景尺度。

    长时间负载会把均值/中值带偏，众数仍对应最常出现的背景状态。
    """
    lo, hi = np.percentile(x, [1, q])
    xs = x[(x >= lo) & (x <= hi)]
    if len(xs) < 10:
        xs = x
        lo, hi = float(x.min()), float(x.max())
    hist, edges = np.histogram(xs, bins=200)
    k = int(hist.argmax())
    mu = 0.5 * (edges[k] + edges[k + 1])
    thr = hist.max() * 0.05
    l = r = k
    while l > 0 and hist[l - 1] > thr:
        l -= 1
    while r < len(hist) - 1 and hist[r + 1] > thr:
        r += 1
    sel = (x >= edges[l]) & (x <= edges[r + 1])
    if sel.sum() < 10:
        sel = (x >= lo) & (x <= hi)
    mu = float(np.median(x[sel]))          # 用背景簇中值做中心
    sd = 1.4826 * np.median(np.abs(x[sel] - mu))
    return (x - mu) / max(sd, 1e-9), mu, sd


def two_window_stat(z, w1=10, w2=10):
    """因果双窗统计量：pre=[i-w1-w2, i-w2)，post=[i-w2, i)，单位 σ。

    触发时刻 i 已经包含完整 post 窗，避免使用未来数据。
    """
    n = len(z)
    c = np.concatenate([[0.0], np.cumsum(z)])
    stat = np.zeros(n)
    if n <= w1 + w2:
        return stat
    idx = np.arange(w1 + w2, n)
    pre = (c[idx - w2] - c[idx - w1 - w2]) / w1
    post = (c[idx] - c[idx - w2]) / w2
    stat[idx] = (post - pre) / np.sqrt(1.0 / w1 + 1.0 / w2)
    return stat


def cusum(z, k=0.5, h=10.0):
    """CUSUM，每次越限后复位，避免持续越限造成重复触发。

    输入应为"变化检测统计量"（如 two_window_stat 的输出）而非原始
    电平：电平恒定的静默段统计量约为 0，不会累积，判停后不会立即
    重复触发；缓慢爬升时统计量持续小幅为正，累积后仍可检出。
    """
    n = len(z)
    gp = 0.0
    trig = np.zeros(n, dtype=bool)
    last_zero = np.zeros(n, dtype=int)
    lz = 0
    for i in range(n):
        gp = max(0.0, gp + z[i] - k)
        if gp <= 0:
            lz = i
        last_zero[i] = lz
        if gp > h:
            trig[i] = True
            gp = 0.0
    return trig, last_zero


def cusum_decimated(stat, k=1.0, h=10.0, stride=20):
    """先对滑窗统计量做非重叠块均值降采样，再 CUSUM。

    滑窗统计量的自相关长度约 w1+w2 个 bin，直接进 CUSUM 会让
    独立采样假设失效（一次噪声波动被连续累积，误报远超设计值）。
    按 stride（>= w1+w2）分块取均值后噪声近似独立，k/h 恢复
    常规 CUSUM 含义。返回全分辨率的 (trig, last_zero)。
    """
    n = len(stat)
    nb = n // stride
    if nb == 0:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=int)
    # 先取正部再做块均值：相邻负载关断产生的负瞬态不会稀释开启的
    # 正漂移（否则块均值正负抵消，如电风扇开启恰好紧跟电取暖器
    # 关断，正漂移被负尾抵消导致 CUSUM 无法累积而漏检）
    ds = np.maximum(stat[:nb * stride], 0.0).reshape(nb, stride).mean(axis=1)
    trig_ds, lz_ds = cusum(ds, k, h)
    trig = np.zeros(n, dtype=bool)
    trig[:nb * stride] = np.repeat(trig_ds, stride)
    lz = np.zeros(n, dtype=int)
    lz[:nb * stride] = np.minimum(np.repeat(lz_ds, stride) * stride,
                                  np.arange(nb * stride))
    return trig, lz


# ---------------- A：自适应阈值 + 双窗 GLRT ----------------
def detect_A(t, rms, thr=4.5, w1=10, w2=10):
    ev = {}
    for ch in range(1, 7):
        z, _, _ = normalize(rms[ch])
        stat = two_window_stat(z, w1, w2)
        ev[ch] = state_machine(t, z, stat > thr, pers=3)
    return ev


# ---------------- B：CUSUM / Page-Hinkley（对降采样双窗统计量累积） ----------------
def detect_B(t, rms, k=3.0, h=80.0, w=10, stride=20):
    ev = {}
    for ch in range(1, 7):
        z, _, _ = normalize(rms[ch])
        stat = two_window_stat(z, w, w)
        trig, lz = cusum_decimated(stat, k, h, stride)
        ev[ch] = state_machine(t, z, trig, pers=1, backtrack=lz)
    return ev


# ---------------- C：复相量背景扣除 + 残差检测 ----------------
def residual_z(y_ch):
    """基波导纳幅值 abs(Y1) 扣除背景后归一化（背景中值由直方图众数簇估计）。"""
    mag = np.abs(y_ch)
    z, mu, sd = normalize(mag)
    return z, mag, mu


def detect_C(t, y, thr=5.0):
    ev = {}
    for ch in range(1, 7):
        z, r, _ = residual_z(y[ch])
        stat = two_window_stat(z)
        ev[ch] = state_machine(t, z, stat > thr, pers=3)
    return ev


# ---------------- D：多尺度滑动窗统计检验 ----------------
def detect_D(t, rms, thrs=(4.5, 4.5, 4.0, 4.0), wins=(5, 10, 50, 200)):
    ev = {}
    for ch in range(1, 7):
        z, _, _ = normalize(rms[ch])
        trig = np.zeros(len(z), dtype=bool)
        for w, th in zip(wins, thrs):
            trig |= two_window_stat(z, w, w) > th
        ev[ch] = state_machine(t, z, trig, pers=2)
    return ev


# ---------------- 融合：C 残差 + A 快检 + B 慢检 ----------------
def detect_fusion(t, y, thr_A=4.5, k=3.0, h=80.0, stride=20):
    ev = {}
    for ch in range(1, 7):
        z, r, _ = residual_z(y[ch])
        stat = two_window_stat(z)
        trig_A = stat > thr_A
        trig_B, lz = cusum_decimated(stat, k, h, stride)
        # 回溯仅对 B 触发生效：A 触发时起点用当前时刻，避免 B 的累积
        # 起点把 A 的快触发事件拉早到 GT 窗口外
        bt = np.where(trig_B, lz, -1)
        ev[ch] = state_machine(t, z, trig_A | trig_B, pers=1, backtrack=bt)
    return ev
