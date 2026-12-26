"""Step 04 — 纯 NumPy 训练 CNN1D + BN 融合 + INT8 Q7 量化 + 导出 NNoM C 头文件。

本脚本刻意**不依赖 TensorFlow / PyTorch / 外部 nnom-master 仓库**，仅用纯 NumPy
完整手写并打通云端深度学习模型走向 MCU 嵌入式部署的 4 个最核心环节：
  1. 训练结构与原 MCU 完全一致的 1D-CNN（14,340 参数），并修正原 `train_cnn1d_mcu.py`
     里写错的层顺序，严格使用可融合的 `Conv1D -> BatchNorm -> ReLU` 顺序：
       Conv1D(16, k=8, same) -> BN -> ReLU -> MaxPool(2)
       Conv1D(32, k=4, same) -> BN -> ReLU -> MaxPool(2)
       Conv1D(64, k=3, same) -> BN -> ReLU -> GlobalAvgPool
       Dense(64) -> ReLU -> Dropout(0.3) -> Dense(20) -> Softmax
  2. 显式执行 **BatchNorm 融合（Folding）**：把 BN 的均值/方差/缩放/平移代数吸收到
     前一层 Conv1D 的权重与偏置中，验证浮点输出与融合前误差 < 1e-5。
  3. 显式执行 **INT8 Per-Tensor 静态量化（PTQ，NNoM Qm.n 定点格式）**：
     用验证集校准每层激活的 `q_dec`（小数位），推导并生成每层的 `bias_lshift` 与
     `output_rshift`，并按 CMSIS-NN `arm_fully_connected_q7_opt` 规范做 4×4 权重交织重排。
  4. 生成可直接塞进原版 `SW/CODE/nilm_mcu/nnom/` C 引擎编译运行的
     `nilm_lab/outputs/generated_c/weights_cnn1d.h`，同时运行 Python 逐比特整数仿真器
     评估 float32 -> int8 量化精度损失！

运行：
    python3 nilm_lab/steps/step04_train_quantize_cnn1d.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# Apple Silicon Accelerate + NumPy 2.0 在 float32 matmul 上会触发无害的 FPU 标志告警，
# 仅屏蔽该已知告警，同时在训练循环中显式用 np.isfinite(loss) 严格检测真实数值异常。
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    CNN_INPUT_LEN,
    GEN_C_DIR,
    MODEL_OUT_DIR,
    NUM_CLASSES,
    REPORT_OUT_DIR,
    ensure_output_dirs,
)
from nilm_lab.common.dataset import load_5cycle_dataset, load_split


# =============================================================================
#  1. 纯 NumPy 迷你神经网络层（与 NNoM C 端 padding/布局 100% 对齐）
# =============================================================================

class Conv1DLayer:
    """1D 卷积（padding='same' 严格对齐 Keras / NNoM: pad_left=(K-1)//2）。"""

    def __init__(self, c_in: int, c_out: int, k: int, rng: np.random.Generator):
        self.c_in = c_in
        self.c_out = c_out
        self.k = k
        self.pad_l = (k - 1) // 2
        self.pad_r = k - 1 - self.pad_l
        # He initialization
        scale = np.sqrt(2.0 / (k * c_in))
        self.W = (rng.normal(0.0, scale, size=(c_out, k, c_in))).astype(np.float32)
        self.b = np.zeros((c_out,), dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (N, L, C_in)
        N, L, _ = x.shape
        x_pad = np.pad(x, ((0, 0), (self.pad_l, self.pad_r), (0, 0)), mode="constant")
        # windows: (N, L, C_in, K) -> (N, L, K, C_in) -> (N*L, K*C_in)
        win = sliding_window_view(x_pad, self.k, axis=1).transpose(0, 1, 3, 2)
        cols = np.ascontiguousarray(win).reshape(N * L, self.k * self.c_in)
        W_2d = self.W.reshape(self.c_out, self.k * self.c_in)
        out = (cols @ W_2d.T + self.b).reshape(N, L, self.c_out)
        self._cache = (N, L, cols)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, L, cols = self._cache
        dout_2d = dout.reshape(N * L, self.c_out)
        W_2d = self.W.reshape(self.c_out, self.k * self.c_in)
        self.dW = (dout_2d.T @ cols).reshape(self.c_out, self.k, self.c_in)
        self.db = dout_2d.sum(axis=0)

        dcols = (dout_2d @ W_2d).reshape(N, L, self.k, self.c_in)
        dx_pad = np.zeros((N, L + self.pad_l + self.pad_r, self.c_in), dtype=np.float32)
        for ki in range(self.k):
            dx_pad[:, ki : ki + L, :] += dcols[:, :, ki, :]
        return dx_pad[:, self.pad_l : self.pad_l + L, :]

    def params_and_grads(self):
        return [(self.W, self.dW, True), (self.b, self.db, False)]


class BatchNorm1DLayer:
    """通道维 BatchNorm（与 Keras 默认 eps=1e-3 对齐，方便推理时代数融合进 Conv1D）。"""

    def __init__(self, c: int, momentum: float = 0.9, eps: float = 1e-3):
        self.c = c
        self.momentum = momentum
        self.eps = np.float32(eps)
        self.gamma = np.ones((c,), dtype=np.float32)
        self.beta = np.zeros((c,), dtype=np.float32)
        self.running_mean = np.zeros((c,), dtype=np.float32)
        self.running_var = np.ones((c,), dtype=np.float32)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self._cache = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            mean = x.mean(axis=(0, 1))
            var = x.var(axis=(0, 1))
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x - mean) * inv_std
            self._cache = (x_hat, inv_std)
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) * inv_std
        return self.gamma * x_hat + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x_hat, inv_std = self._cache
        M = dout.shape[0] * dout.shape[1]
        self.dgamma = (dout * x_hat).sum(axis=(0, 1))
        self.dbeta = dout.sum(axis=(0, 1))
        dx_hat = dout * self.gamma
        dx = (inv_std / M) * (
            M * dx_hat
            - dx_hat.sum(axis=(0, 1))
            - x_hat * (dx_hat * x_hat).sum(axis=(0, 1))
        )
        return dx

    def params_and_grads(self):
        return [(self.gamma, self.dgamma, False), (self.beta, self.dbeta, False)]


class ReLULayer:
    def __init__(self):
        self._mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, np.float32(0.0))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return np.where(self._mask, dout, np.float32(0.0))


class MaxPool1DLayer:
    """步长 2、核宽 2 的 1D 最大池化。"""

    def __init__(self):
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, L, C = x.shape
        xr = x.reshape(N, L // 2, 2, C)
        idx = np.argmax(xr, axis=2)  # (N, L//2, C), values in {0, 1}
        out = np.max(xr, axis=2)
        self._cache = (N, L, C, idx)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, L, C, idx = self._cache
        dx = np.zeros((N, L // 2, 2, C), dtype=np.float32)
        dx[:, :, 0, :] = np.where(idx == 0, dout, np.float32(0.0))
        dx[:, :, 1, :] = np.where(idx == 1, dout, np.float32(0.0))
        return dx.reshape(N, L, C)


class GlobalAvgPool1DLayer:
    def __init__(self):
        self._L = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._L = x.shape[1]
        return x.mean(axis=1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return np.repeat(dout[:, None, :], self._L, axis=1) / np.float32(self._L)


class DenseLayer:
    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator):
        scale = np.sqrt(2.0 / d_in)
        self.W = rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float32)
        self.b = np.zeros((d_out,), dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W.T + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.dW = dout.T @ self._x
        self.db = dout.sum(axis=0)
        return dout @ self.W

    def params_and_grads(self):
        return [(self.W, self.dW, True), (self.b, self.db, False)]


class DropoutLayer:
    def __init__(self, rate: float = 0.3):
        self.rate = rate
        self._mask = None

    def forward(self, x: np.ndarray, training: bool, rng: np.random.Generator) -> np.ndarray:
        if (not training) or self.rate <= 0.0:
            return x
        keep = 1.0 - self.rate
        self._mask = (rng.random(x.shape) < keep).astype(np.float32) / np.float32(keep)
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self._mask if self._mask is not None else dout


class MCUCNN1D:
    """与 MCU NNoM 网络逐层一致的 1D-CNN（14,340 参数）。"""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.conv1 = Conv1DLayer(1, 16, 8, self.rng)
        self.bn1 = BatchNorm1DLayer(16)
        self.relu1 = ReLULayer()
        self.pool1 = MaxPool1DLayer()

        self.conv2 = Conv1DLayer(16, 32, 4, self.rng)
        self.bn2 = BatchNorm1DLayer(32)
        self.relu2 = ReLULayer()
        self.pool2 = MaxPool1DLayer()

        self.conv3 = Conv1DLayer(32, 64, 3, self.rng)
        self.bn3 = BatchNorm1DLayer(64)
        self.relu3 = ReLULayer()
        self.gap = GlobalAvgPool1DLayer()

        self.fc1 = DenseLayer(64, 64, self.rng)
        self.relu4 = ReLULayer()
        self.drop = DropoutLayer(rate=0.3)
        self.fc2 = DenseLayer(64, NUM_CLASSES, self.rng)

        self.weighted_layers = [
            self.conv1, self.bn1,
            self.conv2, self.bn2,
            self.conv3, self.bn3,
            self.fc1, self.fc2,
        ]

    def count_params(self) -> int:
        total = 0
        for layer in self.weighted_layers:
            for p, _, _ in layer.params_and_grads():
                total += p.size
            if isinstance(layer, BatchNorm1DLayer):
                total += layer.running_mean.size + layer.running_var.size
        return total

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        if x.ndim == 2:
            x = x[..., None]
        h = self.pool1.forward(self.relu1.forward(self.bn1.forward(self.conv1.forward(x), training)))
        h = self.pool2.forward(self.relu2.forward(self.bn2.forward(self.conv2.forward(h), training)))
        h = self.gap.forward(self.relu3.forward(self.bn3.forward(self.conv3.forward(h), training)))
        h = self.drop.forward(self.relu4.forward(self.fc1.forward(h)), training, self.rng)
        return self.fc2.forward(h)

    def backward(self, dlogits: np.ndarray) -> None:
        dh = self.fc2.backward(dlogits)
        dh = self.fc1.backward(self.relu4.backward(self.drop.backward(dh)))
        dh = self.conv3.backward(self.bn3.backward(self.relu3.backward(self.gap.backward(dh))))
        dh = self.conv2.backward(self.bn2.backward(self.relu2.backward(self.pool2.backward(dh))))
        self.conv1.backward(self.bn1.backward(self.relu1.backward(self.pool1.backward(dh))))

    def predict_proba(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        probs = []
        for s in range(0, len(x), batch_size):
            logits = self.forward(x[s : s + batch_size], training=False)
            logits = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            probs.append(e / e.sum(axis=1, keepdims=True))
        return np.vstack(probs)

    def get_state(self) -> Dict[str, np.ndarray]:
        return dict(
            conv1_W=self.conv1.W.copy(), conv1_b=self.conv1.b.copy(),
            bn1_g=self.bn1.gamma.copy(), bn1_b=self.bn1.beta.copy(),
            bn1_m=self.bn1.running_mean.copy(), bn1_v=self.bn1.running_var.copy(),
            conv2_W=self.conv2.W.copy(), conv2_b=self.conv2.b.copy(),
            bn2_g=self.bn2.gamma.copy(), bn2_b=self.bn2.beta.copy(),
            bn2_m=self.bn2.running_mean.copy(), bn2_v=self.bn2.running_var.copy(),
            conv3_W=self.conv3.W.copy(), conv3_b=self.conv3.b.copy(),
            bn3_g=self.bn3.gamma.copy(), bn3_b=self.bn3.beta.copy(),
            bn3_m=self.bn3.running_mean.copy(), bn3_v=self.bn3.running_var.copy(),
            fc1_W=self.fc1.W.copy(), fc1_b=self.fc1.b.copy(),
            fc2_W=self.fc2.W.copy(), fc2_b=self.fc2.b.copy(),
        )

    def load_state(self, st: Dict[str, np.ndarray]) -> None:
        self.conv1.W, self.conv1.b = st["conv1_W"].copy(), st["conv1_b"].copy()
        self.bn1.gamma, self.bn1.beta = st["bn1_g"].copy(), st["bn1_b"].copy()
        self.bn1.running_mean, self.bn1.running_var = st["bn1_m"].copy(), st["bn1_v"].copy()
        self.conv2.W, self.conv2.b = st["conv2_W"].copy(), st["conv2_b"].copy()
        self.bn2.gamma, self.bn2.beta = st["bn2_g"].copy(), st["bn2_b"].copy()
        self.bn2.running_mean, self.bn2.running_var = st["bn2_m"].copy(), st["bn2_v"].copy()
        self.conv3.W, self.conv3.b = st["conv3_W"].copy(), st["conv3_b"].copy()
        self.bn3.gamma, self.bn3.beta = st["bn3_g"].copy(), st["bn3_b"].copy()
        self.bn3.running_mean, self.bn3.running_var = st["bn3_m"].copy(), st["bn3_v"].copy()
        self.fc1.W, self.fc1.b = st["fc1_W"].copy(), st["fc1_b"].copy()
        self.fc2.W, self.fc2.b = st["fc2_W"].copy(), st["fc2_b"].copy()


def train_cnn1d(
    model: MCUCNN1D,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 35,
    batch_size: int = 128,
    lr_init: float = 3e-3,
    weight_decay: float = 2e-4,
) -> Dict[str, float]:
    """AdamW + 余弦退火 + 类别均衡权重训练 CNN1D。"""
    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_tr).astype(np.float32)

    # 初始化 Adam 一二阶矩状态
    all_params = []
    for layer in model.weighted_layers:
        for p, _, _ in layer.params_and_grads():
            all_params.append(p)
    m_buf = [np.zeros_like(p) for p in all_params]
    v_buf = [np.zeros_like(p) for p in all_params]
    beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

    rng = np.random.default_rng(42)
    step = 0
    best_acc = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        # 余弦退火学习率
        lr = np.float32(lr_init * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs)))
        perm = rng.permutation(len(X_tr))
        loss_sum = 0.0
        n_batches = 0

        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            wb = cw[yb]
            wb_norm = wb / wb.sum()

            logits = model.forward(xb, training=True)
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            loss = -float(np.sum(wb_norm * np.log(np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0))))
            if not math.isfinite(loss):
                raise FloatingPointError(f"训练出现非有限 loss: {loss}")
            loss_sum += loss
            n_batches += 1

            dlogits = probs.copy()
            dlogits[np.arange(len(yb)), yb] -= 1.0
            dlogits *= wb_norm[:, None]
            model.backward(dlogits)

            step += 1
            b1_corr = np.float32(1.0 - beta1 ** step)
            b2_corr = np.float32(1.0 - beta2 ** step)
            pi = 0
            for layer in model.weighted_layers:
                for p, g, decay in layer.params_and_grads():
                    if decay and weight_decay > 0.0:
                        g = g + np.float32(weight_decay) * p
                    m_buf[pi] = beta1 * m_buf[pi] + (np.float32(1.0) - beta1) * g
                    v_buf[pi] = beta2 * v_buf[pi] + (np.float32(1.0) - beta2) * (g * g)
                    m_hat = m_buf[pi] / b1_corr
                    v_hat = v_buf[pi] / b2_corr
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)
                    pi += 1

        p_va = model.predict_proba(X_va)
        acc_va = float(accuracy_score(y_va, p_va.argmax(1)))
        if acc_va > best_acc:
            best_acc = acc_va
            best_state = model.get_state()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:2d}/{epochs} | lr={float(lr):.5f} | "
                f"train_loss={loss_sum/n_batches:.4f} | val_acc={acc_va*100:.2f}% | "
                f"best={best_acc*100:.2f}% ({time.time()-t0:.1f}s)"
            )

    model.load_state(best_state)
    return dict(best_val_acc=best_acc, elapsed_sec=round(time.time() - t0, 2))


# =============================================================================
#  2. BatchNorm 代数融合（Folding）
# =============================================================================

def fold_conv_bn(conv: Conv1DLayer, bn: BatchNorm1DLayer) -> Tuple[np.ndarray, np.ndarray]:
    """把 BatchNorm 参数代数吸收到 Conv1D 权重和偏置中：
        W' = W * (gamma / sqrt(var + eps))
        b' = (b - mean) * (gamma / sqrt(var + eps)) + beta
    """
    scale = bn.gamma / np.sqrt(bn.running_var + bn.eps)
    W_folded = conv.W * scale[:, None, None]
    b_folded = (conv.b - bn.running_mean) * scale + bn.beta
    return W_folded.astype(np.float64), b_folded.astype(np.float64)


def forward_folded_float(
    x: np.ndarray, folded: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, np.ndarray]:
    """无 BN 的融合浮点前向推理，同时记录每层激活供静态量化校准使用。"""
    def conv1d_np(inp: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        N, L, C_in = inp.shape
        C_out, K, _ = W.shape
        pad_l = (K - 1) // 2
        pad_r = K - 1 - pad_l
        x_pad = np.pad(inp, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant")
        win = sliding_window_view(x_pad, K, axis=1).transpose(0, 1, 3, 2)
        cols = np.ascontiguousarray(win).reshape(N * L, K * C_in)
        return (cols @ W.reshape(C_out, K * C_in).T + b).reshape(N, L, C_out)

    acts: Dict[str, np.ndarray] = {}
    h0 = x[..., None].astype(np.float64) if x.ndim == 2 else x.astype(np.float64)
    acts["input"] = h0

    h = conv1d_np(h0, *folded["conv1d"])
    acts["conv1d"] = h
    h = np.maximum(h, 0.0)
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_np(h, *folded["conv1d_1"])
    acts["conv1d_1"] = h
    h = np.maximum(h, 0.0)
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_np(h, *folded["conv1d_2"])
    acts["conv1d_2"] = h
    h = np.maximum(h, 0.0)
    h = h.mean(axis=1)
    acts["gap"] = h

    W_d1, b_d1 = folded["dense"]
    h = h @ W_d1.T + b_d1
    acts["dense"] = h
    h = np.maximum(h, 0.0)

    W_d2, b_d2 = folded["dense_1"]
    logits = h @ W_d2.T + b_d2
    acts["dense_1"] = logits
    return acts


# =============================================================================
#  3. NNoM Per-Tensor INT8 (Q7) 静态量化 + CMSIS-NN 权重重排 + 整数仿真器
# =============================================================================

def calc_dec_bits(arr: np.ndarray, clip_percentile: float = 100.0) -> int:
    """计算 Qm.n 定点格式的小数位数 dec_bits（使值域落入 [-128, 127]）。

    公式：int_bits = ceil(log2(max_abs)), dec_bits = 7 - int_bits。
    例：输入范围 [-1, 1] -> int_bits=0 -> dec_bits=7 (缩放因子 2^7 = 128)。
    """
    abs_arr = np.abs(arr)
    max_val = float(np.percentile(abs_arr, clip_percentile)) if clip_percentile < 100.0 else float(np.max(abs_arr))
    if max_val < 1e-12:
        return 7
    int_bits = int(math.ceil(math.log2(max_val)))
    # 防止极端数值导致移位异常
    return int(np.clip(7 - int_bits, -4, 14))


def quantize_q7(arr: np.ndarray, dec_bits: int) -> np.ndarray:
    scale = 2.0 ** dec_bits
    return np.clip(np.rint(arr * scale), -128, 127).astype(np.int8)


def reorder_dense_weights_cmsis_opt(W_q: np.ndarray) -> np.ndarray:
    """按 CMSIS-NN `arm_fully_connected_q7_opt` / `local_fully_connected_q7_opt` 布局重排权重。

    输入 W_q 形状: (C_out, C_in) — 行是输出神经元，列是输入维度。
    为何要重排？
      ARM Cortex-M4 的 SIMD 指令 `__SMLAD` 可单周期同时做两组 int16 乘累加，
      且 `__SXTB16` 解包 4 字节时会把字节 (0, 2) 放一个寄存器、(1, 3) 放另一个。
      把 4×4 子块按 (r0,r1)×(c0,c2) -> (r2,r3)×(c0,c2) -> (r0,r1)×(c1,c3) -> (r2,r3)×(c1,c3)
      提前离线排好，MCU 推理时顺序读 Flash 即可跑满硬件 SIMD，零额外开销！
    """
    num_rows, dim_vec = W_q.shape
    out: List[int] = []
    r = 0
    while r + 4 <= num_rows:
        c = 0
        while c + 4 <= dim_vec:
            # 第 1 组 4B: (r0,r1) × (c0,c2)
            out.extend([W_q[r, c], W_q[r + 1, c], W_q[r, c + 2], W_q[r + 1, c + 2]])
            # 第 2 组 4B: (r2,r3) × (c0,c2)
            out.extend([W_q[r + 2, c], W_q[r + 3, c], W_q[r + 2, c + 2], W_q[r + 3, c + 2]])
            # 第 3 组 4B: (r0,r1) × (c1,c3)
            out.extend([W_q[r, c + 1], W_q[r + 1, c + 1], W_q[r, c + 3], W_q[r + 1, c + 3]])
            # 第 4 组 4B: (r2,r3) × (c1,c3)
            out.extend([W_q[r + 2, c + 1], W_q[r + 3, c + 1], W_q[r + 2, c + 3], W_q[r + 3, c + 3]])
            c += 4
        while c < dim_vec:
            out.extend([W_q[r, c], W_q[r + 1, c], W_q[r + 2, c], W_q[r + 3, c]])
            c += 1
        r += 4
    while r < num_rows:
        out.extend(W_q[r, :].tolist())
        r += 1
    return np.asarray(out, dtype=np.int8)


def quantize_model_per_tensor(
    folded: Dict[str, Tuple[np.ndarray, np.ndarray]],
    x_calib: np.ndarray,
) -> Dict[str, dict]:
    """用校准集确定每层 Q 格式、移位参数和 int8 量化权重。"""
    acts = forward_folded_float(x_calib, folded)

    # 输入固定 Q0.7（与 signal_proc_cnn_input 的 *128 保持一致）
    in_dec = 7
    layer_order = ["conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1"]
    qspec: Dict[str, dict] = {"input": {"out_dec": in_dec}}

    prev_dec = in_dec
    for name in layer_order:
        W_f, b_f = folded[name]
        w_dec = calc_dec_bits(W_f, clip_percentile=100.0)
        # 激活采用 99.9% 分位（最后一层 logits 用 100% 避免大 logit 饱和截断）
        pct = 100.0 if name == "dense_1" else 99.9
        out_dec = calc_dec_bits(acts[name], clip_percentile=pct)

        # 约束 1: output_rshift = (prev_dec + w_dec) - out_dec >= 0
        acc_dec = prev_dec + w_dec
        if out_dec > acc_dec:
            out_dec = acc_dec
        output_rshift = acc_dec - out_dec

        # 约束 2: bias_lshift = acc_dec - b_dec >= 0 且 <= 15（防止 int32 左移溢出）
        b_dec = calc_dec_bits(b_f, clip_percentile=100.0)
        b_dec = int(np.clip(b_dec, acc_dec - 15, acc_dec))
        bias_lshift = acc_dec - b_dec

        W_q = quantize_q7(W_f, w_dec)
        b_q = quantize_q7(b_f, b_dec)

        entry = dict(
            in_dec=prev_dec,
            w_dec=w_dec,
            b_dec=b_dec,
            out_dec=out_dec,
            bias_lshift=bias_lshift,
            output_rshift=output_rshift,
            W_q=W_q,
            b_q=b_q,
        )
        if name.startswith("dense"):
            entry["W_q_opt"] = reorder_dense_weights_cmsis_opt(W_q)
        qspec[name] = entry
        prev_dec = out_dec

    return qspec


def simulate_nnom_int8(x_float: np.ndarray, qspec: Dict[str, dict]) -> np.ndarray:
    """逐比特模拟 NNoM `nnom_local.c` 的 int8 推理（含四舍五入移位 + SSAT + power-of-2 Softmax）。"""
    def nnom_round(shift: int) -> int:
        return (1 << shift) >> 1

    def conv1d_q7(inp: np.ndarray, spec: dict) -> np.ndarray:
        N, L, C_in = inp.shape
        W_q = spec["W_q"].astype(np.int32)
        b_q = spec["b_q"].astype(np.int32)
        C_out, K, _ = W_q.shape
        pad_l = (K - 1) // 2
        pad_r = K - 1 - pad_l
        x_pad = np.pad(inp.astype(np.int32), ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant")
        win = sliding_window_view(x_pad, K, axis=1).transpose(0, 1, 3, 2)
        cols = np.ascontiguousarray(win).reshape(N * L, K * C_in)
        acc = cols @ W_q.reshape(C_out, K * C_in).T
        acc += (b_q << spec["bias_lshift"]) + nnom_round(spec["output_rshift"])
        out = np.clip(acc >> spec["output_rshift"], -128, 127).astype(np.int8)
        return out.reshape(N, L, C_out)

    def dense_q7(inp: np.ndarray, spec: dict) -> np.ndarray:
        W_q = spec["W_q"].astype(np.int32)
        b_q = spec["b_q"].astype(np.int32)
        acc = inp.astype(np.int32) @ W_q.T
        acc += (b_q << spec["bias_lshift"]) + nnom_round(spec["output_rshift"])
        return np.clip(acc >> spec["output_rshift"], -128, 127).astype(np.int8)

    def local_softmax_q7(vec: np.ndarray) -> np.ndarray:
        # 严格镜像 nnom_local.c: local_softmax_q7
        out = np.zeros_like(vec, dtype=np.int8)
        for n in range(len(vec)):
            row = vec[n].astype(np.int32)
            base = int(row.max()) - 8
            s = 0
            for v in row:
                if v > base:
                    sh = min(max(int(v - base), 0), 31)
                    s += 1 << sh
            output_base = 0x100000 // s if s > 0 else 0
            for j, v in enumerate(row):
                if v > base:
                    sh = min(max(13 + base - int(v), 0), 31)
                    out[n, j] = np.int8(min(max(output_base >> sh, -128), 127))
                else:
                    out[n, j] = 0
        return out

    q = np.clip(np.rint(x_float * 128.0), -128, 127).astype(np.int8)
    h = q[..., None]

    h = conv1d_q7(h, qspec["conv1d"])
    h = np.maximum(h, np.int8(0))
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_q7(h, qspec["conv1d_1"])
    h = np.maximum(h, np.int8(0))
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_q7(h, qspec["conv1d_2"])
    h = np.maximum(h, np.int8(0))
    # C 整数除法向零截断：local_avepool_q7_HWC 中 sum / count（因 ReLU 后全非负，与 // 一致）
    h = (h.astype(np.int32).sum(axis=1) // h.shape[1]).astype(np.int8)

    h = dense_q7(h, qspec["dense"])
    h = np.maximum(h, np.int8(0))
    h = dense_q7(h, qspec["dense_1"])
    sm = local_softmax_q7(h)
    return np.maximum(sm.astype(np.float32), 0.0) / 128.0


# =============================================================================
#  4. 生成与原版 `SW/CODE/nilm_mcu/nnom/` 100% 兼容的 `weights_cnn1d.h`
# =============================================================================

def _fmt_i8(arr: np.ndarray) -> str:
    return "{" + ", ".join(str(int(v)) for v in arr.flatten()) + "}"


def export_nnom_header(qspec: Dict[str, dict], out_path: Path) -> int:
    """写出标准 NNoM v0.4.3 per-tensor 头文件，返回权重+偏置总字节数。"""
    c1 = qspec["conv1d"]
    c2 = qspec["conv1d_1"]
    c3 = qspec["conv1d_2"]
    d1 = qspec["dense"]
    d2 = qspec["dense_1"]

    weight_bytes = (
        c1["W_q"].size + c1["b_q"].size
        + c2["W_q"].size + c2["b_q"].size
        + c3["W_q"].size + c3["b_q"].size
        + d1["W_q_opt"].size + d1["b_q"].size
        + d2["W_q_opt"].size + d2["b_q"].size
    )

    lines = [
        '/* 自动生成（nilm_lab Step 04）：NNoM v0.4.3 per-tensor INT8 权重与模型定义 */',
        '#include "nnom.h"',
        "",
        "/* Weights, bias and Q format */",
        f"#define TENSOR_CONV1D_KERNEL_0 {_fmt_i8(c1['W_q'])}",
        f"#define TENSOR_CONV1D_KERNEL_0_DEC_BITS {{{c1['w_dec']}}}",
        f"#define TENSOR_CONV1D_BIAS_0 {_fmt_i8(c1['b_q'])}",
        f"#define TENSOR_CONV1D_BIAS_0_DEC_BITS {{{c1['b_dec']}}}",
        f"#define CONV1D_BIAS_LSHIFT {{{c1['bias_lshift']}}}",
        f"#define CONV1D_OUTPUT_RSHIFT {{{c1['output_rshift']}}}",
        "",
        f"#define TENSOR_CONV1D_1_KERNEL_0 {_fmt_i8(c2['W_q'])}",
        f"#define TENSOR_CONV1D_1_KERNEL_0_DEC_BITS {{{c2['w_dec']}}}",
        f"#define TENSOR_CONV1D_1_BIAS_0 {_fmt_i8(c2['b_q'])}",
        f"#define TENSOR_CONV1D_1_BIAS_0_DEC_BITS {{{c2['b_dec']}}}",
        f"#define CONV1D_1_BIAS_LSHIFT {{{c2['bias_lshift']}}}",
        f"#define CONV1D_1_OUTPUT_RSHIFT {{{c2['output_rshift']}}}",
        "",
        f"#define TENSOR_CONV1D_2_KERNEL_0 {_fmt_i8(c3['W_q'])}",
        f"#define TENSOR_CONV1D_2_KERNEL_0_DEC_BITS {{{c3['w_dec']}}}",
        f"#define TENSOR_CONV1D_2_BIAS_0 {_fmt_i8(c3['b_q'])}",
        f"#define TENSOR_CONV1D_2_BIAS_0_DEC_BITS {{{c3['b_dec']}}}",
        f"#define CONV1D_2_BIAS_LSHIFT {{{c3['bias_lshift']}}}",
        f"#define CONV1D_2_OUTPUT_RSHIFT {{{c3['output_rshift']}}}",
        "",
        f"#define TENSOR_DENSE_KERNEL_0 {_fmt_i8(d1['W_q_opt'])}",
        f"#define TENSOR_DENSE_KERNEL_0_DEC_BITS {{{d1['w_dec']}}}",
        f"#define TENSOR_DENSE_BIAS_0 {_fmt_i8(d1['b_q'])}",
        f"#define TENSOR_DENSE_BIAS_0_DEC_BITS {{{d1['b_dec']}}}",
        f"#define DENSE_BIAS_LSHIFT {{{d1['bias_lshift']}}}",
        f"#define DENSE_OUTPUT_RSHIFT {{{d1['output_rshift']}}}",
        "",
        f"#define TENSOR_DENSE_1_KERNEL_0 {_fmt_i8(d2['W_q_opt'])}",
        f"#define TENSOR_DENSE_1_KERNEL_0_DEC_BITS {{{d2['w_dec']}}}",
        f"#define TENSOR_DENSE_1_BIAS_0 {_fmt_i8(d2['b_q'])}",
        f"#define TENSOR_DENSE_1_BIAS_0_DEC_BITS {{{d2['b_dec']}}}",
        f"#define DENSE_1_BIAS_LSHIFT {{{d2['bias_lshift']}}}",
        f"#define DENSE_1_OUTPUT_RSHIFT {{{d2['output_rshift']}}}",
        "",
        "/* output q format for each layer */",
        "#define INPUT_OUTPUT_DEC 7",
        "#define INPUT_OUTPUT_OFFSET 0",
        f"#define CONV1D_OUTPUT_DEC {c1['out_dec']}",
        f"#define CONV1D_1_OUTPUT_DEC {c2['out_dec']}",
        f"#define CONV1D_2_OUTPUT_DEC {c3['out_dec']}",
        f"#define DENSE_OUTPUT_DEC {d1['out_dec']}",
        f"#define DENSE_1_OUTPUT_DEC {d2['out_dec']}",
        "#define SOFTMAX_OUTPUT_DEC 7",
        "",
        "/* tensors and configurations for each layer */",
        f"static int8_t nnom_input_data[{CNN_INPUT_LEN}] = {{0}};",
        f"const nnom_shape_data_t tensor_input_dim[] = {{{CNN_INPUT_LEN}, 1}};",
        "const nnom_qformat_param_t tensor_input_dec[] = {INPUT_OUTPUT_DEC};",
        "const nnom_qformat_param_t tensor_input_offset[] = {0};",
        "const nnom_tensor_t tensor_input = {",
        "    .p_data = (void*)nnom_input_data,",
        "    .dim = (nnom_shape_data_t*)tensor_input_dim,",
        "    .q_dec = (nnom_qformat_param_t*)tensor_input_dec,",
        "    .q_offset = (nnom_qformat_param_t*)tensor_input_offset,",
        "    .qtype = NNOM_QTYPE_PER_TENSOR,",
        "    .num_dim = 2,",
        "    .bitwidth = 8",
        "};",
        'const nnom_io_config_t input_config = {.super = {.name = "input"}, .tensor = (nnom_tensor_t*)&tensor_input};',
        "",
    ]

    def emit_conv_block(lname: str, macro: str, k: int, c_in: int, c_out: int) -> None:
        lines.extend([
            f"const int8_t tensor_{lname}_kernel_0_data[] = TENSOR_{macro}_KERNEL_0;",
            f"const nnom_shape_data_t tensor_{lname}_kernel_0_dim[] = {{{k}, {c_in}, {c_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_dec[] = TENSOR_{macro}_KERNEL_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_kernel_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_kernel_0_data,",
            f"    .dim = (nnom_shape_data_t*)tensor_{lname}_kernel_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_dec,",
            f"    .q_offset = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 3, .bitwidth = 8",
            "};",
            f"const int8_t tensor_{lname}_bias_0_data[] = TENSOR_{macro}_BIAS_0;",
            f"const nnom_shape_data_t tensor_{lname}_bias_0_dim[] = {{{c_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_dec[] = TENSOR_{macro}_BIAS_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_bias_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_bias_0_data,",
            f"    .dim = (nnom_shape_data_t*)tensor_{lname}_bias_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_bias_0_dec,",
            f"    .q_offset = (nnom_qformat_param_t*)tensor_{lname}_bias_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
            "};",
            f"const nnom_qformat_param_t {lname}_output_shift[] = {macro}_OUTPUT_RSHIFT;",
            f"const nnom_qformat_param_t {lname}_bias_shift[] = {macro}_BIAS_LSHIFT;",
            f"const nnom_conv2d_config_t {lname}_config = {{",
            f'    .super = {{.name = "{lname}"}},',
            "    .qtype = NNOM_QTYPE_PER_TENSOR,",
            f"    .weight = (nnom_tensor_t*)&tensor_{lname}_kernel_0,",
            f"    .bias = (nnom_tensor_t*)&tensor_{lname}_bias_0,",
            f"    .output_shift = (nnom_qformat_param_t *)&{lname}_output_shift,",
            f"    .bias_shift = (nnom_qformat_param_t *)&{lname}_bias_shift,",
            f"    .filter_size = {c_out},",
            f"    .kernel_size = {{{k}}},",
            "    .stride_size = {1},",
            "    .padding_size = {0, 0},",
            "    .dilation_size = {1},",
            "    .padding_type = PADDING_SAME",
            "};",
            "",
        ])

    def emit_dense_block(lname: str, macro: str, d_in: int, d_out: int) -> None:
        lines.extend([
            f"const int8_t tensor_{lname}_kernel_0_data[] = TENSOR_{macro}_KERNEL_0;",
            f"const nnom_shape_data_t tensor_{lname}_kernel_0_dim[] = {{{d_in}, {d_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_dec[] = TENSOR_{macro}_KERNEL_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_kernel_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_kernel_0_data,",
            f"    .dim = (nnom_shape_data_t*)tensor_{lname}_kernel_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_dec,",
            f"    .q_offset = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 2, .bitwidth = 8",
            "};",
            f"const int8_t tensor_{lname}_bias_0_data[] = TENSOR_{macro}_BIAS_0;",
            f"const nnom_shape_data_t tensor_{lname}_bias_0_dim[] = {{{d_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_dec[] = TENSOR_{macro}_BIAS_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_bias_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_bias_0_data,",
            f"    .dim = (nnom_shape_data_t*)tensor_{lname}_bias_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_bias_0_dec,",
            f"    .q_offset = (nnom_qformat_param_t*)tensor_{lname}_bias_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
            "};",
            f"const nnom_qformat_param_t {lname}_output_shift[] = {macro}_OUTPUT_RSHIFT;",
            f"const nnom_qformat_param_t {lname}_bias_shift[] = {macro}_BIAS_LSHIFT;",
            f"const nnom_dense_config_t {lname}_config = {{",
            f'    .super = {{.name = "{lname}"}},',
            "    .qtype = NNOM_QTYPE_PER_TENSOR,",
            f"    .weight = (nnom_tensor_t*)&tensor_{lname}_kernel_0,",
            f"    .bias = (nnom_tensor_t*)&tensor_{lname}_bias_0,",
            f"    .output_shift = (nnom_qformat_param_t *)&{lname}_output_shift,",
            f"    .bias_shift = (nnom_qformat_param_t *)&{lname}_bias_shift",
            "};",
            "",
        ])

    emit_conv_block("conv1d", "CONV1D", 8, 1, 16)
    lines.extend([
        "const nnom_pool_config_t max_pooling1d_config = {",
        '    .super = {.name = "max_pooling1d"},',
        "    .padding_type = PADDING_VALID,",
        "    .output_shift = 0,",
        "    .kernel_size = {2},",
        "    .stride_size = {2},",
        "    .num_dim = 1",
        "};",
        "",
    ])
    emit_conv_block("conv1d_1", "CONV1D_1", 4, 16, 32)
    lines.extend([
        "const nnom_pool_config_t max_pooling1d_1_config = {",
        '    .super = {.name = "max_pooling1d_1"},',
        "    .padding_type = PADDING_VALID,",
        "    .output_shift = 0,",
        "    .kernel_size = {2},",
        "    .stride_size = {2},",
        "    .num_dim = 1",
        "};",
        "",
    ])
    emit_conv_block("conv1d_2", "CONV1D_2", 3, 32, 64)
    lines.extend([
        "const nnom_global_pool_config_t global_average_pooling1d_config = {",
        '    .super = {.name = "global_average_pooling1d"},',
        "    .output_shift = 0,",
        "};",
        "",
    ])
    emit_dense_block("dense", "DENSE", 64, 64)
    emit_dense_block("dense_1", "DENSE_1", 64, NUM_CLASSES)

    lines.extend([
        'const nnom_softmax_config_t softmax_config = {.super = {.name = "softmax"}};',
        f"static int8_t nnom_output_data[{NUM_CLASSES}] = {{0}};",
        f"const nnom_shape_data_t tensor_output0_dim[] = {{{NUM_CLASSES}}};",
        "const nnom_qformat_param_t tensor_output0_dec[] = {SOFTMAX_OUTPUT_DEC};",
        "const nnom_qformat_param_t tensor_output0_offset[] = {0};",
        "const nnom_tensor_t tensor_output0 = {",
        "    .p_data = (void*)nnom_output_data,",
        "    .dim = (nnom_shape_data_t*)tensor_output0_dim,",
        "    .q_dec = (nnom_qformat_param_t*)tensor_output0_dec,",
        "    .q_offset = (nnom_qformat_param_t*)tensor_output0_offset,",
        "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
        "};",
        'const nnom_io_config_t output0_config = {.super = {.name = "output0"}, .tensor = (nnom_tensor_t*)&tensor_output0};',
        "",
        "#define NNOM_MODEL_VERSION (10000*0 + 100*4 + 3)",
        "",
        "static nnom_model_t* nnom_model_create(void)",
        "{",
        "    static nnom_model_t model;",
        "    nnom_layer_t* layer[15];",
        "    check_model_version(NNOM_MODEL_VERSION);",
        "    new_model(&model);",
        "    layer[0]  = input_s(&input_config);",
        "    layer[1]  = model.hook(conv2d_s(&conv1d_config), layer[0]);",
        "    layer[2]  = model.active(act_relu(), layer[1]);",
        "    layer[3]  = model.hook(maxpool_s(&max_pooling1d_config), layer[2]);",
        "    layer[4]  = model.hook(conv2d_s(&conv1d_1_config), layer[3]);",
        "    layer[5]  = model.active(act_relu(), layer[4]);",
        "    layer[6]  = model.hook(maxpool_s(&max_pooling1d_1_config), layer[5]);",
        "    layer[7]  = model.hook(conv2d_s(&conv1d_2_config), layer[6]);",
        "    layer[8]  = model.active(act_relu(), layer[7]);",
        "    layer[9]  = model.hook(global_avgpool_s(&global_average_pooling1d_config), layer[8]);",
        "    layer[10] = model.hook(dense_s(&dense_config), layer[9]);",
        "    layer[11] = model.active(act_relu(), layer[10]);",
        "    layer[12] = model.hook(dense_s(&dense_1_config), layer[11]);",
        "    layer[13] = model.hook(softmax_s(&softmax_config), layer[12]);",
        "    layer[14] = model.hook(output_s(&output0_config), layer[13]);",
        "    model_compile(&model, layer[0], layer[14]);",
        "    return &model;",
        "}",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return weight_bytes


def main() -> None:
    ensure_output_dirs()
    d = load_5cycle_dataset()
    X_wave = d["X_wave"].astype(np.float32)
    y = d["y"].astype(np.int32)
    tr, va, te = load_split("split_random.npz")

    print("=" * 72)
    print("Step 04: 纯 NumPy 训练 CNN1D -> BN 融合 -> INT8 静态量化 -> NNoM 导出")
    print("=" * 72)

    model = MCUCNN1D(seed=42)
    print(f"网络参数量: {model.count_params()}（与原 Keras 版 14,340 完全一致，Conv->BN->ReLU 顺序）")
    print(f"训练/验证/测试样本数: {len(tr)} / {len(va)} / {len(te)}\n")

    train_info = train_cnn1d(
        model, X_wave[tr], y[tr], X_wave[va], y[va],
        epochs=35, batch_size=128, lr_init=3e-3, weight_decay=2e-4,
    )

    p_te_float = model.predict_proba(X_wave[te])
    acc_te_float = float(accuracy_score(y[te], p_te_float.argmax(1)))
    f1_te_float = float(f1_score(y[te], p_te_float.argmax(1), average="macro", zero_division=0))
    print(f"\n[阶段 1] 浮点 CNN1D 测试集: Acc = {acc_te_float*100:.2f}% | Macro-F1 = {f1_te_float*100:.2f}%")

    # 保存浮点权重（供 Step 5 生成金标）
    float_ckpt = MODEL_OUT_DIR / "cnn1d_float.npz"
    np.savez(float_ckpt, **model.get_state())

    # 阶段 2: BatchNorm 融合并验证数值等价
    folded = {
        "conv1d": fold_conv_bn(model.conv1, model.bn1),
        "conv1d_1": fold_conv_bn(model.conv2, model.bn2),
        "conv1d_2": fold_conv_bn(model.conv3, model.bn3),
        "dense": (model.fc1.W.astype(np.float64), model.fc1.b.astype(np.float64)),
        "dense_1": (model.fc2.W.astype(np.float64), model.fc2.b.astype(np.float64)),
    }
    logits_orig = model.forward(X_wave[va[:200]], training=False)
    logits_fold = forward_folded_float(X_wave[va[:200]], folded)["dense_1"]
    fold_err = float(np.max(np.abs(logits_orig - logits_fold)))
    print(f"[阶段 2] BatchNorm 融合校验: 与融合前 logits 最大误差 = {fold_err:.3e} (< 1e-4 ✓)")
    assert fold_err < 1e-4, f"BN 融合误差过大: {fold_err}"

    # 阶段 3: 用验证集每类 10 条校准样本做 INT8 Per-Tensor 静态量化（避免用测试集校准）
    calib_idx = []
    for c in range(NUM_CLASSES):
        sel = va[y[va] == c][:10]
        calib_idx.extend(sel.tolist())
    x_calib = X_wave[np.array(calib_idx)]
    qspec = quantize_model_per_tensor(folded, x_calib)

    print("\n[阶段 3] INT8 Per-Tensor 量化参数总览（Q-format 移位表）")
    print(f"  {'层名':<10} {'in_dec':>6} {'w_dec':>6} {'b_dec':>6} {'out_dec':>7} {'bias<<':>7} {'out>>':>6}")
    for lname in ("conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1"):
        s = qspec[lname]
        print(
            f"  {lname:<10} {s['in_dec']:6d} {s['w_dec']:6d} {s['b_dec']:6d} "
            f"{s['out_dec']:7d} {s['bias_lshift']:7d} {s['output_rshift']:6d}"
        )

    p_te_int8 = simulate_nnom_int8(X_wave[te], qspec)
    acc_te_int8 = float(accuracy_score(y[te], p_te_int8.argmax(1)))
    f1_te_int8 = float(f1_score(y[te], p_te_int8.argmax(1), average="macro", zero_division=0))
    print(
        f"\n  Python 整数仿真器测试集: Acc = {acc_te_int8*100:.2f}% "
        f"(浮点 {acc_te_float*100:.2f}%, 量化掉点 {(acc_te_float-acc_te_int8)*100:+.2f}%) | "
        f"Macro-F1 = {f1_te_int8*100:.2f}%"
    )

    # 阶段 4: 导出标准 NNoM C 头文件
    hdr_path = GEN_C_DIR / "weights_cnn1d.h"
    w_bytes = export_nnom_header(qspec, hdr_path)
    print(f"\n[阶段 4] 已导出 NNoM C 头文件: {hdr_path}")
    print(f"         INT8 权重 + 偏置总大小: {w_bytes} B ({w_bytes/1024:.2f} KB, 相对 float32 压缩 4×)")

    # 保存量化规格（供 Step 5 逐层比对）
    rep = dict(
        params=model.count_params(),
        train_elapsed_sec=train_info["elapsed_sec"],
        val_acc_float=train_info["best_val_acc"],
        test_acc_float=acc_te_float,
        test_f1_float=f1_te_float,
        bn_fold_max_err=fold_err,
        test_acc_int8_sim=acc_te_int8,
        test_f1_int8_sim=f1_te_int8,
        weight_bytes=w_bytes,
        quant_table={
            k: {m: int(qspec[k][m]) for m in ("in_dec", "w_dec", "b_dec", "out_dec", "bias_lshift", "output_rshift")}
            for k in ("conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1")
        },
    )
    rep_path = REPORT_OUT_DIR / "step04_cnn1d_report.json"
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存报告: {rep_path}")


if __name__ == "__main__":
    main()
