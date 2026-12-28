"""PyTorch `NILMCNN1D` -> BatchNorm Folding -> INT8 Q7 PTQ -> NNoM C Header Exporter.

Key PyTorch-to-MCU translations performed explicitly here (zero black box):
  1. Algebraic BatchNorm folding: absorb `BatchNorm1d` into preceding `Conv1d`.
  2. Tensor layout conversion: PyTorch Conv1d weights are NCL `(C_out, C_in, K)`,
     while NNoM / CMSIS-NN expects HWC `(C_out, K, C_in)` -> `.transpose(0, 2, 1)`.
  3. Per-tensor power-of-2 Qm.n quantization: compute `dec_bits`, `bias_lshift`,
     and `output_rshift` from calibration activations.
  4. CMSIS-NN `DENSE_WEIGHT_OPT` 4x4 weight interleaving for Cortex-M4 `__SMLAD` SIMD.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from nilm.models.cnn1d import ConvBNReLU1d, NILMCNN1D


def _fold_conv_bn_block(block: ConvBNReLU1d) -> tuple[np.ndarray, np.ndarray]:
    """Fold PyTorch `Conv1d + BatchNorm1d` and transpose weight NCL -> HWC `(C_out, K, C_in)`."""
    w = block.conv.weight.detach().cpu().numpy().astype(np.float64)  # (C_out, C_in, K)
    b = (
        block.conv.bias.detach().cpu().numpy().astype(np.float64)
        if block.conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float64)
    )
    gamma = block.bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = block.bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = block.bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = block.bn.running_var.detach().cpu().numpy().astype(np.float64)

    scale = gamma / np.sqrt(var + float(block.bn.eps))
    w_folded_ncl = w * scale[:, None, None]
    b_folded = (b - mean) * scale + beta
    # PyTorch (C_out, C_in, K) -> NNoM HWC (C_out, K, C_in)
    w_folded_hwc = np.ascontiguousarray(w_folded_ncl.transpose(0, 2, 1))
    return w_folded_hwc, b_folded


def fold_pytorch_cnn1d(model: NILMCNN1D) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract folded float64 weights `(W, b)` from a trained PyTorch `NILMCNN1D`."""
    model.eval()
    return {
        "conv1d": _fold_conv_bn_block(model.block1),
        "conv1d_1": _fold_conv_bn_block(model.block2),
        "conv1d_2": _fold_conv_bn_block(model.block3),
        "dense": (
            model.fc1.weight.detach().cpu().numpy().astype(np.float64),
            model.fc1.bias.detach().cpu().numpy().astype(np.float64),
        ),
        "dense_1": (
            model.fc2.weight.detach().cpu().numpy().astype(np.float64),
            model.fc2.bias.detach().cpu().numpy().astype(np.float64),
        ),
    }


def forward_folded_float(
    x_wave: np.ndarray,
    folded: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Reference HWC float64 forward pass on folded weights, returning layer activations."""
    def conv1d_hwc(inp: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        N, L, C_in = inp.shape
        C_out, K, _ = W.shape
        pad_l = (K - 1) // 2
        pad_r = K - 1 - pad_l
        x_pad = np.pad(inp, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant")
        win = sliding_window_view(x_pad, K, axis=1).transpose(0, 1, 3, 2)
        cols = np.ascontiguousarray(win).reshape(N * L, K * C_in)
        return (cols @ W.reshape(C_out, K * C_in).T + b).reshape(N, L, C_out)

    acts: dict[str, np.ndarray] = {}
    h = x_wave[..., None].astype(np.float64) if x_wave.ndim == 2 else x_wave.astype(np.float64)
    acts["input"] = h

    h = conv1d_hwc(h, *folded["conv1d"])
    acts["conv1d"] = h
    h = np.maximum(h, 0.0).reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_hwc(h, *folded["conv1d_1"])
    acts["conv1d_1"] = h
    h = np.maximum(h, 0.0).reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = conv1d_hwc(h, *folded["conv1d_2"])
    acts["conv1d_2"] = h
    h = np.maximum(h, 0.0).mean(axis=1)
    acts["gap"] = h

    W1, b1 = folded["dense"]
    h = h @ W1.T + b1
    acts["dense"] = h
    h = np.maximum(h, 0.0)

    W2, b2 = folded["dense_1"]
    acts["dense_1"] = h @ W2.T + b2
    return acts


def calc_dec_bits(arr: np.ndarray, percentile: float = 100.0) -> int:
    abs_arr = np.abs(arr)
    max_val = float(np.percentile(abs_arr, percentile)) if percentile < 100.0 else float(np.max(abs_arr))
    if max_val < 1e-12:
        return 7
    int_bits = int(math.ceil(math.log2(max_val)))
    return int(np.clip(7 - int_bits, -4, 14))


def quantize_q7(arr: np.ndarray, dec_bits: int) -> np.ndarray:
    return np.clip(np.rint(arr * (2.0 ** dec_bits)), -128, 127).astype(np.int8)


def reorder_dense_weights_cmsis_opt(W_q: np.ndarray) -> np.ndarray:
    """Interleave `(C_out, C_in)` Dense weights for CMSIS-NN `arm_fully_connected_q7_opt`."""
    num_rows, dim_vec = W_q.shape
    out: list[int] = []
    r = 0
    while r + 4 <= num_rows:
        c = 0
        while c + 4 <= dim_vec:
            out.extend([W_q[r, c], W_q[r + 1, c], W_q[r, c + 2], W_q[r + 1, c + 2]])
            out.extend([W_q[r + 2, c], W_q[r + 3, c], W_q[r + 2, c + 2], W_q[r + 3, c + 2]])
            out.extend([W_q[r, c + 1], W_q[r + 1, c + 1], W_q[r, c + 3], W_q[r + 1, c + 3]])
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


def _build_qspec(
    folded: dict[str, tuple[np.ndarray, np.ndarray]],
    out_decs: dict[str, int],
) -> dict[str, dict[str, Any]]:
    qspec: dict[str, dict[str, Any]] = {"input": {"out_dec": 7}}
    prev_dec = 7
    for name in ("conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1"):
        W_f, b_f = folded[name]
        w_dec = calc_dec_bits(W_f, percentile=100.0)
        acc_dec = prev_dec + w_dec
        out_dec = min(out_decs[name], acc_dec)
        if name == "dense_1":
            out_dec = min(out_dec, 1)
        output_rshift = acc_dec - out_dec

        b_dec = int(np.clip(calc_dec_bits(b_f, percentile=100.0), acc_dec - 15, acc_dec))
        bias_lshift = acc_dec - b_dec

        W_q = quantize_q7(W_f, w_dec)
        b_q = quantize_q7(b_f, b_dec)
        entry: dict[str, Any] = {
            "in_dec": prev_dec,
            "w_dec": w_dec,
            "b_dec": b_dec,
            "out_dec": out_dec,
            "bias_lshift": bias_lshift,
            "output_rshift": output_rshift,
            "W_q": W_q,
            "b_q": b_q,
        }
        if name.startswith("dense"):
            entry["W_q_opt"] = reorder_dense_weights_cmsis_opt(W_q)
        qspec[name] = entry
        prev_dec = out_dec
    return qspec


def quantize_folded_per_tensor(
    folded: dict[str, tuple[np.ndarray, np.ndarray]],
    x_calib: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Calibrate per-tensor Q-format shifts on `x_calib` (max_min + 1-bit greedy MAE tuning)."""
    acts = forward_folded_float(x_calib, folded)
    logits_f = acts["dense_1"]
    shifted = logits_f - logits_f.max(axis=1, keepdims=True)
    ref_probs = np.exp(shifted)
    ref_probs /= ref_probs.sum(axis=1, keepdims=True)

    # Start from conservative max_min calibration on post-ReLU activations
    out_decs: dict[str, int] = {}
    for name in ("conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1"):
        if name == "dense_1":
            out_decs[name] = min(calc_dec_bits(acts[name], percentile=100.0), 1)
        else:
            out_decs[name] = calc_dec_bits(np.maximum(acts[name], 0.0), percentile=100.0)

    best_qspec = _build_qspec(folded, out_decs)
    best_mae = float(np.mean(np.abs(simulate_nnom_int8(x_calib, best_qspec) - ref_probs)))

    # 1-bit greedy calibration refinement on validation set (reduces outlier dynamic-range waste)
    for name in ("conv1d", "conv1d_1", "conv1d_2", "dense"):
        cand_decs = dict(out_decs)
        cand_decs[name] = out_decs[name] + 1
        cand_qspec = _build_qspec(folded, cand_decs)
        cand_mae = float(np.mean(np.abs(simulate_nnom_int8(x_calib, cand_qspec) - ref_probs)))
        if cand_mae < best_mae:
            out_decs = cand_decs
            best_qspec = cand_qspec
            best_mae = cand_mae

    return best_qspec


def simulate_nnom_int8(x_wave: np.ndarray, qspec: dict[str, dict[str, Any]]) -> np.ndarray:
    """Bit-accurate Python simulator mirroring `edge_mcu/nnom/src/backends/nnom_local.c`."""
    def nnom_round(shift: int) -> int:
        return (1 << shift) >> 1

    def conv1d_q7(inp: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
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
        return np.clip(acc >> spec["output_rshift"], -128, 127).astype(np.int8).reshape(N, L, C_out)

    def dense_q7(inp: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
        acc = inp.astype(np.int32) @ spec["W_q"].astype(np.int32).T
        acc += (spec["b_q"].astype(np.int32) << spec["bias_lshift"]) + nnom_round(spec["output_rshift"])
        return np.clip(acc >> spec["output_rshift"], -128, 127).astype(np.int8)

    def local_softmax_q7(vec: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vec, dtype=np.int8)
        for n in range(len(vec)):
            row = vec[n].astype(np.int32)
            base = int(row.max()) - 8
            s = sum(1 << min(max(int(v - base), 0), 31) for v in row if v > base)
            output_base = 0x100000 // s if s > 0 else 0
            for j, v in enumerate(row):
                if v > base:
                    sh = min(max(13 + base - int(v), 0), 31)
                    out[n, j] = np.int8(min(max(output_base >> sh, -128), 127))
        return out

    h = np.clip(np.rint(x_wave * 128.0), -128, 127).astype(np.int8)[..., None]
    h = np.maximum(conv1d_q7(h, qspec["conv1d"]), np.int8(0))
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = np.maximum(conv1d_q7(h, qspec["conv1d_1"]), np.int8(0))
    h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)

    h = np.maximum(conv1d_q7(h, qspec["conv1d_2"]), np.int8(0))
    h = (h.astype(np.int32).sum(axis=1) // h.shape[1]).astype(np.int8)

    h = np.maximum(dense_q7(h, qspec["dense"]), np.int8(0))
    sm = local_softmax_q7(dense_q7(h, qspec["dense_1"]))
    return np.maximum(sm.astype(np.float32), 0.0) / 128.0


def _fmt_i8(arr: np.ndarray) -> str:
    return "{" + ", ".join(str(int(v)) for v in arr.ravel()) + "}"


def write_nnom_header(qspec: dict[str, dict[str, Any]], out_path: Path, num_classes: int = 20) -> int:
    """Write a NNoM v0.4.3 per-tensor C header drop-in compatible with `edge_mcu/nnom/`."""
    c1, c2, c3 = qspec["conv1d"], qspec["conv1d_1"], qspec["conv1d_2"]
    d1, d2 = qspec["dense"], qspec["dense_1"]
    weight_bytes = (
        c1["W_q"].size + c1["b_q"].size
        + c2["W_q"].size + c2["b_q"].size
        + c3["W_q"].size + c3["b_q"].size
        + d1["W_q_opt"].size + d1["b_q"].size
        + d2["W_q_opt"].size + d2["b_q"].size
    )

    lines = [
        "/* Auto-generated from PyTorch NILMCNN1D by nilm.deployment.quantize_nnom */",
        '#include "nnom.h"',
        "",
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
        "#define INPUT_OUTPUT_DEC 7",
        f"#define CONV1D_OUTPUT_DEC {c1['out_dec']}",
        f"#define CONV1D_1_OUTPUT_DEC {c2['out_dec']}",
        f"#define CONV1D_2_OUTPUT_DEC {c3['out_dec']}",
        f"#define DENSE_OUTPUT_DEC {d1['out_dec']}",
        f"#define DENSE_1_OUTPUT_DEC {d2['out_dec']}",
        "#define SOFTMAX_OUTPUT_DEC 7",
        "",
        "static int8_t nnom_input_data[128] = {0};",
        "const nnom_shape_data_t tensor_input_dim[] = {128, 1};",
        "const nnom_qformat_param_t tensor_input_dec[] = {INPUT_OUTPUT_DEC};",
        "const nnom_qformat_param_t tensor_input_offset[] = {0};",
        "const nnom_tensor_t tensor_input = {",
        "    .p_data = (void*)nnom_input_data, .dim = (nnom_shape_data_t*)tensor_input_dim,",
        "    .q_dec = (nnom_qformat_param_t*)tensor_input_dec, .q_offset = (nnom_qformat_param_t*)tensor_input_offset,",
        "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 2, .bitwidth = 8",
        "};",
        'const nnom_io_config_t input_config = {.super = {.name = "input"}, .tensor = (nnom_tensor_t*)&tensor_input};',
        "",
    ]

    def emit_conv(lname: str, macro: str, k: int, c_in: int, c_out: int) -> None:
        lines.extend([
            f"const int8_t tensor_{lname}_kernel_0_data[] = TENSOR_{macro}_KERNEL_0;",
            f"const nnom_shape_data_t tensor_{lname}_kernel_0_dim[] = {{{k}, {c_in}, {c_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_dec[] = TENSOR_{macro}_KERNEL_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_kernel_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_kernel_0_data, .dim = (nnom_shape_data_t*)tensor_{lname}_kernel_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_dec, .q_offset = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 3, .bitwidth = 8",
            "};",
            f"const int8_t tensor_{lname}_bias_0_data[] = TENSOR_{macro}_BIAS_0;",
            f"const nnom_shape_data_t tensor_{lname}_bias_0_dim[] = {{{c_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_dec[] = TENSOR_{macro}_BIAS_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_bias_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_bias_0_data, .dim = (nnom_shape_data_t*)tensor_{lname}_bias_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_bias_0_dec, .q_offset = (nnom_qformat_param_t*)tensor_{lname}_bias_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
            "};",
            f"const nnom_qformat_param_t {lname}_output_shift[] = {macro}_OUTPUT_RSHIFT;",
            f"const nnom_qformat_param_t {lname}_bias_shift[] = {macro}_BIAS_LSHIFT;",
            f"const nnom_conv2d_config_t {lname}_config = {{",
            f'    .super = {{.name = "{lname}"}}, .qtype = NNOM_QTYPE_PER_TENSOR,',
            f"    .weight = (nnom_tensor_t*)&tensor_{lname}_kernel_0, .bias = (nnom_tensor_t*)&tensor_{lname}_bias_0,",
            f"    .output_shift = (nnom_qformat_param_t*)&{lname}_output_shift, .bias_shift = (nnom_qformat_param_t*)&{lname}_bias_shift,",
            f"    .filter_size = {c_out}, .kernel_size = {{{k}}}, .stride_size = {{1}},",
            "    .padding_size = {0, 0}, .dilation_size = {1}, .padding_type = PADDING_SAME",
            "};",
            "",
        ])

    def emit_dense(lname: str, macro: str, d_in: int, d_out: int) -> None:
        lines.extend([
            f"const int8_t tensor_{lname}_kernel_0_data[] = TENSOR_{macro}_KERNEL_0;",
            f"const nnom_shape_data_t tensor_{lname}_kernel_0_dim[] = {{{d_in}, {d_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_dec[] = TENSOR_{macro}_KERNEL_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_kernel_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_kernel_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_kernel_0_data, .dim = (nnom_shape_data_t*)tensor_{lname}_kernel_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_dec, .q_offset = (nnom_qformat_param_t*)tensor_{lname}_kernel_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 2, .bitwidth = 8",
            "};",
            f"const int8_t tensor_{lname}_bias_0_data[] = TENSOR_{macro}_BIAS_0;",
            f"const nnom_shape_data_t tensor_{lname}_bias_0_dim[] = {{{d_out}}};",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_dec[] = TENSOR_{macro}_BIAS_0_DEC_BITS;",
            f"const nnom_qformat_param_t tensor_{lname}_bias_0_offset[] = {{0}};",
            f"const nnom_tensor_t tensor_{lname}_bias_0 = {{",
            f"    .p_data = (void*)tensor_{lname}_bias_0_data, .dim = (nnom_shape_data_t*)tensor_{lname}_bias_0_dim,",
            f"    .q_dec = (nnom_qformat_param_t*)tensor_{lname}_bias_0_dec, .q_offset = (nnom_qformat_param_t*)tensor_{lname}_bias_0_offset,",
            "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
            "};",
            f"const nnom_qformat_param_t {lname}_output_shift[] = {macro}_OUTPUT_RSHIFT;",
            f"const nnom_qformat_param_t {lname}_bias_shift[] = {macro}_BIAS_LSHIFT;",
            f"const nnom_dense_config_t {lname}_config = {{",
            f'    .super = {{.name = "{lname}"}}, .qtype = NNOM_QTYPE_PER_TENSOR,',
            f"    .weight = (nnom_tensor_t*)&tensor_{lname}_kernel_0, .bias = (nnom_tensor_t*)&tensor_{lname}_bias_0,",
            f"    .output_shift = (nnom_qformat_param_t*)&{lname}_output_shift, .bias_shift = (nnom_qformat_param_t*)&{lname}_bias_shift",
            "};",
            "",
        ])

    emit_conv("conv1d", "CONV1D", 8, 1, 16)
    lines.append(
        'const nnom_pool_config_t max_pooling1d_config = {.super = {.name = "max_pooling1d"}, '
        ".padding_type = PADDING_VALID, .output_shift = 0, .kernel_size = {2}, .stride_size = {2}, .num_dim = 1};\n"
    )
    emit_conv("conv1d_1", "CONV1D_1", 4, 16, 32)
    lines.append(
        'const nnom_pool_config_t max_pooling1d_1_config = {.super = {.name = "max_pooling1d_1"}, '
        ".padding_type = PADDING_VALID, .output_shift = 0, .kernel_size = {2}, .stride_size = {2}, .num_dim = 1};\n"
    )
    emit_conv("conv1d_2", "CONV1D_2", 3, 32, 64)
    lines.append(
        'const nnom_global_pool_config_t global_average_pooling1d_config = '
        '{.super = {.name = "global_average_pooling1d"}, .output_shift = 0};\n'
    )
    emit_dense("dense", "DENSE", 64, 64)
    emit_dense("dense_1", "DENSE_1", 64, num_classes)

    lines.extend([
        'const nnom_softmax_config_t softmax_config = {.super = {.name = "softmax"}};',
        f"static int8_t nnom_output_data[{num_classes}] = {{0}};",
        f"const nnom_shape_data_t tensor_output0_dim[] = {{{num_classes}}};",
        "const nnom_qformat_param_t tensor_output0_dec[] = {SOFTMAX_OUTPUT_DEC};",
        "const nnom_qformat_param_t tensor_output0_offset[] = {0};",
        "const nnom_tensor_t tensor_output0 = {",
        "    .p_data = (void*)nnom_output_data, .dim = (nnom_shape_data_t*)tensor_output0_dim,",
        "    .q_dec = (nnom_qformat_param_t*)tensor_output0_dec, .q_offset = (nnom_qformat_param_t*)tensor_output0_offset,",
        "    .qtype = NNOM_QTYPE_PER_TENSOR, .num_dim = 1, .bitwidth = 8",
        "};",
        'const nnom_io_config_t output0_config = {.super = {.name = "output0"}, .tensor = (nnom_tensor_t*)&tensor_output0};',
        "#define NNOM_MODEL_VERSION (10000*0 + 100*4 + 3)",
        "",
        "static nnom_model_t* nnom_model_create(void) {",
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


@torch.no_grad()
def export_pytorch_cnn1d_to_nnom(
    model: NILMCNN1D,
    x_calib: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    """Full PyTorch -> BN fold (verified) -> INT8 Q7 PTQ -> NNoM C header pipeline."""
    model_cpu = model.to("cpu").eval()
    folded = fold_pytorch_cnn1d(model_cpu)

    # Verify algebraic BN folding equivalence against PyTorch forward
    x_check = np.asarray(x_calib[: min(128, len(x_calib))], dtype=np.float32)
    pt_logits = model_cpu(torch.from_numpy(x_check).unsqueeze(1)).numpy()
    folded_logits = forward_folded_float(x_check, folded)["dense_1"]
    fold_max_err = float(np.max(np.abs(pt_logits - folded_logits)))
    if fold_max_err >= 1e-4:
        raise RuntimeError(f"BN folding discrepancy too large: {fold_max_err:.3e}")

    qspec = quantize_folded_per_tensor(folded, x_calib)
    weight_bytes = write_nnom_header(qspec, out_path, num_classes=model_cpu.num_classes)

    return {
        "bn_fold_max_err": fold_max_err,
        "weight_bytes": weight_bytes,
        "weight_kb": round(weight_bytes / 1024.0, 2),
        "out_path": str(out_path),
        "qspec": qspec,
        "quant_table": {
            k: {m: int(qspec[k][m]) for m in ("in_dec", "w_dec", "b_dec", "out_dec", "bias_lshift", "output_rshift")}
            for k in ("conv1d", "conv1d_1", "conv1d_2", "dense", "dense_1")
        },
    }
