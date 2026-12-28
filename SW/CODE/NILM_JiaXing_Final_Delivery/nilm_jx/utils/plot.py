# -*- coding: utf-8 -*-
"""纯 PIL 绘图工具（环境无 matplotlib）。

提供：折线图（多序列）、直方图、散点、热力图（V-I 图像/混淆矩阵）、柱状图、多子图网格。
全部返回 PIL.Image，也支持直接 save()。中文字体使用系统 msyh/SimHei。
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhl.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]

PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
]

_FONT_CACHE = {}


def get_font(size: int = 14, bold: bool = False):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                f = ImageFont.truetype(p, size)
                _FONT_CACHE[key] = f
                return f
            except Exception:  # noqa: BLE001
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


class Axes:
    """简单直角坐标系映射。"""

    def __init__(self, draw, box, xlim, ylim, font_size=14):
        self.d = draw
        self.box = box  # (x0,y0,x1,y1) 像素，y 向下
        self.xlim = xlim
        self.ylim = ylim
        self.fs = font_size

    def px(self, x, y):
        x0, y0, x1, y1 = self.box
        if self.xlim[1] == self.xlim[0]:
            xr = 1.0
        else:
            xr = self.xlim[1] - self.xlim[0]
        if self.ylim[1] == self.ylim[0]:
            yr = 1.0
        else:
            yr = self.ylim[1] - self.ylim[0]
        px = x0 + (np.asarray(x) - self.xlim[0]) / xr * (x1 - x0)
        py = y1 - (np.asarray(y) - self.ylim[0]) / yr * (y1 - y0)
        return px, py


def _draw_axes(draw, ax: Axes, xlabel="", ylabel="", title="", gridy=True, xticks=5, yticks=5, fs=14):
    x0, y0, x1, y1 = ax.box
    draw.rectangle([x0, y0, x1, y1], outline=(40, 40, 40), width=1)
    f = get_font(fs)
    if title:
        draw.text((x0, y0 - fs - 6), title, font=f, fill=(0, 0, 0))
    if gridy:
        for k in range(yticks + 1):
            yy = y0 + (y1 - y0) * k / yticks
            draw.line([x0, yy, x1, yy], fill=(225, 225, 225), width=1)
            val = ax.ylim[1] - (ax.ylim[1] - ax.ylim[0]) * k / yticks
            draw.text((x0 - 6 - 6 * len(f"{val:.0f}"), yy - fs // 2), f"{val:.4g}", font=f, fill=(60, 60, 60))
    for k in range(xticks + 1):
        xx = x0 + (x1 - x0) * k / xticks
        val = ax.xlim[0] + (ax.xlim[1] - ax.xlim[0]) * k / xticks
        draw.text((xx - fs, y1 + 4), f"{val:.4g}", font=f, fill=(60, 60, 60))
    if xlabel:
        draw.text(((x0 + x1) / 2 - len(xlabel) * fs / 3, y1 + fs + 18), xlabel, font=f, fill=(0, 0, 0))
    if ylabel:
        draw.text((4, y0 - fs - 6), ylabel, font=f, fill=(0, 0, 0))


def line_plot(series, title="", xlabel="", ylabel="", size=(1000, 460), xlim=None, ylim=None,
              labels=None, colors=None, markers=None, fig_margin=(70, 46, 24, 56), fs=14):
    """多序列折线图。series: list of (x, y) 或 (x, y, dict{label,color,width,dash})"""
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ml, mt, mr, mb = fig_margin
    box = (ml, mt, W - mr, H - mb)
    if isinstance(series, tuple):
        series = [series]
    all_x, all_y = [], []
    for s in series:
        all_x.append(np.asarray(s[0], float))
        all_y.append(np.asarray(s[1], float))
    if xlim is None:
        xlim = (float(np.min([a.min() for a in all_x])), float(np.max([a.max() for a in all_x])))
    if ylim is None:
        ymin = float(np.min([a.min() for a in all_y]))
        ymax = float(np.max([a.max() for a in all_y]))
        pad = (ymax - ymin) * 0.08 + 1e-9
        ylim = (ymin - pad, ymax + pad)
    ax = Axes(d, box, xlim, ylim)
    _draw_axes(d, ax, xlabel, ylabel, title, fs=fs)
    for i, s in enumerate(series):
        x, y = np.asarray(s[0], float), np.asarray(s[1], float)
        meta = s[2] if len(s) > 2 else {}
        col = meta.get("color") or (colors[i] if colors and i < len(colors) else PALETTE[i % len(PALETTE)])
        wid = int(meta.get("width", 2))
        m = min(x.size, y.size)
        if m < 2:
            continue
        px, py = ax.px(x[:m], y[:m])
        pts = list(zip(px.tolist(), py.tolist()))
        if meta.get("dash"):
            _dashed_polyline(d, pts, fill=col, width=wid)
        else:
            d.line(pts, fill=col, width=wid, joint="curve")
        lab = meta.get("label") or (labels[i] if labels and i < len(labels) else None)
        if lab:
            lx, ly = px[0], py[0]
            d.text((lx + 3, ly - fs - 2), str(lab), font=get_font(fs - 2), fill=col)
    return img


def _dashed_polyline(d, pts, fill, width=2, dash=10, gap=6):
    acc = 0
    on = True
    seg = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seglen = float(np.hypot(x1 - x0, y1 - y0))
        if seglen < 1e-9:
            continue
        t = 0.0
        while t < seglen:
            step = min((dash if on else gap) - acc, seglen - t)
            xa = x0 + (x1 - x0) * t / seglen
            ya = y0 + (y1 - y0) * t / seglen
            t += step
            xb = x0 + (x1 - x0) * t / seglen
            yb = y0 + (y1 - y0) * t / seglen
            if on:
                d.line([xa, ya, xb, yb], fill=fill, width=width)
            acc += step
            if acc >= (dash if on else gap) - 1e-9:
                acc = 0
                on = not on


def bar_plot(values, labels=None, title="", xlabel="", ylabel="", size=(900, 420),
             colors=None, horizontal=False, fs=13):
    vals = np.asarray(values, float)
    n = vals.size
    labels = labels or [str(i) for i in range(n)]
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ml, mt, mr, mb = (150 if horizontal else 70), 46, 24, (40 if horizontal else 80)
    box = (ml, mt, W - mr, H - mb)
    if horizontal:
        xlim = (0, float(max(vals.max(), 1e-9)) * 1.12)
        ax = Axes(d, box, xlim, (0, n))
        _draw_axes(d, ax, xlabel, ylabel, title, gridy=False, yticks=n, fs=fs)
        for i, v in enumerate(vals):
            yy0 = box[1] + (n - i - 1) * (box[3] - box[1]) / n + 2
            yy1 = box[1] + (n - i) * (box[3] - box[1]) / n - 2
            xx = box[0] + (v - xlim[0]) / (xlim[1] - xlim[0]) * (box[2] - box[0])
            col = colors[i % len(colors)] if colors else PALETTE[i % len(PALETTE)]
            d.rectangle([box[0], yy0, xx, yy1], fill=col)
            d.text((4, (yy0 + yy1) / 2 - fs / 2), str(labels[i]), font=get_font(fs - 1), fill=(0, 0, 0))
    else:
        ylim = (min(0.0, float(vals.min())), float(max(vals.max(), 1e-9)) * 1.12)
        ax = Axes(d, box, (0, n), ylim)
        _draw_axes(d, ax, xlabel, ylabel, title, fs=fs)
        for i, v in enumerate(vals):
            xx0 = box[0] + (i + 0.12) * (box[2] - box[0]) / n
            xx1 = box[0] + (i + 0.88) * (box[2] - box[0]) / n
            y_base = float(np.asarray(ax.px(0, 0)[1]))
            y_v = float(np.asarray(ax.px(0, v)[1]))
            ytop, ybot = min(y_base, y_v), max(y_base, y_v)
            col = colors[i % len(colors)] if colors else PALETTE[i % len(PALETTE)]
            d.rectangle([float(xx0), ytop, float(xx1), ybot], fill=col)
            lab = str(labels[i])
            d.text((float(xx0), ybot + 4), lab, font=get_font(fs - 3), fill=(0, 0, 0))
    return img


def histogram(x, bins=50, title="", xlabel="", ylabel="count", size=(900, 400), color=(31, 119, 180),
              logy=False, fs=13):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=bins)
    if logy:
        hist = np.log10(hist + 1)
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    box = (70, 46, W - 24, H - 56)
    ax = Axes(d, box, (float(edges[0]), float(edges[-1])), (0, float(hist.max()) * 1.1 + 1e-9))
    _draw_axes(d, ax, xlabel, ylabel, title, fs=fs)
    for i in range(len(hist)):
        x0 = box[0] + (edges[i] - edges[0]) / (edges[-1] - edges[0]) * (box[2] - box[0])
        x1 = box[0] + (edges[i + 1] - edges[0]) / (edges[-1] - edges[0]) * (box[2] - box[0])
        _, ytop = ax.px(0, hist[i])
        d.rectangle([x0, ytop, max(x1 - 1, x0 + 1), box[3]], fill=color)
    return img


def heatmap(mat, title="", xlabel="", ylabel="", size=(520, 520), cmap="viridis",
            xticklabels=None, yticklabels=None, vmin=None, vmax=None, fs=12, colorbar=True):
    """矩阵热力图（V-I 图像、混淆矩阵）。"""
    m = np.asarray(mat, float)
    if vmin is None:
        vmin = float(np.nanmin(m))
    if vmax is None:
        vmax = float(np.nanmax(m))
    rng = max(vmax - vmin, 1e-12)
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    left = 110 if yticklabels else 60
    bottom = 110 if xticklabels else 50
    box = (left, 46, W - (60 if colorbar else 24), H - bottom)
    ny, nx = m.shape
    lut = _colormap(cmap)
    for j in range(ny):
        for i in range(nx):
            v = (m[j, i] - vmin) / rng
            v = min(max(v, 0.0), 1.0)
            col = lut[int(v * 255)]
            x0 = box[0] + i * (box[2] - box[0]) / nx
            x1 = box[0] + (i + 1) * (box[2] - box[0]) / nx
            y0 = box[1] + j * (box[3] - box[1]) / ny
            y1 = box[1] + (j + 1) * (box[3] - box[1]) / ny
            d.rectangle([x0, y0, x1, y1], fill=col)
    d.rectangle([box[0], box[1], box[2], box[3]], outline=(30, 30, 30))
    f = get_font(fs)
    if title:
        d.text((box[0], 46 - fs - 10), title, font=get_font(fs + 2), fill=(0, 0, 0))
    if xlabel:
        d.text(((box[0] + box[2]) / 2 - len(xlabel) * fs / 3, H - bottom + 58), xlabel, font=f, fill=(0, 0, 0))
    if ylabel:
        d.text((6, box[1] - fs - 10), ylabel, font=f, fill=(0, 0, 0))
    if xticklabels:
        step = max(1, len(xticklabels) // 20)
        for i, lab in enumerate(xticklabels):
            if i % step:
                continue
            xx = box[0] + (i + 0.5) * (box[2] - box[0]) / nx
            d.text((xx - len(str(lab)) * fs / 4, box[3] + 4), str(lab), font=get_font(fs - 2), fill=(0, 0, 0))
    if yticklabels:
        step = max(1, len(yticklabels) // 25)
        for j, lab in enumerate(yticklabels):
            if j % step:
                continue
            yy = box[1] + (j + 0.5) * (box[3] - box[1]) / ny
            d.text((6, yy - fs / 2), str(lab), font=get_font(fs - 2), fill=(0, 0, 0))
    if colorbar:
        cbx0, cbx1 = W - 46, W - 28
        for k in range(256):
            col = lut[255 - k]
            y0 = box[1] + k * (box[3] - box[1]) / 256
            y1 = box[1] + (k + 1) * (box[3] - box[1]) / 256
            d.rectangle([cbx0, y0, cbx1, y1], fill=col)
        d.text((cbx1 + 2, box[1] - fs - 6), f"{vmax:.3g}", font=get_font(fs - 3), fill=(0, 0, 0))
        d.text((cbx1 + 2, box[3] - 4), f"{vmin:.3g}", font=get_font(fs - 3), fill=(0, 0, 0))
    return img


def _colormap(name="viridis"):
    if name == "gray":
        return [tuple(int(255 * k / 255) for _ in range(3)) for k in range(256)]
    if name == "hot":
        out = []
        for k in range(256):
            v = k / 255
            out.append((min(255, int(255 * v * 3)), min(255, int(255 * max(0, v * 3 - 1))),
                        min(255, int(255 * max(0, v * 3 - 2)))))
        return out
    # viridis 近似
    anchors = [(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142),
               (38, 130, 142), (31, 158, 137), (53, 183, 121), (109, 205, 89),
               (180, 222, 44), (253, 231, 37)]
    out = []
    for k in range(256):
        t = k / 255 * (len(anchors) - 1)
        i0 = int(np.floor(t))
        i1 = min(i0 + 1, len(anchors) - 1)
        fr = t - i0
        c = tuple(int(anchors[i0][c] * (1 - fr) + anchors[i1][c] * fr) for c in range(3))
        out.append(c)
    return out


def scatter(x, y, title="", xlabel="", ylabel="", size=(640, 520), color=(31, 119, 180), radius=1,
            xlim=None, ylim=None, fs=13):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    box = (70, 46, W - 24, H - 56)
    if xlim is None:
        xlim = (float(x.min()), float(x.max()))
    if ylim is None:
        ylim = (float(y.min()), float(y.max()))
    ax = Axes(d, box, xlim, ylim)
    _draw_axes(d, ax, xlabel, ylabel, title, fs=fs)
    px, py = ax.px(x, y)
    for a, b in zip(px.tolist(), py.tolist()):
        d.ellipse([a - radius, b - radius, a + radius, b + radius], fill=color)
    return img


def grid(images, cols=2, pad=10, bg="white"):
    """把多张 PIL 图拼成网格。"""
    ims = [im for im in images if im is not None]
    if not ims:
        return Image.new("RGB", (10, 10), bg)
    rows = (len(ims) + cols - 1) // cols
    cw = max(im.width for im in ims)
    ch = max(im.height for im in ims)
    W = cols * cw + (cols + 1) * pad
    H = rows * ch + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), bg)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        canvas.paste(im, (pad + c * (cw + pad), pad + r * (ch + pad)))
    return canvas


def save(img, path, mkdir=True):
    if mkdir:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    return path
