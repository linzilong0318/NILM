"""基于事件检测结果的稳态差分特征提取（Hart 稳态差分法）。

对 A / C 两方案检测到的每个事件的开启沿（接入 +）与关断沿（切除 -），
提取事件前后稳态特征的差分向量，用于后续负载辨识：

    Δ = median(post 窗特征) - median(pre 窗特征)

稳态窗的位置约束（避免混入相邻事件的运行态/暂态）：
    接入沿   pre ⊆ (前一事件结束, ta)    事件前间隙（背景态）
             post ⊆ (ta, tb)             事件内（接入后运行态）
    切除沿   pre ⊆ (ta, tb)              事件内（关断前运行态）
             post ⊆ (tb, 后一事件开始)    事件后间隙（背景态）
LED 先关后开的间隙仅 1.6~2 s、吹风机→烘干机间隔 1.5 s，固定 3 s 窗
放不下，因此窗长按 3→2→1.2 s 梯度收缩；首选位置距沿 settle=2 s
（避开暂态），不稳时在约束区间内以 0.5 s 步进双向滑动，窗内电流
RMS 的 IQR 检验（中值过小改用绝对阈值）作为平稳判据。

沿标签（容差 ±20 s，接入沿比 GT 开启、切除沿比 GT 关断，取最近端点）：
    TP开启 / TP关断  沿时刻匹配 GT 端点
    子事件           沿落在 GT 窗口内（间歇启停负载的中间状态切换）
    无标签           GT 窗口外（误报事件沿、检测关断明显晚于 GT 等，
                     参见"最近GT负载/距端点s"诊断列）

特征（仅取事件所在通道）：
    ΔIrms  电流 RMS 差分 (A)
    ΔY1    基波复导纳差分（实部/虚部/幅值）
    ΔP/ΔQ  基波有功/无功差分 (W/var)
    ΔI3/ΔI5/ΔI7  3/5/7 次谐波电流幅值差分 (A)

输出（保存到本目录）：
    delta_features_A.csv / delta_features_C.csv   逐沿差分特征表
    delta_scatter_PQ / Y1 / HARM .png             特征平面散点（A/C 并排，
        按负载着色，接入=圆点，切除=叉，无标签=黑三角）
"""
import datetime
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common
import detectors as D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))

SETTLE = 2.0        # 窗首选位置距沿的间距 (s)，避开暂态
WIN_CANDS = (3.0, 2.0, 1.2, 1.0)   # 窗长梯度 (s)，适配窄间隙
STEP = 0.5          # 滑动步进 (s)
GAP_M = 0.2         # 事件边界安全边 (s)
S_MIN = {'pre': 0.3, 'post': 0.3}   # 窗边距沿的最小间距 (s)
TOL = 20.0          # GT 匹配容差 (s)，与事件检测评估一致
IQR_REL = 0.15      # 窗内 RMS 的 IQR/中值 稳态阈值
IQR_ABS = 0.03      # RMS 中值过小时的绝对 IQR 阈值 (A)
MED_ABS = 0.10      # 相对/绝对判据的分界中值 (A)

FEATS = ['ΔIrms', 'ΔY1实部', 'ΔY1虚部', 'ΔY1幅值',
         'ΔP', 'ΔQ', 'ΔI3', 'ΔI5', 'ΔI7']


def fmt(e):
    return datetime.datetime.fromtimestamp(e).strftime('%H:%M:%S.%f')[:-3]


def _stable(seg):
    """窗内 RMS 序列是否平稳（IQR 检验，小电流改用绝对阈值）。"""
    med = float(np.median(seg))
    q25, q75 = np.percentile(seg, [25, 75])
    iqr = float(q75 - q25)
    if med >= MED_ABS:
        return iqr <= IQR_REL * med
    return iqr <= IQR_ABS


def find_window(t, rms, e, side, lo, hi):
    """在约束区间 (lo, hi) 内为沿 e 搜索平稳稳态窗。

    side='pre'：窗位于 e 左侧（沿前状态段）；'post'：右侧。
    窗长按 WIN_CANDS 梯度收缩；首选位置距沿 SETTLE 秒，放不下时贴
    区间边界；不稳时以 STEP 步进双向滑动。返回 (a, b, shift, w) 或 None。
    """
    smin = S_MIN[side]
    for w in WIN_CANDS:
        if hi - lo < w + smin:
            continue
        if side == 'post':
            lo_c = max(lo, e + smin)
            hi_c = hi - w
            c0 = e + SETTLE
        else:
            lo_c = lo
            hi_c = min(hi - w, e - smin - w)
            c0 = e - SETTLE - w
        if lo_c > hi_c:
            continue
        c0 = min(max(c0, lo_c), hi_c)
        cands = [c0]
        i = 1
        while True:
            k = i * STEP
            ok_hi = c0 + k <= hi_c + 1e-9
            ok_lo = c0 - k >= lo_c - 1e-9
            if not ok_hi and not ok_lo:
                break
            if ok_hi:
                cands.append(c0 + k)
            if ok_lo:
                cands.append(c0 - k)
            i += 1
        need = max(int(round(w * 10 * 0.8)), 8)
        for c in cands:
            m = (t >= c) & (t <= c + w)
            if m.sum() < need:
                continue
            if _stable(rms[m]):
                return float(c), float(c + w), round(abs(c - c0), 2), w
    return None


def edge_delta(F, ch, e, pre_rng, post_rng):
    """提取沿时刻 e 的差分特征。返回 (row_dict, pre, post)。

    pre/post 为 find_window 结果（None=失败）；失败时 row_dict 为空。
    """
    t = F.t
    rms = F.rms[ch]
    pre = find_window(t, rms, e, 'pre', *pre_rng)
    post = find_window(t, rms, e, 'post', *post_rng)
    row = {}
    if pre is None or post is None:
        return row, pre, post
    mp = (t >= pre[0]) & (t <= pre[1])
    mq = (t >= post[0]) & (t <= post[1])

    def dm(arr):
        return float(np.nanmedian(arr[mq]) - np.nanmedian(arr[mp]))

    dry, diy = dm(F.y[ch].real), dm(F.y[ch].imag)
    row.update({
        'ΔIrms': dm(rms),
        'ΔY1实部': dry,
        'ΔY1虚部': diy,
        'ΔY1幅值': float(np.hypot(dry, diy)),
        'ΔP': dm(F.p[ch]),
        'ΔQ': dm(F.q[ch]),
        'ΔI3': dm(F.i3[ch]),
        'ΔI5': dm(F.i5[ch]),
        'ΔI7': dm(F.i7[ch]),
    })
    return row, pre, post


def label_edge(ch, e, etype, gt):
    """沿的 GT 标签（最近端点匹配），返回 (负载名, 匹配类型)。"""
    wins = [(name, on, off) for c, name, on, off in gt if c == ch]
    if not wins:
        return '', '无标签'
    end = '开启' if etype == '接入' else '关断'
    k = 1 if etype == '接入' else 2      # wins 元素 (name, on, off)
    best = min(wins, key=lambda wn: abs(e - wn[k]))
    if abs(e - best[k]) <= TOL:
        return best[0], f'TP{end}'
    inside = [wn for wn in wins if wn[1] - TOL <= e <= wn[2] + TOL]
    if inside:
        return inside[0][0], '子事件'
    return '', '无标签'


def nearest_gt(ch, e, etype, gt):
    """诊断列：距最近同类型 GT 端点的负载与距离。"""
    wins = [(name, on, off) for c, name, on, off in gt if c == ch]
    if not wins:
        return '', np.nan
    k = 1 if etype == '接入' else 2
    best = min(wins, key=lambda wn: abs(e - wn[k]))
    return best[0], round(abs(e - best[k]), 1)


def extract_scheme(F, ev, gt, scheme):
    """一个方案的全部事件×全部沿 → 差分特征 DataFrame。"""
    rows = []
    t = F.t
    for ch in range(1, 7):
        evs = sorted(ev.get(ch, []))
        for j, (ta, tb) in enumerate(evs):
            pre_lo = evs[j - 1][1] + GAP_M if j > 0 else float(t[0])
            next_hi = evs[j + 1][0] - GAP_M if j + 1 < len(evs) else float(t[-1])
            edges = [
                ('接入', ta, (pre_lo, ta), (ta, min(tb - GAP_M, next_hi))),
                ('切除', tb, (ta + GAP_M, tb), (tb + GAP_M, next_hi)),
            ]
            # 事件负载：优先接入沿标签，为空时用切除沿标签
            lab = {}
            for etype, e, pre_rng, post_rng in edges:
                lab[etype] = label_edge(ch, e, etype, gt)
            ev_load = lab['接入'][0] or lab['切除'][0]

            for etype, e, pre_rng, post_rng in edges:
                name, mtype = lab[etype]
                near_nm, near_d = nearest_gt(ch, e, etype, gt)
                row = {
                    '方案': scheme,
                    '通道': f'CH{ch}',
                    '负载标签': name,
                    '匹配类型': mtype,
                    '事件负载': ev_load,
                    '沿类型': etype,
                    '沿时刻': fmt(e),
                    '事件开始': fmt(ta),
                    '事件结束': fmt(tb),
                    '最近GT负载': near_nm,
                    '距端点s': near_d,
                }
                feat, pre, post = edge_delta(F, ch, e, pre_rng, post_rng)
                for tag, win in (('pre', pre), ('post', post)):
                    row[f'{tag}窗'] = f'{fmt(win[0])}~{fmt(win[1])}' if win else ''
                    row[f'{tag}窗长s'] = win[3] if win else np.nan
                    row[f'{tag}滑动s'] = win[2] if win else np.nan
                if feat:
                    row.update(feat)
                    note = []
                    if pre[3] < WIN_CANDS[0] or post[3] < WIN_CANDS[0]:
                        note.append(f'窗收缩 {min(pre[3], post[3]):.1f}s')
                    if pre[2] > 0 or post[2] > 0:
                        note.append('滑动')
                    row['备注'] = '/'.join(note)
                else:
                    why = ('pre+' if pre is None else '') + \
                          ('post' if post is None else '')
                    row.update({k: np.nan for k in FEATS})
                    row['备注'] = f'{why} 稳态窗搜索失败'
                rows.append(row)
    cols = ['方案', '通道', '负载标签', '匹配类型', '事件负载', '沿类型',
            '沿时刻', '事件开始', '事件结束', 'pre窗', 'pre窗长s', 'pre滑动s',
            'post窗', 'post窗长s', 'post滑动s', '最近GT负载', '距端点s'] + \
        FEATS + ['备注']
    return pd.DataFrame(rows)[cols]


def make_plots(dfs):
    """三张特征平面散点图，每张左右并排方案 A / C。

    颜色=负载，形状=沿类型（接入 ○ / 切除 ×），黑三角=无标签（误报等）。
    """
    loads = [name for _, name, _, _ in common.GT]
    colors = {nm: plt.cm.turbo(i / max(len(loads) - 1, 1))
              for i, nm in enumerate(loads)}
    specs = [
        ('ΔP 有功差分 (W)', 'ΔQ 无功差分 (var)', 'ΔP', 'ΔQ', 'PQ',
         '有功-无功平面'),
        ('ΔIrms 电流 RMS 差分 (A)', 'ΔY1 导纳幅值差分 (S)', 'ΔIrms', 'ΔY1幅值',
         'Y1', '电流-导纳平面'),
        ('ΔI3 三次谐波差分 (A)', 'ΔI5 五次谐波差分 (A)', 'ΔI3', 'ΔI5',
         'HARM', '3/5 次谐波平面'),
    ]
    for xl, yl, cx, cy, tag, title in specs:
        fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)
        present = set()
        for ax, (nm, df) in zip(axes, dfs.items()):
            d = df.dropna(subset=[cx, cy])
            for name in loads:
                dd = d[d['负载标签'] == name]
                if not len(dd):
                    continue
                present.add(name)
                on = dd[dd['沿类型'] == '接入']
                off = dd[dd['沿类型'] == '切除']
                if len(on):
                    ax.scatter(on[cx], on[cy], color=colors[name], marker='o',
                               s=45, alpha=0.85)
                if len(off):
                    ax.scatter(off[cx], off[cy], color=colors[name], marker='x',
                               s=55, alpha=0.9)
            nb = d[d['匹配类型'] == '无标签']
            if len(nb):
                ax.scatter(nb[cx], nb[cy], color='black', marker='^',
                           s=40, alpha=0.6)
            ax.axhline(0, color='gray', lw=0.6, alpha=0.7)
            ax.axvline(0, color='gray', lw=0.6, alpha=0.7)
            ax.grid(alpha=0.3)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_title(f'方案 {nm}：{title}')
        handles = [Line2D([0], [0], marker='o', ls='', color=colors[nm],
                          label=nm, markersize=7)
                   for nm in loads if nm in present]
        handles += [
            Line2D([0], [0], marker='o', ls='', color='dimgray',
                   label='接入沿 (○)', markersize=7),
            Line2D([0], [0], marker='x', ls='', color='dimgray',
                   label='切除沿 (×)', markersize=7),
            Line2D([0], [0], marker='^', ls='', color='black',
                   label='无标签（误报事件沿等）', markersize=7),
        ]
        fig.legend(handles=handles, loc='outside center right', fontsize=9)
        fig.savefig(os.path.join(HERE, f'delta_scatter_{tag}.png'), dpi=140)
        plt.close(fig)
        print(f'  已保存 delta_scatter_{tag}.png')


def main():
    print('读取/提取特征 ...')
    F = common.extract_features()
    print(f'特征就绪：{len(F.t)} 个 0.1s 分箱')

    gt = common.gt_epoch()
    schemes = [('A', D.detect_A(F.t, F.rms)), ('C', D.detect_C(F.t, F.y))]
    dfs = {}
    for name, ev in schemes:
        df = extract_scheme(F, ev, gt, name)
        df.to_csv(os.path.join(HERE, f'delta_features_{name}.csv'),
                  index=False, encoding='utf-8-sig')
        dfs[name] = df

        ok = df['ΔIrms'].notna()
        print(f'\n===== 方案 {name} =====')
        print(f'沿总数 {len(df)}，成功提取 {int(ok.sum())}，'
              f'失败 {int((~ok).sum())} '
              f'（接入 {(df["沿类型"] == "接入").sum()} / '
              f'切除 {(df["沿类型"] == "切除").sum()}）')
        for mt in ('TP开启', 'TP关断', '子事件', '无标签'):
            sub = df[df['匹配类型'] == mt]
            print(f'  {mt}: {len(sub)} 条（成功 {int(sub["ΔIrms"].notna().sum())}）')
        n_shrink = int(((df['pre窗长s'].fillna(3) < 3) |
                        (df['post窗长s'].fillna(3) < 3)).sum())
        n_slide = int(((df['pre滑动s'].fillna(0) > 0) |
                       (df['post滑动s'].fillna(0) > 0)).sum())
        print(f'  窗收缩沿数：{n_shrink}，触发滑动的沿数：{n_slide}')
        tp = df[df['匹配类型'].str.startswith('TP')]
        cnt = tp.groupby('负载标签').size()
        miss = [nm for nm in [g[1] for g in common.GT] if nm not in cnt.index]
        print('  TP 沿负载覆盖：', ' '.join(f'{k}×{v}' for k, v in cnt.items()))
        if miss:
            print(f'  无 TP 沿的负载：{", ".join(miss)}')

    print('\n生成特征平面散点图 ...')
    make_plots(dfs)
    print('\n完成：delta_features_A/C.csv + delta_scatter_*.png 已保存到本目录')


if __name__ == '__main__':
    main()
