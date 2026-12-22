"""HTML 报告生成."""
from __future__ import annotations
import os
import json
import datetime
import config as C


def _tbl(headers, rows):
    h = '<tr>' + ''.join(f'<th>{x}</th>' for x in headers) + '</tr>'
    b = ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows)
    return f'<table>{h}{b}</table>'


def build_report(path, ctx):
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    ev = ctx.get('event_metrics', [])
    rec = ctx.get('rec_metrics', {})
    energy = ctx.get('energy', {})
    figs = ctx.get('figures', [])
    ev_rows = [[r.get('scene'), r.get('tp'), r.get('fp'), r.get('fn'),
                f"{r.get('precision', 0):.3f}", f"{r.get('recall', 0):.3f}", f"{r.get('f1', 0):.3f}"]
               for r in ev]
    folds = rec.get('folds', [])
    rec_rows = [[r.get('scene'), r.get('tp'), r.get('fp'), r.get('fn'),
                 f"{r.get('precision', 0):.3f}", f"{r.get('recall', 0):.3f}", f"{r.get('f1', 0):.3f}"]
                for r in folds]
    # 汇总: 各折 TP/FP/FN 求和, F1 用汇总混淆矩阵重算 (非各折平均)
    e_tp = sum(r.get('tp', 0) for r in ev)
    e_fp = sum(r.get('fp', 0) for r in ev)
    e_fn = sum(r.get('fn', 0) for r in ev)
    e_p = e_tp / (e_tp + e_fp) if e_tp + e_fp else 0
    e_r = e_tp / (e_tp + e_fn) if e_tp + e_fn else 0
    e_f1 = 2 * e_p * e_r / (e_p + e_r) if e_p + e_r else 0
    s_tp = sum(r.get('tp', 0) for r in folds)
    s_fp = sum(r.get('fp', 0) for r in folds)
    s_fn = sum(r.get('fn', 0) for r in folds)
    s_p = s_tp / (s_tp + s_fp) if s_tp + s_fp else 0
    s_r = s_tp / (s_tp + s_fn) if s_tp + s_fn else 0
    s_f1 = 2 * s_p * s_r / (s_p + s_r) if s_p + s_r else 0
    e_rows = [[s, f"{v['total_kwh']:.4f}"] for s, v in energy.items()]
    fig_html = ''.join(f'<figure><img src="figures/{os.path.basename(f)}" loading="lazy">'
                       f'<figcaption>{os.path.basename(f)}</figcaption></figure>' for f in figs)
    html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>NILM 完整算法方案 - 验证报告</title>
<style>
body{{font-family:"Microsoft YaHei",sans-serif;margin:24px;color:#222;background:#fafafa}}
h1,h2,h3{{color:#1f4e79}} table{{border-collapse:collapse;margin:12px 0;background:#fff}}
th,td{{border:1px solid #ccc;padding:6px 10px;font-size:13px}} th{{background:#e8f0f8}}
figure{{margin:18px 0;background:#fff;padding:10px;border:1px solid #ddd}}
figure img{{max-width:100%;height:auto}} figcaption{{font-size:12px;color:#666;margin-top:6px}}
.note{{background:#fffbe6;border-left:4px solid #ffc107;padding:10px 14px;margin:12px 0}}
</style></head><body>
<h1>多负载 NILM 完整方案 — 轻量原型验证报告</h1>
<p>生成时间: {ts} ｜ 采样率 7200 Hz ｜ {len(ev)} 个场景全纳入 ｜ 事件阈值 4 等效 W</p>
<div class="note"><b>方案链路</b>: 原始连续波形 → 总功率多阈值事件检测 → 差分特征 + 单负载模板匹配识别 →
事件 on/off 配对 × 稳态功率 → 分项/总 kWh (分钟/小时聚合)。真值为 LoadStatus 投切脉冲 (弱真值, ±2 s 容差);
功率为经验标定的<b>等效瓦, 未标定</b>, 仅用于相对比较。</div>
<h2>1. 事件检测 P/R/F1 (用户要求: 识别全部事件, 重复合并去重)</h2>
{_tbl(['场景', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'], ev_rows)}
<p>微平均汇总: TP={e_tp}, FP={e_fp}, FN={e_fn},
Precision={e_p:.3f}, Recall={e_r:.3f}, F1={e_f1:.3f}</p>
<h2>2. 负荷识别 (逐场景留出评估)</h2>
{_tbl(['折(测试场景)', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'], rec_rows)}
<p>微平均汇总: TP={s_tp}, FP={s_fp}, FN={s_fn},
Precision={s_p:.3f}, Recall={s_r:.3f}, F1={s_f1:.3f}</p>
<h2>3. 电量统计 (kWh, 由未标定等效瓦累加)</h2>
{_tbl(['场景', '总电量 kWh'], e_rows)}
<h2>4. 数据流识别结果图</h2>
<p>每条流含 4 个子图: 原始电流波形 / RMS与功率 / 事件检测 / 识别结果。</p>
{fig_html}
</body></html>'''
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(html)
    return path
