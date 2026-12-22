"""从 Python 模板库生成 C 静态数组 (nilm_templates.h/.c).

当前方案: 34 个设备·模式标签, 83 个模板, 每模板 [P, |Q|, RMS, HARM]。
识别尺度按标签预计算: P 0.35/floor5, Q 0.5/floor30, RMS 0.35/floor0.3, HARM 0.5/floor0.05。

用法: python tools/gen_templates.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NILM_C = os.path.dirname(HERE)
ROOT = os.path.dirname(NILM_C)
sys.path.insert(0, os.path.join(ROOT, 'stream_pipeline'))
sys.path.insert(0, ROOT)

import data_loader as DL  # noqa: E402


def fmt(v):
    s = f'{float(v):.9g}'
    if '.' not in s and 'e' not in s and 'E' not in s:
        s += '.0'
    return s + 'f'


def c_str(s):
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'


def main():
    templates = DL.load_single_templates()
    labels = list(templates.keys())
    if not labels:
        raise SystemExit('模板库为空')

    inc_dir = os.path.join(NILM_C, 'include')
    src_dir = os.path.join(NILM_C, 'src')
    os.makedirs(inc_dir, exist_ok=True)
    os.makedirs(src_dir, exist_ok=True)

    header = f'''#ifndef NILM_TEMPLATES_H
#define NILM_TEMPLATES_H

/* 自动生成: tools/gen_templates.py, 勿手工修改 */
#define NILM_NUM_LABELS {len(labels)}

#ifdef __cplusplus
extern "C" {{
#endif

extern const int nilm_num_labels;
extern const char *const nilm_label_names[NILM_NUM_LABELS];
extern const int nilm_tpl_count[NILM_NUM_LABELS];
extern const float *const nilm_tpl_data[NILM_NUM_LABELS];   /* [count][4] */
extern const float *const nilm_scale_data[NILM_NUM_LABELS]; /* [4] */

#ifdef __cplusplus
}}
#endif

#endif /* NILM_TEMPLATES_H */
'''

    lines = ['/* 自动生成: tools/gen_templates.py, 勿手工修改 */',
             '#include "nilm_templates.h"', '']
    counts = []
    for i, lab in enumerate(labels):
        lst = templates[lab]
        tv = np.array([[t['p'], abs(t['q']), t['rms'], t['harm']] for t in lst],
                      dtype=np.float64)
        lines.append(f'static const float tpl_{i}[] = {{')
        for row in tv:
            lines.append('    ' + ', '.join(fmt(x) for x in row) + ',')
        lines.append('};')
        scale = [
            max(float(np.max(np.abs(tv[:, 0]))) * 0.35, 5.0),
            max(float(np.max(np.abs(tv[:, 1]))) * 0.5, 30.0),
            max(float(np.max(np.abs(tv[:, 2]))) * 0.35, 0.3),
            max(float(np.max(np.abs(tv[:, 3]))) * 0.5, 0.05),
        ]
        lines.append(f'static const float scale_{i}[4] = {{ '
                     + ', '.join(fmt(x) for x in scale) + ' };')
        lines.append('')
        counts.append(len(lst))

    lines.append(f'const int nilm_num_labels = {len(labels)};')
    lines.append(f'const int nilm_tpl_count[NILM_NUM_LABELS] = {{ '
                 + ', '.join(str(c) for c in counts) + ' };')
    lines.append('const float *const nilm_tpl_data[NILM_NUM_LABELS] = {')
    lines.append('    ' + ', '.join(f'tpl_{i}' for i in range(len(labels))) + ',')
    lines.append('};')
    lines.append('const float *const nilm_scale_data[NILM_NUM_LABELS] = {')
    lines.append('    ' + ', '.join(f'scale_{i}' for i in range(len(labels))) + ',')
    lines.append('};')
    lines.append('const char *const nilm_label_names[NILM_NUM_LABELS] = {')
    for lab in labels:
        lines.append(f'    {c_str(lab)},')
    lines.append('};')
    lines.append('')

    with open(os.path.join(inc_dir, 'nilm_templates.h'), 'w',
              encoding='utf-8', newline='\n') as fh:
        fh.write(header)
    with open(os.path.join(src_dir, 'nilm_templates.c'), 'w',
              encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))

    print(f'已生成 {len(labels)} 个标签 / {sum(counts)} 个模板:')
    print('  include/nilm_templates.h')
    print('  src/nilm_templates.c')


if __name__ == '__main__':
    main()
