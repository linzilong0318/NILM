import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import delta_scheme as DS
import train_delta_models as TD

T = DS.get_T()
OUT = os.path.join(HERE, 'outputs', 'win02_selected')


def main():
    p = os.path.join(HERE, 'outputs', 'delta_proto', 'model_root', 'model',
                     'labels.txt')
    labels = [ln.rstrip('\n').split('\t', 1)[1]
              for ln in open(p, encoding='utf-8') if ln.strip()]
    T.LABELS = labels
    T.LABEL2ID = {x: i for i, x in enumerate(labels)}
    T.ID2LABEL = {i: x for x, i in T.LABEL2ID.items()}
    T.NUM_CLASSES = len(labels)
    T.CHARGER_MERGE = {}

    df = pd.read_csv(os.path.join(OUT, 'events_02.csv'))
    metrics = json.load(open(os.path.join(OUT, 'metrics.json'), encoding='utf-8'))
    freq = metrics['selected_features']['frequency']
    fcols = [c for c, v in freq.items() if v >= 3]
    print('consensus features >=3 folds:', fcols)
    df = df[['file', 'label', 'label_id'] + fcols].copy()
    y = df['label_id'].values.astype(np.int32)
    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = T.assign_folds(file_label, 5, seed=42)
    df['fold'] = df['file'].map(fold_map)
    labels_tr = {}
    for k in range(5):
        tr_files = [f for f, fk in fold_map.items() if fk != k]
        labels_tr[k] = set(file_label[f] for f in tr_files)
    file_eval = {f: file_label[f] in labels_tr[fold_map[f]]
                 for f in file_label}
    ev_eval = df['file'].map(file_eval).values

    oof, _ = T.run_lgbm_group(df, fcols, 5, fold_map, seed=42)
    me = TD.event_metrics(y, oof, 'LGBM_02_cons', mask=ev_eval)
    mr = TD.recording_metrics(df, y, oof, file_eval, 'LGBM_02_cons')[0]
    out = dict(features=fcols, event=me, recording=mr)
    with open(os.path.join(OUT, 'consensus_metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, 'item') else list(o))
    print(out)


if __name__ == '__main__':
    main()
