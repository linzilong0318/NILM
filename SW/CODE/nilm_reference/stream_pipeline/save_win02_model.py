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
    labels = [ln.rstrip('\n').split('\t', 1)[1]
              for ln in open(os.path.join(HERE, 'outputs', 'delta_proto',
                                          'model_root', 'model', 'labels.txt'),
                             encoding='utf-8') if ln.strip()]
    T.LABELS = labels
    T.LABEL2ID = {x: i for i, x in enumerate(labels)}
    T.ID2LABEL = {i: x for x, i in T.LABEL2ID.items()}
    T.NUM_CLASSES = len(labels)
    T.CHARGER_MERGE = {}

    cons = json.load(open(os.path.join(OUT, 'consensus_metrics.json'),
                          encoding='utf-8'))
    fcols = cons['features']
    df = pd.read_csv(os.path.join(OUT, 'events_02.csv'))
    df = df[['file', 'label', 'label_id'] + fcols].reset_index(drop=True)
    waves = np.load(os.path.join(OUT, 'waves.npy'))
    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = T.assign_folds(file_label, 5, seed=42)

    T.CFG.MODEL_DIR = os.path.join(OUT, 'model_root')
    T.save_final_v2(df, waves, fcols, 120, OUT, fold_map,
                    tag='model', cnn_modes=('3cyc',), seed=42)
    print('saved:', os.path.join(OUT, 'model_root', 'model'))


if __name__ == '__main__':
    main()
