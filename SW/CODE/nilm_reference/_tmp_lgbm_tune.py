import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NA = os.path.join(HERE, 'nilm_algorithm')
SP = os.path.join(HERE, 'stream_pipeline')
for p in (SP, HERE, NA):
    while p in sys.path:
        sys.path.remove(p)
for p in (SP, HERE, NA):
    sys.path.insert(0, p)

import train_new_lgbm_cnn_v2 as V2
import config as CFG

OUT = os.path.join(NA, 'outputs', 'new_lgbm_cnn_v2')
df = pd.read_csv(os.path.join(OUT, 'dataset.csv'))
waves = np.load(os.path.join(OUT, 'waves.npy'))
amps = np.load(os.path.join(OUT, 'amps.npy'))
fcols = V2.feature_cols('all')
file_label = df.groupby('file')['label'].first().to_dict()
fold_map = V2.assign_folds(file_label, 5, 42)
y = df['label_id'].values.astype(np.int32)

configs = [
    ('default', {}),
    ('reg1', dict(num_leaves=7, min_child_samples=5, feature_fraction=0.5)),
    ('reg2', dict(num_leaves=7, min_child_samples=10, feature_fraction=0.4)),
    ('reg3', dict(num_leaves=15, min_child_samples=5, feature_fraction=0.5)),
]
base = dict(CFG.LGBM_PARAMS)
for name, over in configs:
    CFG.LGBM_PARAMS = dict(base)
    CFG.LGBM_PARAMS.update(over)
    oof, ev = V2.run_lgbm_group(df, fcols, 5, fold_map)
    m, *_ = V2.aggregate_recording(df, y, oof, ev, name)