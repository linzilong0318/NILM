"""部署冒烟测试: 加载模型并对示例特征推理。

用法:
    cd cloud_deploy/lgbm_v4
    python selftest.py
"""
import json
import os

from inference import LoadInferenceEngine

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    eng = LoadInferenceEngine(os.path.join(HERE, 'model'))
    with open(os.path.join(HERE, 'examples', 'request_features.json'),
              encoding='utf-8') as fh:
        req = json.load(fh)
    out = eng.predict(req['features'], topk=req.get('topk', 3))
    print('单条:', json.dumps(out, ensure_ascii=False, indent=2))
    assert out['device'] == '苏泊尔电热水壶', out
    assert len(out['probabilities']) == 18

    with open(os.path.join(HERE, 'examples', 'request_batch.json'),
              encoding='utf-8') as fh:
        batch = json.load(fh)
    outs = eng.predict_batch(batch['features_list'], topk=3)
    print('批量:', [(x['device'], round(x['confidence'], 3)) for x in outs])
    assert len(outs) == 2
    print('selftest OK')


if __name__ == '__main__':
    main()