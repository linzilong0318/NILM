# SW/CODE 源码目录说明

- `NILM_JiaXing_Final_Delivery/`：嘉兴 NILM 最终交付包（算法 Python 包 `nilm_jx/`、`scripts/`、`tests/`、静态 C99 固件 `firmware/`、`notebook/`、结构化数据集 `datasets/`、部署模型/指标/配置 `requirements*.txt`、文档 `docs/` 与 `README_操作说明.md`）。
  - 为控制仓库体积，`data/raw_samples/`（含 >100MB 原始样本）、`outputs/cache/`、`outputs/features/transient/vi_*.npy`、`firmware/build/` 等大文件/缓存/构建产物已由根目录 `.gitignore` 忽略，不入库；完整原始数据保留在本地数据盘，按需用环境变量 `NILM_DATA_ROOT` 指向即可。
  - 快速验证：在交付包根目录执行 `python -m unittest discover -s tests`（24 项）、`python -X utf8 scripts/s49_offline_predict.py`；完整流程见包内 `README_操作说明.md`。
