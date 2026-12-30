# SW/CODE 源码目录说明

- `NILM_JiaXing_Final_Delivery/`：嘉兴 NILM 最终交付包（2026-12-30 复核版：算法 Python 包 `nilm_jx/`、`scripts/`、`tests/`、静态 C99 固件 `firmware/`、`notebook/`、结构化数据集 `datasets/`、部署模型/指标/配置 `requirements*.txt`、文档 `docs/` 与 `README_操作说明.md`）。
  - 最新算法复核入口：`docs/算法复核与优化验证.md`、`scripts/s54_disagg_regression.py`；单元测试 33 项。
  - 为控制仓库体积，`data/raw_samples/`（含 >100MB 原始样本）、`outputs/cache/`、`outputs/features/transient/vi_*.npy`、`firmware/build/` 等大文件/缓存/构建产物已由根目录 `.gitignore` 忽略，不入库；完整原始数据保留在本地数据盘。
  - 快速验证：`python -m unittest discover -s tests`（33 项通过）；完整流程见包内 `README_操作说明.md`。
