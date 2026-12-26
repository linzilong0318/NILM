# =============================================================================
#  NILM 可学习、可复现实验套件 — 一键运行入口
#  用法：make all / make step1 .. step6 / make c-trace / make c-orig / make clean
# =============================================================================

PYTHON ?= python3
ENV    := MPLCONFIGDIR=/tmp/nilm_mpl

.PHONY: help all step1 step2 step3 step4 step5 step6 c-test c-orig c-trace c-size clean

help:
	@echo "NILM 算法与 MCU 工程化学习套件 (基于 dataset_5cycle.npz 端到端可复现)"
	@echo ""
	@echo "常用命令:"
	@echo "  make all      按顺序运行 Step 1 ~ Step 6 + C 单帧追踪解剖 (~35 秒)"
	@echo "  make step1    Step 1: 探索 dataset_5cycle.npz、特征一致性检验、诊断 int16 截断坑"
	@echo "  make step2    Step 2: 52 维全特征提取 -> 三步特征筛选复现 (方差/相关性/Gain)"
	@echo "  make step3    Step 3: 训练 MCU 版 LGBM + 随机/时序划分泄漏对比 + 导出纯 C 树表"
	@echo "  make step4    Step 4: 纯 NumPy 训练 CNN1D + BN 融合 + INT8 Q7 量化 + 导出 NNoM 头文件"
	@echo "  make step5    Step 5: 生成金标向量 + 编译运行真实 MCU C 引擎做 bit 级端到端验证"
	@echo "  make step6    Step 6: 组合负载差分特征与云端 LightGBM 推理引擎复现"
	@echo "  make c-trace  单帧 MCU 全链路逐层解剖 (默认演示 4 个代表帧)"
	@echo "  make c-orig   编译并运行原作者原始 C 权重与金标 (对照基线)"
	@echo "  make c-size   统计各 MCU C 模块代码/只读数据/静态内存占用"
	@echo "  make clean    清理所有生成产物与编译缓存"

all: step1 step2 step3 step4 step5 step6 c-trace
	@echo ""
	@echo "========================================================================"
	@echo "  全部 6 个实验步骤与 MCU C 引擎仿真验证完成！详见 nilm_lab/outputs/reports/"
	@echo "========================================================================"

step1:
	$(ENV) $(PYTHON) nilm_lab/steps/step01_explore_data.py

step2:
	$(ENV) $(PYTHON) nilm_lab/steps/step02_feature_pipeline.py

step3:
	$(ENV) $(PYTHON) nilm_lab/steps/step03_train_export_lgbm.py

step4:
	$(ENV) $(PYTHON) nilm_lab/steps/step04_train_quantize_cnn1d.py

step5:
	$(ENV) $(PYTHON) nilm_lab/steps/step05_gen_golden_and_verify.py

step6:
	$(ENV) $(PYTHON) nilm_lab/steps/step06_multiload_cloud_demo.py

c-test:
	$(MAKE) -C nilm_lab/c_sim MODEL=reproduced test

c-orig:
	$(MAKE) -C nilm_lab/c_sim MODEL=original test

c-trace:
	$(MAKE) -C nilm_lab/c_sim MODEL=reproduced trace

c-size:
	$(MAKE) -C nilm_lab/c_sim MODEL=reproduced size

clean:
	rm -rf nilm_lab/outputs
	$(MAKE) -C nilm_lab/c_sim clean
