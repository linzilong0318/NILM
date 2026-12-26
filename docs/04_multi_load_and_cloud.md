# 04. 组合负载并发识别与云端服务架构

在完成单负载 MCU 工程化后，原作者进一步探索了更贴近真实家庭场景的**多负载并发识别与电量分解**（位于 `SW/CODE/nilm_algorithm/multi_load/`），并配套实现了 FastAPI 云端推理服务（`cloud_deploy/`）。

---

## 1. 为什么单负载模型不能直接用于多负载？

单负载场景下，总电流 $i(t)$ 就是目标电器自身的电流；但当冰箱、电视已经开着（背景功率 200 W），此时用户又打开烧水壶（+1800 W）：
- 总有功功率变成 2000 W，总电流波形是多个电器叠加的结果；
- 单负载的绝对特征（`y1_mag`、`h3_abs`、V-I 轨迹图）全部混在一起，直接送进单负载分类器会彻底失效。

**经典破局思路（George Hart 1992 稳态差分法）**：
1. 先用**事件检测器**在连续时间序列上抓住电器开/关的跳变时刻 $t_0$；
2. 截取跳变前稳态窗口（`pre`：事件前 5~8 s）与跳变后稳态窗口（`post`：事件后 2~5 s）；
3. 用两者的**稳态差分**（$\Delta P = P_{\text{post}} - P_{\text{pre}}$、$\Delta Q$、$\Delta I_3$、$\Delta Y_1$ 等）把背景负载减掉，还原出**新投切的那一台电器**的独立特征！

---

## 2. 原工程多负载流水线四大模块

完整流式管线定义在 [`SW/CODE/nilm_algorithm/multi_load/nilm_pipeline.py`](../SW/CODE/nilm_algorithm/multi_load/nilm_pipeline.py)：

```text
0.1s 分箱流 -> [1. StepDetector 事件检测] -> [2. DifferentialFeatureExtractor 20维差分特征]
            -> [3. LGBM/CNN 分类识别]     -> [4. LoadStateManager 活跃负载状态机 & 电量积分(Wh)]
```

### (1) 事件检测器的三次演进（为什么目录里有三个检测器文件？）
- **`event_detector.py`（早期版）**：30 s 滑窗中位数基线 + diff-MAD 噪声估计 + 双窗 GLRT 统计量 + 温控循环抑制。逻辑最重（1099 行），调参复杂。
- **`event_detector_v5.py`（V5 重写版）**：四路宽检测（短窗差分 / 滑窗方差 / 60s 长窗中位数差 / CUSUM）取并集追求高召回，再做持续性 + 谐波 + P-Q 验证过滤（863 行）。
- **`step_detector.py`（最终主流程采用）**：大道至简（352 行）——0.1 s 分箱算 $P$/RMS → 前后 0.5 s 窗口滑动中位数差分 → $|\Delta P| \ge 20\text{ W}$ → 0.5 s 不应期 + 0.5 s 持续保持过滤毛刺 → 2 s 内 WBF（加权框融合）合并重复触发。

### (2) 差分特征（`differential_features.py`）
共提取 **20 维传统差分特征**：
- 事件前后绝对上下文：`pre_p, post_p, pre_q, post_q, p_ratio (= delta_p / post_p)`
- 功率与电流差分：`delta_p, delta_q, delta_s, delta_pf, delta_rms`
- 基波导纳差分：`delta_y_real, delta_y_imag, delta_y_mag, delta_y_angle`
- 谐波差分：`delta_i3, delta_i5, delta_i7, delta_i3_ratio, delta_i5_ratio, delta_i7_ratio`
此外还尝试提取 128 点相量对齐后的差分电流波形和 128×128 差分 V-I 图，存放在 `outputs/diff_train_data/`（共 152 条事件）。

### (3) 活跃负载状态机与电量分解（`load_state_manager.py`）
- 检测到 `on` 事件 → 识别设备名，记入该通道活跃负载列表 `(device, power, on_time)`；
- 检测到 `off` 事件 → 按 $|\Delta P|$ 最接近原则从活跃列表中匹配并移除对应设备，积分该时段用电量 `power × duration / 3600`（Wh）；
- 最终按分钟和按设备输出 `energy_minute.csv` 与 `energy_by_device.csv`。

### (4) 云端推理服务（`cloud_deploy/`）
面向云端部署的轻量 FastAPI + Docker 服务（仅部署 LightGBM，不依赖 TensorFlow）：
- **接口契约**：接收固定 **30 维** 浮点向量（索引 `0~19` 为上述 20 维差分特征，索引 `20~29` 预留填 `0.0`，方便未来协议前向兼容扩展）。
- **端点**：`POST /predict`（单条）、`POST /predict/batch`（批量）、`GET /health`、`GET /labels`、`GET /features`。
- **独立推理内核**：`inference.py` 的 `LoadInferenceEngine` 完全解耦 HTTP 框架，本分支 `make step6` 直接调用它在 `test_samples.csv` 上跑出 **0.126 ms/条** 的推理吞吐。

---

## 3. 客观评估：为什么多负载仍是探索原型？

在运行 `make step6` 后你会看到一个非常值得深思的对比：
- 原 `cloud_deploy/test_samples.csv`（100 条）准确率显示 **100.00%**，但核查特征值发现它直接取自训练源 `diff_features.csv`；
- 当我们在 152 条真实事件（107 条多负载 + 45 条单负载）上做**无增强泄漏的严格 3 折分层交叉验证**时（19 类样本数 $\ge 3$，电风扇仅 1 条样本无法交叉验证），真实 Out-of-Fold 准确率仅为 **61.59%（Macro-F1 50.79%）**；
- 查看 `outputs/pipeline_results/ScenarioA/events.csv` 也能看到大量低置信度事件（如 `0.29~0.45`）和长时累计电量误差。

**结论与工程启发**：
1. **端侧单负载 MCU 工程（`nilm_mcu/`）** 已经非常成熟，是学习信号处理、模型压缩、定点量化、C 语言嵌入式落地与金标测试的绝佳范本；
2. **多负载组合识别（`multi_load/`）** 给出了完整的工业架构蓝图（事件检测 → 差分特征 → 状态机 → 云端 API），但要真正商用，还需要：（a）扩大多负载真实采集事件规模（当前每类仅 1~16 条远远不够）；（b）用相量同步相减（而不是仅标量功率相减）提升并发叠加下的波形纯度；（c）在状态机中引入联合优化/HMM 或整数规划来约束多设备功率守恒。
