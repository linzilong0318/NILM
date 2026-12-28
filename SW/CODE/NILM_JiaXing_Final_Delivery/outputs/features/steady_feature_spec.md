# 稳态特征规格说明（T2）

本文件由 scripts/s04_steady_features.py 自动生成，记录稳态特征库的特征定义、归一化方式与样本构造口径。

## 1. 样本构造

- 数据源：
  - 单负载切分片段 25 个（config.SINGLE_LOAD_DIR，13~2159 s，ch1~ch6）
  - 多负载稳态片段 213 个（L.list_multiload_split_segments()），仅保留**活跃设备集合可唯一映射到单一类别**的片段（如 LED1~3、洗衣机、卧室空调），多设备组合片段留作 T4 分解/组合验证，不进入单负载分类训练集。
- 窗：1 s（6400 点）滑窗，步进 0.5 s；每个片段最多取 max_win_single=60（单负载）/ max_win_split=20（多负载）个窗，时间上等间隔采样，窗间最小间隔 2.0 s。
- 稳态判据（剔除开/关暂态）：
  1. 运行态：窗功率 P > on_thr = 关机底噪 + max(5 W, 15%)，底噪取片段内 <8 W 低功率窗的 10 分位；无低功率窗的片段视为恒开，不设门限。
  2. 窗内平稳：窗内 5 个 0.2 s 子块功率变异系数 < 3%
  3. 邻窗平稳：与左右相邻窗的功率相对差 < 15%（排除阶跃/斜坡）
  4. 电压有效：V_rms > 20 V
- dominant 标记：|P - 片段稳态功率中位数|/中位数 <= 15%，即任务书"与整段中位功率偏离>15%"口径；主库保留全部稳态运行窗（多档负荷的次要档位也是合法稳态运行态），该标记用于"仅主档位"敏感性实验。
- 类别下采样：每类最多 250 个窗（分层随机，seed=0）。
- 总样本数：2133；类别数：21；片段组数：121

## 2. 特征表（共 104 维）

| # | 特征名 | 分组 | 含义 | 归一化/量纲 |
|---|---|---|---|---|
| 1 | logP | power | 窗有功 P 的 log10，压缩量纲 | log10(W) |
| 2 | logS | power | 视在功率 S=Vrms*Irms 的 log10 | log10(VA) |
| 3 | logQ | power | 无功 Q=sqrt(S^2-P^2) 的 log10(|Q|+0.1) | log10(var) |
| 4 | pf | power | 功率因数 P/S（带符号，反送为负） | [-1,1] |
| 5 | abs_pf | power | |功率因数| | [0,1] |
| 6 | q_over_s | power | |Q|/S，无功占比 | [0,1] |
| 7 | p_rel_std | power | 窗内 5 个 0.2 s 子块功率的变异系数 | 无量纲 |
| 8 | p_skew | power | 窗内 0.2 s 子块功率偏度 | 无量纲 |
| 9 | dp_ratio | power | (P - 片段稳态基值)/基值，(功率相对基线增量) | 无量纲 |
| 10 | p_peak_rel | power | 子块最大功率/平均功率 | 无量纲 |
| 11 | logI | current | 窗电流 RMS 的 log10 | log10(A) |
| 12 | logIpeak | current | 窗电流峰值 |I|max 的 log10 | log10(A) |
| 13 | v_rms_pu | current | 电压 RMS 标幺值（/230V） | 无量纲 |
| 14 | crest_i | current | 电流峰值因子 Ipk/Irms | 无量纲 |
| 15 | form_i | current | 电流波形因子 Irms/mean|I| | 无量纲 |
| 16 | dc_ratio | current | 电流直流分量/ Irms（含传感器零漂） | 无量纲 |
| 17 | crest_v | current | 电压峰值因子 Vpk/Vrms | 无量纲 |
| 18 | h2_ratio | harm | 2 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 19 | h2_cos | harm | 2 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 20 | h2_sin | harm | 2 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 21 | h3_ratio | harm | 3 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 22 | h3_cos | harm | 3 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 23 | h3_sin | harm | 3 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 24 | h4_ratio | harm | 4 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 25 | h4_cos | harm | 4 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 26 | h4_sin | harm | 4 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 27 | h5_ratio | harm | 5 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 28 | h5_cos | harm | 5 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 29 | h5_sin | harm | 5 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 30 | h6_ratio | harm | 6 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 31 | h6_cos | harm | 6 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 32 | h6_sin | harm | 6 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 33 | h7_ratio | harm | 7 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 34 | h7_cos | harm | 7 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 35 | h7_sin | harm | 7 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 36 | h8_ratio | harm | 8 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 37 | h8_cos | harm | 8 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 38 | h8_sin | harm | 8 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 39 | h9_ratio | harm | 9 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 40 | h9_cos | harm | 9 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 41 | h9_sin | harm | 9 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 42 | h10_ratio | harm | 10 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 43 | h10_cos | harm | 10 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 44 | h10_sin | harm | 10 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 45 | h11_ratio | harm | 11 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 46 | h11_cos | harm | 11 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 47 | h11_sin | harm | 11 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 48 | h12_ratio | harm | 12 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 49 | h12_cos | harm | 12 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 50 | h12_sin | harm | 12 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 51 | h13_ratio | harm | 13 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 52 | h13_cos | harm | 13 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 53 | h13_sin | harm | 13 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 54 | h14_ratio | harm | 14 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 55 | h14_cos | harm | 14 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 56 | h14_sin | harm | 14 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 57 | h15_ratio | harm | 15 次电流谐波幅值 / 基波幅值 | 无量纲 |
| 58 | h15_cos | harm | 15 次谐波相对基波的时移不变相位差 cos | [-1,1] |
| 59 | h15_sin | harm | 15 次谐波相对基波的时移不变相位差 sin | [-1,1] |
| 60 | thd_i | harm | 电流总谐波畸变率（相对基波 RMS） | 无量纲 |
| 61 | odd_even | harm | 奇次谐波能量 / 偶次谐波能量 | 无量纲 |
| 62 | band1 | tf | FFT 0-50 Hz 频带能量占比 | [0,1] |
| 63 | band2 | tf | FFT 50-150 Hz 频带能量占比 | [0,1] |
| 64 | band3 | tf | FFT 150-350 Hz 频带能量占比 | [0,1] |
| 65 | band4 | tf | FFT 350-750 Hz 频带能量占比 | [0,1] |
| 66 | band5 | tf | FFT 750-1500 Hz 频带能量占比 | [0,1] |
| 67 | band6 | tf | FFT 1500-3200 Hz 频带能量占比 | [0,1] |
| 68 | spec_entropy | tf | 归一化谱熵（能量分布的平坦程度） | [0,1] |
| 69 | w_d1 | tf | db4 小波第 1 层细节（1600-3200 Hz）能量占比 | [0,1] |
| 70 | w_d2 | tf | db4 小波第 2 层细节（800-1600 Hz）能量占比 | [0,1] |
| 71 | w_d3 | tf | db4 小波第 3 层细节（400-800 Hz）能量占比 | [0,1] |
| 72 | w_d4 | tf | db4 小波第 4 层细节（200-400 Hz）能量占比 | [0,1] |
| 73 | w_d5 | tf | db4 小波第 5 层细节（100-200 Hz）能量占比 | [0,1] |
| 74 | w_a5 | tf | db4 小波第 5 层近似（0-100 Hz）能量占比 | [0,1] |
| 75 | stft_b1 | tf | STFT 0-50 Hz 平均能量占比 | [0,1] |
| 76 | stft_b2 | tf | STFT 50-150 Hz 平均能量占比 | [0,1] |
| 77 | stft_b3 | tf | STFT 150-350 Hz 平均能量占比 | [0,1] |
| 78 | stft_b4 | tf | STFT 350-750 Hz 平均能量占比 | [0,1] |
| 79 | stft_b5 | tf | STFT 750-3200 Hz 平均能量占比 | [0,1] |
| 80 | stft_mod | tf | 帧能量调制指数 std/mean（幅值起伏） | 无量纲 |
| 81 | sc_centroid | shape | 谱质心 f/fnyq | [0,1] |
| 82 | sc_bandwidth | shape | 谱带宽（以质心为二阶矩） | 无量纲 |
| 83 | sc_skew | shape | 谱偏度 | 无量纲 |
| 84 | sc_flat | shape | 谱平坦度（几何均值/算术均值） | [0,1] |
| 85 | sc_rolloff | shape | 谱滚降点（累计能量 85% 对应频率） | [0,1] |
| 86 | zero_frac | wave | |I| < 2% 峰值的采样点占比（导通死区） | [0,1] |
| 87 | halfwave | wave | 半波不对称度 mean|i(t)+i(t+T/2)|/Irms | 无量纲 |
| 88 | conduction_angle | wave | 平均周期波形中 |I|>10% 峰值的占比（导通角/2pi） | [0,1] |
| 89 | peak_phase | wave | 平均周期波形峰值相位（/2pi，电压过零点为 0） | [0,1] |
| 90 | cycle_rms_cv | wave | 逐周期 RMS 的变异系数 | 无量纲 |
| 91 | cycle_p_cv | wave | 逐周期有功的变异系数 | 无量纲 |
| 92 | cyc_ok | wave | 是否成功切出整周期（质量标志） | {0,1} |
| 93 | env_mean_rel | env | Hilbert 包络均值/Irms | 无量纲 |
| 94 | env_cv | env | Hilbert 包络变异系数 | 无量纲 |
| 95 | env_p95_rel | env | Hilbert 包络 95 分位/Irms | 无量纲 |
| 96 | vi_major | vi | V-I 轨迹点云协方差主轴长（I/V 双归一后） | 无量纲 |
| 97 | vi_minor | vi | V-I 轨迹点云次轴长 | 无量纲 |
| 98 | vi_aspect | vi | 短轴/长轴（轨迹细长程度） | [0,1] |
| 99 | vi_angle | vi | 主轴旋转角（/180deg） | [-1,1] |
| 100 | vi_symmetry | vi | i>0 与 i<0 面积比（正负半波对称性） | [0,1] |
| 101 | vi_q1 | vi | V-I 平面第一象限点占比 | [0,1] |
| 102 | vi_q2 | vi | V-I 平面第二象限点占比 | [0,1] |
| 103 | vi_q3 | vi | V-I 平面第三象限点占比 | [0,1] |
| 104 | vi_q4 | vi | V-I 平面第四象限点占比 | [0,1] |

## 3. 分组统计

| 分组 | 维数 |
|---|---|
| power | 10 |
| current | 7 |
| harm | 44 |
| tf | 19 |
| shape | 5 |
| wave | 7 |
| env | 3 |
| vi | 9 |
| **合计** | **104** |

## 4. 各类样本量

| 类别 | 样本数 | 单负载来源 | 多负载片段来源 |
|---|---|---|---|
| 空调 | 250 | 58 | 192 |
| LED照明 | 250 | 11 | 239 |
| 洗衣机 | 233 | 60 | 173 |
| 抽油烟机 | 205 | 60 | 145 |
| 电视 | 200 | 60 | 140 |
| 电饭煲 | 138 | 60 | 78 |
| 电取暖器 | 100 | 60 | 40 |
| 冰箱 | 95 | 0 | 95 |
| 吹风机 | 78 | 58 | 20 |
| 吸尘器 | 71 | 51 | 20 |
| 烧水壶 | 60 | 60 | 0 |
| 跑步机 | 60 | 60 | 0 |
| 洗碗机 | 60 | 60 | 0 |
| 水泵 | 60 | 60 | 0 |
| 空气炸锅 | 56 | 56 | 0 |
| 微波炉 | 55 | 55 | 0 |
| 电磁炉 | 35 | 35 | 0 |
| 烘干机 | 35 | 35 | 0 |
| 电风扇 | 32 | 31 | 1 |
| 烤箱 | 30 | 30 | 0 |
| 电压力锅 | 30 | 30 | 0 |

## 5. 与暂态特征拼接的接口（供 T3 使用）

特征库已预留外部特征矩阵拼接接口，T3 产出暂态特征后可直接合并训练：

    from nilm_jx.features import steady as ST
    d = ST.load_dataset('outputs/cache/t2/steady_feats.npz')
    ids = ST.make_sample_ids(d)        # 样本 id = group@t_center
    Xe, ext_names = ST.load_external_features(
        'outputs/cache/t3/transient_feats.npz', sample_ids=ids)   # 按 id 对齐
    X, names = ST.concat_feature_blocks(d['X'], d['feat_names'], Xe, ext_names)

约定：外部 npz 至少含键 ids（与 make_sample_ids 一致）、X（n x F_ext），可选 feat_names；缺失样本填 0。

## 6. 特征库 npz 字段

| 键 | 说明 |
|---|---|
| X | (n, 104) float64 稳态特征矩阵 |
| y | (n,) 规范类名（config.SINGLE_LOAD_CLASSES + 冰箱）|
| feat_names | (F,) 特征名，顺序同 X 列 |
| group | (n,) 片段级分组 id（分组 CV 防泄漏）|
| chunk | (n,) 片段内 10 s 块 id（片段内分隔敏感性协议）|
| source | (n,) single / split |
| path / t_center / p_w / v_rms / i_rms | 样本溯源元数据 |
| dominant | (n,) bool，是否主档位窗 |
| Xw | (n, 2, 128) float32 周期平均 I/V 波形（幅值归一，供 1D-CNN）|
| ids | (n,) str 样本 id = group@t_center（跨库对齐用）|
| cfg_json / info_json | 扫描参数 / 每片段统计 |
