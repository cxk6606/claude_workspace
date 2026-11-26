# 研究内容三：局部噪声条件下房颤证据保持的抗噪心电房颤检测

单导联（II 导联）、10 s、100 Hz 的房颤 / 非房颤二分类。方法是"去噪辅助任务 + 干净–含噪一致性约束"的多任务学习：

```
含噪 ECG ─→ 共享编码器（CRNN）─┬─→ 房颤分类头      L_cls
                               └─→ 轻量重建头      L_rec = 心房区间加权 MSE + f 波频带(4–9 Hz)误差
干净 ECG ─→ EMA 教师（不回传）──→ 一致性约束       L_cons = 预测 MSE + 特征余弦
L = L_cls + w_rec·L_rec + w_cons·ramp(t)·L_cons
```

推理时只用编码器和分类头，没有额外开销。重建的干净目标和心房区间掩码都由数据自动得到：噪声是人工注入的，心房区间按 R 峰前 50–370 ms 自动划定，所以不需要任何人工标注。

## 1. 环境

```bash
pip install -r requirements.txt     # torch, numpy, scipy, pandas, scikit-learn, wfdb, openpyxl
```

## 2. 数据（自行下载）

| 数据 | 需要的内容 | `--root` 指向 |
|---|---|---|
| PTB-XL 1.0.3 | `ptbxl_database.csv`、`records100/`（只需 100 Hz 版本） | 含 csv 的目录 |
| Chapman–Shaoxing（原始 10,646 条版本） | `Diagnostics.xlsx`、`ECGData/*.csv`（**原始**版本，不是 ECGDataDenoised） | 分别给出两个路径 |
| MIT-BIH NSTDB | `bw.*`、`ma.*`、`em.*` | 含这些文件的目录 |

```bash
python scripts/prepare_ptbxl.py   --root /path/ptb-xl/1.0.3 --out data/ptbxl.npz
python scripts/prepare_chapman.py --diagnostics /path/Diagnostics.xlsx --ecg_dir /path/ECGData --out data/chapman.npz
python scripts/prepare_nstdb.py   --root /path/nstdb/1.0.0 --out data/nstdb.npz
```

预处理会把每条记录取 II 导联，重采样到 100 Hz，截取或补零到 1000 点，做 0.5–40 Hz 带通，然后用简化的 Pan–Tompkins 检测 R 峰，生成心房区间掩码。

- **PTB-XL 标签**：`scp_codes` 含 `AFIB` 记为房颤。只有 `AFLT`（房扑）的记录默认剔除，加 `--aflt keep_nonaf` 可改为保留并算作非房颤。
- **PTB-XL 噪声标注**：`baseline_drift / static_noise / burst_noise / electrodes_problems` 中凡涉及 II 导联或全部导联的，记为 `noisy=1`。这些记录仍参与分类训练，但不作为重建和一致性的干净参照；测试折中的这部分记录单独构成"真实含噪子集"，用于评价。
- **Chapman 标签**：`Rhythm == AFIB` 记为房颤，`AF`（这个库里表示房扑）剔除，II 导联平直或含 NaN 的记录剔除。
- **划分**：PTB-XL 官方折 1–8 训练、9 验证（选模型和阈值）、10 内部测试；Chapman 全部记录作外部测试，只在方法冻结后评价一次。

## 3. 噪声注入协议（所有方法相同）

- NSTDB 重采样到 100 Hz，每个通道在时间上按 60% / 20% / 20% 连续切分为 train / val / test，测试时用到的噪声在训练中从未出现。
- **SNR 在 100 Hz 信号上定义**：P_signal 取整段干净记录的平均功率，P_noise 取注入段去均值后的平均功率。注入段两端各加 0.2 s 余弦渐变，避免出现阶跃。
- **先滤波后加噪**：带通只作用于干净信号，加噪之后不再滤波，因此基线漂移噪声会保留下来。
- **训练时**：以 0.8 的概率注入一段局部噪声，类型随机，时长 1–5 s，位置随机，SNR 取 −6 到 12 dB。
- **测试时**：
  - `local_<类型>_<SNR>`：固定在 3–6 s 注入 3 s 噪声，SNR 取 −6 / 0 / 6 / 12 dB；
  - `whole_<类型>_<SNR>`：整段污染，SNR 取 0 / 6 dB；
  - 每个条件做 3 次噪声实现。种子由条件名和实现序号决定，因此所有模型看到的含噪输入完全相同，可以做配对比较。
- **主指标**：`local_{bw,ma,em}_{0,6}` 共 6 个条件的平均房颤 F1，同时报告误报率（非房颤判为房颤的比例）和预测翻转率（与干净输入相比预测发生改变的比例）。

## 4. 方法与对比

| `--method` | 说明 | 对应文献 |
|---|---|---|
| `baseline` | CRNN + 局部加噪训练 | Venton 等 2021 |
| `denoiser` → `twostage` | 先训练 U-Net 去噪器，再在去噪后的信号上训练 CRNN | 两阶段方法（DAE、DeScoD 一类） |
| `mt_mse` | 加普通 MSE 重建辅助任务 | Wang 等 2026；DAE-ConvBiLSTM |
| `cons` | 只加干净教师–含噪学生一致性 | 噪声不变性约束 |
| `mt_af` | 心房区间加权重建 + f 波频带损失 | **本文**（第一部分） |
| `full` | `mt_af` + `cons` | **本文** |
| `full --w_atrial 0` / `full --w_fband 0` | 消融 | |

默认超参数为 40 个 epoch、batch 128、AdamW，学习率 1e-3，OneCycle 调度。其他默认值：`w_rec=1`、`w_atrial=4`、`w_fband=1`、`w_cons=1`（前 30% 训练步按 sigmoid 曲线 ramp-up）、EMA 衰减 0.995。所有参数都可以在命令行覆盖。选模型的规则是验证集上（干净 F1 + 含噪 F1）/2 取最大，相同时比较 AUPRC。阈值在验证集上选定，测试时固定使用。

## 5. 运行

一键运行（先在 `run_all.sh` 中填写三个数据路径）：

```bash
bash run_all.sh                         # 默认 5 个种子
SEEDS="0" EPOCHS=40 bash run_all.sh     # 只跑一个种子
```

单独运行：

```bash
python scripts/train.py --method full --ptbxl data/ptbxl.npz --nstdb data/nstdb.npz --out runs/full_s0 --seed 0
python scripts/evaluate.py --ckpt runs/full_s0/best.pt --data data/ptbxl.npz --fold 10 --nstdb data/nstdb.npz --out runs/full_s0/eval_ptbxl
python scripts/evaluate.py --ckpt runs/full_s0/best.pt --data data/chapman.npz --nstdb data/nstdb.npz --out runs/full_s0/eval_chapman
python scripts/compare.py --a runs/full_s0/eval_ptbxl/preds.npz --b runs/baseline_s0/eval_ptbxl/preds.npz
python scripts/summarize.py --runs runs --out runs/summary.md
```

## 6. 输出

- `runs/<方法>_s<种子>/best.pt`：模型、验证阈值、训练参数。`train_log.json` 记录每个 epoch 的各项损失和验证指标。
- `eval_*/metrics.json`：每个条件的 F1、Se、Sp、FPR、PPV、AUROC、AUPRC、翻转率。有重建头的模型还会给出污染区及其心房区间内的重建 MSE，以及 4–9 Hz 频带的相对误差，可用来直接检验是否保留了心房证据。PTB-XL 另有 `clean[real_noisy]` 和 `clean[annot_clean]` 两个子集的结果。
- `eval_*/preds.npz`：逐条记录的预测概率，供 `compare.py` 使用。
- `runs/compare/*.json`：配对 bootstrap 的结果，包括 ΔF1 和 ΔFPR 的 95% 置信区间与 p 值。
- `runs/summary.md`：各方法在多个种子上的均值 ± 标准差。

## 7. 冒烟测试（不需要真实数据）

```bash
python scripts/make_synthetic.py --out /tmp/afnr_synth   # 按真实文件格式生成小规模合成数据
# 然后把 run_all.sh 中的路径指向 /tmp/afnr_synth/{ptbxl,chapman,nstdb}，并设 EPOCHS=3
```

合成数据上的结果没有意义，只用来确认代码能够跑通。

## 8. 使用前需要确认的地方

1. **R 峰检测**：这里用的是简化 Pan–Tompkins，只用来生成心房区间掩码。如果你的研究内容一已有 Hamilton 检测结果，可以替换 `afnr/preprocess.py` 中的 `detect_rpeaks`，保持三项研究一致。
2. **PTB-XL 噪声列**：噪声列的字符串格式不统一，`involves_lead2` 无法解析的字符串一律按"含噪"处理，这是保守做法。建议抽查几条，确认判断符合预期。
3. **Chapman 版本**：如果你下载的是 PhysioNet 上 WFDB 格式的扩展版（约 4.5 万条），需要改写 `prepare_chapman.py`。
4. **计算时间**：在 CPU 上，PTB-XL 每个 epoch 约 1–2 分钟（4 核估算），一次训练约 1 小时；在 2080 Ti 上会快很多。数据增广在 DataLoader 中完成，可以调大 `--workers`。
