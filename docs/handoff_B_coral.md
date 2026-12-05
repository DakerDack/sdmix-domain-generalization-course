# 阶段 B 增量交接：source-only CORAL

状态：CORAL 实现、真实源预实验及 CPU 增量回归已完成，可提交负责人增量审核；新增 CORAL 和九方法配置尚未正式批准，阶段 C 正式评测保持待启动。执行者仍为阶段 B 负责人及 Codex，接收者仍为成员 B。原八方法 `ae752e0136aff536765c419e9fcc30f612ed8999` 的技术审核和独立接收保留，不自动覆盖此次增量。

依据：[负责人追加决定](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7435733074)、[完整任务书](../tasks/stage_B_coral_codex_prompt.md)。开发前已将现有 `codex/stage-b-method` 快进同步至 `a430a540794c3b17a373a0cca93bf195c18c42cd`，未重置、覆盖他人文件或修改主分支。交付仍在 [PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)。

## 实现与预算

新增 [coral.py](../src/algorithms/coral.py) 通过共同 [run.py](../src/training/run.py) 注册第九方法 `coral`；原 [sdmix.py](../src/algorithms/sdmix.py) 八方法计算及 [CNN](../src/models/cnn.py) 保持原样。仅在源训练锚点的 64 维瓶颈特征上按 G1 训练用户/域 ID 分组，以无偏协方差 C_g=(Z_g−mean(Z_g))ᵀ(Z_g−mean(Z_g))/(n_g−1) 计算每对有效域的 ||C_g−C_h||_F²/(4d²)，对有效域对等权取均值。总损失为分类交叉熵加 **1.0×对齐惩罚**，公式及来源见 [method_spec.md](method_spec.md)。权重在任何 CORAL 运行前预声明，没有做候选搜索或源验证权重选择。

少于两个样本的域不估计协方差；少于两个有效域时返回可反传的零正则，分类仍使用全部训练锚点。空分组、域 ID 错位和非有限输入有显式测试；奇异协方差无需求逆。源验证只参与 epoch 后评分/checkpoint 选择，绝不参与协方差、BN 更新或反向传播。每个 epoch 记录实际对齐项、分类项、有效域对和优化步数，不能把始终为零的正则当作有效实现。

沿用 CNN 的 26118 参数、Adam、lr=0.001、weight_decay=0.0005、batch=128、训练集统计标准化、源验证 Macro-F1 选 checkpoint（并列最早 epoch）。正式预算不变：20 epoch、种子 7/17/27；CORAL 不增加模型参数或额外正式训练轮次。单独 1 epoch smoke 仅验证流水线，5 epoch、种子 7 的九方法源预实验用于有界证据，同一方向九方法在同一 job 内完成，不能当作三种子目标结果。

## 配置、兼容性与旧成果保护

| 文件 | 状态 / SHA256 |
|---|---|
| [stage_b_final.v1.json](../configs/experiments/stage_b_final.v1.json) | 原八方法原字节；`c1edfc43a053a53f30e4ac590dc7e056e9f97e0d749998265fb18cb08a1aa1dc` |
| [stage_b_final.v2.json](../configs/experiments/stage_b_final.v2.json) | 九方法冻结候选；`966e3ece9a8968d72390136fe21f810ff551b1a606aaa01aa0dcf188e8463af2` |
| [stage_b_coral_pilot.v1.json](../configs/experiments/stage_b_coral_pilot.v1.json) | 九方法 5 epoch 预声明；`48a8ab55d6f5ce52a57db45f021e279467f866ceebbe834595c1aa67ea782bb7` |
| [stage_b_coral_smoke.v1.json](../configs/experiments/stage_b_coral_smoke.v1.json) | CORAL 1 epoch smoke；`a326f83f9c85c0e8a3b3833289e7b31b2e845d161924f6889de7be30fbbf0756` |

v2 只增加 `coral`、预声明权重、版本/增量审核元数据及必要代码绑定，保留 v1 的三种子、20 epoch、数据/标签指纹、旧方法顺序、扩展选择、统计、指标、资源与目标输入契约。v1 继续绑定原接收检出点的代码；由于共同训练入口增加分支，**复刻 v1 用原 `ae752e0` checkout，新增运行用 v2**，不得原地修改 v1 哈希或覆盖其结果。v2 的 11 个实现 SHA256 逐一校验；模型结构、预测接口和 G1 仍未改动。

两版 `gate` 均为 `G2_REVIEW_PENDING`。原预测器仍先检查 `status=FROZEN` 且 `gate=G2_APPROVED`，在 checkpoint/真实目标 NPZ I/O 前拒绝 pending；无绕过开关。测试中的获批对象只是内存合成 fixture，不是项目批准。

保护范围：`src/data/`、`src/baselines/`、`configs/data/`、`tests/data/`、`configs/protocol.v1.json`、G1 数据/基线证据、`src/models/`、`src/algorithms/sdmix.py`、`src/training/predict.py`、v1 正式/预实验配置、`artifacts/pilot/stage_b_v1/`、`artifacts/pilot/g2_review_fix/`。保护内容逐文件与原接收提交比对；G1 部分另与 `g1-data-v1` 比对，不修改旧证据清单。原 UCI-HAR 扩展选择 A+B、PAMAP2 扩展选择 A 保持不变，不因此次 CORAL 或同机重跑重新选择。

## 最小接收命令

参考环境仍为 Ubuntu 24.04 / Python 3.13.7 / torch 2.8.0+cpu 及固定科学依赖；CPU 使用 2 线程。获取/审计/训练均按方向只读自己的源库。本机 PyTorch wheel 安装先前超时，未把本机科学环境声称为已验证；本轮本地只运行现有 G0/G1 环境检查，算法和真实训练使用干净云端 CPU runner。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install --index-url https://pypi.org/simple -r configs/models/requirements-b.txt
python -m pip check
python -m unittest discover -s tests/algorithms -p 'test_*.py' -v
python -m unittest discover -s tests/data -p 'test_*.py' -v
python scripts/validate_scaffold.py
```

管理员只准备 UCI-HAR 源库时的真实最小路径：

```bash
python -c "from pathlib import Path; from src.data import acquire; acquire.OUTPUT=Path('artifacts/pilot/runs/coral_acquisition'); acquire.acquire('uci_har')"
python -m src.training.run uci_har_to_pamap2 --method coral --config configs/experiments/stage_b_coral_smoke.v1.json --output artifacts/pilot/runs/coral_acceptance_smoke
```

完整同机源预实验：

```bash
python -m src.training.run uci_har_to_pamap2 --config configs/experiments/stage_b_coral_pilot.v1.json --output artifacts/pilot/runs/coral_acceptance_pilot
```

反向在隔离环境只准备 PAMAP2，将 `acquire('uci_har')` 改为 `acquire('pamap2')`，direction 改为 `pamap2_to_uci_har`。重复运行须换新输出目录，不覆盖已有结果。上述命令仅把新获取清单定向到忽略的运行目录；新 CI 同样使用 `.tools/coral-ci/acquisition`，不修改 G1 获取代码或覆盖旧清单。实际下载包仍保存在 G1 定义的默认路径，训练入口重算 ZIP SHA256 并比对原冻结清单。

正式 20 epoch×三种子源训练接口使用 `--config configs/experiments/stage_b_final.v2.json`；本轮没有运行该正式矩阵或真实目标预测。阶段 C 的目标导出、全量用户/窗口/NPZ 指纹核验以及三种子评测仍由成员 B 在新版本增量接收和负责人批准后执行。

## 真实源域结果（同一方向同机比较）

[增量 run 47513251509](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47513251509) 两个独立源 job 全部 success，代码头 `1371e6821206f54a4a916e1203e1f27a7bedc580`。每个方向在自己的同一 runner 中依次运行九方法，种子 7、5 epoch、batch=128，按本方向源验证选 checkpoint。每组只获取对应源包，所有训练记录 `target_accessed=false`、`working_tree_dirty=false`。下表仅来源于本次同一源 job，不与历史 runner 分数拼接。

| 方法 | UCI-HAR 源验证 Macro-F1 | PAMAP2 源验证 Macro-F1 |
|---|---:|---:|
| ERM | 89.8671% | 74.6403% |
| Mixup | 91.3766% | 75.1321% |
| semantic_mixup | 89.8787% | 73.9620% |
| margin_mixup | 89.1360% | 77.1556% |
| SDMix | 88.0986% | 76.1383% |
| SDMix-A | 89.2368% | 72.7801% |
| SDMix-B | 88.9963% | 76.9556% |
| SDMix-A+B | 89.8545% | 75.0683% |
| **source-only CORAL** | **90.7768%** | **72.8954%** |

| CORAL 源域 | 最佳 epoch | Balanced Accuracy | Accuracy | 5 epoch 训练/验证耗时 | 1 epoch smoke Macro-F1 |
|---|---:|---:|---:|---:|---:|
| UCI-HAR | 5 | 90.8591% | 90.7703% | 3.719 s | 88.1113% |
| PAMAP2 | 4 | 72.3913% | 71.1264% | 0.782 s | 63.6531% |

UCI-HAR 的 CORAL 高于本次 ERM/SDMix、低于普通 Mixup；PAMAP2 的 CORAL 低于 ERM/SDMix，负结果照实保留。以上单种子短源验证不证明目标泛化增益，也不代表三种子均值/显著性。原团队扩展选择仍为 UCI-HAR A+B、PAMAP2 A，不依据本轮新分数重选。

参考环境：Ubuntu 24.04、Python 3.13.7、torch 2.8.0+cpu、NumPy 2.3.4、SciPy 1.16.3、Pandas 2.3.3、scikit-learn 1.7.2；模型使用 CPU 2 线程，runner 可见 4 逻辑核。UCI-HAR runner 为 Intel Xeon 6975P-C，PAMAP2 runner 为 AMD EPYC 9V45；每个方向内部九方法同机，不能直接把两个方向的耗时相除作算法效率结论。CPU 记录、后端配置、完整依赖、源/配置/代码指纹、每轮 CE/对齐项、最佳源验证、混淆矩阵及权重 SHA 均已归档，权重和原始数据未公开上传。

源数据指纹与 G1 一致：UCI-HAR ZIP `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`，PAMAP2 ZIP `76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352`。源训练/验证窗分别为 UCI-HAR 7352/2947、PAMAP2 5450/1749。CORAL 每轮优化步数分别为 58/43，与共同窗口遍历预算一致；首轮平均对齐项分别约 0.060475/0.027330，确实参与计算。

证据：[summary.json](../artifacts/pilot/coral_v1/run_47513251509/summary.json) 与 [逐文件校验清单](../artifacts/pilot/coral_v1/evidence.sha256)。两个源目录各保留 `results/pilot_<method>.json`、`results/smoke_coral.json`、`pilot.txt`、`smoke.txt`、`cpu.txt`、`torch-backend.txt` 和完整测试/环境/数据获取日志。独立重算九方法源混淆矩阵的 Macro-F1、最佳 epoch、配置、归档/代码/数据指纹并验证对齐项有效；没有修改旧证据。

## 验证与失败记录

- 本地 G0 scaffold、4 组 G0 单测、G1 20 项数据单测已通过。
- 先提交 CORAL 测试 `2c0aa30`；[run 47512688973](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47512688973) 因 `src.algorithms.coral` 尚不存在而按预期失败，未执行真实训练。
- 首次实现 [run 47513036350](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47513036350) 暴露测试对 shuffled float32 窗口求和的约 3.05e−5 累加误差；公式、梯度和旧门禁测试通过。用逐窗 SHA256 multiset 的精确检查替代有顺序依赖的求和，没有放宽容差、改算法或配置。失败日志保留。
- 修正后增量 run 两个 job 的全部 29 项 G2 数学/训练/门禁/CORAL 测试为 **28 PASS、1 CUDA SKIP**，其中 10 项 CORAL 测试、7 项既有批准门禁测试通过；总覆盖率 **86%**（359 行中 309 行覆盖），新增 `coral.py` 26 行全部覆盖。G1 20 项及 G0 四组单测、scaffold 均通过。
- PAMAP2 获取首个尝试在 900 秒、305990481 字节处超时（curl 28），G1 下载器自动重试后成功，最终 CRC 和 SHA256 与冻结包一致，原始失败行保留在本次 `pamap2_to_uci_har/acquire.txt`，不删改成“首次成功”。
- `failures/47512688973/` 保留缺模块红测试，`failures/47513036350/` 保留精确隔离断言修复前的 float32 累加误差；各下载包原始 SHA256 和头提交分别保留。此前其他阶段/实验全部失败证据继续原样保留。
- 归档后复核发现 Windows 本地四个文本日志的 CRLF 在 Git 中变为 LF，已按实际入库 LF 字节更正本轮证据清单；实验文本内容不变。冻结/版本保护测试同时逐文件校验新清单，以干净 CI checkout 的字节验证，避免只核对工作区通过。

## 增量 G2 核查

| G2 项目 | 核查结论 |
|---|---|
| DSADS 作者复现记录 | 原有有界训练/阻塞证据保留；本次没有宣称完整论文准确率复现 |
| 统一算法接口 | 新 `coral` 与原八方法共用训练/源验证/输出契约，旧模型与 SDMix 实现原样保留 |
| 数值、梯度、消融及隔离测试 | 29 项中 28 PASS、1 CUDA SKIP，含 CORAL 手算、边界、梯度、零权重 ERM、精确源窗哈希和 v2 门禁 |
| 实质扩展和源域证据 | 原 A/B/AB、选择及负结果不变；本次 CORAL 是追加独立基线，不冒充新扩展 |
| 协议与配置冻结 | v1 原件不变；v2 恰为原八方法加 CORAL，原三种子/20 epoch/统计/指标/资源保留，λ=1 固定且无搜索 |
| 目标域隔离 | 两个 job 只读自己的源库，pending 在预测 I/O 前拒绝，真实目标评测为零 |
| 版本/命令/失败/交接 | 本增量文档、真实数据、测试与逐文件摘要齐全；负责人增量批准和成员 B 新签收均 PENDING |

## 限制与增量接收边界

历史早期 UCI-HAR 最大 1.71 pp、成员 B 独立接收时 UCI-HAR 1.95 pp / PAMAP2 3.44 pp 的跨 runner 变化均保留，根因仍 UNKNOWN。本轮旧方法与首轮描述性复测对比出现 PAMAP2 SDMix-A −4.1945 pp，已在 summary 中逐方法保留，说明 3.44 pp 不是波动上界；不据此修改既定创新方法选择。不得拼接不同 runner 的绝对指标作正式方法比较，本轮同一方向九方法在同一参考环境内运行；未来正式比较应在同一方向同机完成全部九方法×三种子并记录设备、依赖和后端。新源域分数不是目标泛化证据，不保证 CORAL 或扩展提高成绩。

GPU 一致性仍 SKIP；DSADS 完整论文准确率、三种子正式矩阵、真实目标数据导出/预测均 NOT RUN。CORAL 是源训练域之间的 DG 对照，不能写成使用目标无标签数据的原始 DA 复现。DANN 未新增。

增量 G2 的终点是：可复现 CORAL、真实两方向源预实验、测试/代码/数据/配置证据齐全，提交负责人审核。**不合并、不打标签、不发布 G2_APPROVED，不启动阶段 C。** 成员 B 必须在新的独立工作树核对 v2 的九方法与全部 11 个代码哈希，运行新增 CORAL 最小路径，确认源域隔离和记录，补签增量接收意见；原八方法签收不代替这一步。
