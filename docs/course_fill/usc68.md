# USC-HAD 论文复现实验补充协议

2026-12-24，项目负责人明确批准取消 USC-HAD 独立盲测预留，仅用于论文复现。未做解封前的盲测，不再将该库称为未见的独立验证。此前各版本的 HOLD 是当时的真实决定，仍然有效地描述那些版本。[原审计](audit.md) 的 204 条 HOLD 在本队列中一一映射，旧清单不回写。训练结果尚需回传验收。G3、V1–V7 和 DSADS 云端分区均不变。

## 范围和协议

依据 [SDMix](https://arxiv.org/pdf/2206.06629) 第 10–14 页，表 4 的 4 个 USC 方向各九法，表 5 的四个整库留一方向各八法。三个种子 7、17、27。仅覆盖上述 68 个单元。作者 NPY、完整分组、每方向调参结果和预处理脚本均无法确证，统一标为近似复现。此处不增开搜索、其他消融或测试反馈。表 4、5 分属独立任务，不共享模型。

- [USC-HAD](https://sipi.usc.edu/had/)，Mi Zhang 与 Alexander Sawchuk。官方 USC-HAD.zip 44,583,390 字节，840 条 MAT。六通道原序，跨人保留 g、度/秒。100 Hz 每次试验独立切 200 点，步长 100。共 27,205 窗，乘窗长后恰为表 2 的 5,441,000。穷举人员子集，四组计数同时精确吻合有三解，[清单](../../artifacts/usc68/plan.json) 保留三解，固定字典序第一解。每组 trial 1–4 训练、5 验证，人员在源训练和验证间可重复，试验互斥。目标组人员和源人员互斥，评分合并其所有试验。
- 表 5 固定六类顺序为走、上楼、下楼、坐、站、躺，详见[映射](../../configs/usc68.json)。加速度按 g、角速度按 rad/s 统一，保留重力。每库独立按固定用户留出约两成做源验证，目标库所有人仅用于该方向的最终评分。源训练统计逐通道标准化。重采样用 scipy.signal.resample_poly。六轴、25 Hz、50 点。
- [DSADS](https://doi.org/10.24432/C5C59F) 躯干前六轴，按 m/s² 和 rad/s 解释，A3/A4 合并、步行取 A9。5 秒记录内步长 25。13,440 窗。USC 右髋只取前行，Sleeping 作为躺卧代理，按试验降采样。16,211 窗。表 2 对应 810,550 点，图 5(b) 图注列出的躺卧数 3,608 与重建 3,680 差 72，其余五类匹配，不裁掉记录迎合图注。
- [UCI-HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 合并公开 train/test 后按用户重划。腰部 total_acc 和 body_gyro，每个已有 128 点窗口居中取 100 点降至 50，保留原始步长，无法确认原文裁剪法。10,299 窗。[PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) Protocol 胸部 ±16g 和陀螺，标签变化、时间倒退或间隔超过 15 ms 断开。连续段内降采样后丢弃含非有限值窗口 1,214 个，保留 8,976 窗，共 448,800 点，比表 2 的 470,850 少 441 窗。不同身体位置和单位解释有不确定性。
- 表 3 两层卷积核宽度均改为 6。沿用 paper_v1 的八法实现、CPU 兼容的微软 MIT 模块、首 64 例语义半径上限、max-L2、α=0.2、top=1、γ=10000、Adam 0.01 与衰减 0.0005。完整 150 轮采用此前最小源样本数乘 150 除以 32 取整加一，每域每步抽 32 个，每 100 步和末步验证。192 次共 5,241,456 步。GILE 另按[前案](gile.md)适配 CPU，12 次各 100 轮，共 302,400 批，每批两次 Adam。按源验证各域 Accuracy 等权均值第一次最高点选模。保留 GILE 原损失的局限。全部训练结束后先核对锁定，再一次性按方向计分。
- 仅个人课程工作区可用。不得公开分发数据、GILE 源码、运行时或权重。UCI 数据遵循 CC BY 4.0。微软实现保留 MIT 文本。USC 和 GILE 未确认再分发授权。原始 MAT、个人属性、Git 凭证、G3 结果和旧模型不打包。

## 操作

本机从项目根目录执行 `python -B scripts/prepare_usc68.py` 复核输入，使用已有本地原始缓存。合成预算的短程检查 `python -B scripts/test_usc68.py` 只读取每个方向的源数据子样本，不能计为正式训练。私有运行包构建入口为 `python -B scripts/pack_usc68.py`。云端只需 Ubuntu x86_64，在 /workspace 上传 SDMix_USC68.zip 后执行

```bash
cd /workspace
test -d SDMixUSC68 || python3 -m zipfile -e SDMix_USC68.zip .
cd SDMixUSC68
bash run.sh check && bash run.sh train
```

与同一工作区的 IID、scan、position 共享排他锁，先完成上一批。只运行一份。可用资源充足时初始 12 个双线程 GILE 和 38 个单线程 CNN，最多使用 62 核。任务耗时不等，最后只剩 GILE 时使用率会下降。脚本不管理机时，须自行监控剩余额度。暂停请在另一终端运行 `cd /workspace/SDMixUSC68 && bash run.sh stop`，等原终端输出 Verified 和 ZIP 后手动关闭实例。保留整个工作区，恢复用 `bash run.sh resume`。正常停止在 GILE 批次或 CNN 验证点保存，意外退出可回到上个周期存档。部分返回包不包含续跑状态。不要重复解压或更换 CPU 类型。完整回传 return_usc68_204_*.zip 和 usc68.log，核对终端 SHA256。
