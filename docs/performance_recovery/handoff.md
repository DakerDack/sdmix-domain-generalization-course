# Issue #7 技术交接（待负责人审核，不是G4）

**327次完整训练和14次smoke已完成；跨设备可靠性能突破未达成，USC-HAD继续封存。** 本交接不申请合并，不批准G4，也不替代原G3跨库负结果。

## 入口与结论

- [预注册主合同](preregistered_plan.md)、[数据与协议诊断](diagnosis.md)。
- [S1作者及两库六类组外结果](results_S1.md)：DSADS完整重建基准SDMix85.38% Accuracy，相对ERM+2.259pp；UCI/PAM六类组外SDMix87.17/63.07%受试者等权F1，低于ERM91.24/64.10%。全部比较/每类/每人数据保留。
- [S2位置预注册](preregistered_positions.md)、[结果与失败门禁](results_S2.md)：144项完整矩阵，最差源位置选择对SDMix+1.341pp但不足2pp，类别召回失败，无合格候选。
- [全部公开证据SHA清单](../../artifacts/performance_recovery/evidence.sha256)。每个JSON含配置/代码/数据/模型指纹及真实结果；模型文件和信号不入Git，原实验权重保存在本机.tools/recovery/B_formal_v1、S2_formal_v1及下载作者artifact目录。

## 干净检出与环境

初次克隆使用`git -c core.autocrlf=false clone https://github.com/DakerDack/sdmix-domain-generalization-course.git`，避免冻结JSON换行改变原始SHA。进入仓库，显式选择所需科学提交；A/B为`3c0e48e6ba53de2b4b314a27a60d14e31eef746c`，S2为`151fbee583d2b03204c910779ffcaf4238032797`。最终交接提交只新增证据/分析/复现入口，不用其SHA冒充原运行版本。

```text
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r configs/models/requirements-b.txt
python -m unittest discover -s tests/performance_recovery -v
python scripts/validate_scaffold.py
```

本机科学环境Python3.13.3/CPU2线程；作者手动环境Ubuntu24.04/Python3.13.7/torch2.8.0+cpu，固定依赖来自工作流与requirements。原作者Python3.8.5/torch1.10.1CUDA环境未复验。依赖锁及执行元数据在公开证据中；Windows原生源SHA和Git规范LF文本已核对，公开证据统一LF，不能混淆原始/公开字节指纹。

## 获取源数据（仅新机器需要）

最终交接提供下列入口，把下载验收元数据写入新忽略目录，保留冻结G1 manifest不变。若先检出早期科学版本，可先在最终提交获取数据/生成cache后再检出科学提交；data与.tools均忽略，验收前确认工作树干净。已有本机源数据无需重下。

```text
python -u -m src.performance_recovery.acquire_sources uci_har
python -u -m src.performance_recovery.acquire_sources pamap2
python -u -m src.performance_recovery.data
python -u -m src.performance_recovery.author_data
```

作者数据下载固定官方UCI ZIP SHA `f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e`，CRC与全部9120段形状核验。原作者NPY均409，禁止绕过访问控制；重建与原NPY预处理一致性UNKNOWN。若本机传输不稳定，可按已执行的手动工作流在受控runner使用相同URL与SHA。普通PR不运行真实训练。

## 完整固定矩阵复现

以下占位符只表示遍历预注册集合，不是任意参数搜索；所有输出使用全新目录，程序拒绝覆盖。单个任务实际CLI如下：

```text
python -u -m src.performance_recovery.author 0 sdmix 7 --output .tools/replay/A/0/sdmix/7
python -u -m src.performance_recovery.grouped uci_har 0 erm 7 --output .tools/replay/B/uci_har/0/erm/7
python -u -m src.performance_recovery.positions chest 0 sdmix 7 --output .tools/replay/S2/chest/0/sdmix/7
```

- A：env0/1/2/3 × erm/mixup/sdmix × seed7/17/27，共36次；150轮、8551更新、batch32每源域，官方四组参数不变，源验证Accuracy最早最优选checkpoint。`--smoke`仅允许env0、seed7，三更新；每方法一个。受控手动工作流performance-recovery.yml输入DSADS_RESEARCH，实际完整运行48026207971。A的ERM/Mixup是官方同网络/同源批次控制，只有SDMix由该子项目原生提供；ERM合并域批次、Mixup逐域对混合，BN统计路径相应不同，不能把全部作用归为单个loss。
- B：uci_har三fold0..2、pamap2四fold0..3 × erm/mixup/semantic_mixup/margin_mixup/sdmix/sdmix_ab/coral × 三种子，共147次20轮。`--smoke`仅PAMfold0、seed7，7方法各一轮；不选型。
- S2：wrist/chest/ankle × fold0..3 × erm/sdmix/balanced_erm/balanced_sdmix × 三种子，共144次20虚拟轮。`--smoke`仅chest、fold0、seed7，4方法各一轮；两套checkpoint规则共用每条训练轨迹。

```text
python -m src.performance_recovery.summarize --track A --root .tools/replay/A --output .tools/replay/A-summary.json
python -m src.performance_recovery.summarize --track B --root .tools/replay/B --output .tools/replay/B-summary.json
python -m src.performance_recovery.summarize_positions --root .tools/replay/S2 --output .tools/replay/S2-summary.json
```

主估计量和门禁以配置为准，汇总拒绝缺项/重复/混合版本/smoke。三位置同人不能当24独立人；CI是固定模型/种子的描述性受试者重采样，不含新种子/折训练依赖，未校正多重比较。复现实验需单独存档，不能覆盖或混入首轮。

## 验收边界

协议先于训练、真实运行、分组隔离、全部失败与指纹归档已完成工程核查；下一接收人仍须独立复核最小路径并出具审核意见，不能由执行者自批。源开发门禁失败，不能创建批准标签/合并或调用USC。原作者预处理可比性、跨位置姿态/标签实施差异与类别塌缩仍需新协议研究；不通过追加种子、延长训练或USC试分追成绩。

原G1/G2/G3/V2/V3文件与历史成果保留；GPU一致性、Windows作者完整矩阵、独立USC评测、个人报告/PPT均NOT RUN。
