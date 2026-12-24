# USC68 · 云端训练前验收

- 基准 8e4af218255f43f91152b7d67833934eec6e4c54。新版本 course-usc68-v1，不覆盖 G3、V1–V7 或旧 HOLD。正式训练和最终评分均为 NOT RUN。只在 Cloud Studio 执行此队列。任务不与本机 position、云端 position、scan 和 iid 共用 ID 或实验方向。
- 本地 Python 3.13.3，PyTorch 2.8.0+cpu，NumPy 2.3.4，SciPy 1.16.3。按顺序运行 `python -B scripts/prepare_usc68.py`、`python -B scripts/test_usc68.py`、`python -B scripts/pack_usc68.py`。原始缓存与哈希见 plan.json。旧表 204 条 HOLD 一一映射。17 组小样本按方法和任务类型实跑，见 smoke.txt。仅测试方向 0 的源子集，非正式预算。GILE、DANN、GroupDRO、SDMix 模拟暂停后验证轨迹和最优权重 SHA256 与连续运行一致。错域拒绝。
- 早期测试故障保存在本机 .tools/usc68/test1.txt 和 test3.txt。系统临时目录创建子目录失败后改项目内独立测试目录。增加 GILE 批次断点测试时，连续运行遗留的 epoch 快照导致测试错误跳过中断点，现使用独立目录，test4.txt 通过。仓库根目录直接启动云端脚本因缺包内 SHA256SUMS 被拒，解压目录校验通过。Git Bash 沙箱无法创建信号管道，授权后仅进行 bash -n 语法检查通过。
- 私有 SDMix_USC68.zip 共 357833295 字节、46 项，SHA256 `86a3ec474acf91e77a6bda4fabb651f04007201cd16d92171d7b0243470b3858`。实际解压、全包 CRC、45 项 SHA、解压后 Windows 同版本 Python 的 check 和空回传 export 通过。包内 SHA256SUMS 的 SHA256 为 `c96d93dbce1ba241e7e1494ef179827e9a6ab27461cdaa2953130e9071d961cb`。脚本需 Linux 资源接口，Windows 识别 0 个云工作槽符合预期。模拟 64 核、127155 MiB，遍历剩余数量的 2509 种组合未超出 CPU 或内存估算上限。Linux 真实吞吐和峰值待测。
- 本地 `python -B scripts/score_usc68.py <完整回传包路径>` 需要先验收终端 SHA 与本机一致。空归档在写锁和评分前被拒。零输入和源侧分组元数据测试覆盖表 4 GILE、SDMix 和表 5 DANN，逐人混淆矩阵之和等于总体矩阵。全量训练日志、权重、耗时和最终混淆矩阵必须在真实回传后验收。不得将预检结果作为性能。
