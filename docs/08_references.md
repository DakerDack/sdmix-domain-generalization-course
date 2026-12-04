# 官方资源与来源（入口列表，不能代替下载验证）

- 论文：Lu et al., *Semantic-Discriminative Mixup for Generalizable Sensor-based Cross-domain Activity Recognition*, ACM IMWUT 2022 — <https://arxiv.org/abs/2206.06629>
- 微软公开算法实现：<https://github.com/microsoft/robustlearn/tree/main/sdmix>
- DSADS（Daily and Sports Activities）：<https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities>
- UCI-HAR：<https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>
- PAMAP2：<https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring>
- Deep CORAL：Sun & Saenko, ECCV Workshops 2016 — <https://arxiv.org/abs/1607.01719>
- DANN：Ganin et al., JMLR 2016 — <https://jmlr.org/papers/v17/15-239.html>

仓库不得把第三方源码、教师 PDF、数据文件直接复制进公共仓库，除非取得并核对相应许可证授权。复现中使用第三方算法/脚本应记录来源与 commit。

## 已知公开实现限制（2026-12-04 静态检查）

- `sdmix/utils/util.py` 的配置仅有 `dsads`，`task` 仅支持 `cross_people`。
- `sdmix/network/act_network.py` 为 DSADS 固定输入，默认 45 通道、125 时间步。
- `sdmix/alg/algs/` 仅有 SDMix 与基础算法类；完整对照需另外开发。
- `sdmix/datautil/util.py` 随机划分样本，不能直接满足老师的用户级防泄漏评测。
- 源码存在多处 `.cuda()`；需修复设备管理并保留原版本。
- 官方公开 DSADS NPY 下载链接能否成功下载，尚未在本项目中实际验证。

上述限制是阅读源码所得，不等同于实际跑通/失败的结论。每个核验项由阶段执行者补充实验日志和解决方案。
