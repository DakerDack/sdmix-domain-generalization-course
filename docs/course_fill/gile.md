# P1 · GILE 的可执行边界与事前方案

本地 [SDMix 原文](https://arxiv.org/pdf/2206.06629) 页 11–12 单列 GILE，页 14 注 4 指出其按目标选点。采用[公开实现](https://github.com/Hangwei12358/cross-person-HAR) main_shar.py 默认 100 个**完整 epoch**，批 64，分域逆频有放回抽样，舍末批。该 VAE 有独立的优化器和预算，不能与主表九法的 150 轮路线直接解释为算法净效应。用源验证每域准确率等权第一次最高点替代目标选点。三库按 [相同输入清单和源划分](audit.md)，种子 7、17、27。目标仅在整库冻结后一次评分，不比较官方的目标选点结果。

本地只读 .tools/final9/gile2.zip 指纹见 [配置](../../configs/course_gile.json)，只加载哈希相符的 model_GILE_shar.py，源码与本次[公开核查](../../artifacts/course_fill/public_checks.json)一致，不打包第三方代码。入口 python -m src.course_gile 合成检查，python scripts/run_course_gile.py shar person pam 正式训练。依赖本地 .tools/replay_cuda，torch 2.8.0+cu128。各通道按源训练统计标准化。保持原模型 view 的物理通道次序。原项目未提供 DSADS/PAMAP2 训练入口，按表 3 适配输入及类别，以 ceil((T−3)/16) 改瓶颈宽度和反池化末层长度。非重叠池化索引唯一，用 scatter 完成确定性反池化。保留六维域输出，使用四个域号，构造函数未用的目标字符串仅作兼容。

train.py 的 train_auxi 先计算两个损失，再以 Adam 1e−4 和 1e−3 依次更新。classifier 在 no_grad 下返回硬标签，false 损失成为独立叶张量，其反传保留第一步的梯度。合成测试逐参数断言了这一事实。按发布实现保留该局限，不把训练解释为有效的独立对抗梯度。公开评估函数分母按整批，改用混淆矩阵实际总数。全为近似复现。

初次启动 CUDA 包目录无权读取，批准后发现缺少构造参数 target_domain，已修正。三种形状各重复两次同种子六批，首末损失相同，峰值约 1.18 GB 显存。单批约 81、62、89 ms，三种子四折分别 12,600、100,800、127,800 批，每批两次 Adam。纯训练估计合计 5.2 GPU 小时，验证另计，低于预估上限 12 小时。在 P0 已优先启动后可用独立 GPU，不抢占 CPU 并行槽。无扩参、无重选，遇非有限或确定性失败留痕。
