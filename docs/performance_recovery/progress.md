# Performance Recovery 当前状态

G4暂停，USC-HAD **HOLDOUT_NOT_OPENED**。Issue #7为本线任务，PR #8是独立草稿；不合并旧PR或修改冻结成果。

- P0合同提交24e82817d2f3039da0dcd36c8d1479fdb995d235，配置SHA256 `36ecf2203f0dd4c5f60cf5acb314ada38acc829588b47e4eb552ff230b4bc27c`。
- 初版科学实现0156879916b537b5c9c70cdf3a94d7985601e311；4项合成测试、G0和push CI48023702403通过。
- [S0源数据三步数值重放](../../artifacts/performance_recovery/numeric_replay.json)：原始数组布局导致R2表示首处分叉（6.67572e-6），标准化后3.99351e-6，第一步梯度9.68575e-8。新C连续路径与V3路径逐值一致，新路径自身重放的3步状态/梯度哈希逐位相同。只定位早期路径，未证明全部20轮分数漂移由此导致。
- 本机UCI DSADS curl传输900秒超时、另一路urllib分块传输IncompleteRead，均未得到合法完整原包，失败元数据保留。换受控GitHub Actions环境，以同一官方URL和固定源ZIP SHA核验。
- 作者4任务手动运行[48024339422](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/48024339422)执行中，尚无完整作者成绩，不可称复现成功。
- 两库分组真实smoke/147次完整训练下一步执行，尚未完成。位置域专项须在P1后另行固定方案。

所有结论将由真实结果更新；不生成个人报告/PPT。

## 已核实工程修复

首次手动作者运行48024339422在训练前失败：新下载目录未建立，流水线未设pipefail，使下载错误一度被tee隐藏；完整错误/失败日志已归档。新增重现测试先失败，再创建父目录并强制pipefail；实验参数与预算不变，尚未产生完整作者模型。

B线路七方法单轮真实smoke全部成功，结果逐项保留；smoke不参与选型。完整147运行尚未开始。

## S1已完成并复核

A36/36完整训练和3smoke、B147/147完整训练和7smoke完成。A手动运行48026207971全部success，39个权重SHA核对；B147个权重、20轮预算、最早源验证最优checkpoint、训练归一化人群和科学源码指纹已核对。结果详见results_S1.md。源开发增益不外推USC。下一步独立冻结至多两项真实位置源策略。

注意：Windows原生源码有混合换行，源指纹记录原字节；已逐文件验证原生SHA且规范LF后等于科学Git对象。公开证据统一LF，证据总清单记录公开字节；不能把native SHA误叫Git blob SHA。
