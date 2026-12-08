# P-H0.1：时间重建仍未获证（NO）

**结论：`NO / TEMPORAL_RECONSTRUCTION_UNVERIFIED`，不建议进入实际性能实验。** 本轮复用了本机既有两份完整metadata JSON，没有下载原包、重读CSV、解析x/y/z或训练。找到了反对“直接Index排序/混设备解释”的具体证据，也确认现有元数据粒度不足以认证任何逐样本重建。没有据此造一个看似更长的排序序列。

审核依据为[正式评论7520401859](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/8#issuecomment-7520401859)。[事前合同](preregistration.md)与配置提交 `00c34b2394b67d86737a4dbc0c2bfe555660a54c` 先于分析实现与执行 `68437d2f5ec67efbef7965d1951a08dad631aea4`。配置SHA256为 `8f170b5b03545999ff360eaac56efce90b9f169b5110963658dbce74c6fca561`。结果与运行指纹见[summary.json](../../../artifacts/performance_recovery/hhar_temporal_v1/summary.json)、[execution.json](../../../artifacts/performance_recovery/hhar_temporal_v1/execution.json)。

## 输入真正保留了什么

旧投影器虽读取过七个元数据字段，**只输出块首尾、计数及增量直方图，没有保存逐样本七字段表**。本轮对其全JSON字节SHA核对成功、每传感器一次读入分析；“完整”指该输出文件完整，不是原始逐样本信息完整。

| 传感器元数据 | 原CSV行数 | 保留了个别Index/时戳的端点行 | 没有逐行保留Index/时戳的内部行 |
|---|---:|---:|---:|
| 手机加速度（主任务） | 13,062,475 | 341,709（2.62%） | **12,720,766** |
| 手机陀螺仪（仅旁证） | 13,932,632 | 377,159（2.71%） | **13,555,473** |

缺失的内部信息不能由统计量还原。合成测试构造了三种逐行Index：`[0,1,2,3,4]`、`[0,1,1,3,4]`、`[0,3,2,1,4]`，其余七字段元数据相同，旧投影器产生**完全相同**的JSON，但第一种唯一且递增、第二种重复、第三种倒序。因此现存文件无法认证全体Index唯一性或内部Index顺序。这个反例只证明摘要的信息损失，不说明真实内部行一定重复。

## Index、多设备、重复与重启

| 主加速度观察 | 计数 / 含义 |
|---|---|
| Nexus4 Creation_Time下降边界 | 161,455，全部Arrival_Time不回退 |
| 同时Index非递增 | 160,954（99.69%） |
| Creation_Time下降而Index仍增加 | **501** |
| 旧Creation_Time严格递增块，首尾Index反向 | **21块** |
| Nexus4下降且活动标签改变 | **0** |
| Nexus4下降超过1e9原单位 | 2次；都不伴随Index降至0/1 |
| Nexus4块边界Index降至0/1 | 0；不证明没有设备重启 |
| 已保留端点的全局Index重复超额 | 119,110；**Index不能直接当跨用户/设备的全局唯一键** |
| 同user/model/device端点Index重复超额 | 0；只覆盖端点，不认证内部样本 |
| 同key端点Creation_Time重复 / 完整七字段重复超额 | 均0；不代表无重复波形 |

旧读取器始终按`User/Model/Device`取上一次记录，不会拿另一设备上一个样本计算同key增量。故“不同设备交错”**单独不能解释这些同key倒退**。本次还发现所有旧块的`row_stop-row_start+1 == rows`，即其首尾之间没有其他key的行；这限制了块内交错解释，**没有把它夸大为已证明整份CSV从无任何设备交错**。不以原文件全局行范围构造同设备时间窗。

160,954次联合倒退支持发布/流顺序与创建时刻顺序不同这一线索；501次相反关系和21块首尾反向使“Index天然是唯一可靠采样全序”不能直接成立。块内Index不受旧单调条件约束，其所有内部排列仍不可见。逐行排序可能恢复某种顺序，但当前没有证据证明那就是物理采样顺序或不会跨原采集段。

关于重启/回绕，Index近零、creation大跳、arrival长间隔和活动切换已分别计数，不能任选一项当真实会话ID。Nexus4两次大幅倒退均不伴随Index降至0/1；s3mini有8次Index降至0/1、16次creation下降超过1e9原单位，两者也没有同时发生。本版没有可核验的boot/session事件或时钟模数记录，**设备重启、偏移重置、32/64位回绕均UNVERIFIED，不执行unwrap**。这些计数不是物理原因标签。

陀螺旁证显示Nexus4有156,991次creation下降，156,520次伴随Index非递增、471次相反；还存在29个单调creation块首尾Index反向。s3陀螺773次同值creation边界和同key端点822次时间重复超额，说明重复时间不天然等于相同样本。陀螺没有samsungold，不能改为额外通道来绕过主任务。全部已观察到的用户设备流端点范围、各型号异常计数均完整归档；不补造缺失流。

## 不同时间字段与会话边界

原包README定义Index为行号，Creation_Time为OS附着的时间，Arrival_Time为应用收到测量的时间；没有在该定义中提供全局唯一采集事件ID。[原始论文§3.3](https://www.researchgate.net/publication/301464144_Smart_Devices_are_Different_Assessing_and_MitigatingMobile_Sensing_Heterogeneities_for_Activity_Recognition)说明arrival以NTP记录、用于同步和标注，也警告creation的时间格式与采样不稳定；§4.1以creation构窗。[Android SensorEvent规范](https://developer.android.com/reference/android/hardware/SensorEvent#timestamp)规定ns与设备单调时基，不能由现行API规范反向认证2015年发布文件的驱动或转换实现。

真实端点也显示不同原点/尺度：例如用户a的Nexus4 creation在约`1.424e18`量级，而s3_1在约`5.25e13`量级；arrival均约`1.424e12`。**这只证明数值原点并不统一，不直接证明单位不同，也不提供可相减的校准偏移。** 各流原值范围仅留在元数据证据，不把它们转换成已认证的统一墙钟或会话时间。arrival不回退可能与接收顺序相符，但缓冲/批量到达使其不是天然采样时刻。

没有原采集session/boot标识、明确事件日志或逐样本支持，无法证实哪些断点为重启、标签切换、文件拼接或乱序；同一用户不同设备的接近时间亦不证明共享采样时钟。更不能先按标签把非相邻片段拼在一起，再以拼接后长达30秒放行。

## 全216单元：旧口径与重建口径分开

加速度的旧口径逐字段复算与P-H0原JSON完全一致，216/216型号级单元有≥1000行、30e9严格块规则仍为**143 PASS /73 FAIL**，原17个实例缺类继续原样列出。没有选择新用户划分。

| 固定组 | 旧规则通过/全部 | 旧块数（六类） | 短于2.56e9原单位块 | 条件性跨度格数 | 新重建资格 |
|---|---:|---:|---:|---:|---|
| 训练a–e×nexus4/s3 | 28/60 | 80,181 | 79,219 | 5,594 | 60个NOT_EVALUABLE |
| 验证f/g×s3mini | 9/12 | 1,922 | 1,675 | 1,161 | 12个NOT_EVALUABLE |
| 评价h/i×samsungold | 12/12 | 61 | 0 | 2,774 | 12个NOT_EVALUABLE |
| 其余隔离交叉单元 | 94/132 | 70,309 | 68,577 | 17,314 | 132个NOT_EVALUABLE |

这里“跨度格数”严格为每块`floor((creation_stop-creation_start)/2.56e9)`之和，仅按文档ns约定描述；块时间可相互重叠，也没有内部每步间隔/滤波支持。**这些数不是合法窗口容量或独立有效时长，不可作为训练预算已能兑现的证据**。认证的合法秒数、容量均为null。单元级短段比例、时长跨度和异常源数据完整见[全部216并排记录](../../../artifacts/performance_recovery/hhar_temporal_v1/Phones_accelerometer.json)。陀螺对应216单元亦另列，旧门禁41通过，不与加速度混算。

由于候选先决条件没有满足，[候选冻结决定](../../../configs/performance_recovery/hhar_temporal_v1/candidate_decision.json)为`candidate=null / NOT_REGISTERED_PREREQUISITES_FAILED`。**新口径216个均NOT_EVALUABLE，pass_count=null；不是一次已执行且0/216失败的排序，也不是把旧143搬成新PASS。** 本轮没有全局/会话内排序、去重、时间替换或实际时序重建。

## 停止与下一步

已有证据足以阻止把Index/arrival当作未经验证的修复，尚不足以识别唯一物理原因。按合同停止：P-H0.1结论NO、旧P-H0 NO保持、不建议进入性能训练；没有准备可激活的训练前数据工程合同。[旧6fit+2smoke草案](../hhar_qualification_v1/protocol_proposal.md)仍inactive，不能由本次审计自动批准。

最多一个替代元数据动作供负责人选择：**取得有来源的原采集顺序/会话边界依据，并在合法原包可用时做一次持久化无损七字段投影**，保留原文件SHA、行定位、Index与两时戳，不解析信号；先认证身份和会话，再决定唯一会话内规则。当前没有这些输入，本轮不重新下载、不请求放宽阈值、不继续试不同排序。若无法取得该证据，保持时序不可验证并停止这条HHAR训练路线。

本版引用`analyze-data-quality`的粒度/唯一性/来源区分方法；项目全部旧结果与失败记录不变，USC-HAD封存，PR #8不合并，G4不启动。
