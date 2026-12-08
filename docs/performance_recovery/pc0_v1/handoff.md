# P-C0 V1 审核交接

结论 **NO / `CALIBRATION_REFERENCE_UNAVAILABLE`**，完整依据见 [audit.md](audit.md)。这是安装/姿态参考可得性的审计结论，不是新性能结果或三轴信息不可能性证明。[替代路线](next_protocol_proposal.md)仅为待审核提案。

## 验收范围

- 已读取 PR #8 [正式审核7516580375](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/8#issuecomment-7516580375)，评论原文在 [review_basis.json](../../../artifacts/performance_recovery/pc0_v1/review_basis.json)。
- 官方5份PDF、详细原始论文网页全文、作者学位论文相关正文/附录、2020腕部轴向图、Colibri手册镜像已分级核对；ISWC两页全文受限单列，未充作已读全文。
- 5份PDF与ZIP成员逐字节匹配；原包SHA保持不变；原生加速度列、orientation排除与DC定义已核对。保留腕部默认轴向的有限正证据，不由位置名称猜安装矩阵。
- 未找到适合现有三位置任务的独立校准记录，因此不创建训练配置。新训练/探针/smoke/信号实验全部0；不读取信号 `.dat`，不访问USC。
- 仅新增本 `pc0_v1` 文档和证据目录；旧文件、旧失败记录与所有冻结成果不变。自动检查实际输出见 [verification.txt](../../../artifacts/performance_recovery/pc0_v1/verification.txt)。

本机验证结果：G0框架PASS、G0 4项测试PASS、既有研究22项测试PASS；Diagnostic V1 239份证据SHA256全部不变。第一次G0在其日志文件生成前发现该日志链接尚无文件，真实失败输出保留在 [verification_first_attempt.txt](../../../artifacts/performance_recovery/pc0_v1/verification_first_attempt.txt)，随后原检查通过，未修改冻结检查器。另有元数据工具首次使用Python3.10不具备的哈希便捷API失败，改用标准库流式哈希后成功，见 [execution.json](../../../artifacts/performance_recovery/pc0_v1/execution.json)。这些是审计工程记录，不是新实验失败或模型成绩。

## 最小只读复核

本次不需要安装依赖或下载数据。以下标准库命令校验本版全部已公开文档/证据的文件指纹；这是归档完整性核验，不是重新训练、重新访问论文或独立验证学术结论：

```python
from pathlib import Path
import hashlib

manifest = Path('artifacts/performance_recovery/pc0_v1/evidence.sha256')
for row in manifest.read_text(encoding='utf8').splitlines():
    expected, relative = row.split('  ', 1)
    assert hashlib.sha256(Path(relative).read_bytes()).hexdigest() == expected, relative
print('PASS P-C0 evidence hashes')
```

如已有合法原始PAM文件，可进一步用标准库 `zipfile.ZipFile` 读取 `official_metadata.json` 中列出的五个 `archive_member`，将其 SHA256 与解压PDF和清单逐项比较；不要解压/读取 `.dat`、不要运行数据构建/训练命令。提取文本的哈希依赖清单注明的PyMuPDF版本；跨工具复核以PDF原字节SHA和原页内容为准。

G0和既有研究测试可在项目固定环境运行：

```text
python scripts/validate_scaffold.py
python -m unittest discover -s tests -p test_g0.py -v
python -m unittest discover -s tests/performance_recovery -v
```

这些检查包含合成与既有小JSON汇总核验，不启动真实训练。CI使用现有Performance recovery工作流；不得手动dispatch作者benchmark来验证纯资料审计。

## 待负责人决定

审核本版NO和引用限制；若认可，可另行授权HHAR手机子集元数据资格核验。此处不代表路线已批准，也不建议因此解封USC。PR #8保持Draft/Open/Unmerged，G4、个人报告/PPT继续暂停。
