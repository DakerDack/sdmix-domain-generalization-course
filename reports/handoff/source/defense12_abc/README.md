# 12 页答辩稿的图表来源与生成

这是演示文件的生成辅助，不运行训练或模型推理。修改现有 PPTX 的原生图表即可改排版。改实验数字前必须核查归档，不允许手填成绩。

- data.json：59 个图表点、误差线、静态类别召回、14 个归档来源的 SHA256。
- data.py：从仓库 CSV、已保存混淆矩阵和 V7 日志重算图表。请在仓库根目录运行。
- story.json：12 页标题、A/B/C 分配、讲稿、秒数、证据与解释边界。
- build.mjs：导入已有可编辑 PPTX，保留深圳大学母版，重排文本、图示、11 张原生图表和协议表。
- prepare.py：按源数据补自定义误差线、图表顺序和小数标签。
- labels.ps1：Windows PowerPoint COM 对标签避让误差线，只改位置。
- render.ps1：PowerPoint 实际导出 PDF 和逐页 PNG。

生成使用 Codex 自带 Artifact Tool、Python lxml、PowerPoint，不安装或替换依赖。先备份现有文件，再在新工作目录复制这些脚本和 JSON，创建 draft、out 子目录。运行 build.mjs 时第一个参数为该工作目录，第二个参数为备份 PPTX 路径，ARTIFACT_MODULE 环境变量指向自带 artifact_tool.mjs。脚本不会回写输入 PPT。后续 prepare.py、labels.ps1 和 render.ps1 的工作目录须按实际位置设置。当前交付无需重新生成。

正式导出另做嵌入工作簿、几何与字体验收。11 个 XLSX 都是显示数据快照，不是作者原始数据。Office 写入的横向标签偏移负零 `-` 规范为 `0`，数值缓存保留十位有效数字以兼容 Excel，不修改源日志。finalizer3.json、data-check.json、workbooks.json 为本次实际验收记录，路径对应生成时的本地工作区。

原论文页码与完整文件依据见 [逐页来源](../../逐页来源.md)，当前顺序见 [轮讲结构](../../轮讲结构.md)。
