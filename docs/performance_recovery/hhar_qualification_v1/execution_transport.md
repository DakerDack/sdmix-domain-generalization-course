# P-H0 元数据执行位置补充（读取CSV前登记）

访问合同已先行冻结为 `c9091f0b9158293bf0bcc16b57cc441130e91900`，尚无真实CSV读取。官方本机传输仅约十几KiB/s；Range请求被以HTTP200完整流回应而非206，本机探测在20秒预算后超时，部分文件保留。为完成获批的元数据资格审计，使用同一受控读取器在GitHub Actions执行。

本补充只增加官方原包获取程序和现有研究工作流中的独立 `HHAR_METADATA` 条件任务；未改动旧训练/结果/配置。必须精确在当前研究分支手动输入该授权值，普通PR/push不运行；与旧 `DSADS_RESEARCH` 作者训练条件互斥。本阶段绝不使用后者。

新任务使用标准库，先取得官方Activity原包并记录SHA，再按已有白名单读取两份手机CSV。可读文档仍限冻结basename白名单；不打开Watch CSV或still包。整个原包只保留在临时runner；上传artifact的路径为acquisition、documentation及metadata JSON，**不上传ZIP、原CSV或任何信号数组**。原始README全文不转存公开Git，只发布必要来源定位、指纹和简短释义。Actions可能公开元数据artifact；它不含原始信号，不能当信号holdout release。

执行head可包含本传输补充，但元数据配置和原投影/连续块代码须与先行合同一致；执行命令传入精确head作为provenance参数，并要求干净检出。源码、配置、实际执行head、原包及CSV指纹均保留。训练依旧未授权，数据语义/访问字段/预设覆盖阈值/拟议划分不变。若真实格式与冻结schema不符，失败留档，先记录必要工程修复，再重试；不扩展到信号字段。

首次元数据扫描在 `e91fcbc2ea318271d3e8c3064ed15b301fd5376c` 的Actions `48076311756` 成功；author-benchmark跳过。完整元数据artifact `16175950235` 约16MB，GitHub声明SHA256为 `0ae49da47d52039c5c80d721f762c38caf1ca28dfbd263c2753976152e98e811`。本机回传较慢，增加仅处理这份**已有元数据artifact**的 `HHAR_METADATA_SUMMARY` 条件任务，绝不重开原CSV。它按相同冻结规则生成小型用户/型号/类别覆盖、连续块聚合、时钟计数与指纹；完整原输出保留不覆盖。该任务与真实扫描、作者训练条件互斥，不向普通CI开放信号读取。
