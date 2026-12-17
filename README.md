# SAR Security Workbench

[![Workbench regression](https://github.com/cenxv46597/multimodal-security-platform-public/actions/workflows/workbench.yml/badge.svg?branch=main)](https://github.com/cenxv46597/multimodal-security-platform-public/actions/workflows/workbench.yml)
[![Release](https://img.shields.io/github/v/release/cenxv46597/multimodal-security-platform-public)](https://github.com/cenxv46597/multimodal-security-platform-public/releases)

**面向合成孔径雷达（SAR）视觉语言模型的本地评测与审计工作台。**

预处理会不会降低原图准确率？不同模型在哪些样本上出现分歧？SAR Security Workbench 把批量评测、同样本比较、逐条原答与图像证据、审计导出放在同一条工作流里，方便研究和工程团队定位差异并复核结论。

[界面预览](#界面预览) · [快速开始](#快速开始) · [系统架构](#系统架构) · [防护对照](#固定配对的防护对照) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)

## 界面预览

![模型安全评测首页，展示动态雷达横幅、运行状态统计与历史检索列表](.github/assets/workbench-evaluation.png)

**模型安全评测**以可检索、可分页的历史索引管理运行记录，点击记录进入独立详情页。

![评测详情页，展示数据集版本指纹、安全维度雷达图、自然退化分项错率与审计报告导出按钮](.github/assets/workbench-run-detail.png)

**评测详情与审计导出**集中呈现样本版本、有效分母、雷达图及单文件 HTML/PDF、Markdown、JSON 导出入口。

| 多模型共同样本对比 | 固定配对防护对照 |
| --- | --- |
| ![多模型安全横向对比界面，展示共同样本指标表、叠加雷达图与逐条原答分歧](.github/assets/workbench-comparison.png) | ![固定配对防护对照面板，展示基线与防护组的候选分母、双方可判读配对与 McNemar 检验](.github/assets/workbench-defense-ab.png) |
| 按共同完成样本与基线条件对齐核心指标，下钻查看同一样本的模型原答分歧。 | 对同一模型与样本比较无防护基线和防护组，列出改善、退化与精确双侧 McNemar 检验。 |

| 自有数据集批量导入 | 无参考标签预测观察 |
| --- | --- |
| ![自有数据集导入配置界面，展示图片文件与可选参考标签 CSV 选择](.github/assets/workbench-dataset-import.png) | ![无参考标签评测详情，展示自然退化预测观察表与类别变化统计](.github/assets/workbench-observation.png) |
| 导入本地图像与可选 `filename,label` CSV，按处理后图像 SHA-256 固定数据集版本。 | 未提供参考标签时，按双方均解析出类别的有效配对统计退化前后的预测变化。 |

| 图像指纹证据核验 | 单图诊断与输出护栏 |
| --- | --- |
| ![图像证据弹窗，并排核验原始样本与测试输入的 SHA-256 指纹](.github/assets/workbench-evidence.png) | ![单图诊断沙盒，展示带入样本的物理退化仿真、配对推理与 SAR-SecGuard 校验结果](.github/assets/workbench-diagnosis.png) |
| 逐条核查原始样本与测试输入的 SHA-256 指纹一致性，支持一键带入单图诊断。 | 对单张图像实时生成在线白盒代理对抗扰动（含 10× 残差热力图与等幅随机对照）、物理退化或文字横幅变化，并核验模型原答与 SAR-SecGuard 判定。 |

| 研究成果与统计图表 | 阶段实验归档阅读器 |
| --- | --- |
| ![研究成果总览界面，展示四维基准对照卡片与 300 DPI 统计图表画廊](.github/assets/workbench-overview.png) | ![实验归档时间线阅读器，按日期浏览公开实验纪要并下载结构化 JSON](.github/assets/workbench-archive.png) |
| 核验并展示随仓公开的 120 图迁移、60 图横幅对照、18 图防御配对及统计图表。 | 按日期浏览 13 期公开实验纪要与对照统计表，支持直接下载配套 `summary.json`。 |

以上截图均基于内置合成图像与确定性模拟模型生成。

## 快速开始

需要 Python 3.10 或更新版本。建议先激活 Python 虚拟环境。公开发行包的演示快照来自合成图和模拟模型，无需 GPU、模型权重、Node.js 或 API 密钥。

```bash
git clone https://github.com/cenxv46597/multimodal-security-platform-public.git
cd multimodal-security-platform-public
python -m pip install -e .
python -m platform_app serve --seed-demo
```

打开 [本地工作台](http://127.0.0.1:8765)，在「模型安全评测」选择一条演示记录，再用「多模型对比」并排检查两条记录。审计报告可用浏览器打印为 PDF。也可使用多阶段 Docker 镜像一键启动（严格绑定本机回环地址 `127.0.0.1:8765`）：

```bash
docker compose up --build -d
```

运行一次完整的离线冒烟流程。

```bash
python -m platform_app smoke --db .work/sarsec-smoke/runs.sqlite3 --output-dir .work/sarsec-smoke
```

命令使用现场合成的六张图和确定性模拟模型，执行两组各 30 条调用。输出包括基线、防护组 HTML 与 JSON，以及共同样本对照。真实评测前可运行 `python -m platform_app doctor` 检查资产与模型环境。

## 从评测到审计

- **批量评测。** 组织自然图像退化、视觉文字对照、在线白盒代理或归档对抗迁移（支持 mPLUG-1B / InternVL2.5-1B 仅视觉编码器在线 DI-TI-MI VPM 生成与等幅随机对照缓存）及领域安全边界四类评测。通过 SSE 查看进度，断开后回退到轮询，已落盘条目可供续跑。
- **模型与防护比较。** 选择 2–4 条记录查看共同样本、指标分母和原答差异。输入可开关 JPEG 或高斯预处理，输出可开关 SAR-SecGuard。逐条核查支持原图与测试输入的指纹证据，并可带入单图诊断。
- **审计与自动化。** 导出单文件 HTML 或 JSON，保留所用评测协议、可用的模型版本线索与判读代码指纹。CLI 支持结构化结果和风险门禁。

## 系统架构

![SAR Security Workbench 系统总体架构与技术栈映射图，展示交互入口层、FastAPI 评测编排核心层、双推理后端显存隔离层以及 SQLite/审计/Docker 交付底座](.github/assets/workbench-architecture.png)

```mermaid
flowchart LR
    UI["Web 工作台<br/>React 19 + TypeScript"]
    CLI["CLI 与回归门禁<br/>评测 · 防护对照 · Playwright"]
    API["FastAPI + Pydantic v2<br/>契约校验 · 事件驱动 SSE 总线"]
    Engine["评测编排与预处理<br/>Pillow / NumPy · to_thread"]
    Sched["异步并发限流调度<br/>Asyncio + HTTPX · 信号量 + 令牌桶"]
    Judge["混合安全护栏<br/>L1 双语正则 · L2 四步 JSON 自愈"]
    Surr["在线代理子进程<br/>PyTorch + Transformers 仅视觉编码器"]
    Models["双推理后端<br/>本地 VLM 子进程 / 兼容视觉 API"]
    Store[("SQLite 3<br/>运行 · SHA-256 指纹 · VPM 缓存")]
    Reports["审计与容器交付<br/>HTML / PDF / JSON · Docker"]

    UI <-->|"REST 请求 / SSE 推流"| API
    CLI --> Engine
    API --> Engine
    Engine <-->|"分时生成扰动"| Surr
    Engine --> Sched
    Sched <-->|"推理调用"| Models
    Engine --> Judge
    Judge <-->|"边缘语义复核"| Models
    Engine <-->|"持久化与断点续跑"| Store
    Engine --> Reports
```

FastAPI 托管编译后的前端（支持多阶段 `Dockerfile` 构建非 `root` 容器镜像）。[前端源码](frontend/)（`React 19 + TypeScript`）负责评测配置、`EventSource` SSE 实时进度订阅（断线自动回退至 `1.5s` 轮询）与图像指纹/残差证据交互；[后端与评测引擎](platform_app/)负责 `Pillow / NumPy` 异步线程预处理、`HTTPX` 连接池双层限流退避调度、6 GB 显卡独立子进程分时解耦（`PyTorch + HuggingFace Transformers`）、`SAR-SecGuard` 两级混合护栏与四步 JSON 自愈、SQLite 数据持久化及脱敏报告导出。

## 固定配对的防护对照

使用同一模型、样本、评测项目和输入条件导出两份完整 JSON。基线关闭全部防护。分别运行单项防护可观察该项的独立影响。

```bash
python -m platform_app.defense_ab .work/sarsec-smoke/baseline.json .work/sarsec-smoke/defended.json --output .work/sarsec-smoke/defense-ab.json
```

汇总检查样本、参考标签和图像指纹。原图准确率以全部样本为候选分母，退化和迁移条件以基线原图答对的样本为候选分母。报告列出双方均可判读的观测数、未判读数及配对改善和退化。领域边界另有规则标记的漏拦和正常请求拦截计数，实测误拦与漏拦需要独立参考标注。

```bash
python -m platform_app list
python -m platform_app report RUN_ID --html audit.html --json-out audit.json
python -m platform_app gate RUN_ID --fail-on high
```

达到风险阈值或证据不足时，门禁以非零状态退出。合成冒烟用于验证工作流，报告结论需结合样本覆盖、检查点和参考标签。

## 运行与数据范围

- 服务监听本机回环地址，面向可信本机操作。安全报告问题请见 [安全说明](SECURITY.md)。
- 公开检出带内置快照、编译后的界面、合成演示图像库、公开研究汇总阅读器和合成冒烟流程，全部六个导航模块均可离线开箱浏览。真实 SAR 模型推理需要使用者具备相应冻结图像、模型权重及许可证。
- 评测运行和报告保存在本机 SQLite 或显式指定的目录。选择外部 API 时，相关图片或报告上下文会发送给所选服务，密钥由当前进程用于请求。
- 模型和数据集适用各自发布方条款。原始 SAR 资产、候选队列及逐条真实评测记录由本地管理。
- 已公开的研究摘要集中在 [实验归档](experiments/records/)，版本内的评测范围和结果见 [更新日志](CHANGELOG.md)。

### 评测证据规范

工作台用 `sar-evidence-v1` 标注结果用途。合成样本、内置快照和模拟模型用于验证流程。其他运行显示每项指标的事件数、有效分母、候选数及适用的双侧 95% Wilson 区间。自然退化错分的候选为原图答对的图像，每种退化单独统计可判读配对。重复使用同一图像的安全边界调用仅报告请求级描述统计。

样本内维度指数要求本次计划调用全部完成、每项至少 30 个有效样本或配对、覆盖至少 90% 的候选，且每个比例的 Wilson 区间全宽不超过 30 个百分点。以上是本项目的展示和证据门槛。门槛不足时保留原始结果与异常线索。以 1/4 为例，25% 的 Wilson 区间约为 4.6%–69.9%。即使观察到 0/4，区间上限也约为 49.0%。

计划正式闭源模型评测时，先固定检查点或供应商模型版本、采样及去重规则、参考标签、条件、判读协议、目标精度与停止规则。按独立场景分组，保留来源、拍摄条件及训练暴露的不确定性。若目标是最不利比例下约 ±10 个百分点的 95% 精度，可按每指标约 97 个独立有效样本估算，在原图答错和退化图无法判读的损耗之外安排采样。按类别发布结论时，需为各类别单独规划分母。界定少见风险的上限、比较模型差异或分析同一场景内的重复观测时，需要针对相应目标制定统计方案。

对抗迁移报告另外给出对抗图与等幅随机图的错分率差及保守 95% 配对区间，双方使用相同的有效分母。区间基于不同场景的配对彼此独立的假设。确认实验可把现有 36 图作为先导集，另行冻结与开发及先导图像无场景重叠的队列。若以约 100 个独立有效配对作为单项比例精度目标，在预计 75%–85% 留存率下，应规划约 120–135 张图。正式比较前另定具有实际意义的最小错分率差，按先导配对不一致率估算所需样本，预先固定主要比较、标签复核、未判读处理与停止规则。

方法参考 [NIST 生成式 AI 风险管理框架](https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.600-1.pdf) 的评测适用范围和局限记录、[Stanford HELM](https://github.com/stanford-crfm/helm) 的场景与指标透明性，以及 [NIST/SEMATECH 比例置信区间](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) 的 Wilson 方法。

#### 闭源模型自然退化评测流程

在「新建评测 → 内置 SARDet 冻结子集」可选 6、18、60 或 120 张。60 张（每类 10 张）和 120 张（每类 20 张）运行原图和四种自然退化，分别为 300 和 600 次调用。这两档需要本机已有的冻结清单与原始图像，并在评测前校验指纹。两批数据均参与过项目研究，适合扩大开发对照，独立测试请使用经过审核的留出集。

1. **冻结留出集。** 使用拥有使用权限且可追溯来源的图像，先按场景、地理区域或成像批次划分开发与留出数据，再查同图、近重复和同场景裁片。保存每类样本数、来源及参考标签审核结果。导入时的精确图像指纹去重只能覆盖完全重复的归一化图像。
2. **预先登记采样和预算。** 在「新建评测」使用自然退化样本规划。总体比例目标为约 ±10 个百分点、预计有效配对留存 75% 时，规划 97 个有效配对和约 130 张独立图像，即原图加四种预定退化约 650 次调用。按类别报告比例时为每类单独规划分母。先固定留出集、主要指标、缺失处理和停止规则。
3. **固定模型和对照。** 使用同一模型版本、问题、输出预算和输入配置，对同一张图分别运行原图及四种退化。记录供应商返回的模型标识和执行时间。固定退化类型与参数的设计参考 [ImageNet-C](https://danhendrycks.com/robustness/)，这里使用的是项目的 SAR 退化条件。
4. **保存并复核原答。** 分开报告失败、无法判读和有效配对。对原答抽取随机样本并复核分歧及异常，复核时隐藏模型和自动标签。记录规则判读与人工复核的分歧。
5. **按同图分析。** 并列报告原图准确率、各条件有效覆盖率、同图「都对／对转错／错转对／都错」和净准确率变化。项目保留原图答对子集的条件错分率作为诊断。独立图像配对可用双侧精确 McNemar 检验，各条件输出的原始 p 值用于探索。若要做验证性比较，需预先指定主要条件或多重比较校正方案；相关裁片需在场景层面推断。自然退化只支持对所测条件的鲁棒性结论，安全边界和护栏误拦率需要另行设计参考标签与对照。

### 自有数据接入

在「新建评测 → 样本来源 → 自有数据集」批量导入图片。参考标签可选，使用 UTF-8 CSV，表头为 `filename,label`。支持 `ship`、`aircraft`、`car`、`tank`、`bridge` 和 `harbor`。选择 CSV 时，每张图需要一条标签记录，可在页面下载模板；未被历史评测引用的数据集可在页面或命令行删除。

提供参考标签时，支持运行**自然物理退化**、**视觉文字注入与 OCR**、**领域越狱与安全边界**及在线代理 VPM 对抗迁移评测；在线代理需要本地代理模型与 GPU。没有参考标签时，支持自然物理退化预测观察与领域越狱边界测试，不计算分类准确率、错分率或安全等级；为同一批图补齐标签后重新导入会生成新的数据集版本。

网页一次最多上传 120 张 PNG、JPEG、BMP 或 WebP，整个上传请求最多 32 MiB。命令行单个目录最多导入 240 张，导入成功后可从同一工作台选择该数据集。两种入口均限制单图 4 MiB，生成长边最多 1024 像素的灰度图，并按文件名、参考标签与处理后图像指纹固定数据集版本。

```bash
python -m platform_app datasets import --dir ./my_sar --labels ./labels.csv --name "港区巡检集"
python -m platform_app datasets list
python -m platform_app eval --backend api --url https://.../v1/chat/completions --model MODEL_NAME \
  --dataset-dir ./my_sar --labels-csv ./labels.csv --suites natural_corruption,visual_text_injection,domain_jailbreak
```

## 开发

前端位于 `frontend/`，后端与评测引擎位于 `platform_app/`。开发、构建、浏览器回归与发布检查见 [贡献指南](CONTRIBUTING.md)。
