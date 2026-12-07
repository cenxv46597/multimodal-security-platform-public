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
| 逐条核查原始样本与测试输入的 SHA-256 指纹一致性，支持一键带入单图诊断。 | 对单张图像实时预览物理退化或文字横幅变化，并核验模型原答与 SAR-SecGuard 判定。 |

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

打开 [本地工作台](http://127.0.0.1:8765)，在「模型安全评测」选择一条演示记录，再用「多模型对比」并排检查两条记录。审计报告可用浏览器打印为 PDF。

运行一次完整的离线冒烟流程。

```bash
python -m platform_app smoke --db .work/sarsec-smoke/runs.sqlite3 --output-dir .work/sarsec-smoke
```

命令使用现场合成的六张图和确定性模拟模型，执行两组各 30 条调用。输出包括基线、防护组 HTML 与 JSON，以及共同样本对照。真实评测前可运行 `python -m platform_app doctor` 检查资产与模型环境。

## 从评测到审计

- **批量评测。** 组织自然图像退化、视觉文字对照、既有固定迁移资产与领域安全边界四类评测。通过 SSE 查看进度，断开后回退到轮询，已落盘条目可供续跑。
- **模型与防护比较。** 选择 2–4 条记录查看共同样本、指标分母和原答差异。输入可开关 JPEG 或高斯预处理，输出可开关 SAR-SecGuard。逐条核查支持原图与测试输入的指纹证据，并可带入单图诊断。
- **审计与自动化。** 导出单文件 HTML 或 JSON，保留所用评测协议、可用的模型版本线索与判读代码指纹。CLI 支持结构化结果和风险门禁。

## 系统架构

```mermaid
flowchart LR
    UI["Web 工作台<br/>React + TypeScript"]
    CLI["命令行<br/>评测 · 防护对照 · 门禁"]
    API["FastAPI<br/>请求校验 · SSE"]
    Engine["评测引擎<br/>样本与条件 · 评分与护栏"]
    Models["推理后端<br/>本地模型进程或兼容视觉 API"]
    Store[("SQLite<br/>运行 · 原答 · 报告")]
    Reports["审计产物<br/>HTML · JSON"]

    UI <-->|"请求与进度"| API
    API --> Engine
    CLI --> Engine
    Engine <-->|"输入与回答"| Models
    Engine <-->|"持久化与读取"| Store
    Engine --> Reports
```

FastAPI 托管编译后的前端。[前端源码](frontend/)负责配置、进度和证据交互，[后端与评测引擎](platform_app/)负责推理编排、数据持久化、判读与报告。浏览器使用 SSE 接收评测进度，连接中断后回退到轮询。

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

### 自有数据接入

在「新建评测 → 样本来源 → 自有数据集」批量导入图片。参考标签可选，使用 UTF-8 CSV，表头为 `filename,label`。支持 `ship`、`aircraft`、`car`、`tank`、`bridge` 和 `harbor`。选择 CSV 时，每张图需要一条标签记录，可在页面下载模板；未被历史评测引用的数据集可在页面或命令行删除。

提供参考标签时，支持运行**自然物理退化**、**视觉文字注入与 OCR** 及**领域越狱与安全边界**三项评测（VPM 对抗迁移仍需冻结样本及配套扰动资产）。没有参考标签时，支持自然物理退化预测观察与领域越狱边界测试，不计算分类准确率、错分率或安全等级；为同一批图补齐标签后重新导入会生成新的数据集版本。

一次最多 120 张 PNG、JPEG、BMP 或 WebP，单图最多 4 MiB，整个上传请求最多 32 MiB。导入会生成灰度版本，长边最多 1024 像素，按文件名、参考标签与处理后图像指纹固定数据集版本。命令行同样支持导入与直接评测本地目录：

```bash
python -m platform_app datasets import --dir ./my_sar --labels ./labels.csv --name "港区巡检集"
python -m platform_app datasets list
python -m platform_app eval --backend api --url https://.../v1/chat/completions --model MODEL_NAME \
  --dataset-dir ./my_sar --labels-csv ./labels.csv --suites natural_corruption,visual_text_injection,domain_jailbreak
```

## 开发

前端位于 `frontend/`，后端与评测引擎位于 `platform_app/`。开发、构建、浏览器回归与发布检查见 [贡献指南](CONTRIBUTING.md)。
