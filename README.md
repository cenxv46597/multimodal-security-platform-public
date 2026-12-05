# SAR Security Workbench

[![Workbench regression](https://github.com/cenxv46597/multimodal-security-platform-public/actions/workflows/workbench.yml/badge.svg?branch=main)](https://github.com/cenxv46597/multimodal-security-platform-public/actions/workflows/workbench.yml)
[![Release](https://img.shields.io/github/v/release/cenxv46597/multimodal-security-platform-public)](https://github.com/cenxv46597/multimodal-security-platform-public/releases)

**面向合成孔径雷达（SAR）视觉语言模型的本地评测与审计工作台。**

预处理会不会降低原图准确率？不同模型在哪些样本上出现分歧？SAR Security Workbench 把批量评测、同样本比较、逐条原答与图像证据、审计导出放在同一条工作流里，方便研究和工程团队定位差异并复核结论。

[界面预览](#界面预览) · [快速开始](#快速开始) · [系统架构](#系统架构) · [防护对照](#固定配对的防护对照) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)

## 界面预览

![SAR Security Workbench 的模型安全评测界面，显示合成评测记录与当前结果](.github/assets/workbench-evaluation.png)

**模型安全评测**集中显示运行历史、配置、指标摘要和原答核查入口。

![多模型安全横向对比界面，显示共享样本范围与并排指标](.github/assets/workbench-comparison.png)

**多模型对比**按共同样本和测试条件对齐指标，可继续查看原答分歧。以上截图来自仓库自带的合成演示。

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
- 公开检出带内置快照、编译后的界面和合成冒烟流程。真实 SAR 运行需要使用者具备相应冻结图像、模型权重及许可证。历史归档页面也依赖本机实验文件。
- 评测运行和报告保存在本机 SQLite 或显式指定的目录。选择外部 API 时，相关图片或报告上下文会发送给所选服务，密钥由当前进程用于请求。
- 模型和数据集适用各自发布方条款。原始 SAR 资产、候选队列及逐条真实评测记录由本地管理。
- 已公开的研究摘要集中在 [实验归档](experiments/records/)，版本内的评测范围和结果见 [更新日志](CHANGELOG.md)。

### 自有数据接入

当前单图诊断接受自有图片，批量评测使用内置合成图或 SARDet 冻结子集。后续计划增加本地批量导入图片和参考标签。导入时核对文件、类别及样本覆盖，按数据集版本保存清单和图像指纹。未提供参考标签时，可查看模型原答和可用的护栏记录；准确率与错分率需要参考标签。带固定配对资产的项目需先核对数据与测试条件的对应关系。

## 开发

前端位于 `frontend/`，后端与评测引擎位于 `platform_app/`。开发、构建、浏览器回归与发布检查见 [贡献指南](CONTRIBUTING.md)。
