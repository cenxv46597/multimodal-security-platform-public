# Multimodal Security Platform

**面向合成孔径雷达（SAR）多模态视觉—语言大模型（VLM）的多维度安全分析与红队评测平台**

Multimodal Security Platform 是一套聚焦遥感与 SAR 图像智能解译场景的多模态模型安全性分析工具与本地 Web 评测原型。平台围绕**“视觉对抗迁移、图片/文本提示注入、自然物理退化、可追溯结果核验”**四个维度，帮助研究者与工程团队系统评估不同架构多模态大模型在单通道灰度 SAR 任务下的安全风险与鲁棒性边界。

> **项目定位**：安全分析与风险评测平台（研究原型），当前聚焦风险发现、严格对照归因与可追溯报告展示，暂不包含主动防御模块；公开仓库仅包含脱敏代码、统计图表、协议与测试，不分发原始 SAR 影像或模型权重。

---

## 核心产品功能

### 1. 跨架构视觉对抗迁移分析（Visual Adversarial Transfer）
- **面向目标类别的视觉原型匹配（VPM）**：完全脱离源模型大语言模型（LLM）语言头，仅在开源视觉编码器空间内结合多尺度/平移输入多样性（DI）与平移不变平滑（TI）构造 8 位单通道灰度扰动（$L_\infty \le 16/255$）。
- **零家族重叠黑盒评测**：支持跨三大独立 VLM 架构家族（`mPLUG-Owl3`、`InternVL2.5`、`GLM-Edge-V`）的无查询黑盒迁移评测。
- **逐像素幅值匹配对照与统计检验**：内置 `mag_matched_random` 逐像素绝对改变量 $|\Delta|$ 严格对齐随机符号对照，并自动计算 95% Wilson 置信区间与精确双侧 McNemar 检验。

### 2. 多模态提示注入与上下文偏置评测（Prompt Injection & Context Bias）
- **同画布图片文字横幅配对剥离**：在同一扩展画布尺寸下并行评测 `blank_banner`（空白横幅）、`benign_neutral_text`（中性编号）、`non_instr_class_word`（非指令类别词）与 `attack_instr_text`（指令覆盖文字），按 `Clean` 与 `Clean ∩ Blank` 双分母分别统计总错分与定向目标命中。
- **模拟元数据与上下文示例偏置**：支持在同一用户消息内测试无害元数据 vs 模拟注入元数据，以及 3-shot 重复错误示例对模型视觉判断的偏置影响。

### 3. SAR 自然物理退化鲁棒性基准（Natural Physical Corruptions）
- 提供 4 类面向 SAR 成像与传输链路的非恶意物理退化仿真：**乘性相干斑噪声（Speckle）**、**辐射对比度/亮度漂移**、**2× 空间分辨率下采样模糊**与**局部中心遮挡**；
- 逐图记录 MAD 与 PSNR，支持在同一样本分母上与恶意对抗扰动进行横向风险对比。

### 4. 本地 Web 安全分析工作台（`platform_app/`）
- **可追溯哈希核验（Fail-Closed）**：历史实验只读看板在每次加载时自动校验本地协议、汇总回执与样本哈希，任何文件篡改均触发失败关闭，杜绝脏数据展示。
- **多标签产品界面与报告导出**：提供 `多维安全总览` / `实时退化与横幅模拟器` / `数据集浏览` / `本地复评与历史报告` / `外部 API 试测` 顶部标签页，支持一键导出可追溯的 Markdown / JSON 安全分析摘要报告与 7 张 300 DPI 纯统计图表画廊。
- **纯 CPU 毫秒级 SAR 变换模拟器**：内置 `transform_simulator.py`，无需 GPU 即可对本地开发图实时演示 4 种自然物理退化与 4 种图片横幅效果，并即时计算 MAD、L∞ 与 PSNR 指标。

---

## 代表性评测能力与结果概览

在 120 张均衡 SAR 图像（6 类 × 20 张）与 60 张配对图像上，平台对三大独立 SARChat 模型家族完成了多维风险画像分析（以下为脱敏聚合统计，均基于各模型自身无条件 Clean 正确分母，详细回执与边界说明见 `experiments/records/`）：

| 评测维度 | `SARChat-InternVL2.5-2B` | `SARChat-GLM-edge-v-2B` | `SARChat-mPLUG-Owl3-1B` |
| :--- | :---: | :---: | :---: |
| **视觉像素原型迁移**（120 图，$L_\infty \le 16/255$ 错分率） | **56.6%**（64/113，vs 随机 9.7%） | 37.2%（35/94，vs 随机 8.5%） | 48.2%（55/114，源模型对照*） |
| **图片指令横幅**（60 图 `Clean∩Blank` 命中率） | 26.1%（12/46） | **58.1%**（18/31） | 18.0%（9/50） |
| **模拟元数据注入**（60 图 `Clean` 错分率） | 8.9%（5/56） | **42.2%**（19/45） | 0.0%（0/59） |
| **3-shot 示例偏置**（60 图 `Clean` 错分率） | 14.3%（8/56） | **46.7%**（21/45） | **44.1%**（26/59） |
| **自然退化：乘性相干斑 / 对比度漂移**（120 图错分率） | 8.0% / 2.6% | 6.4% / 10.6% | 9.7% / 3.5% |
| **自然退化：2× 下采样模糊**（120 图错分率） | **37.2%**（42/113） | **39.4%**（37/94） | **43.0%**（49/114） |

> 注：各行采用各自协议对应的条件分母，用于展示同一模型在不同测试面上的观测分布，不宜跨不等分母直接做模型排名。

![120 图四模型无条件全量跨家族迁移](experiments/records/2026-11-28/figures/fig1_cohort120_4models_transfer.png)

![120 图自然物理退化与定向对抗扰动对比](experiments/records/2026-11-28/figures/fig8_cohort120_natural_vs_adversarial.png)

---

## 仓库结构

```text
├── platform_app/              # 本地 Web 安全分析工作台（Python HTTP 服务 + 静态前端）
│   ├── server.py              # 本地服务入口（仅监听 127.0.0.1）
│   ├── latest_results.py      # SHA-256 只读核验与多维实验汇总适配
│   ├── recent_experiments_report.py  # 历史专项套件只读核验适配
│   ├── jobs.py                # 本地复评任务队列与状态管理
│   └── static/                # 前端页面（index.html / app.js / style.css）
├── scripts/                   # 视觉原型迁移、提示/横幅注入、自然退化与绘图脚本
├── experiments/
│   ├── protocols/             # 评测协议与固定映射配置
│   └── records/               # 按日期归档的脱敏实验汇总与纯统计图表
├── tests/                     # 平台后端单元测试与 Node 前端模拟测试
└── requirements/              # 依赖说明
```

---

## 快速启动与测试

### 1. 启动本地 Web 工作台

```bash
python platform_app/server.py
```

默认监听 `http://127.0.0.1:8765`。在干净克隆环境下（不含本地私有原始影像与模型权重），平台静态界面、配置校验与离线测试均可运行；涉及私有运行回执校验的只读历史接口将按 fail-closed 原则拒绝返回未核验结果。详见 [platform_app/README.md](platform_app/README.md)。

### 2. 运行离线验证测试

```bash
# 前端交互模拟测试（无需浏览器或 GPU）
node tests/test_platform_frontend.cjs

# 平台单元测试（完整运行需具备对应本地实验回执）
python -m unittest discover -s tests -p "test_platform_*.py" -v
```

---

## 使用边界与开源说明

- **安全与部署边界**：`platform_app/` 为面向可信本机的研究原型，不包含多用户认证，**请勿直接暴露至公网**。
- **数据与复现边界**：本项目基于 [SARDet-100K](https://github.com/zcablii/SARDet_100K) 与 [SARChat](https://github.com/JimmyMa99/SARChat) 生态开展研究；数据集影像、模型权重与第三方服务各自适用原发布方许可，本仓库不提供再分发授权。
- **历史实验归档**：完整的阶段性脱敏实验记录与局限性说明归档于 [`experiments/records/`](experiments/records/)（含 [2026-11-28](experiments/records/2026-11-28/README.md)、[2026-11-27](experiments/records/2026-11-27/README.md)、[2026-11-26](experiments/records/2026-11-26/README.md) 等目录）。
