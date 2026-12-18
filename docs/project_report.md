# AIGC 图像鉴伪 Agent — 项目技术报告

> **项目定位**：面向真实复杂场景的**分级路由多模态 AIGC 图像取证 Agent**。融合本地视觉分类器、元数据硬证据解析、ELA/FFT 图像取证特征与云端多模态大模型（VLM）视觉盲审，在**准确率、延迟与 API 成本**之间实现可量化的 Pareto 最优权衡。

---

## 1. 项目背景与核心价值

当前 AIGC 图像鉴伪落地存在一对典型矛盾：
- **纯本地开源检测器**：推理快（~50 ms）、零边际成本，但在跨生成器（Midjourney / SD / DALL-E 3）、非写实插画及部分真实相机照片上泛化能力不足（本项目 `dev` 集实测准确率仅 **65.79%**）。
- **纯云端 VLM（如 `qwen3-vl-plus`）**：语义理解与细粒度解剖/几何破绽识别能力极强（`dev` 集已判定准确率 **100.00%**），但单图耗时 **9.5 秒**以上且每次调用均产生较高 API 成本。

**核心解决思路**：基于 **LangGraph** 构建“**快路径短路 + 模糊区间深路径并行取证**”的分级路由状态机：
1. 元数据命中明确生成器硬证据，或本地分类器处于极高/极低置信区间时，**直接短路裁决**（毫秒级返回，零 VLM 成本）；
2. 仅当本地分类器落入模糊区间（或用户显式勾选 `force_deep`）时，**异步并行扇出**生成 ELA 误差热力图 / FFT 频谱图，并调用云端 VLM 执行结构化盲审，最后经纯函数加权融合产出带可解释依据的取证报告。

**核心实测收益（`dev` 集 `N = 152`，RTX 4060 FP16 + 百炼 `qwen3-vl-plus`）**：
- 相比 `local_only`：准确率显著提升 **+14.47pt**（`65.79% → 80.26%`），F1 提升 **+0.1280**（`0.7111 → 0.8391`），AI 召回率达 **96.05%**；
- 相比 `agent_no_vlm`（消融实验）：准确率显著提升 **+16.44pt**，实证 VLM 复审的边际价值；
- 相比 `vlm_only`：VLM 调用率从 `97.37%` 降至 **30.26%**（**节省近 70% 云端调用成本**），整体 `p50` 延迟从 **9,526 ms** 降至 **496 ms**（提速 **19×**）。

---

## 2. 系统架构与工作流设计

### 2.1 四层单向依赖架构
项目采用严格的四层架构，并由 `tests/unit/test_layering.py` 通过 **AST 静态扫描**在每次测试中强制校验依赖方向：

```mermaid
graph TD
    subgraph EntryLayer
        API["入口层: FastAPI 路由与 SSE (app/api/*)"]
        MAIN["入口层: 应用入口与 Lifespan (app/main.py)"]
        CLI["入口层: 独立命令行入口 (app/cli.py)"]
    end
    subgraph ServicesLayer
        DS["编排层: 核心检测编排 (detection_service.py)"]
        TM["编排层: 内存任务与事件总线 (task_manager.py)"]
    end
    subgraph GraphLayer
        NODES["状态机层: 7 节点与并行图 (builder/nodes/tracing)"]
        PURE["状态机层: 零 IO 纯函数 (fusion.py / report.py)"]
        CTX["状态机层: 上下文与状态 (context.py / state.py)"]
    end
    subgraph LeafLayer
        TOOLS["叶子层: 确定性工具 (local_classifier/metadata/artifacts/vlm/images)"]
        DB["叶子层: SQLite WAL 仓储 (db.py)"]
        CORE["叶子层: 配置与领域模型 (config/schemas/logging_setup)"]
    end

    API --> DS
    API --> TM
    MAIN --> DS
    MAIN --> TM
    CLI --> DS
    DS --> NODES
    DS --> DB
    NODES --> PURE
    NODES --> CTX
    NODES --> TOOLS
    NODES --> DB
    TOOLS --> CORE
    DB --> CORE
    PURE --> CORE
```

### 2.2 LangGraph 7 节点并行路由状态机
在 `langgraph==1.3.0` 上通过 T30 Spike 验证后，系统采用**真异步并发扇出 + 屏障汇合**拓扑（`app/graph/builder.py`）：

```mermaid
graph LR
    START["Start"] --> INTAKE["intake: 解码与查缓存"]
    INTAKE -->|cache_hit| ENDNODE["End"]
    INTAKE -->|cache_miss| META["metadata_tool: EXIF 与 PNG chunk"]
    INTAKE -->|cache_miss| LOCAL["local_classifier: RTX 4060 FP16"]
    META --> ROUTER["router: 分层路由决策"]
    LOCAL --> ROUTER
    ROUTER -->|short_circuit| SYNTH["synthesizer: 融合与报告"]
    ROUTER -->|deep| ART["artifact_tool: ELA 与 FFT"]
    ROUTER -->|deep| VLM["vlm_review: qwen3-vl-plus"]
    ART --> SYNTH
    VLM --> SYNTH
    SYNTH --> ENDNODE
```

### 2.3 分级路由、加权融合与降级策略
核心路由 `decide_route()` 与融合 `fuse()` 均设计为**零 IO 纯函数**（`app/graph/fusion.py`），既支持表驱动单测（46 用例），也支撑了 Phase 4 零成本离线网格扫描：

1. **路由优先级**：
   - 元数据命中生成器硬证据（如 SD WebUI `parameters`、ComfyUI `workflow`）→ `short_circuit`（直接判 `fake`，`fake_score = 0.99`）；
   - `force_deep = True` 或本地分类器不可用 → 强制 `deep`；
   - `local.fake_prob >= ROUTER_HI (0.97)` 或 `<= ROUTER_LO (0.02)` → `short_circuit`；
   - 落入模糊区间 `(0.02, 0.97)` → `deep`。
2. **加权融合与阈值嵌套约束（D10）**：
   - 配置校验强制 `ROUTER_LO (0.02) <= LABEL_REAL_LE (0.35) <= LABEL_FAKE_GE (0.65) <= ROUTER_HI (0.97)` 且 `FUSE_W_LOCAL (0.2) + FUSE_W_VLM (0.8) == 1.0`；
   - 深路径双路齐全时：`fake_score = 0.2 × local.fake_prob + 0.8 × vlm.suspicion`；
   - `>= 0.65 → fake`，`<= 0.35 → real`，其余 `→ uncertain`。
3. **优雅降级矩阵**：
   - VLM 超时/限流/内容审核拒绝/非法 JSON（重试 1 次后仍失败）→ `degraded = True`，自动回退仅用本地分数裁决，且降级记录写入 DB 时标记 `degraded = 1` **永不污染去重缓存**；
   - 本地 CUDA 前向异常 → 自动回退 CPU FP32 重试 1 次；仍失败则强制 `deep` 交由 VLM；
   - ELA/FFT 或元数据解析失败 → 局部容错不影响主裁决链路。

---

## 3. 关键技术选型与工程亮点

### 3.1 本地视觉检测器实测选型（T11）
在 D01 烟雾集（24 张原始字节图片：12 张真实相机原图 + 12 张 MJ/SD/DALL-E 3 生成图）上，以 `RTX 4060 Laptop 8GB (CUDA FP16)` 实测 3 个主流 Hugging Face 检测器（详见 `docs/model_selection.md`）：

| 候选模型 | 架构 | 实读 `id2label` | 烟雾集 Acc (`@0.5`) | F1 | 高置信误判数 | 稳态延迟 `p50` | 峰值显存 |
|---|---|---|---:|---:|---:|---:|---:|
| `Ateeqq/ai-vs-human-image-detector` | SigLIP | `{0:'ai', 1:'hum'}` | 66.67% | 0.7333 | 7 例 | 25.6 ms | 197.9 MB |
| **`Organika/sdxl-detector`（最终选定）** | **Swin** | **`{0:'artificial', 1:'human'}`** | **87.50%** | **0.8889** | **仅 1 例** | **51.4 ms** | **188.5 MB** |
| `dima806/ai_vs_real_image_detection` | ViT | `{0:'REAL', 1:'FAKE'}` | 58.33% | 0.7059 | 5 例 | 56.1 ms | 184.1 MB |

> **工程防坑实证**：`Organika` 与 `Ateeqq` 的伪造类均在下标 `0`，而 `dima806` 在下标 `1`。系统在 `LocalClassifier.load()` 中按 `LOCAL_FAKE_LABEL` 显式反查 `config.id2label` 并严格校验，彻底杜绝标签反转隐患。

### 3.2 核心工程实现亮点
- **并发与显存安全**：单 worker 异步事件循环下，通过 `asyncio.Semaphore(1)` 串行保护 GPU 前向推理，将 Pillow 解码、ELA/FFT 计算与 SQLite 读写全部卸载至 `asyncio.to_thread`，兼顾高并发响应与 8GB 显存不 OOM。
- **VLM 鲁棒客户端与零成本回放**：`app/tools/vlm.py` 统一抽象 `LiveVLM` / `MockVLM` / `ReplayVLM` / `OffVLM` + `RecordingVLM` 装饰器；支持 `VLM_JSON_MODE` 开关、400/422 自动去参重发、Markdown 围栏剥离与非法 JSON 纠正重试。
- **实时可观测事件总线（SSE）**：`app/services/task_manager.py` 与 `app/api/sse.py` 为每个任务维护单调递增 `seq` 内存缓冲，支持 `Last-Event-ID` 断线续传补齐、15s 心跳保活、TTL 自动清理及终态优雅关流。
- **精确去重缓存**：按 `(image_sha256, force_deep, pipeline_version)` 三元组缓存（`pipeline_version = v{CODE_VERSION}+{hash6}`，修改任意阈值/权重/模型自动失效旧缓存），二次检测同图实测 `< 40 ms`。
- **零构建链交互式演示 UI**：`app/static/index.html`（132 行原生 HTML/CSS/JS + `EventSource`）实时高亮 7 节点流转与快/深路由决策，并支持原图 / ELA 误差热力图 / FFT 频谱图三图并排对比。

---

## 4. 评测数据集与实验设计

- **数据集规模**（`data/eval/manifest.csv`）：共 **512 条样本**（128 张 SHA-256 去重原图 × 4 种分组）：
  - **原图构成**：真实相机原图 **64 张**（覆盖 Canon EOS R5 / 5D4、SONY ILCE-7M3、Nikon Z7 / D850、Google Pixel 8 Pro、iPhone 15 Pro、Xiaomi 15 Ultra），AI 生成图 **64 张**（覆盖 Midjourney ×22、Stable Diffusion ×22、DALL-E 3 ×20）；
  - **确定性扰动**（`eval/make_perturb.py`）：每张原图生成 `jpeg_q70`（有损压缩）、`resize_q75`（50% 缩放重压）、`crop80`（中心 80% 无损裁剪）3 种扰动，全部剥离 EXIF / PNG 元数据以测试抗社媒传播鲁棒性；
  - **防泄漏切分**（`eval/make_manifest.py`）：严格按 `base_id` 以 `3:7` 比例划分 `dev`（152 条）与 `test`（360 条，配备 `.test_lock` 冻结锁），同一原图的 4 个版本绝不跨 split。
- **四模式对比与零成本复现**：`local_only`、`vlm_only`、`agent_no_vlm`（消融）、`agent`（完整图），评测时强制 `use_cache=False` 避免缓存失真；先录制 VLM 响应缓存，再通过 `--vlm replay` 与纯函数离线回放完成 120 组网格扫描。

---

## 5. 实验结果与消融分析（Dev 集 `N = 152`）

### 5.1 离线网格扫描与 Pareto 权衡（T63）
在 `lo ∈ {0.02, 0.05, 0.08, 0.15, 0.25}` × `hi ∈ {0.75, 0.85, 0.92, 0.97}` × `w_local ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.7}` 共 **120 组**组合上离线回放（`eval/results/dev_live_base/sweep.csv`），自动选定最优工作点：**`ROUTER_LO=0.02, ROUTER_HI=0.97, FUSE_W_LOCAL=0.2, FUSE_W_VLM=0.8`**。

![VLM 调用率与准确率 Pareto 权衡图](../eval/results/dev_live_base/pareto.png)

> **关键发现**：当采用初始权重 `0.6 / 0.4` 时，进入深路径的样本（本身即本地模型拿不准的边界图）会被本地模型反向拉扯至 `uncertain`；调整为 VLM 主导的 `0.2 / 0.8` 并收紧短路区间至 `[0.02, 0.97]` 后，Abstain 率降至 **1.32%**，F1 达到网格最高 **0.8391**。

### 5.2 四模式总览对比（`dev` 集实测）
数据出处：`eval/results/dev_final_replay/summary.md`（`pipeline_version = v0.1+f81b50`）：

| Mode | N | Acc (全量/计错) | 95% Wilson CI | Acc (仅已判定) | Abstain | Precision | Recall | F1 | VLM 调用率 | p50 / p95 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `local_only` | 152 | 65.79% | [57.9%, 72.9%] | 65.79% | 0.00% | 61.54% | 84.21% | 0.7111 | 0.00% | 273 / 1,175 |
| `agent_no_vlm` | 152 | 63.82% | [55.9%, 71.0%] | 67.36% | 5.26% | 64.36% | 85.53% | 0.7345 | 0.00% | 478 / 3,376 |
| **`agent`** | **152** | **80.26%** | **[73.2%, 85.8%]** | **81.33%** | **1.32%** | **74.49%** | **96.05%** | **0.8391** | **30.26%** | **496 / 11,083** |
| `vlm_only` | 152 | 97.37% | [93.4%, 99.0%] | 100.00% | 2.63% | 100.00% | 100.00% | 1.0000 | 97.37% | 9,526 / 13,259 |

- **分路径延迟表现**：`agent` 模式下 **106 张（69.7%）** 走 `short_circuit` 快路径（`p50 = 241 ms`），仅 **46 张（30.3%）** 走 `deep` 深路径（`p50 = 7,633 ms`）。
- **显著性检验（3pt 门槛）**：`agent` 相对 `local_only`（`+14.47pt`）和 `agent_no_vlm`（`+16.44pt`）均显著领先。

### 5.3 抗扰动与跨来源鲁棒性分析

| 扰动分组 (`group`) | `local_only` Acc / F1 | `agent` Acc / F1 | `agent` VLM 调用率 | 提升幅度 |
|---|---|---|---|---:|
| `clean`（原图） | 60.53% / 0.6667 | **78.95% / 0.8372** | 26.32% | **+18.42pt** |
| `jpeg_q70`（有损压缩） | 63.16% / 0.6818 | **76.32% / 0.8182** | 28.95% | **+13.16pt** |
| `resize_q75`（50% 缩放重压） | 68.42% / 0.7391 | **81.58% / 0.8372** | 28.95% | **+13.16pt** |
| `crop80`（80% 中心裁剪） | 71.05% / 0.7556 | **84.21% / 0.8636** | 36.84% | **+13.16pt** |

按生成器/相机来源看，`agent` 在 **Stable Diffusion**（`89.29% → 100.00%`）、**Midjourney**（`77.50% → 92.50%`）、**DALL-E 3**（`100.00%`）以及 **Google Pixel 8 Pro**（`45.83% → 75.00%`）、**Canon EOS R5**（`40.00% → 60.00%`）上均实现大幅改善。

---

## 6. 工程质量与运行验证

- **自动化测试覆盖**：共 **237+ 个离线测试用例全绿**（无需 GPU 与网络），覆盖配置校验、领域模型、工具层单测、46 例融合表驱动测试、图级 4 条黄金路径集成测试、AST 分层依赖检查（28 例）、FastAPI/SSE 端到端冒烟测试与评测指标手算对拍测试；另含 8 个真机 GPU 测试（`-m gpu`）。
- **代码规范**：`ruff check app eval tests scripts` 全量零告警。
- **一键运行方式**（Windows 原生 PowerShell）：
  - 启动 Web 服务与可视化演示：`.\scripts\tasks.ps1 run` → 访问 `http://127.0.0.1:8000/`
  - 独立 CLI 检测：`uv run python -m app.cli detect <image_path> [--deep] [--no-cache]`
  - 全量非 GPU 测试：`.\scripts\tasks.ps1 test`
  - 离线评测与网格扫描：`.\scripts\tasks.ps1 eval ...` / `.\scripts\tasks.ps1 sweep --split dev`

---

## 7. 当前局限性与后续工作（Future Work）

1. **本地检测器高置信误判瓶颈**：在 `dev` 集上仍有部分真实相机照片（如部分 Nikon Z7 / SONY ILCE-7M3 强后期图）被 `Organika/sdxl-detector` 打出 `> 0.97` 从而直接短路误判。这是 `agent`（80.26%）与 `vlm_only`（97.37%）之间主要差距来源。后续可引入轻量多模型投票或 CLIP 线性探针做第二道本地校准。
2. **尚未在冻结 `test` 集运行最终一次验收（T64）**：当前实验数字均来自 `dev` 集（N=152），后续需在冻结的 `test` 集（N=360）上执行最终一次无调参评测并补充典型 Badcase 的 Failure Analysis（T65）。
3. **概率校准与成本精细化**：当前融合分数为启发式加权分，后续可在 `dev` 集上对本地模型增加 Temperature Scaling 概率校准，并在 `.env` 中配置实时百炼 token 单价以输出精确 USD/CNY 单图成本。
4. **扩展能力（P1）**：支持 C2PA 内容凭证（Content Credentials）解析、检测历史分页查询（`GET /api/v1/detections`）及 CPU-only Docker 容器化部署。
