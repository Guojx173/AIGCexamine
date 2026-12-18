# SPEC.md — AIGC 图片鉴伪 Agent（2 周 MVP）

> 版本：v0.2　｜　周期：14 天　｜　硬件：RTX 4060 8GB / CUDA 12.8　｜　开发环境：Windows 原生（PowerShell + uv）　｜　目标：Agent 应用开发实习简历项目
>
> 优先级约定：**P0** = 必做，缺一不可；**P1** = 仅当 Gate 1 提前通过才做；**CUT** = 明确不做，只在 README 的 Future Work 里写一句。
>
> **v0.2 变更**：已把 `ARCHITECTURE.md` §1 的实现决策 A1–A14 与 §12 的已确认决策合并进本文。正文中用 `（A编号）` 标注出处；实现细节（库选型、模块契约）仍以 `ARCHITECTURE.md` 为准。

---

## 1. 目标与成功标准

### 1.1 项目一句话

基于 LangGraph 的“分级路由”鉴伪 Agent：本地确定性工具先行，仅对存疑样本调用云端 VLM；全程 SSE 流式可观测；附离线评测证明“降本多少、掉点多少”。

### 1.2 必须保留的 4 个简历亮点（及对应硬产出）

| 亮点 | 硬产出（面试可演示/可追问） |
|---|---|
| LangGraph 状态机 | 带条件路由 + 并行扇出/汇合 + 异常降级的 StateGraph；graph 可在 CLI 脱离 FastAPI 独立运行 |
| 分级路由降本 | 置信度路由器 + 阈值扫描曲线（VLM 调用率 vs 准确率），阈值在 dev 集选定 |
| SSE 流式追踪 | 节点级 `node_start / node_end / route_decision / final` 事件，页面实时展示 |
| 离线评测 | 一条命令复现的 `local_only / vlm_only / agent` 三方对比表（准确率、延迟 p50/p95、单图成本、VLM 调用率） |

### 1.3 简历量化指标模板（**数字必须来自 test 集实测，禁止编造**）

- 在自建 `N` 张测试集（真实照片 / `K` 种生成器 / 微信式压缩与裁剪扰动）上，分级路由将 VLM 调用率降至 `X%`，单图平均成本较纯 VLM 下降 `Y%`，准确率较纯本地模型 `+/-Z` pt。
- 本地快路径 p50 延迟 `A ms`（4060，FP16），深度路径 p50 `B s`；SSE 首事件 < 200 ms。
- 若 agent 没赢过 baseline：照实写“成本降 `Y%`，准确率损失 `Z` pt（95% CI）”，这同样是合格结果。

---

## 2. 范围裁剪（最重要的一节）

### 2.1 为什么砍：2 周内最容易烂尾的坑

| 坑 | 为什么致命 | 处理 |
|---|---|---|
| **Docker + CUDA** | WSL2 / nvidia-container-toolkit / CUDA 基础镜像 / torch wheel 版本四者对齐，通常吃掉 1.5 到 2 天，且对 Agent 岗位加分极小 | **CUT**。Windows 原生 `uv sync` 后执行 `.\scripts\tasks.ps1 run` 本地启动（A11）；P1 才考虑 CPU-only Dockerfile |
| **React + Vite + AntD** | 状态管理弱；SSE 前端、图片对比、表单会抢后端调试时间 | **CUT**。FastAPI 直接托管单文件 `index.html`（原生 JS + `EventSource`，≤150 行，无构建链）。Streamlit 不选：重跑机制与 SSE 流式不友好 |
| **批量异步队列** | Celery/Redis 引入新基础设施，且与核心亮点无关 | **CUT** |
| **追问对话模式** | 需要会话状态、上下文管理、新的 prompt 与评测；是第二个项目的量 | **CUT** |
| **人工纠错反馈 UI** | 前端 + 后端 + 数据回流闭环，收益低 | **CUT**（SQLite 里留 `feedback` 表即可，不做页面） |
| **ONNX 转换对比** | 导出、算子兼容、数值对齐验证 ≥ 1 天 | **CUT**；FP16 vs FP32 对比（10 行代码）降为 **P1** |
| **PostgreSQL** | 无并发写需求 | **CUT**，只用 SQLite（标准库 `sqlite3`，WAL 模式） |
| **C2PA** | `c2pa-python` 安装/平台问题 + 现实中几乎找不到带凭证的测试样本 | **P1**，`try-import`，失败即跳过；MVP 用“生成器元数据痕迹”替代（见 3.2） |
| **ELA/FFT 参与打分** | 对微信二次压缩图，ELA 噪声大、误导性强；FFT 对现代扩散模型指示性弱 | **P0 但只做“证据可视化”，不计分**（见 D3） |
| **自己训练/微调检测器** | 数据、算力、时间都不够 | **CUT**。只做“选型 + 评测” |
| **评测集收集** | 真正的隐形时间黑洞：找图、清洗、标注、合规 | **P0 但强约束**：并行进行，每天 ≤ 30 分钟，D6 前必须 ≥ 100 张 |
| **LangGraph 过度抽象** | 子图、checkpointer、人机中断等花活不产生简历价值 | **CUT**：只用 StateGraph + 条件边 + 并行扇出 |
| **FastAPI 分层过重** | 不熟，易陷入“架构而非功能” | 采用固定分层目录（见 4.2），**依赖方向单向**，不引入 DI 框架（依赖只靠 `RunContext` 与函数参数注入，A4） |

### 2.2 MVP 功能边界

| 编号 | 功能 | 优先级 |
|---|---|---|
| F1 | 单图上传 → 鉴伪全流程（jpg/png/webp，≤10MB） | P0 |
| F2 | LangGraph：intake → [metadata ∥ local_classifier] → router → 二选一（short_circuit 或 [artifact ∥ vlm]）→ synthesizer | P0 |
| F3 | SSE 节点级事件流 + 单页 UI 展示（节点进度、路由决策、最终结论、ELA/FFT 证据图） | P0 |
| F4 | SHA256 精确去重缓存（命中直接返回） | P0 |
| F5 | SQLite 持久化检测记录（缓存、历史查询共用；评测结果不入库，A7） | P0 |
| F6 | 异常降级（VLM 超时/失败 → 仅本地结论 + `degraded=true`） | P0 |
| F7 | 离线评测：`local_only / vlm_only / agent / agent_no_vlm` + 阈值扫描 + 置信区间 | P0 |
| F8 | pytest：路由 4 条黄金路径 + 融合函数表驱动测试（VLM 用 mock）+ 分层依赖检查 | P0 |
| F9 | `GET /detections` 历史列表 | P1 |
| F10 | FP16 vs FP32 耗时/显存对比表 | P1 |
| F11 | blind vs informed VLM prompt 消融 | P1 |
| F12 | C2PA 读取 | P1 |
| F13 | CPU-only Dockerfile + compose | P1 |

---

## 3. 关键设计决策（同时是面试防守点）

### 3.1 决策清单

**D1　最终裁决由“确定性规则融合”给出，LLM 不拍板。**
VLM 只返回结构化的可疑度与发现项；`fuse()` 是纯函数，可表驱动测试、可在评测里离线复现（A8）。面试问“为什么不让 LLM 综合判断”时，答案是可复现、可解释、可调参、不引入额外幻觉。

**D2　“无 EXIF”不是证据。**
微信/社交平台会剥离 EXIF，缺失 EXIF 对真假均无指示性。元数据只有两类有效信号：

- **硬证据（触发 short_circuit → fake）**：命中生成器痕迹（见 3.2）。
- **软证据（只展示、不计分）**：存在完整相机 EXIF（可伪造，故不能据此判 real）。

**D3　ELA/FFT 只做可视化证据，不进入打分。**
报告中如实标注“ELA 对重压缩图可靠性有限”。评测中不声称其带来准确率提升。

**D4　VLM 默认 `blind` prompt（不喂本地分数）。**
避免锚定效应导致两路误差相关。`informed` 变体作为 P1 消融。

**D5　每图最多 1 次 VLM 调用，报告用模板拼装，不再额外调用 LLM。**
成本上界可算，评测里“单图成本”口径清晰。报告模板是纯函数 `graph/report.py::build_result()`（A13）。

**D6　缓存键 = `sha256 + force_deep + pipeline_version`。**
`pipeline_version = "v{CODE_VERSION}+{hash6}"`（A5）：`CODE_VERSION` 是 `app/__init__.py` 中手动维护的常量；`hash6` 是“路由阈值、融合权重、标签阈值、`LOCAL_MODEL_ID`、`LOCAL_PRECISION`、`VLM_MODEL`、`PROMPT_VERSION`、`prompt_variant`”规范化 JSON 的 sha256 前 6 位。配置一变缓存自动失效；**不使用 git sha**（否则每次提交都让缓存失效），git sha 只记录在评测的 `config.json` 中。

**D7　单 worker + GPU 信号量。**
uvicorn 单进程；模型在 `lifespan` 启动时加载一次；推理放 `asyncio.to_thread`，用 `Semaphore(1)` 串行化 GPU 访问，避免 8GB 显存 OOM 与事件循环阻塞。

**D8　SSE 事件由节点装饰器产生，不依赖 LangGraph 的 stream 模式细节。**
每个节点用 `@traced("node_name")` 包装，通过 `config["configurable"]["ctx"].emit` 注入的回调推送事件（A4：`RunContext` 同时携带 `classifier`、`vlm`、`gpu_sem`、`repo`、`settings`、`use_cache`、`started_perf`）。这样不受 LangGraph 版本间 stream API 变动影响，且同时拿到 start/end/耗时。

**D9　送给本地模型的是原图（由模型自带 preprocessor 处理）；送给 VLM 的是长边缩放到 `VLM_MAX_SIDE`（1024）、JPEG q`VLM_JPEG_Q`（85）的副本。**
前者保留像素级痕迹，后者控成本。

**D10　阈值嵌套约束（A9）。**
配置加载时强制 `0 ≤ ROUTER_LO ≤ LABEL_REAL_LE ≤ LABEL_FAKE_GE ≤ ROUTER_HI ≤ 1`、`ROUTER_LO < ROUTER_HI`、`FUSE_W_LOCAL + FUSE_W_VLM = 1`，不满足则启动失败。含义：“敢跳过 VLM 直接拍板”的门槛必须比“最终贴标签”的门槛更严格，因此 short_circuit 的结论永远不会是 `uncertain`，`fuse()` 可以统一只用 `LABEL_*` 出标签。

### 3.2 生成器元数据痕迹

`tools/metadata.py` 中的 `GENERATOR_TRACE_RULES` 常量表：PNG text key（`parameters` 来自 SD WebUI，`prompt` / `workflow` 来自 ComfyUI 等），以及 EXIF `Software` / `ImageDescription` 中的关键词（Midjourney、DALL·E、Stable Diffusion、Firefly…）。命中时返回 `"png_chunk:parameters"`、`"software:Midjourney"` 这类可读标识。

---

## 4. 架构

### 4.1 流程图

```mermaid
graph TD
    S((START)) --> I["intake: 解码 / 尺寸 / 哈希缓存"]
    I -->|cache_hit| E((END))
    I -->|miss| M[metadata_tool]
    I -->|miss| L[local_classifier]
    M --> R{router}
    L --> R
    R -->|short_circuit| Y[synthesizer]
    R -->|deep| A["artifact_tool: ELA + FFT"]
    R -->|deep| V[vlm_review]
    A --> Y
    V --> Y
    Y --> E
```

### 4.2 目录结构与依赖方向

仓库根目录 = 工作区 `AIGCexamine/`。完整目录与每个文件的职责见 `ARCHITECTURE.md` §2，这里只列骨架：

```
AIGCexamine/
├── pyproject.toml / uv.lock / .python-version   # uv 管理；Python 3.11；依赖精确锁定
├── .env.example                                 # 完整配置项，见 4.3
├── scripts/tasks.ps1                            # 主入口：run / test / eval / sweep / lint（A11）
├── Makefile                                     # 薄封装，仅为 README 读者与 P1 Docker 保留
├── docs/                                        # model_selection / spike_langgraph / failure_analysis
├── app/
│   ├── __init__.py                              # CODE_VERSION 常量（A5）
│   ├── config.py      【叶子】                  # Settings + PipelineConfig + pipeline_version()
│   ├── schemas.py     【叶子】                  # 全部 Pydantic 领域模型 / 事件 / Result（A1）
│   ├── db.py          【叶子】                  # sqlite3 仓储（A3）
│   ├── logging_setup.py
│   ├── main.py        【入口】                  # FastAPI 实例、lifespan、/healthz
│   ├── cli.py         【入口】                  # python -m app.cli detect <img> [--deep]（A2）
│   ├── api/           【层1】                   # routes.py / sse.py / errors.py
│   ├── services/      【层2】                   # detection_service.py（run_detection）/ task_manager.py
│   ├── graph/         【层3】                   # state / context / tracing / nodes / builder / fusion / report
│   ├── tools/         【叶子】                  # metadata / local_classifier / artifacts / images / vlm
│   ├── prompts/                                 # vlm_blind_v1.txt（PROMPT_VERSION 跟文件名走）
│   └── static/index.html
├── eval/                                        # make_manifest / make_perturb / modes / metrics / report / run / sweep
├── tests/                                       # unit / integration / api / gpu
└── data/                                        # gitignore（仅放行 data/eval/manifest.csv）
```

**依赖规则（违反即重构，由 `tests/unit/test_layering.py` 用 AST 扫描强制）**：

1. 方向：入口层（`api/`、`cli.py`、`main.py`）→ `services` → `graph` → 叶子层（`tools/`、`db.py`、`schemas.py`、`config.py`），反向 import 禁止。
2. 叶子层不得 import `fastapi` / `starlette` / `langgraph` / `app.graph` / `app.services` / `app.api`，便于单测与 eval 复用。
3. `graph/fusion.py` 与 `graph/report.py` 是纯函数，不做 IO，只依赖 `schemas`（及纯数据快照，`report.py` 可复用同层纯函数 `fusion.confidence`）。
4. `eval/` 可 import `services`、`graph.fusion`、`tools`，但不能 import `api`。

### 4.3 配置项（`.env`）

完整模板见 `.env.example`；标 ★ 的是 v0.2 新增项（来自 `ARCHITECTURE.md` §8）。

```
LOCAL_MODEL_ID=Organika/sdxl-detector   # T11 选型定案
LOCAL_FAKE_LABEL=artificial             # ★ id2label 中表示“伪造”的标签名，load 时校验
LOCAL_PRECISION=fp16              # fp16|fp32
LOCAL_DEVICE=cuda                 # ★ cuda|cpu
VLM_MODE=mock                     # live|mock|replay|off（off 用于 agent_no_vlm，A6；开发期默认 mock）
VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1   # 阿里云百炼通用兼容端点（专属空间可在本地 .env 覆盖）
VLM_API_KEY=                      # 只写在 .env，不提交
VLM_MODEL=qwen3-vl-plus           # T22 实网验收定案
VLM_JSON_MODE=true                # ★ 是否发送 response_format=json_object；不参与 pipeline_version
VLM_PROMPT_VARIANT=blind          # ★ blind|informed（D4）
PROMPT_VERSION=blind_v1           # ★ 参与 pipeline_version
VLM_PRICE_IN_PER_M=...            # 每百万 token 价格，评测成本口径（README 注明币种）
VLM_PRICE_OUT_PER_M=...
VLM_TIMEOUT_S=30
VLM_MAX_SIDE=1024                 # ★ D9
VLM_JPEG_Q=85                     # ★ D9
ROUTER_HI=0.92                    # 初值，只允许由 dev 扫描结果覆盖
ROUTER_LO=0.08
FUSE_W_LOCAL=0.6                  # 两者之和必须为 1
FUSE_W_VLM=0.4
LABEL_FAKE_GE=0.65                # 受 D10 / A9 约束
LABEL_REAL_LE=0.35
MAX_UPLOAD_MB=10
MAX_IMAGE_SIDE=8000               # ★
DATA_DIR=./data                   # ★ 其余路径都从它派生
TASK_TTL_S=600                    # ★
SSE_PING_S=15                     # ★
LOG_LEVEL=INFO                    # ★
LOG_FORMAT=kv                     # ★ kv|json
```

---

## 5. LangGraph 设计

### 5.1 State 字段定义

按 A1，**全部 Pydantic 领域模型放在叶子模块 `app/schemas.py`**（工具层要返回这些模型，而工具层不能 import graph）；`app/graph/state.py` 只定义 `ForensicState` TypedDict。

```python
# app/schemas.py（节选；另含 Fusion、NodeName 枚举、6 种 SSE 事件 payload、DetectionResult）
from typing import Literal, Optional
from pydantic import BaseModel, Field


class ImageInfo(BaseModel):
    width: int
    height: int
    format: str                       # JPEG / PNG / WEBP
    mode: str
    size_bytes: int


class MetadataResult(BaseModel):
    has_exif: bool
    camera_make_model: Optional[str] = None
    software: Optional[str] = None
    # 命中即为硬证据，例如 "png_chunk:parameters"(SD WebUI)、"png_chunk:prompt"(ComfyUI)、
    # "software:Midjourney" 等；匹配规则集中在 tools/metadata.py 的常量表里
    generator_trace: Optional[str] = None
    c2pa: Optional[Literal["ai_generated", "camera_signed", "absent", "unavailable"]] = None  # P1
    notes: list[str] = Field(default_factory=list)   # 软证据文字，仅展示


class LocalModelResult(BaseModel):
    model_id: str
    fake_prob: float                  # [0,1]，“伪造”类概率；注意：未经校准
    device: str                       # cuda / cpu
    precision: Literal["fp32", "fp16"]
    latency_ms: int


class ArtifactRef(BaseModel):
    kind: Literal["ela_heatmap", "fft_spectrum"]
    path: str                         # 本地文件路径
    url: str                          # /artifacts/{task_id}/ela.png
    note: str                         # 例如 "ELA 对重压缩图可靠性有限"


class VLMFinding(BaseModel):
    category: Literal["lighting", "hands", "text", "texture", "geometry", "other"]
    description: str
    severity: Literal["low", "medium", "high"]


class VLMResult(BaseModel):
    model: str
    prompt_variant: Literal["blind", "informed"]
    suspicion: float                  # [0,1]，越大越像 AI 生成
    findings: list[VLMFinding]
    summary: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class NodeTrace(BaseModel):
    node: str                         # 取值见 NodeName 枚举
    status: Literal["ok", "error", "skipped"]
    started_at: float                 # epoch seconds
    elapsed_ms: int
    error: Optional[str] = None


class Fusion(BaseModel):
    fake_score: float
    label: Literal["real", "fake", "uncertain"]
    degraded: bool
```

```python
# app/graph/state.py
from operator import add
from typing import Annotated, Literal, Optional, TypedDict

from app.schemas import (ArtifactRef, ImageInfo, LocalModelResult,
                         MetadataResult, NodeTrace, VLMResult)


class ForensicState(TypedDict, total=False):
    # ---- 输入（API/CLI 写入，之后只读）----
    task_id: str
    image_path: str
    image_sha256: str
    force_deep: bool
    cfg: dict                         # PipelineConfig.to_dict() 快照，保证可复现

    # ---- intake ----
    image_info: ImageInfo
    cache_hit: bool

    # ---- 快路径（两个并行节点各写各的 key，无冲突）----
    metadata_result: Optional[MetadataResult]
    local_result: Optional[LocalModelResult]

    # ---- router ----
    route: Literal["short_circuit", "deep"]
    route_reason: str                 # 例如 "local fake_prob=0.97 >= hi(0.92)"

    # ---- 深路径（并行；artifacts 用 reducer 追加）----
    artifacts: Annotated[list[ArtifactRef], add]
    vlm_result: Optional[VLMResult]

    # ---- synthesizer（唯一写入者）----
    verdict: Optional[dict]           # 见 6.4 Result schema
    degraded: bool

    # ---- 可观测性（所有节点追加）----
    errors: Annotated[list[dict], add]    # {"node","type","message"}
    trace: Annotated[list[NodeTrace], add]
```

**State 设计规则**

1. 并行节点只写**各自独占**的 key；多节点共写的 key（`errors`、`trace`、`artifacts`）必须带 `Annotated[..., add]` reducer。
2. 工具失败不抛出：节点写入 `errors`，对应结果 key 保持 `None`，由 synthesizer 处理缺失。
3. `verdict` 只由 synthesizer 或 intake（缓存命中时回填，A10）写入。
4. `cfg` 由 `PipelineConfig`（frozen，只含影响结果的字段：`hi / lo / w_local / w_vlm / label_fake_ge / label_real_le / prompt_variant / price_in / price_out`）导出；`fuse()` 拿到的是由它重建的对象。

### 5.2 节点契约

| 节点 | 读 | 写 | 说明 |
|---|---|---|---|
| `intake` | `image_path`, `image_sha256`, `force_deep`, `cfg` | `image_info`, `cache_hit`, （命中时）`verdict` | 仅当 `use_cache=True` 时查 SQLite 缓存（A7）；命中按 A10 回填；API 层已做格式/大小校验 |
| `metadata_tool` | `image_path` | `metadata_result` | Pillow 读 EXIF + PNG text chunks，匹配生成器痕迹表 |
| `local_classifier` | `image_path` | `local_result` | 先取 GPU 信号量再 `to_thread`；FP16；失败则 CPU（fp32）重试一次 |
| `router` | `metadata_result`, `local_result`, `force_deep`, `cfg` | `route`, `route_reason` | 见 5.3；额外发出 `route_decision` 事件（A12） |
| `artifact_tool` | `image_path`, `task_id` | `artifacts` | 生成 ELA 热力图、FFT 频谱图，写入 `data/artifacts/{task_id}/` |
| `vlm_review` | `image_path`, `cfg` | `vlm_result` | 30s 超时；1 次重试（5xx/超时/JSON 非法）；缩放后 base64；`VLM_MODE=off` 时直接返回 `None` 并在 `trace` 标记 `skipped`（A6） |
| `synthesizer` | 以上全部 | `verdict`, `degraded` | 依次调用 `fusion.fuse()` 与 `report.build_result()`（A13） |

### 5.3 路由逻辑（`graph/fusion.py::decide_route`，纯函数便于测试）

```python
def decide_route(meta, local, force_deep, hi, lo) -> tuple[str, str]:
    if meta and meta.generator_trace:
        return "short_circuit", f"metadata hard evidence: {meta.generator_trace}"
    if force_deep:
        return "deep", "user requested deep forensics"
    if local is None:
        return "deep", "local classifier unavailable"
    p = local.fake_prob
    if p >= hi:
        return "short_circuit", f"local fake_prob={p:.2f} >= hi({hi})"
    if p <= lo:
        return "short_circuit", f"local fake_prob={p:.2f} <= lo({lo})"
    return "deep", f"local fake_prob={p:.2f} in ambiguous range ({lo}, {hi})"
```

Builder（`graph/builder.py::build_graph()`，编译一次后复用）中的边：

```python
g.add_conditional_edges(
    "intake",
    lambda s: END if s.get("cache_hit") else ["metadata_tool", "local_classifier"],
    [END, "metadata_tool", "local_classifier"],
)
g.add_edge(["metadata_tool", "local_classifier"], "router")       # 汇合
g.add_conditional_edges(
    "router",
    lambda s: "synthesizer" if s["route"] == "short_circuit" else ["artifact_tool", "vlm_review"],
    ["synthesizer", "artifact_tool", "vlm_review"],
)
g.add_edge(["artifact_tool", "vlm_review"], "synthesizer")        # 汇合
g.add_edge("synthesizer", END)
```

> **T30 spike（已完成，见 `docs/spike_langgraph.md`）**：已在 `langgraph==1.3.0` 下验证“条件边直达 synthesizer”与“并行汇合到 synthesizer”双入边共存、`config["configurable"]["ctx"]` 零拷贝透传及条件边返回 `list` 真实并发扇出全部正常，**正式采用并行方案（不启用 Plan B 串行）**；同时确认两处 `add_conditional_edges` 必须显式传入第 3 个参数目标节点列表（`path_map`），否则 `draw_mermaid()` 静态导出会丢边。

### 5.4 融合与裁决（`graph/fusion.py`，纯函数）

```python
def fuse(meta, local, vlm, route, cfg) -> Fusion:
    # 1) 硬证据
    if meta and meta.generator_trace:
        return Fusion(fake_score=0.99, label="fake", degraded=False)

    # 2) 快路径结论
    if route == "short_circuit":
        score = local.fake_prob
        degraded = False
    else:  # deep
        if local and vlm:
            score = cfg.w_local * local.fake_prob + cfg.w_vlm * vlm.suspicion
            degraded = False
        elif local:                     # VLM 失败或 VLM_MODE=off → 降级
            score, degraded = local.fake_prob, True
        elif vlm:                       # 本地失败 → 降级
            score, degraded = vlm.suspicion, True
        else:                           # 全部失败
            return Fusion(fake_score=0.5, label="uncertain", degraded=True)

    label = ("fake" if score >= cfg.label_fake_ge
             else "real" if score <= cfg.label_real_le
             else "uncertain")
    return Fusion(fake_score=score, label=label, degraded=degraded)
```

- `confidence = max(fake_score, 1 - fake_score)`；文档与 UI 明确标注“**未校准**，不是概率”。
- short_circuit 路径语义上是“`p >= hi → fake`，`p <= lo → real`”。由于 D10（A9）保证 `ROUTER_HI ≥ LABEL_FAKE_GE` 且 `ROUTER_LO ≤ LABEL_REAL_LE`，统一用 `LABEL_*` 出标签与之结果完全相同，因此 `fuse()` 只保留一套标签规则。
- 权重与阈值初值仅为起点，**只允许在 dev 集上调整**。
- `agent_no_vlm` 模式与“VLM 失败”走同一条降级路径，但评测按模式区分统计（A6）。

### 5.5 VLM 输出契约

Prompt（`app/prompts/vlm_blind_v1.txt`）要求仅返回 JSON（无 markdown 围栏），且 prompt 中必须出现“JSON”一词（百炼开启 JSON mode 的前提）：

```json
{
  "suspicion": 0.0,
  "findings": [
    {"category": "lighting|hands|text|texture|geometry|other",
     "description": "…", "severity": "low|medium|high"}
  ],
  "summary": "一两句话"
}
```

- 服务商：阿里云百炼 `qwen3-vl-plus`（原候选 `qwen2.5-vl-72b-instruct` 在专属业务空间未授权返回 403，经 T22 实测定案），OpenAI 兼容协议，openai SDK 设 `max_retries=0`，重试由我们自己控制。
- `VLM_JSON_MODE=true` 时请求带 `response_format={"type":"json_object"}`；若服务端因参数不支持返回 400/422（排除 401/403 鉴权错误），记 warning 后去掉该参数重发一次（不计入重试次数）。
- 兜底逻辑两种模式共用：剥掉可能出现的代码围栏 → 用 `VLMResult` 校验 → 失败时带“请只输出合法 JSON”重试 1 次 → 仍失败抛出 `VLMError`，按 VLM 失败处理（降级）。
- `VLM_MODE=mock`：基于文件 sha256 返回确定性假数据，用于单测与开发（零成本，开发期默认）。
- `VLM_MODE=replay`：读取评测缓存（见 8.3），未命中抛出 `VLMError`（评测中计为降级）。
- `VLM_MODE=off`：不调用 VLM，用于 `agent_no_vlm` 消融（A6）。

### 5.6 异常与降级矩阵

| 故障 | 行为 | 对外表现 |
|---|---|---|
| VLM 超时/限流/非法 JSON（重试后） | `vlm_result=None`，写 `errors` | `degraded=true`，用本地分数裁决 |
| `VLM_MODE=off` | `vlm_result=None`，`trace` 标记 `skipped`，不写 `errors` | 同上，按 `agent_no_vlm` 统计 |
| 本地模型推理异常 | CPU 重试一次；仍失败则 `local_result=None` | router 强制 deep；无 VLM 则 `uncertain` |
| ELA/FFT 失败 | `artifacts` 为空 | 不影响裁决，UI 不展示证据图 |
| metadata 解析失败 | `metadata_result=None` | 不影响裁决 |
| 配置非法（违反 D10） | 启动期 `Settings` 校验失败 | 进程启动即失败并打印明确错误 |
| 模型加载失败（启动期） | 启动即失败并打印明确错误 | `/healthz` 不可达 |
| 上传非法/损坏文件 | API 层直接 4xx | 不创建任务 |
| 图本身崩溃 / 未产生 `verdict` | `run_detection` 发 `error` 事件，DB 写 `status=failed` | SSE 收到 `error` 后关闭 |

---

## 6. FastAPI 接口

### 6.1 端点一览

| 方法 | 路径 | 说明 | 优先级 |
|---|---|---|---|
| POST | `/api/v1/detections` | 上传图片，创建任务，返回 202 | P0 |
| GET | `/api/v1/detections/{task_id}/events` | SSE 事件流 | P0 |
| GET | `/api/v1/detections/{task_id}` | 查询任务状态/结果（先查 TaskManager，再查 DB） | P0 |
| GET | `/api/v1/detections?limit=20&offset=0` | 历史列表 | P1 |
| GET | `/healthz` | `{status, model_id, device, precision, pipeline_version, vlm_mode}` | P0 |
| GET | `/artifacts/{task_id}/{name}.png` | 证据图（StaticFiles，挂载 `data/artifacts`） | P0 |
| GET | `/` | 单页 UI（`static/index.html`） | P0 |

### 6.2 `POST /api/v1/detections`

- `multipart/form-data`：`file`（必填，`image/jpeg`、`image/png`、`image/webp` 之一，≤ `MAX_UPLOAD_MB`），`force_deep`（可选，bool，默认 false）
- 校验顺序：分块读取并流式计数，超过 `MAX_UPLOAD_MB` 立即 413 → MIME 校验（A14：不依赖 `python-magic`；请求头 `Content-Type` 合法，且 Pillow 打开后 `format ∈ {JPEG, PNG, WEBP}`，两者同时满足）→ Pillow `verify()` 实际可解码（verify 之后重新打开再读尺寸）→ 长边 ≤ `MAX_IMAGE_SIDE`（8000px）
- 成功 `202`：

```json
{
  "task_id": "01JXXXXXXXXXXXXXXXXXXXXXXX",
  "status": "queued",
  "events_url": "/api/v1/detections/01JXXXX.../events",
  "result_url": "/api/v1/detections/01JXXXX..."
}
```

- 流程：落盘 `data/uploads/{sha256}.{ext}` → `TaskManager.create()` → `asyncio.create_task(run_detection(...))`（任务对象强引用保存在 `TaskRun.runner` 上）→ 立即返回。缓存命中同样返回 202，事件流里体现。`task_id` 为 ULID（`python-ulid`）。

统一错误体：

```json
{"error": {"code": "UNSUPPORTED_MEDIA_TYPE", "message": "only jpeg/png/webp are supported"}}
```

| HTTP | code |
|---|---|
| 413 | `FILE_TOO_LARGE` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` |
| 422 | `INVALID_IMAGE`（损坏/无法解码/尺寸超限） |
| 404 | `TASK_NOT_FOUND` |
| 500 | `INTERNAL` |

### 6.3 `GET /api/v1/detections/{task_id}/events`（SSE）

- 实现：`sse-starlette`（自带心跳与断连检测），Last-Event-ID 重放逻辑在 `api/sse.py` 中自己实现。
- Headers：`Content-Type: text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`
- 每条事件格式：

```
id: <seq>
event: <type>
data: <json，单行>

```

- **有序且可重放**：`seq` 从 0 单调递增；服务端在内存 `TaskRun.events` 缓冲全部事件；客户端晚连接或断线重连时，带 `Last-Event-ID` 请求头（或 `?last_event_id=`，或从头）即可补齐。任务结束后保留缓冲 `TASK_TTL_S`（10 分钟），过期后结果从 DB 读取。
- **心跳**：每 `SSE_PING_S`（15s）发送注释行 `: ping`。
- **终止**：收到 `final` 或 `error` 后服务端关闭流；未知 task 返回 404 JSON。

事件类型与 payload：

```
event: task_started
data: {"seq":0,"task_id":"01J...","ts":1733650000.123,"image_sha256":"ab12...","force_deep":false,"pipeline_version":"v0.1+8a3f2c"}

event: node_start
data: {"seq":1,"task_id":"01J...","ts":1733650000.150,"node":"local_classifier"}

event: node_end
data: {"seq":2,"task_id":"01J...","ts":1733650000.240,"node":"local_classifier","status":"ok","elapsed_ms":87,"summary":{"fake_prob":0.97,"device":"cuda","precision":"fp16"},"error":null}

event: route_decision
data: {"seq":5,"task_id":"01J...","ts":1733650000.250,"route":"short_circuit","reason":"local fake_prob=0.97 >= hi(0.92)","thresholds":{"hi":0.92,"lo":0.08},"skipped_nodes":["artifact_tool","vlm_review"]}

event: final
data: {"seq":9,"task_id":"01J...","ts":1733650000.300,"result":{ ...见 6.4... }}

event: error
data: {"seq":4,"task_id":"01J...","ts":1733650000.260,"code":"INTERNAL","message":"graph execution failed"}
```

**事件来源**（A12）：

| 事件 | 发出位置 | 时机 |
|---|---|---|
| `task_started` | `run_detection` | 调用图之前（第一个事件，seq=0） |
| `node_start` / `node_end` | `tracing.traced` | 每个节点执行前后 |
| `route_decision` | `router` 节点函数体内部（在 `@traced` 自动发出的 `node_start`/`node_end` 之外额外调用 `emit`） | 路由决策完成后，严格位于 router 的 `node_start` 之后、`node_end` 之前 |
| `final` | `run_detection` | 落库之后；缓存命中时同样发出（`result.cache_hit=true`） |
| `error` | `run_detection` | 图本身崩溃，或没有产生 `verdict` |

CLI 模式下，`emit` 的实现改为在终端打印单行事件。

**节点名枚举**（`schemas.NodeName`，前后端共用，不得随意改）：
`intake`, `metadata_tool`, `local_classifier`, `router`, `artifact_tool`, `vlm_review`, `synthesizer`

`node_end.summary` 约定（供 UI 展示）：

| 节点 | summary 字段 |
|---|---|
| intake | `{"cache_hit":false,"width":..,"height":..,"format":".."}` |
| metadata_tool | `{"has_exif":true,"generator_trace":null}` |
| local_classifier | `{"fake_prob":..,"device":..,"precision":..}` |
| router | `{"route":..,"reason":..}` |
| artifact_tool | `{"artifacts":["ela_heatmap","fft_spectrum"]}` |
| vlm_review | `{"suspicion":..,"n_findings":..,"input_tokens":..,"output_tokens":..}` |
| synthesizer | `{"label":..,"fake_score":..,"degraded":..}` |

事件生成方式（D8，`graph/tracing.py`）：

```python
def traced(name, summarize=None):
    def deco(fn):
        async def wrapper(state, config):
            emit = config["configurable"]["ctx"].emit      # A4：从 RunContext 取
            started_at, t0 = time.time(), time.perf_counter()
            emit("node_start", {"node": name})
            try:
                out = dict(await fn(state, config) or {})
                status, err = "ok", None
            except NodeSkipped as skip_exc:                 # A6：如 VLM_MODE=off 主动跳过，不写 errors
                out, status, err = dict(skip_exc.updates), "skipped", None
            except Exception as e:                          # 工具异常不让图崩溃
                out, status, err = {}, "error", f"{type(e).__name__}: {e}"
                out["errors"] = [{"node": name, "type": type(e).__name__, "message": str(e)}]
            ms = int((time.perf_counter() - t0) * 1000)
            out["trace"] = [NodeTrace(node=name, status=status, started_at=started_at,
                                      elapsed_ms=ms, error=err)]
            emit("node_end", {"node": name, "status": status, "elapsed_ms": ms,
                              "summary": summarize(out) if (status == "ok" and summarize) else {},
                              "error": err})
            return out
        return wrapper
    return deco
```

### 6.4 Result schema（`final.result` 与 `GET /detections/{id}` 的 `result` 完全一致）

对应 `app/schemas.py::DetectionResult`（别名 `Result`），由 `graph/report.py::build_result()` 组装（A13）。

```json
{
  "task_id": "01J...",
  "label": "fake",
  "fake_score": 0.682,
  "confidence": 0.682,
  "route": "deep",
  "route_reason": "local fake_prob=0.55 in ambiguous range (0.08, 0.92)",
  "cache_hit": false,
  "degraded": false,
  "scores": {
    "metadata": {"has_exif": false, "generator_trace": null},
    "local_model": {"model_id": "…", "fake_prob": 0.55, "latency_ms": 87, "precision": "fp16"},
    "vlm": {"model": "…", "suspicion": 0.88, "prompt_variant": "blind"}
  },
  "reasons": [
    {"source": "local_model", "text": "本地检测器给出伪造概率 0.55，处于模糊区间", "weight": 0.6},
    {"source": "vlm", "text": "[hands/high] 右手呈现六指畸形", "weight": 0.4},
    {"source": "metadata", "text": "未发现生成器痕迹；无 EXIF（社交平台常见，不作判据）", "weight": 0}
  ],
  "evidence": [
    {"type": "ela_heatmap", "url": "/artifacts/01J.../ela.png", "note": "ELA 对重压缩图可靠性有限"},
    {"type": "fft_spectrum", "url": "/artifacts/01J.../fft.png", "note": "仅供参考，不参与打分"}
  ],
  "report": "综合结论：疑似 AI 生成（0.68，未校准）。…",
  "cost": {"vlm_calls": 1, "input_tokens": 1450, "output_tokens": 210, "est_cost_usd": 0.0021},
  "timing": {"total_ms": 6420, "per_node_ms": {"intake": 12, "metadata_tool": 5, "local_classifier": 87,
                                               "router": 1, "artifact_tool": 310, "vlm_review": 5900, "synthesizer": 3}},
  "pipeline_version": "v0.1+8a3f2c"
}
```

- `vlm` 在 short_circuit 或失败时为 `null`；`evidence` 在 short_circuit 时为空数组；`est_cost_usd` 在无 VLM 调用时为 0。
- `reasons`：每个来源一条，`weight` 取融合权重，metadata 固定为 0。`timing` 由 `trace` 汇总，保证日志、SSE、结果中的耗时同源。
- **缓存命中回填（A10）**：`task_id` 换成本次 id，`cache_hit=true`，`timing` 用本次实际耗时，`cost` 记为 0；`evidence` 继续指向原任务的证据图 URL（文件永久保留）；`route` / `reasons` / `report` 原样沿用。

---

## 7. 数据层（SQLite）

使用标准库 `sqlite3`（WAL 模式，A3：`db.py` 为叶子基础设施模块，graph 层可直接 import）。每次操作单独开连接，异步上下文中用 `asyncio.to_thread` 包一层。

```sql
CREATE TABLE IF NOT EXISTS detections (
  task_id          TEXT PRIMARY KEY,
  image_sha256     TEXT NOT NULL,
  force_deep       INTEGER NOT NULL,
  pipeline_version TEXT NOT NULL,
  status           TEXT NOT NULL,      -- queued|running|succeeded|failed
  label            TEXT,
  fake_score       REAL,
  route            TEXT,
  degraded         INTEGER,
  result_json      TEXT,
  error            TEXT,
  created_at       REAL NOT NULL,
  finished_at      REAL
);
CREATE INDEX IF NOT EXISTS idx_cache
  ON detections(image_sha256, force_deep, pipeline_version, status);
-- 另预留 feedback 表（只建表，不写接口）
```

- 缓存命中条件：同一 `(image_sha256, force_deep, pipeline_version)` 存在 `status='succeeded'` 且 `degraded=0` 的记录（**降级结果写成 `succeeded` 但带 `degraded=1`，自然不进缓存**）。
- 仓储 `insert` / `update` 统一接收结构化 `result`（`DetectionResult` 或 `dict`），内部以 `json.dumps(payload, ensure_ascii=False)` 序列化写入 `result_json` 列。
- 评测调用 `run_detection(..., use_cache=False)`：不读、不写缓存，也不写 `detections` 表（A7）。

---

## 8. 离线评测规格

### 8.1 数据集

`data/eval/manifest.csv`（**只提交 manifest，不提交图片**）：

| 列 | 含义 |
|---|---|
| `id` | 唯一 ID |
| `path` | 本地路径 |
| `label` | `real` / `fake` |
| `source` | 相机型号 / 生成器（sd15、sdxl、flux、mj…） |
| `group` | `clean` / `jpeg_q70` / `resize_q75` / `crop80` |
| `base_id` | 扰动前的原图 ID |
| `split` | `dev` / `test`（**按 `base_id` 划分**，同一原图的所有扰动版本必须同 split，防止泄漏） |
| `origin_note` | 来源链接/授权备注 |

规模与构成（P0 下限）：

- 原图 ≥ 120 张：真实 ≥ 60（自己手机拍摄 + 公开授权图库）、伪造 ≥ 60 且 ≥ 3 种生成器（本地 SD/SDXL、免费额度的在线生成、公开展示图等）。
- 扰动由 `eval/make_perturb.py` 确定性生成（固定随机种子）：`jpeg_q70`、`resize_q75`（宽高缩至 50% 后 JPEG q75）、`crop80`（中心裁 80%，输出无损 PNG 以解耦有损压缩伪影）。
- 划分 `dev:test = 3:7`。dev 用于选阈值/权重/改 prompt；**test 冻结，最终只跑一次**，记录 git sha。
- 可选加分（有就用，不强求）：5 到 10 张真实经微信发送再保存的图，单独 `group=wechat_real`。

### 8.2 对比模式

| 模式 | 定义 |
|---|---|
| `local_only` | 本地分类器，`fake_prob >= 0.5 → fake`，无 uncertain |
| `vlm_only` | 全部图片走 VLM（blind prompt），`suspicion >= 0.5 → fake` |
| `agent` | 完整 LangGraph（`force_deep=false`），按 `ROUTER_HI/LO` 路由 |
| `agent_no_vlm`（P0 消融） | 完整图但 `VLM_MODE=off`（A6），验证“VLM 的边际收益” |

### 8.3 VLM 响应缓存（评测的关键省钱技巧）

- 缓存路径：`data/eval/vlm_cache/{sha256}_{prompt_variant}_{model}.json`，内容含完整 VLM 响应与 token 用量、原始 latency，由 `RecordingVLM` 录制。
- 流程：**先跑一次 `eval.run --vlm live --modes vlm_only`，再用 `agent --force-deep-all` 补齐缓存**（约 `N` 次 API 调用），此后阈值扫描、权重调整、融合改动全部 `--vlm replay` 零成本。
- 回放模式下延迟取缓存中记录的 `latency_ms`，deep 路径延迟 = intake + max(metadata, local) + router + max(artifact, vlm_recorded) + synthesizer，报告中标注 `latency: recorded`。

### 8.4 指标与输出

命令（Windows 下统一 `uv run`，或 `.\scripts\tasks.ps1 eval` / `sweep`）：

```powershell
uv run python -m eval.run   --manifest data/eval/manifest.csv --split dev  --modes local_only,vlm_only,agent,agent_no_vlm
uv run python -m eval.sweep --split dev          # 输出 sweep.csv + pareto.png
uv run python -m eval.run   --split test --modes local_only,vlm_only,agent,agent_no_vlm   # 最终一次
```

- `eval.sweep` **离线回放**（A8）：读取 `per_sample.jsonl` 中记下的 `local_fake_prob` / `vlm_suspicion` / `generator_trace`，直接调用纯函数 `decide_route()` 与 `fuse()` 重算，不重跑图。
- **test 冻结**：`--split test` 首次运行生成 `data/eval/.test_lock`；已存在且未加 `--i-know` 时拒绝运行。

输出 `eval/results/<timestamp>/`：`summary.md`、`per_sample.jsonl`、`sweep.csv`、`pareto.png`、`config.json`（含 git sha（dirty 时警告）、`pipeline_version`、完整 `PipelineConfig`、split、modes、时间戳）。

`per_sample.jsonl` 每行：`id`、`label`、`group`、`source`、`split`、`mode`、`pred`、`fake_score`、`route`、`degraded`、`local_fake_prob`、`vlm_suspicion`、`generator_trace`、`latency_ms`、`latency_kind`（`measured` / `recorded`）、`in_tokens`、`out_tokens`、`cost_usd`。

`summary.md` 必含：

| 指标 | 说明 |
|---|---|
| Accuracy / Precision / Recall / F1（fake 为正类） | 对 `uncertain`：单列 **abstain rate**，并给出“仅已判定样本准确率”与“uncertain 计错”两种口径 |
| 95% Wilson 置信区间 | N 约 100 到 200 时区间很宽，**差异 < 3pt 不得宣称“更好”** |
| 延迟 p50 / p95 | 分路径（short_circuit / deep）和整体 |
| VLM 调用率 | `agent` 下实际走 VLM 的比例 |
| 单图平均成本（USD） | `Σ(in_tokens×price_in + out_tokens×price_out)/N`；相对 `vlm_only` 的降幅 |
| 分组明细 | 按 `group`（clean / 压缩 / 裁剪）和 `source`（生成器）拆分 |
| 阈值扫描 | `lo ∈ {0.02,0.05,0.08,0.15,0.25}` × `hi ∈ {0.75,0.85,0.92,0.97}`，画 VLM 调用率—准确率 Pareto 图，标出选定点（网格全部满足 D10） |

### 8.5 结果解读规则（防止自欺）

1. 阈值、权重、prompt 只在 dev 上调。
2. test 上的数字无论好坏都照实写进 README。
3. 若本地检测器在压缩/新生成器上“高置信但错误”，这是重要发现，单独列一节“Failure Analysis”，附 ≥ 5 个典型 badcase 截图——这比单纯的高分更能说服面试官。

---

## 9. 时间表与阶段验收

> **总原则**：D8 晚必须完成 Gate 1（端到端可演示）；之后全部时间用于评测与打磨，不再加功能。评测集收集从 D1 起并行，每日 ≤ 30 分钟，D6 前 ≥ 100 张原图。任务级拆分与依赖见 `PROGRESS.md`。

### Phase 0（D1–D3）：骨架、环境、本地模型 spike、LangGraph spike

**产出**：仓库骨架（含 `scripts/tasks.ps1`）、`config.py` / `schemas.py`、`uv` 环境、GPU 推理跑通、本地检测器选型、LangGraph 并行汇合 spike 结论。

- 候选模型：从 Hugging Face 选 2 到 3 个体量适中的 AIGC 图像检测 checkpoint（需核对许可证、输入尺寸、类别标签顺序——**务必用 `id2label` 显式确认哪个标签是“伪造”类**，写入 `LOCAL_FAKE_LABEL`）。torch 的 CUDA 12.8 版本按 pytorch.org 当前指引安装（Windows cu128 wheel，经 `pytorch-cu128` 显式索引），装好后精确锁定。
- 用 20 到 30 张自备图（真实 + 生成）做烟雾测试，选最稳的一个，**不做任何微调**。

**验收**

- [ ] `uv run python -m app.tools.local_classifier sample.jpg` 输出 `fake_prob`、`device=cuda`
- [ ] 预热后单图推理 p50 < 300 ms；峰值显存 < 4 GB（`torch.cuda.max_memory_allocated` 记录）
- [ ] 烟雾测试 20+ 张记录在 `docs/model_selection.md`（选了哪个模型、为什么）
- [ ] T30 spike（D2–D3）：`docs/spike_langgraph.md` 给出“并行”或“Plan B 串行”的结论与证据
- **Plan B**：所有候选在烟雾测试上都近似随机（准确率 < 65% 或恒定输出）→ 不要继续换模型，如实记录“开源检测器泛化差”，路由策略改为更依赖 VLM（这正是 Agent 的动机）；最后手段是 CLIP 特征 + 逻辑回归的线性探针（≤ 0.5 天）。

### Phase 1（D3–D4）：工具 + mock VLM + 数据脚本

**产出**：`images.py`、`metadata.py`、`artifacts.py`、`vlm.py`（Live / Mock / Replay / Off + Recording）、`eval/make_manifest.py` 与 `make_perturb.py`、`tests/conftest.py` 与 `test_layering.py`。

**验收**

- [ ] `metadata`：对 SD WebUI 的 PNG（含 `parameters` chunk）返回 `generator_trace`；对手机原图返回相机型号；对无 EXIF 图 `generator_trace=None` 且不报错
- [ ] `artifacts`：对任一图生成 `ela.png`、`fft.png`；对 1×1、超大图、灰度图、带 alpha 的 PNG 均不崩溃
- [ ] `vlm`：live 模式返回合法 `VLMResult`（JSON mode 开/关各验证一次）；故意断网/超时 → 1 次重试后抛出可被节点捕获的 `VLMError`；mock 模式对同一输入输出确定
- [ ] pytest：上述 4 类用例 + 分层依赖检查通过（≥ 12 个测试，无需 GPU 与网络）
- [ ] 数据集：原图 ≥ 80 张，manifest 脚本可运行

### Phase 2（D5–D6）：LangGraph 图 + CLI

**产出**：`state.py`、`context.py`、`tracing.py`、`nodes.py`、`builder.py`、`fusion.py`、`report.py`、`db.py`、`services/detection_service.py::run_detection()`；`uv run python -m app.cli detect <img> [--deep] [--no-cache]`。

**验收**

- [ ] `builder.py` 按 T30 spike 结论连边（并行或 Plan B）
- [ ] CLI 对四类样本走通对应路径，并打印 route 与 reason：① SD PNG（元数据硬证据 → short_circuit）② 高置信本地分数 → short_circuit ③ 模糊区间 → deep ④ `--deep` → deep
- [ ] 断开 VLM（live 模式下 `VLM_API_KEY` 置空）：仍产出结果，`degraded=true`
- [ ] 重复检测同一图：第二次 `cache_hit=true`，耗时 < 100 ms
- [ ] pytest：`decide_route` 与 `fuse` 表驱动测试 ≥ 15 个用例；图级黄金路径测试 4 个（用 `FakeClassifier` 注入本地分数 + `MockVLM`）+ VLM 降级 + 缓存命中全绿
- [ ] 评测集原图 ≥ 100 张

### Phase 3（D7–D8）：FastAPI + SSE + SQLite + 单页 UI

**产出**：`main.py`、`api/routes.py`、`api/sse.py`、`api/errors.py`、`services/task_manager.py`、`logging_setup.py`、`static/index.html`。

**验收（Gate 1）**

- [ ] `curl -F file=@x.jpg localhost:8000/api/v1/detections` 返回 202 与 `task_id`
- [ ] `curl -N .../events` 在 200 ms 内收到 `task_started`，随后按序收到各节点 `node_start/node_end`，最后 `final`；`seq` 连续无缺漏
- [ ] 中途断开并带 `Last-Event-ID` 重连，补齐缺失事件
- [ ] 非图片/损坏/超限文件返回 415/422/413，不产生任务
- [ ] 连续并发提交 5 张图不 OOM、不死锁（GPU 信号量生效）
- [ ] 页面能：上传 → 实时看到节点进度与路由决策 → 看到结论、reasons、ELA/FFT 对比图（原图与证据图并排即可）
- [ ] `GET /healthz` 返回模型 ID、设备、`pipeline_version`
- [ ] 全流程录一段 ≤ 60 秒演示 GIF 放 README
- **Gate 1 未过的处理**：前端砍成“Swagger + curl”，**不延期**，进入 Phase 4。

### Phase 4（D9–D11）：离线评测

**产出**：`eval/modes.py`、`eval/metrics.py`、`eval/report.py`、`eval/run.py`、`eval/sweep.py`、结果目录、`docs/failure_analysis.md`。

**验收**

- [ ] D9：`local_only / vlm_only` 在 dev 上跑通，VLM 缓存填满；replay 再跑一遍 API 调用为 0
- [ ] D10：`agent` 与 `agent_no_vlm` 回放跑通；`sweep.csv` 与 `pareto.png` 生成；在 dev 上选定 `ROUTER_HI/LO` 与融合权重，写入 `.env.example`
- [ ] D11：test 冻结跑一次（生成 `.test_lock`），`summary.md` 含 8.4 全部指标与置信区间；单命令可复现（README 给出命令）
- [ ] Failure Analysis ≥ 5 个 badcase 及原因假设
- **D11 晚若 test 跑不出来**：使用 dev 结果并在 README 如实标注“未在冻结 test 上验证”。

### Phase 5（D12–D13）：打磨与文档

**验收**

- [ ] `.\scripts\tasks.ps1 test` 一键全绿（等价 `uv run pytest -m "not gpu"`）；`.\scripts\tasks.ps1 run` 一键启动；新机器（Windows 原生）按 README 15 分钟内能跑起来
- [ ] README：架构图（Mermaid）、LangGraph 流程图、评测结果表与 Pareto 图、局限性（本地检测器对新生成器/压缩图的泛化问题、ELA 的局限、置信度未校准、评测集规模小）、Future Work（Docker/ONNX/批量/追问/反馈）
- [ ] 结构化日志：每个任务以 `task_id` 串联各节点耗时
- [ ] P1 按序择做（任一项不得超过半天）：F10 FP16 对比 → F11 prompt 消融 → F9 历史列表 → F13 CPU Dockerfile → F12 C2PA
- [ ] 面试演示脚本（见 10.2）与 3 分钟讲稿

### D14：缓冲

仅修 bug、补 README、模拟面试。**禁止开新功能。**

---

## 10. 风险与应对

### 10.1 风险表

| 风险 | 概率 | 影响 | 应对 |
|---|---|---|---|
| 开源检测器泛化差（新生成器/压缩） | 高 | 中 | 这是项目动机；做 Failure Analysis；路由阈值保守化 |
| LangGraph 并行汇合行为与预期不符 | 中 | 低 | T30 spike 提前到 D2–D3；Plan B 串行，只改 `builder.py` |
| VLM 返回非 JSON/限流 | 中 | 中 | JSON mode + 剥围栏 + 1 次纠正重试 + 降级；开发期 mock、评测期 replay，不依赖 live |
| 评测集收集拖延 | 高 | 高 | 并行、时间盒、D6 检查点；原图下限 120，扰动自动倍增 |
| API 成本失控 | 低 | 中 | 缓存 + replay + 长边 1024 缩放 + 每图 ≤ 1 次调用 |
| 8GB 显存 OOM | 低 | 中 | 单模型常驻、FP16、GPU 信号量、上传尺寸限制 |
| Windows 环境差异（编码、路径） | 中 | 低 | 一律 `pathlib`；文本文件显式 `encoding="utf-8"`；命令入口统一 `scripts/tasks.ps1` |
| 范围蔓延 | 高 | 高 | 本文件第 2 章为准；新想法一律写入 README Future Work |

### 10.2 面试必答题（实现时就要能回答）

1. 为什么用规则融合而不是让 LLM 直接下结论？（D1）
2. 阈值 0.92/0.08 怎么来的？有没有证据？（dev 集扫描 + Pareto 图；D10 嵌套约束）
3. 本地模型“高置信但错”会被短路放过，怎么评估这个风险？（分组明细 + Failure Analysis）
4. 微信压缩后效果如何？（`group` 拆分结果；EXIF 缺失不作判据）
5. ELA/FFT 对准确率有帮助吗？（不计分，仅可视化；如实说明局限）
6. VLM 本身也不擅长鉴伪，它的价值在哪？（`agent_no_vlm` 消融 + 语义缺陷的可解释证据）
7. 并发与 GPU 如何保护？（信号量 + to_thread + 单 worker）
8. 降级怎么保证“服务不挂”？（5.6 矩阵 + 降级结果不入缓存）
9. SSE 断线怎么办？（seq + Last-Event-ID + 缓冲重放）
10. 评测规模小，结论可信吗？（Wilson 区间 + 冻结 test + 差异 < 3pt 不下结论）

---

## 11. Definition of Done（项目整体）

- [ ] Gate 1 通过且 README 内有演示 GIF
- [ ] `.\scripts\tasks.ps1 test` 全绿；`uv run python -m eval.run --split test` 可复现 `summary.md`
- [ ] README 中所有量化数字均可在 `eval/results/` 里找到出处
- [ ] 能在 5 分钟内口头讲清：状态机、路由依据、降级策略、评测设计与局限
