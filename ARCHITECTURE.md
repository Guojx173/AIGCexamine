# ARCHITECTURE.md — AIGC 图片鉴伪 Agent

> 与 `SPEC.md v0.2` 配套的实现层细化文档。**SPEC 是唯一需求来源**；本文只回答"代码放在哪、用什么库、模块之间怎么接起来"。
> §1 的 `A1…A14` 最初是对 SPEC v0.1 的修正与补充，**现已全部合并进 SPEC v0.2**（SPEC 正文以 `（A编号）` 标注出处）。§1 保留为决策日志，便于追溯"为什么这样设计"；若两份文档出现不一致，以 SPEC v0.2 + 本文 §12 为准，并同步修正另一方。
> 仓库根目录 = 当前工作区 `AIGCexamine/`。
> 文档内 Mermaid 图只使用 `graph` / `sequenceDiagram` 的基础语法（不用 `flowchart`、带 id 的 `subgraph`、带引号的边标签），以兼容 Typora / Obsidian 内置的旧版 Mermaid。

---

## 1. 对 SPEC 的修正与补充（实现决策）

| 编号 | 问题（SPEC v0.1 原文位置） | 决策（v0.2 已合并） |
|---|---|---|
| **A1** | 5.1 把 `MetadataResult` 等 Pydantic 模型放在 `graph/state.py`，但 4.2 规定 `tools/` 不能 import graph，而工具本身就要返回这些模型，两条规则冲突 | 新增叶子模块 **`app/schemas.py`**，放全部领域模型（`ImageInfo` / `MetadataResult` / `LocalModelResult` / `ArtifactRef` / `VLMFinding` / `VLMResult` / `NodeTrace` / `Fusion` / 事件与结果 schema）。`graph/state.py` 只定义 `ForensicState` TypedDict，模型从 `schemas` 引入 |
| **A2** | Phase 2 要求有 `python -m app.cli`，但 4.2 目录里没有 `cli.py`；CLI 与 API 都要"跑图、查缓存、落库" | 新增 **`app/cli.py`**，它和 `api/` 同属入口层。"跑一次检测"的核心函数 `run_detection()` 放进 `services/detection_service.py`，CLI 与 API 共用；`task_manager.py`（事件缓冲）只给 API 用 |
| **A3** | `intake` 节点（graph 层）要查 SQLite 缓存，但 `db.py` 处于哪一层没写 | 把 `db.py` 定为与 `tools/` 同级的**叶子基础设施模块**：不能 import FastAPI / LangGraph / services；graph 层可以 import 它 |
| **A4** | 模型实例、GPU 信号量、VLM 客户端怎么交给节点使用没写（D7/D8 只说了 `emit`） | 新增 **`graph/context.py`**，定义 `RunContext` dataclass（含 `emit`、`classifier`、`vlm`、`gpu_sem`、`repo`、`settings`、`use_cache`、`started_perf`），通过 `config["configurable"]["ctx"]` 注入。`main.py` 的 lifespan 和 `cli.py` 各构造一份。测试时直接塞 fake 实现 |
| **A5** | 6.4 / 7 用到 `pipeline_version`，但没写怎么计算 | `pipeline_version = "v{CODE_VERSION}+{hash6}"`。`CODE_VERSION` 是 `app/__init__.py` 里手动维护的常量；`hash6` = sha256(规范化 JSON：路由阈值、融合权重、标签阈值、`LOCAL_MODEL_ID`、`LOCAL_PRECISION`、`VLM_MODEL`、`PROMPT_VERSION`、`prompt_variant`) 的前 6 位。**不用 git sha**，否则每次提交都会让缓存失效；git sha 只记录在评测的 `config.json` 里 |
| **A6** | 8.2 的 `agent_no_vlm` 需要关掉 VLM，但 `VLM_MODE` 只有 live/mock/replay 三个值 | `VLM_MODE` 加一个值 **`off`**：`vlm_review` 直接返回 `vlm_result=None`，并在 `trace` 里标记 `skipped`（不计入 `errors`）。之后的融合逻辑和"VLM 失败"走同一条路径，但评测按模式区分统计 |
| **A7** | 评测要测延迟，命中缓存会让数字失真 | `run_detection(..., use_cache=False)`：评测时不读缓存也不写缓存，评测结果也不进 `detections` 表 |
| **A8** | 8.4 要扫 20 组阈值，每组都重跑图太慢 | **`sweep.py` 用离线方式回放**：读取 `per_sample.jsonl` 中记下的 `local.fake_prob` / `vlm.suspicion` / `generator_trace`，直接调用纯函数 `decide_route()` 和 `fuse()` 重算。这也是 D1"融合必须是纯函数"在工程上的回报 |
| **A9** | 5.4 规定 short_circuit 时用 `ROUTER_HI/LO` 出标签，但示例 `fuse()` 统一用了 `LABEL_*` | 在配置校验里强制 **`ROUTER_HI ≥ LABEL_FAKE_GE` 且 `ROUTER_LO ≤ LABEL_REAL_LE`**（同时要求 `LABEL_REAL_LE ≤ LABEL_FAKE_GE`），即四个阈值内外嵌套。满足这个约束时两种写法结果相同，`fuse()` 就可以统一用 `LABEL_*`；也保证 short_circuit 的结论永远不会是 `uncertain`。sweep 的网格（hi ≥ 0.75，lo ≤ 0.25）都满足。SPEC v0.2 记为 **D10** |
| **A10** | 缓存命中时，`intake` 回填的 `verdict` 里有些字段该怎么处理没写 | 回填时：`task_id` 换成本次的 id，`cache_hit=true`，`timing` 用本次实际耗时；`cost` 记为 0（本次没有调用 VLM）；`evidence` 继续指向原任务的证据图 URL（文件永久保留）。`route` / `reasons` / `report` 原样沿用 |
| **A11** | SPEC 用的是 `make run`，但开发机是 Windows | **已确认在 Windows 原生开发**（见 §12）。所有命令都写成 `uv run …`；**`scripts/tasks.ps1` 是主入口**（`run` / `test` / `eval` / `sweep` / `lint`）；`Makefile` 只为 README 读者和 P1 的 Docker 保留，作为薄封装，不保证在本机可用 |
| **A12** | `route_decision`、`task_started`、`final`、`error` 这几种事件由谁发出没写（D8 只覆盖 node_start/node_end） | 事件来源见 §7.2：`route_decision` 由 `@traced` 包装的 `router` 节点在函数体内部额外调用 `emit` 发出（严格位于 `node_start` 之后、`node_end` 之前）；`task_started` / `final` / `error` 由 `run_detection()` 发 |
| **A13** | 报告模板放在哪没写 | 新增 **`graph/report.py`**（纯函数），把 state 组装成 6.4 的 Result dict，包括 `reasons` / `report` / `cost` / `timing`。`synthesizer` 依次调用 `fuse()` 和 `build_result()` |
| **A14** | 6.2 要求"MIME 校验" | 不依赖 `python-magic`（Windows 上要装 libmagic，比较麻烦）。做法：先检查请求头 `Content-Type`，再用 Pillow 打开后检查 `format ∈ {JPEG, PNG, WEBP}`，两者都满足才算通过 |

---

## 2. 目录结构

```
AIGCexamine/
├── SPEC.md                         # 需求（只读）
├── ARCHITECTURE.md                 # 本文
├── PROGRESS.md                     # 开发清单
├── README.md                       # Phase 5 产出
├── pyproject.toml                  # uv；Python 3.11；依赖精确锁定，见 §4
├── uv.lock
├── .python-version                 # 3.11
├── .env.example                    # 完整配置项，见 §8
├── .gitignore                      # data/* 但放行 data/eval/manifest.csv
├── Makefile                        # 薄封装，非主入口（A11）
├── scripts/
│   └── tasks.ps1                   # 主入口：.\scripts\tasks.ps1 run|test|eval|sweep|lint（A11）
├── docs/
│   ├── model_selection.md          # Phase 0 选型记录：候选、许可证、标签顺序、烟雾测试结果
│   ├── spike_langgraph.md          # T30 并行汇合 spike 结论
│   ├── vlm_live_verification.md    # T22 百炼实网双模式（JSON mode 开/关）验收记录
│   └── failure_analysis.md         # Phase 4 badcase（含截图，图片放 docs/img/）
├── app/
│   ├── __init__.py                 # CODE_VERSION 常量
│   ├── config.py                   # Settings(pydantic-settings) + PipelineConfig 快照 + pipeline_version()
│   ├── schemas.py                  # 【叶子】全部 Pydantic 领域模型/事件/结果 schema（A1）
│   ├── db.py                       # 【叶子】sqlite3 仓储：DetectionRepository + init/find_cached/insert/update/get/list（A3）
│   ├── logging_setup.py            # 【叶子】结构化日志 + task_id contextvar
│   ├── main.py                     # FastAPI 实例、lifespan、静态挂载、/healthz
│   ├── cli.py                      # python -m app.cli detect <img> [--deep] [--no-cache]（A2）
│   ├── api/                        # 【层1】参数校验 → 调 service → 返回 / SSE
│   │   ├── routes.py               # POST/GET detections、统一错误体
│   │   ├── errors.py               # APIError + 异常处理器（code→HTTP 映射）
│   │   └── sse.py                  # 事件流：Last-Event-ID 重放、心跳、终止
│   ├── services/                   # 【层2】编排：缓存、落库、任务生命周期
│   │   ├── detection_service.py    # run_detection()：CLI/API 共用核心
│   │   └── task_manager.py         # TaskRun：事件缓冲、seq、订阅、TTL 清理
│   ├── graph/                      # 【层3】LangGraph
│   │   ├── state.py                # ForensicState TypedDict（只放 TypedDict）
│   │   ├── context.py              # RunContext：emit/classifier/vlm/gpu_sem/repo/settings/use_cache/started_perf（A4）
│   │   ├── tracing.py              # @traced 装饰器 + NodeSkipped 控制流（D8 / A6）
│   │   ├── nodes.py                # 7 个节点
│   │   ├── builder.py              # build_graph()，编译后的图可复用
│   │   ├── fusion.py               # 纯函数：decide_route() / fuse() / confidence()
│   │   └── report.py               # 纯函数：build_result() → 6.4 Result（A13）
│   ├── tools/                      # 【层4】无框架依赖的确定性工具
│   │   ├── metadata.py             # EXIF + PNG text chunk + GENERATOR_TRACE_RULES 常量表
│   │   ├── local_classifier.py     # LocalClassifier(load/predict) + __main__ 烟雾入口
│   │   ├── artifacts.py            # ELA / FFT 生成 PNG
│   │   ├── images.py               # 安全解码、长边缩放、JPEG 重编码、sha256（共用工具函数）
│   │   └── vlm.py                  # VLMClient 协议 + Live / Mock / Replay / Off + 录制缓存
│   ├── prompts/
│   │   └── vlm_blind_v1.txt        # prompt 文本独立成文件，PROMPT_VERSION 跟文件名走
│   └── static/
│       └── index.html              # 原生 JS + EventSource，≤150 行
├── eval/
│   ├── __init__.py
│   ├── make_manifest.py            # 扫描目录 → manifest.csv（按 base_id 分 split，固定种子）
│   ├── make_perturb.py             # jpeg_q70 / resize_q75 / crop80，确定性
│   ├── modes.py                    # local_only / vlm_only / agent / agent_no_vlm 运行器
│   ├── metrics.py                  # 准确率等指标、Wilson CI、p50/p95、成本、分组
│   ├── report.py                   # summary.md 渲染
│   ├── run.py                      # python -m eval.run
│   ├── sweep.py                    # python -m eval.sweep（离线回放，A8）
│   └── results/<timestamp>/        # summary.md / per_sample.jsonl / sweep.csv / pareto.png / config.json
├── tests/
│   ├── conftest.py                 # 程序化生成测试图、fake classifier、mock VLM、临时 DB
│   ├── fixtures/                   # 少量无法程序化生成的样本（如真实相机 EXIF jpg，小于 50KB）
│   ├── unit/
│   │   ├── test_config.py
│   │   ├── test_schemas.py
│   │   ├── test_db.py
│   │   ├── test_metadata.py
│   │   ├── test_artifacts.py
│   │   ├── test_vlm.py
│   │   ├── test_images.py
│   │   ├── test_fusion.py          # decide_route + fuse + confidence 表驱动（≥15 例）
│   │   ├── test_fusion_report.py   # report.build_result + build_timing + 纯函数零 IO
│   │   ├── test_tracing.py         # RunContext + @traced + NodeSkipped
│   │   ├── test_nodes.py           # 7 个节点契约、写 key 清单、信号量、route_decision、A10 回填
│   │   ├── test_builder.py         # 图编译、Mermaid 12 条边导出、快/深/缓存三条链路执行
│   │   ├── test_detection_service.py # run_detection 事件时序、落库、A7 缓存开关与图崩溃降级
│   │   ├── test_cli.py             # CLI 四类路径、空 Key live 降级、二次命中缓存 < 100ms、--no-cache
│   │   ├── test_make_perturb.py
│   │   ├── test_make_manifest.py
│   │   ├── test_task_manager.py
│   │   └── test_layering.py        # AST 扫描 import，强制依赖方向
│   ├── integration/
│   │   ├── test_graph_paths.py     # 4 条黄金路径 + 降级 + 缓存命中
│   │   └── test_eval_metrics.py
│   ├── api/
│   │   ├── test_upload.py          # 202 / 413 / 415 / 422
│   │   └── test_sse.py             # 顺序、seq 连续、Last-Event-ID 重放、并发 5
│   └── gpu/
│       └── test_local_classifier_gpu.py   # @pytest.mark.gpu，默认跳过
└── data/                           # gitignore
    ├── app.db
    ├── uploads/{sha256}.{ext}
    ├── artifacts/{task_id}/ela.png | fft.png
    └── eval/
        ├── manifest.csv            # 唯一提交到 git 的数据文件
        ├── raw/{smoke,ext}/{real,ai}/…   # 原图及子集 manifest.csv
        ├── perturbed/{group}/…     # 扰动图
        └── vlm_cache/{sha256}_{variant}_{model}.json
```

---

## 3. 分层与依赖规则

```mermaid
graph TD
    subgraph EntryLayer
        API["入口层: api/ (routes, sse, errors)"]
        CLI["入口层: cli.py"]
        MAIN["入口层: main.py (lifespan)"]
    end
    subgraph ServicesLayer
        DS["services: detection_service"]
        TM["services: task_manager"]
    end
    subgraph GraphLayer
        B["graph: builder / nodes / tracing"]
        F["graph: fusion / report (纯函数)"]
        C["graph: context / state"]
    end
    subgraph LeafLayer
        T["叶子: tools/*"]
        DB["叶子: db.py"]
        SC["叶子: schemas.py"]
        CFG["叶子: config.py"]
    end
    EV["eval/*"]

    API --> DS
    API --> TM
    CLI --> DS
    MAIN --> DS
    MAIN --> TM
    DS --> B
    B --> F
    B --> C
    B --> T
    B --> DB
    DS --> DB
    EV --> DS
    EV --> F
    EV --> T
    T --> SC
    DB --> SC
    F --> SC
```

**规则**（由 `tests/unit/test_layering.py` 用 AST 检查 import 来强制执行，不额外引入 import-linter）：

1. 依赖方向：入口层 → `services` → `graph` → 叶子层，禁止反向 import。
2. `tools/`、`db.py`、`schemas.py`、`config.py`、`logging_setup.py` 不能 import `fastapi` / `starlette` / `langgraph` / `app.graph` / `app.services` / `app.api`。
3. `graph/fusion.py` 和 `graph/report.py` 不做 IO（不 import `db`、`tools`、`os`、`pathlib`、`io` 等），只依赖 `schemas`（及纯数据快照，`report.py` 可复用同层纯函数 `fusion.confidence`）。
4. `eval/` 可以 import `services`、`graph.fusion`、`tools`，但不能 import `api`。
5. 不引入 DI 框架；依赖注入只靠 `RunContext`（A4）和函数参数。

---

## 4. 技术栈明细

| 领域 | 选型 | 版本策略 | 理由 / 被否方案 |
|---|---|---|---|
| 语言 | Python 3.11 | `.python-version` 固定 | SPEC 指定；torch / transformers 对它支持最成熟 |
| 包管理 | uv | 提交 `uv.lock` | SPEC 指定。torch 通过 `[[tool.uv.index]]` 配置名为 `pytorch-cu128` 的显式索引（`https://download.pytorch.org/whl/cu128`，`explicit = true`），再在 `[tool.uv.sources]` 里把 `torch` / `torchvision` 绑定到这个索引（T10 已启用并锁定） |
| 深度学习 | torch + torchvision（cu128） | `==` 精确锁定 | 4060 + CUDA 12.8；Windows 原生 cu128 wheel（`2.11.0+cu128` / `0.26.0+cu128`） |
| 本地检测器 | transformers `AutoModelForImageClassification` + `AutoImageProcessor` | 精确锁定 | 模型自带的 preprocessor 负责处理原图（D9）；**`id2label` 要显式映射到 fake 类下标**，不靠"下标 1 就是 fake"的假设 |
| Agent 框架 | langgraph | **`==` 精确锁定**（T00 已锁定 `1.3.0`） | 只用 `StateGraph` + 条件边 + 并行扇出 / 汇合；不用 checkpointer、子图、interrupt |
| Web | FastAPI + uvicorn | 精确锁定 | 单 worker（D7）；Windows 下 `uvicorn[standard]` 会自动跳过 uvloop |
| 上传解析 | python-multipart | — | FastAPI 的 `UploadFile` 依赖它 |
| SSE | **sse-starlette** | 精确锁定 | 自带心跳（`ping=15`，以注释行形式发送）和断连检测；`id` / `event` / `data` 由我们自己填。Last-Event-ID 重放逻辑在 `api/sse.py` 里自己实现。否决方案：手写 `StreamingResponse`（断连检测和心跳都得自己写） |
| 数据模型 | pydantic v2 + pydantic-settings | — | schema 是唯一事实来源；`model_dump(mode="json")` 直接用于 SSE 和落库 |
| 任务 ID | python-ulid | — | 6.2 示例是 ULID（26 位、按时间有序） |
| 数据库 | **标准库 `sqlite3`**（WAL 模式） | — | 写入量极低。每次操作单独开连接；异步上下文中用 `asyncio.to_thread` 包一层。CLI 和 eval 不需要事件循环也能用。否决方案：aiosqlite（多一个依赖，收益几乎为零） |
| 图像 | Pillow、numpy | — | 解码、EXIF、PNG chunk、ELA（Pillow 重压缩后做差）、FFT（`numpy.fft.fft2`，取对数幅度谱） |
| 绘图 | matplotlib（Agg 后端） | — | ELA 热力图上色、FFT 频谱图、`pareto.png` |
| VLM | **openai** SDK → **阿里云百炼 `qwen3-vl-plus`**（OpenAI 兼容模式） | — | 设置 `max_retries=0`，由我们自己控制"1 次重试"（覆盖断网/超时/429/5xx 与非法 JSON，见 5.5）；超时用 `VLM_TIMEOUT_S`；JSON mode 由 `VLM_JSON_MODE` 开关控制（见 §6.2） |
| 评测 | 标准库 csv/json + numpy；pandas 放在 `eval` 依赖组 | — | Wilson 区间和 p50/p95 都手写（不到 20 行），不引入 statsmodels |
| 测试 | pytest、pytest-asyncio、httpx（ASGI 传输） | `dev` 依赖组 | SSE 测试用 `httpx.AsyncClient` + `ASGITransport` 逐行读流 |
| 质量 | ruff（lint + format） | `dev` 依赖组 | 不上 mypy（时间成本），但公共函数写类型注解 |
| 前端 | 单文件 `index.html`、原生 JS、`EventSource` | 无构建链 | `EventSource` 断线后会**自动带上 `Last-Event-ID` 重连**，和服务端的重放逻辑直接配合 |
| 日志 | 标准库 logging + 自定义单行 key=value / JSON formatter | — | `contextvars` 存放 `task_id`；`asyncio.to_thread` 会复制上下文，所以线程里也能取到 |
| P1 | c2pa-python（`try-import`）、CPU-only Dockerfile | — | 失败直接跳过，不阻塞主线 |

**依赖分组**：`[project.dependencies]` 放运行时依赖；`[dependency-groups] dev = pytest…`；`eval = pandas`（matplotlib 运行时本来就要用）。`[tool.uv] package = false`（应用项目，不打包）。

**当前锁定版本（T00 + T10，CPython 3.11.9）**：

| 包 | 锁定方式 | 版本 |
|---|---|---|
| langgraph | `==` | 1.3.0 |
| fastapi | `>=` + `uv.lock` | 0.166.0 |
| uvicorn[standard] | `>=` + `uv.lock` | 0.56.0 |
| sse-starlette | `>=` + `uv.lock` | 3.7.1 |
| transformers | `==` | 5.27.0 |
| torch / torchvision | `==`（`pytorch-cu128`） | 2.11.0+cu128 / 0.26.0+cu128 |
| pydantic / pydantic-settings | `>=` + `uv.lock` | 2.14.4 / 2.16.4 |
| pytest / pytest-asyncio / ruff | `uv.lock`（dev 组） | 9.2.0 / 1.5.0 / 0.17.6 |

**工具配置**：pytest 设 `asyncio_mode = "auto"`、`asyncio_default_fixture_loop_scope = "function"`，注册 `gpu` marker；ruff `target-version = "py311"`、`line-length = 100`、规则集 `E, F, I, UP, B`。

---

## 5. 运行时模型

### 5.1 进程与并发

- **单进程单 worker**：`uvicorn app.main:app --workers 1`。
- **lifespan 启动**：`Settings` 校验（含 A9 约束）→ `db.init()` → `LocalClassifier.load()`（加载失败就直接抛异常退出，对应 5.6"启动即失败"）→ 预热推理 1 次 → 构造 `VLMClient`（按 `VLM_MODE` 选实现）→ `gpu_sem = asyncio.Semaphore(1)` → `graph = build_graph()`（编译一次后复用）→ 启动 `TaskManager` 的 TTL 清理协程。
- **GPU 访问**：`local_classifier` 节点中执行 `async with ctx.gpu_sem: await asyncio.to_thread(classifier.predict, path)`。CPU 回退同样在 `to_thread` 里执行。
- **其他阻塞操作**（Pillow、ELA/FFT、sqlite）：统一放进 `asyncio.to_thread`，不占信号量。
- **VLM**：用 openai 的 `AsyncOpenAI`，多个任务的 VLM 请求可以并发。
- **任务执行**：`POST` 中执行 `asyncio.create_task(run_detection(...))`。任务对象的强引用保存在 `TaskRun.runner` 上，避免被 GC 回收。

### 5.2 请求时序

```mermaid
sequenceDiagram
    participant U as 浏览器
    participant R as api/routes
    participant TM as TaskManager
    participant DS as detection_service
    participant G as LangGraph
    participant DB as SQLite

    U->>R: POST /api/v1/detections: file, force_deep
    R->>R: 大小流式计数 / MIME / Pillow verify / 长边
    R->>R: 落盘 uploads/sha256.ext
    R->>TM: create task_id, 得到 TaskRun
    R->>DS: create_task run_detection
    R-->>U: 202 task_id, events_url
    U->>R: GET /events, 可带 Last-Event-ID
    R->>TM: subscribe task_id, after_seq
    DS->>DB: insert status=running
    DS->>TM: emit task_started
    DS->>G: ainvoke state, configurable.ctx
    G->>TM: node_start / node_end / route_decision, 经 emit
    G-->>DS: final state
    DS->>DB: update succeeded, result=verdict
    DS->>TM: emit final, mark_done
    TM-->>U: 按 seq 推送 → final 后关闭流
```

---

## 6. 模块设计要点

> 下面只描述契约，不给实现代码。

### 6.1 `config.py`
- `Settings`（pydantic-settings，读取 `.env`，UTF-8，忽略未知键）：包含 §8 的全部配置项，以及校验器（阈值与权重 ∈ [0,1]、`lo < hi`、`LABEL_REAL_LE ≤ LABEL_FAKE_GE`、A9 约束、`FUSE_W_LOCAL + FUSE_W_VLM == 1`，容差 1e-6）。派生路径属性：`db_path` / `uploads_dir` / `artifacts_dir` / `eval_dir`，都从 `DATA_DIR` 派生。
- `PipelineConfig`（frozen）：只包含会影响结果的字段，即 `hi / lo / w_local / w_vlm / label_fake_ge / label_real_le / prompt_variant / price_in / price_out`。用 `to_dict()` 写进 `state["cfg"]`，`from_dict()` 重建；**重建时同样执行上述全部校验**，防止手工构造出违反 A9 的快照。`Settings.to_pipeline_config()` 是便捷入口。
- `pipeline_version(settings) -> str`：见 A5。参与哈希的字段：`router_hi / router_lo / fuse_w_local / fuse_w_vlm / label_fake_ge / label_real_le / local_model_id / local_precision / vlm_model / prompt_version / prompt_variant`；`VLM_JSON_MODE`、`VLM_MODE`、超时、API Key、路径、日志等不参与。
- 已实现（T01），单测见 `tests/unit/test_config.py`。

### 6.2 `tools/`

| 模块 | 对外契约 | 关键点 |
|---|---|---|
| `images.py` | `sha256_file`、`open_safe`、`downscale_for_vlm(path, max_side=1024, q=85) -> bytes` | 设置 `Image.MAX_IMAGE_PIXELS` 防解压炸弹；用 `ImageOps.exif_transpose` 只做展示和 VLM 输入，**送给本地模型的仍然是原图** |
| `metadata.py` | `extract(path) -> MetadataResult` | `GENERATOR_TRACE_RULES` 常量表：PNG text key（`parameters` 来自 SD WebUI，`prompt` / `workflow` 来自 ComfyUI 等）、EXIF `Software` / `ImageDescription` 中的关键词（Midjourney、DALL·E、Stable Diffusion、Firefly…）。命中时返回 `"png_chunk:parameters"` 这类可读标识；无 EXIF 时不报错，写入软证据说明 |
| `local_classifier.py` | `LocalClassifier(model_id, precision, device, fake_label).load()`、`.from_settings()`、`.predict(path) -> LocalModelResult`；`python -m app.tools.local_classifier img…` | `fake_idx` 在 load 时根据 `id2label` 解析，找不到就报错；FP16 用 `model.half()`；`torch.inference_mode()`；记录 `latency_ms` 和峰值显存；CUDA 异常时回退 CPU（fp32）重试一次 |
| `artifacts.py` | `make_ela(path, out_dir) -> ArtifactRef`、`make_fft(...)` | 统一先转成 RGB / L（兼容 alpha、灰度、1×1 图）；大图先缩放到长边 2048 再计算；`note` 固定写成 SPEC 6.4 的文案 |
| `vlm.py` | 协议 `VLMClient.review(path, sha256=None) -> VLMResult \| None`；实现 `LiveVLM` / `MockVLM` / `ReplayVLM` / `OffVLM`；`RecordingVLM(inner, cache_dir)` 用于评测时录制 | Live 模式：base64 编码缩放后的 JPEG（data URL）。`VLM_JSON_MODE=true` 时请求带 `response_format={"type":"json_object"}`，且 prompt 里必须出现"JSON"一词（百炼开启 JSON mode 的前提，T22 实测确认）；`false` 时只靠 prompt 约束。**两种模式共用同一段兜底逻辑**：先剥掉可能出现的 markdown 代码围栏（三个反引号包裹的块）→ 用 `VLMResult` 校验 → 失败时带纠正提示重试 1 次 → 仍失败则抛出 `VLMError`。如果服务端因为参数不支持而返回 400/422（排除 401/403 鉴权错误），记一条 warning，然后去掉 `response_format` 重发一次（这次不计入重试次数）。Mock 模式：用 sha256 作为种子生成确定性结果。Replay 模式：缓存未命中时抛出 `VLMError`（评测时会被统计为降级）。Off 模式：返回 `None` |

### 6.3 `graph/`
- **领域模型位置（A1，已实现于 T02）**：`app/schemas.py` 集中定义 SPEC 5.1 全部模型、`Fusion`、`NodeName`（`StrEnum`）、6 种 SSE 事件 payload（`TaskStartedEvent` / `NodeStartEvent` / `NodeEndEvent` / `RouteDecisionEvent` / `FinalEvent` / `ErrorEvent`，共享 `seq / task_id / ts` 信封）与 `DetectionResult`（别名 `Result`）。单测 `tests/unit/test_schemas.py` 用 SPEC 6.4 示例做 round-trip。
- **`ForensicState`**：和 SPEC 5.1 一致，State 规则全部沿用；`state.py` 只含 TypedDict，模型从 `schemas` 导入。
- **`tracing.traced(name, summarize)`**：和 SPEC 6.3 一致，`emit` 从 `config["configurable"]["ctx"].emit` 取得；额外提供 `NodeSkipped` 控制流信号（供 A6 `VLM_MODE=off` 等跳过分支产出 `NodeTrace(status="skipped")` 且不写 `errors`），并锁定包装后函数签名为双参 `(state, config)`。
- **节点实现要点**：
  - `intake`：在 `to_thread` 中读取 `ImageInfo`；仅当 `ctx.use_cache` 为真且 `ctx.repo` 存在时调用 `ctx.repo.find_cached(sha, force_deep, pv)`（返回含反序列化 `"result"` 字段的记录字典）；命中时取 `cached["result"]` 按 A10 回填 `verdict`（配合 `ctx.started_perf` 计算本次墙钟 `total_ms`）。
  - `router`：调用 `fusion.decide_route()`，然后在节点函数体内部**额外** `emit("route_decision", {...})`（位于 `node_start` 与 `node_end` 之间），其中 `skipped_nodes` 在 short_circuit 时为 `["artifact_tool","vlm_review"]`。
  - `vlm_review`：当 `ctx.vlm` 返回 `None`（`OffVLM`）时抛 `NodeSkipped(updates={"vlm_result": None})` 以标记 `skipped`；VLM 调用失败抛 `VLMError` 时由 `traced` 捕获并写入 `errors`，`vlm_result` 保持 None，满足 5.6。
  - `synthesizer`：`fuse()` → `build_result()` → 写入 `verdict` / `degraded`。
- **`builder.build_graph()`**：按 SPEC 5.3 与 T30 spike 定案采用并行连边（不启用 Plan B），两处 `add_conditional_edges` 显式传入第 3 个参数目标列表 `path_map` 以保证 `draw_mermaid()` 完整。
- **`fusion.py`**：`decide_route`、`fuse`、`confidence`，与 SPEC 5.3 / 5.4 对齐（对融合分数取 5 位小数消除 IEEE 754 浮点尾数漂移），再加上 A9。
- **`report.py`**：`reasons`（每个来源一条，`weight` 取融合权重，metadata 与降级 system 固定为 0）、`report` 文本模板、`cost`（tokens × price）、`timing`（`build_timing` 由 `trace` 汇总 `per_node_ms` 并支持注入外层墙钟 `total_ms`）。

### 6.4 `services/`
- **`run_detection(ctx, image_path, sha256, force_deep, task_id, use_cache=True) -> dict`**
  1. 如果 `use_cache`，在 `repo.insert(status="running")`；
  2. `emit task_started`（附带 `pipeline_version`）；
  3. `graph.ainvoke(state, config={"configurable": {"ctx": ctx}})`；
  4. 拿到 `verdict` → 只有 `degraded=False` 时才把 `status=succeeded` 写入可命中缓存的记录（降级结果写成 `succeeded` 但带 `degraded=1`，按 SPEC 7 的查询条件自然不会命中缓存）；
  5. `emit final`；如果有异常，或图跑完没产生 `verdict`，就 `emit error(code=INTERNAL)`，并写入 `status=failed`。
- **`TaskManager` / `TaskRun`**：`events: list[dict]`、`next_seq`、`done: bool`、`cond: asyncio.Condition`、`finished_at`。
  - `emit(type, payload)`：同步调用，只允许在事件循环线程中调用。它负责补全 `seq` / `task_id` / `ts`，把事件追加到 buffer，然后通知订阅者。
  - `subscribe(after_seq)`：异步生成器，先补发 buffer 中已有的事件，再等待新事件，`done` 后退出。
  - TTL 清理：每 60 秒扫描一次，删除 `finished_at` 已超过 `TASK_TTL_S`（600 秒）的任务。任务被清理后再查 `GET /detections/{id}`，从 DB 读取结果。

### 6.5 `api/`
- `routes.py`：分块读取上传内容，超过 `MAX_UPLOAD_MB` 就立即返回 413；然后依次做 A14 校验、`verify()`（verify 之后要**重新打开**文件才能读尺寸）、检查长边 ≤ 8000。
- `GET /detections/{id}`：优先查 TaskManager（运行中的任务），查不到再查 DB，都没有则返回 404 `TASK_NOT_FOUND`。
- `sse.py`：解析 `Last-Event-ID` 请求头（也接受 `?last_event_id=`），从下一个 seq 开始推送；遇到 `final` / `error` 后结束生成器；对未知 task 返回 404 JSON。
- `errors.py`：`APIError(code, http_status, message)` 加全局 handler，统一输出 SPEC 6.2 规定的错误体；未捕获的异常返回 500 `INTERNAL`。

### 6.6 `main.py`
- 静态挂载：`/artifacts` 对应 `data/artifacts`；`/` 返回 `static/index.html`。
- `/healthz`：返回 `{status, model_id, device, precision, pipeline_version, vlm_mode}`。

---

## 7. 事件与数据契约

### 7.1 事件信封
所有事件的 `data` 里都包含 `seq`、`task_id`、`ts`；SSE 的 `id:` 行与 `seq` 相同。payload 结构严格按 SPEC 6.3，节点名枚举和 `summary` 字段放在 `schemas.py` 里集中定义，前后端共用这一份。

### 7.2 事件来源

| 事件 | 发出位置 | 时机 |
|---|---|---|
| `task_started` | `run_detection` | 调用图之前（第一个事件，seq=0） |
| `node_start` / `node_end` | `tracing.traced` | 每个节点执行前后 |
| `route_decision` | `router` 节点内部 | 路由决策完成后，位于 router 的 `node_end` 之前 |
| `final` | `run_detection` | 落库之后；**缓存命中时同样发出**（`result.cache_hit=true`） |
| `error` | `run_detection` | 图本身崩溃，或没有产生 `verdict` |

CLI 模式下，`emit` 的实现改为在终端打印单行事件。

### 7.3 Result 与 DB
- Result 严格对应 SPEC 6.4；仓储 `insert` / `update` 统一接收 `result`（`DetectionResult` 或 `dict`），内部执行 `json.dumps(payload, ensure_ascii=False)` 写入 `result_json` 列。
- DB 表结构与索引照搬 SPEC 7。另外预留一张 `feedback` 表（SPEC 2.1 要求"留表即可"），只建表，不写接口。

---

## 8. 配置项（`.env.example` 完整版）

在 SPEC 4.3 基础上补充以下字段（标 ★ 的为新增）：

| 键 | 默认 | 说明 |
|---|---|---|
| `LOCAL_MODEL_ID` | `Organika/sdxl-detector` | T11 选型定案 HF 模型 ID |
| ★`LOCAL_FAKE_LABEL` | `artificial` | `id2label` 中表示"伪造"的标签名（`idx=0`），load 时校验 |
| `LOCAL_PRECISION` | `fp16` | `fp16` / `fp32` |
| ★`LOCAL_DEVICE` | `cuda` | `cuda` / `cpu` |
| `VLM_MODE` | `mock` | `live` / `mock` / `replay` / ★`off`（A6）。开发期默认用 mock |
| `VLM_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 百炼通用 OpenAI 兼容端点（专属业务空间可在本地 `.env` 覆盖） |
| `VLM_API_KEY` | — | 百炼 API Key（只写在 `.env`，不提交） |
| `VLM_MODEL` | `qwen3-vl-plus` | T22 实网验收定案 |
| ★`VLM_JSON_MODE` | `true` | 是否发送 `response_format=json_object`；非 JSON 兜底重试始终生效。不参与 `pipeline_version` 计算（不改变语义） |
| ★`VLM_PROMPT_VARIANT` | `blind` | D4 |
| ★`PROMPT_VERSION` | `blind_v1` | 参与 `pipeline_version` 计算 |
| `VLM_PRICE_IN_PER_M` / `VLM_PRICE_OUT_PER_M` | — | 成本口径；按百炼控制台当时的标价填写，并在 README 注明币种（人民币报价时换算成 USD，或统一改成 CNY 口径） |
| `VLM_TIMEOUT_S` | `30` | |
| ★`VLM_MAX_SIDE` / `VLM_JPEG_Q` | `1024` / `85` | D9 |
| `ROUTER_HI` / `ROUTER_LO` | `0.92` / `0.08` | 只允许由 dev 扫描结果覆盖 |
| `FUSE_W_LOCAL` / `FUSE_W_VLM` | `0.6` / `0.4` | 两者之和必须为 1 |
| `LABEL_FAKE_GE` / `LABEL_REAL_LE` | `0.65` / `0.35` | 受 A9 约束 |
| `MAX_UPLOAD_MB` | `10` | |
| ★`MAX_IMAGE_SIDE` | `8000` | |
| ★`DATA_DIR` | `./data` | 其余路径都从它派生 |
| ★`TASK_TTL_S` / `SSE_PING_S` | `600` / `15` | |
| ★`LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `kv` | `kv` / `json` |

---

## 9. 测试策略

| 层级 | 范围 | 替身 | 标记 |
|---|---|---|---|
| unit/tools | metadata / artifacts / images / vlm（mock、JSON 解析、重试，用 `httpx2.MockTransport` 或 monkeypatch） | conftest 程序化生成测试图：1×1、灰度、RGBA PNG、带 `parameters` chunk 的 PNG、带 Make/Model EXIF 的 JPEG、超大尺寸图 | 默认运行 |
| unit/graph | `decide_route` / `fuse` 表驱动（至少 15 例，覆盖：硬证据、force_deep、local=None、≥hi、≤lo、模糊区间、deep 时两路都在 / 仅 local / 仅 vlm / 都没有、三种标签边界） | 无 | 默认运行 |
| integration | 图级 4 条黄金路径 + VLM 降级 + 缓存命中 < 100 ms | `FakeClassifier(fake_prob=…)`、`MockVLM` / `FailingVLM`、tmp sqlite | 默认运行 |
| api | 上传校验、SSE 顺序与 seq 连续、断线重连重放、并发 5 张 | 同上，通过 lifespan override 注入 fake | 默认运行 |
| gpu | 真模型推理、p50 < 300 ms、显存 < 4 GB | 真 GPU | `-m gpu`，手动运行 |
| layering | AST 检查依赖方向 | — | 默认运行 |

`.\scripts\tasks.ps1 test`（等价于 `uv run pytest -m "not gpu"`），不需要 GPU 和网络就能全部通过。

---

## 10. 离线评测架构

```mermaid
graph LR
    RAW["data/eval/raw"] --> MP["make_perturb.py"]
    MP --> PERT["perturbed/*"]
    RAW --> MM["make_manifest.py"]
    PERT --> MM
    MM --> MAN["manifest.csv (按 base_id 分 split)"]
    MAN --> RUN["eval.run"]
    RUN -->|local_only| LC["tools.local_classifier"]
    RUN -->|vlm_only| VLM["tools.vlm (Recording / Replay)"]
    RUN -->|agent, agent_no_vlm| DS["run_detection, use_cache=False"]
    VLM --> CACHE["vlm_cache/*.json"]
    CACHE --> VLM
    RUN --> PS["per_sample.jsonl"]
    PS --> MET["metrics + report → summary.md"]
    PS --> SW["eval.sweep (离线回放 fusion)"]
    SW --> OUT["sweep.csv + pareto.png"]
```

- **填缓存**：先执行 `eval.run --vlm live --modes vlm_only`，再用 `agent --force-deep-all` 补齐；之后所有运行都用 `--vlm replay`。
- **per_sample.jsonl 每行**：`id`、`label`、`group`、`source`、`split`、`mode`、`pred`、`fake_score`、`route`、`degraded`、`local_fake_prob`、`vlm_suspicion`、`generator_trace`、`latency_ms`、`latency_kind`（`measured` / `recorded`）、`in_tokens`、`out_tokens`、`cost_usd`。
- **replay 模式下的延迟口径**：deep 路径延迟 = intake + max(metadata, local) + router + max(artifact, vlm_recorded) + synthesizer，并标注为 `latency: recorded`。
- **config.json**：git sha（检测到 dirty 时给出警告）、`pipeline_version`、完整的 `PipelineConfig`、split、modes、时间戳。
- **test 冻结**：`eval.run --split test` 执行前检查 `data/eval/.test_lock`；如果已经存在 lock 且没有加 `--i-know`，就拒绝运行，防止反复在 test 上调参。

---

## 11. 可观测性

- 每条日志都带 `task_id` 和 `node`；`node_end` 时额外输出 `elapsed_ms` 与 `status`。
- `trace` 列表同时用来生成 `result.timing.per_node_ms`，保证日志、SSE、结果中的耗时出自同一来源。
- `/healthz` 是唯一的就绪探针；不接入 Prometheus（超出 MVP 范围）。

---

## 12. 已确认决策（2026-12-08）

| # | 议题 | 决定 | 影响范围 |
|---|---|---|---|
| 1 | 开发环境 | **Windows 原生**：PowerShell + `uv run` + `scripts/tasks.ps1`，不使用 WSL2 | A11；torch 安装 Windows 版 cu128 wheel；路径一律用 `pathlib`；文本文件统一 UTF-8 读写（显式传 `encoding="utf-8"`，避免 Windows 默认 GBK） |
| 2 | VLM 服务商 | **阿里云百炼 `qwen3-vl-plus`**（原定 `qwen2.5-vl-72b-instruct` 在当前专属业务空间返回 403 未授权，2026-12-13 T22 实测切换定案），走 OpenAI 兼容协议；JSON mode 做成 `VLM_JSON_MODE` 开关，同时保留非 JSON 时 1 次重试兜底；**开发期默认 `VLM_MODE=mock`** | §4 VLM 行、§6.2 `vlm.py`、§8 配置项；只有 T22 的 live 验收和 T60 填缓存才需要真实 Key |
| 3 | LangGraph spike（T30） | **提前到 D2–D3**，T00 完成后就可以抽空做 | PROGRESS Phase 0/1 与日程表；T35 仍然依赖 T30 的结论 |
| 4 | 文档合并（2026-12-09） | A1–A14 与本节 1–3 已合并进 **SPEC v0.2**；SPEC 新增 D10（阈值嵌套约束）与 3.2（生成器痕迹表） | SPEC 全文；本文 §1 转为决策日志 |
| 5 | torch 安装时机（2026-12-09） | T00 不安装 torch / torchvision，仅在 `pyproject.toml` 预留 `pytorch-cu128` 索引；由 **T10** 单独安装并锁定 | §4 包管理 / 深度学习行；PROGRESS T10 |
| 6 | Mermaid 兼容性（2026-12-09） | 用户使用 Typora / Obsidian 预览，内置 Mermaid 版本较旧：统一用 `graph TD/LR`，不用 `flowchart`、带 id 的 `subgraph`、带引号的边标签、`([...])` 体育场形节点 | SPEC 4.1；本文 §3 / §5.2 / §10；PROGRESS 0.1 |
