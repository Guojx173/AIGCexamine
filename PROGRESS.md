# PROGRESS.md — 开发清单（按依赖切分）

> 依据：`SPEC.md`（需求）＋ `ARCHITECTURE.md`（实现决策 A1–A14）。
> 状态标记：`[ ]` 未开始 ｜ `[~]` 进行中 ｜ `[x]` 完成 ｜ `[-]` 砍掉/降级（需写原因）
> 任务编号：`T` = 主线代码，`D` = 数据集支线，`P` = P1 可选。**"依赖"列出的任务全部完成后，本任务才能开工。**
> 硬约束：D8 晚必须过 Gate 1；D9 起不加功能；数据集每天最多投入 30 分钟。
> 已确认（见 ARCHITECTURE §12）：① Windows 原生开发，命令入口为 `.\scripts\tasks.ps1`；② VLM 用百炼 `qwen3-vl-plus`（原 `qwen2.5-vl-72b-instruct` 在专属空间未授权 403，T22 实测定案），JSON mode 可开关，开发期 `VLM_MODE=mock`；③ T30 spike 提前到 D2–D3。

---

## 0. 总览

### 0.1 依赖图（主干）

```mermaid
graph LR
    T00["T00 骨架"] --> T01["T01 config"]
    T00 --> T02["T02 schemas"]
    T00 --> T10["T10 torch/GPU"]
    T00 --> T30["T30 LangGraph spike"]
    T00 --> D02["D02 扰动脚本"]
    D02 --> D03["D03 manifest"]
    T02 --> T03["T03 images 工具"]
    T10 --> T11["T11 模型选型"]
    D01["D01 烟雾集"] --> T11
    T11 --> T12["T12 local_classifier"]
    T03 --> T12
    T02 --> T20["T20 metadata"]
    T03 --> T21["T21 artifacts"]
    T01 --> T22["T22 vlm"]
    T03 --> T22
    T01 --> T31["T31 fusion+report"]
    T02 --> T31
    T01 --> T40["T40 db"]
    T02 --> T33["T33 traced/context"]
    T12 --> T34["T34 nodes"]
    T20 --> T34
    T21 --> T34
    T22 --> T34
    T31 --> T34
    T33 --> T34
    T40 --> T34
    T30 --> T35["T35 builder"]
    T34 --> T35
    T35 --> T36["T36 run_detection"]
    T36 --> T37["T37 CLI"]
    T36 --> T38["T38 图级测试"]
    T02 --> T50["T50 TaskManager"]
    T35 --> T51["T51 main/lifespan"]
    T40 --> T51
    T50 --> T51
    T36 --> T52["T52 routes"]
    T51 --> T52
    T50 --> T53["T53 SSE"]
    T51 --> T53
    T52 --> T54["T54 index.html"]
    T53 --> T54
    T54 --> T56["T56 Gate 1"]
    T38 --> T56
    D03 --> T60["T60 eval 基础模式"]
    T12 --> T60
    T22 --> T60
    T56 --> T61["T61 agent 模式"]
    T60 --> T61
    T60 --> T62["T62 metrics"]
    T61 --> T63["T63 sweep"]
    T62 --> T63
    T63 --> T64["T64 test 冻结"]
    T64 --> T71["T71 README"]
    T71 --> T72["T72 新机验证"]
```

### 0.2 关键路径
`T00 → T10 → T11 → T12 → T34 → T35 → T36 → T52 → T54 → T56 (Gate 1) → T61 → T63 → T64 → T71 → T72`

关键路径上任何一项延误，后面的整体都会顺延。下面这些任务**不在关键路径上**，适合穿插着做：T03、T30（已定在 D2–D3）、T20/T21/T22/T31/T32/T40/T50，以及数据集支线 D*。

### 0.3 里程碑

| 里程碑 | 截止 | 判定 |
|---|---|---|
| M0 GPU 推理通 | D2 晚 | T12 验收全过 |
| M1 工具齐 | D4 晚 | T20–T23 全过，原图 ≥ 80 |
| M2 图可独立运行 | D6 晚 | T37/T38 全过，原图 ≥ 100 |
| **Gate 1** 端到端演示 | **D8 晚** | T56 全过；**不过就砍前端，不延期** |
| M3 评测出数 | D11 晚 | T64 完成（跑不出来就用 dev 结果并标注） |
| DoD | D13 晚 | SPEC §11 全部勾选 |

---

## Phase 0（D1–D2）：骨架 + 本地模型

- [x] **T00 仓库骨架**
  - 依赖：无
  - 产出：`pyproject.toml`（Python 3.11、依赖分组、cu128 索引）、`uv.lock`、`.python-version`、`.gitignore`（`data/*`，`!data/eval/manifest.csv`）、`.env.example`（先抄 SPEC 4.3，再加上 ARCHITECTURE §8 的新增项，其中 `VLM_MODE=mock`，百炼端点和模型名作为默认值）、**`scripts/tasks.ps1`（主入口）**、`Makefile`（薄封装）、ARCHITECTURE §2 里所有包的空 `__init__.py`、ruff 与 pytest 配置（注册 `gpu` marker）
  - 验收：在 PowerShell 中 `uv sync` 成功；`.\scripts\tasks.ps1 test` 能跑起来（0 个用例也行）；`.\scripts\tasks.ps1 lint` 通过
  - 完成后即可开始 **T30 spike**（D2–D3 抽空做）

- [x] **T01 配置模块** `app/config.py`
  - 依赖：T00
  - 产出：`Settings`（含 ARCHITECTURE §8 全部字段和校验器，包括 A9 约束和"权重和 = 1"）、`PipelineConfig`、`pipeline_version()`（A5）
  - 验收：非法阈值组合会抛校验错误；改动任意一个影响结果的字段，`pipeline_version` 都会变（测试 ≥ 3 个）

- [x] **T02 领域模型** `app/schemas.py` + `app/graph/state.py`
  - 依赖：T00
  - 产出：SPEC 5.1 的全部 Pydantic 模型（移到 schemas，A1）、`Fusion`、节点名枚举、事件 payload 与 Result 模型（SPEC 6.3/6.4）；`ForensicState` TypedDict
  - 验收：Result 模型能对 SPEC 6.4 的示例 JSON 做 round-trip 校验

- [x] **T03 图像基础工具** `app/tools/images.py`
  - 依赖：T02
  - 产出：`sha256_file`、`open_safe`（设置 `Image.MAX_IMAGE_PIXELS=64_000_000` 并校验 JPEG/PNG/WEBP 完整性，保留原图方向）、`get_image_info`、`downscale_for_vlm`（EXIF 方向校正、长边 ≤ 1024 且不放大、兼容 RGBA/LA/L/P 透明通道转 RGB JPEG q85、不修改原图）及 `tests/unit/test_images.py`
  - 验收：`pytest tests/unit/test_images.py -v` 18 passed、`.\scripts\tasks.ps1 test` 全绿、`.\scripts\tasks.ps1 lint` 通过，叶子层零反向依赖且项目内无 `.venv`

- [x] **T10 torch / GPU 环境**
  - 依赖：T00
  - 产出：虚拟环境外置至 `E:\environment\venvs\AIGCexamine`（`UV_PROJECT_ENVIRONMENT`），缓存统一指向 `E:\environment\cache\{pip,uv,huggingface,torch}`；按 pytorch.org 当前指引通过 `pytorch-cu128` 显式索引（`https://download.pytorch.org/whl/cu128`）安装并精确锁定 `torch==2.11.0+cu128`、`torchvision==0.26.0+cu128`（CUDA `12.8`），已更新 `pyproject.toml`、`uv.lock`、`scripts/tasks.ps1` 与 `.env.example`
  - 验收：`torch.cuda.is_available()` 为 `True`，设备名 `NVIDIA GeForce RTX 4060 Laptop GPU`，最小 GPU 矩阵乘法运行无报错，项目目录下无实体 `.venv`

- [x] **D01 烟雾测试集**（支线，≤ 30 分钟）
  - 依赖：无
  - 产出：共 24 张原始字节样本（`real/` 12 张 + `ai/` 12 张）及 UTF-8 清单 `data/eval/raw/smoke/manifest.csv`，保留原图 EXIF / 编码特征未做重编码；真实样本来自 Wikimedia Commons 公开真实相机拍摄分类（Canon EOS 5D Mark IV ×3、SONY ILCE-7M3 ×3、Nikon D850 ×2、Xiaomi 15 Ultra ×1、Google Pixel 8 Pro ×3），AI 样本来自 Wikimedia Commons 公开多生成器分类（Midjourney ×4、Stable Diffusion ×4、DALL-E 3 ×4），涵盖 JPEG / PNG / WEBP 格式
  - 验收：`OK {'real': 12, 'ai': 12} total= 24`（全部可解码、短边 ≥ 662px、SHA256 去重、每张图来源直链可追溯、项目内无 `.venv`）

- [x] **T11 本地检测器选型**
  - 依赖：T10、D01
  - 产出：`docs/model_selection.md` 与复现脚本 `scripts/bench_smoke_models.py`；在 D01 烟雾集全量 24 张样本（12 Real + 12 AI）上以 RTX 4060 CUDA FP16 实测 3 个候选模型（`Ateeqq/ai-vs-human-image-detector` Acc=`66.67%`、`id2label={0:'ai',1:'hum'}`；`Organika/sdxl-detector` Acc=`87.50%`、`id2label={0:'artificial',1:'human'}`；`dima806/ai_vs_real_image_detection` Acc=`58.33%`、`id2label={0:'REAL',1:'FAKE'}`），最终选定 `LOCAL_MODEL_ID=Organika/sdxl-detector`、`LOCAL_FAKE_LABEL=artificial`（`idx=0`，许可证 `cc-by-nc-3.0`，输入 `224x224`）
  - 验收：未触发 Plan B；`Organika/sdxl-detector` 在烟雾集达 `87.50%` 准确率（21/24，Real TNR `75.00%`、AI Recall `100.00%`、`F1=0.8889`），默认路由 `[0.08, 0.92]` 下快路径短路准确率 `94.74%`（18/19，仅 1 例高置信误判），稳态单图推理 `p50=51.4ms`、峰值显存 `188.5MB`，权重缓存均落于 `E:\environment\cache\huggingface` 且项目内无 `.venv`

- [x] **T30 LangGraph 并行汇合 spike**（**已提前到 D2–D3**，只要 T00 完成就能做，与 T10/T11 并行）
  - 依赖：T00
  - 产出：`docs/spike_langgraph.md` 与最小空壳复现脚本 `scripts/spike_langgraph.py`；在精确锁定环境 `langgraph==1.3.0`（`langchain-core==1.9.2`）下基于 `router` + `a` / `b` / `synthesizer` 空壳拓扑完成双入边共存、非序列化上下文透传、条件边 `list` 并发扇出及 `T35` 写法坑点实测
  - 验收：**唯一结论：采用 SPEC 5.3 并行方案（不启用 Plan B 串行）**。依据：① 条件边直达与 `["a", "b"]` 汇合双入边共存时，快路径、异速深路径及单路异常降级下 `synthesizer` 均严格执行 1 次且状态合并准确；② `config["configurable"]["ctx"]` 携带 `asyncio.Semaphore`、闭包回调与 `sqlite3.Connection` 原样引用透传（`id(ctx)` 一致，零序列化报错）；③ `add_conditional_edges` 返回 `["a", "b"]` 实现真异步并发扇出（`120ms`/`220ms` 异速分支重叠 `>100ms`）；④ 已定位并记录 `T35` 必须为 `add_conditional_edges` 显式传 `path_map`（否则 `draw_mermaid()` 丢边）、严禁并行共写非 reducer 字段及节点统一双参签名以防 `@functools.wraps` 隐藏 `config` 等关键规范

- [x] **T12 本地分类器工具** `app/tools/local_classifier.py`
  - 依赖：T03、T11
  - 产出：实现 `app/tools/local_classifier.py`（`LocalClassifier.load` / `predict` / `warmup`、显式 `id2label` 伪造类校验、CUDA FP16 推理、CUDA 不可用/指定 CPU/运行期故障的 CPU FP32 平滑回退、复用 `open_safe` 安全读图且不改原图、`benchmark_classifier` 与 `__main__` 压测入口）及 GPU 测试 `tests/gpu/test_local_classifier_gpu.py`（`@pytest.mark.gpu`，8 个用例）
  - 验收（SPEC Phase 0）：`python -m app.tools.local_classifier data/eval/raw/smoke/ai/ai_01_midjourney.jpg` 输出 `fake_prob=0.999939`、`device=cuda`、`precision=fp16`；预热后稳态 `p50=59.40 ms`（`< 300 ms`）、`p95=67.27 ms`，CUDA 峰值显存 `188.85 MB`（`0.1844 GB < 4 GB`）；`pytest tests/gpu/test_local_classifier_gpu.py -m gpu -v` 8 passed、`.\scripts\tasks.ps1 test` 43 passed（8 deselected），实测数字已记录到 `docs/model_selection.md`，缓存均位于 `E:\environment\cache\` 且仓库内无 `.venv`

---

## Phase 1（D3–D4）：工具 + mock VLM + 数据脚本

- [x] **T20 元数据工具** `app/tools/metadata.py`
  - 依赖：T02
  - 产出：实现 `app/tools/metadata.py`（声明式常量表 `GENERATOR_TRACE_RULES` 与 `extract()`：复用 `open_safe` 安全读图，支持 EXIF IFD0/ExifIFD 及 PNG tEXt/zTXt/iTXt 解析、相机品牌型号规范化、生成器硬证据命中与无 EXIF 软证据容错）及单元测试 `tests/unit/test_metadata.py`（12 个用例）
  - 验收：`pytest tests/unit/test_metadata.py -v` 12 passed、`.\scripts\tasks.ps1 test -v` 55 passed（8 deselected）、`ruff check app tests` 通过，原图零修改且叶子层零反向依赖

- [x] **T21 证据图工具** `app/tools/artifacts.py`
  - 依赖：T03
  - 产出：实现 `app/tools/artifacts.py`（`make_ela`、`make_fft`，输出 `ela.png` 与 `fft.png` 并返回对齐 `ArtifactRef` 的路径、URL 与 SPEC §6.4 固定 `note`；复用 `open_safe` 安全读图与像素炸弹防护，大图先缩放到长边 <= 2048px 防 OOM，兼容 `1×1` 极小图、灰度图 `L` 及 `RGBA`/`LA`/`P` 透明通道）及单元测试 `tests/unit/test_artifacts.py`（10 个用例）
  - 验收：`pytest tests/unit/test_artifacts.py -v` 10 passed、`.\scripts\tasks.ps1 test -v` 65 passed（8 deselected）、`ruff check app tests` 通过；烟雾集实图 `real_01_canon5d4.jpg`（3007×2348）生成 `2048×1599` `ela.png`/`fft.png` 验证正常并已清理临时目录，仓库内无 `.venv` 且无脏产物残留

- [x] **T22 VLM 工具** `app/tools/vlm.py` + `app/prompts/vlm_blind_v1.txt`
  - 依赖：T01、T03
  - 产出：已实现 `app/prompts/vlm_blind_v1.txt`（含大写 `JSON` 关键字及字段/枚举约束）、`app/tools/vlm.py`（`VLMError`、`VLMClient` 协议、`LiveVLM` / `MockVLM` / `ReplayVLM` / `OffVLM`、`RecordingVLM`、`build_vlm_client` 及 `--verify-both-json-modes --write-doc` 脱敏实网验收 CLI；复用 `images.downscale_for_vlm`；支持 `VLM_JSON_MODE` 开关、400/422 自动移除 `response_format` 重发、剥离代码围栏、非法 JSON 带纠正提示重试 1 次、断网/超时/限流/5xx 重试 1 次后抛 `VLMError`）与离线单元测试 `tests/unit/test_vlm.py`（25 个用例）
  - 验收：
    - [x] 单测（mock / 打桩，不连网）：`pytest tests/unit/test_vlm.py -v` 25 passed、`ruff check app tests` 通过（覆盖非法 JSON 纠正重试 1 次、断网/超时/5xx/429 重试 1 次后抛 `VLMError`、`VLM_JSON_MODE` 开/关请求参数校验、400/422 去 `response_format` 重发、Mock 同输入输出恒等、Recording/Replay 闭环及叶子层零反向依赖）
    - [x] 手动 live 验证（已记录至 `docs/vlm_live_verification.md`）：使用专属业务空间可用视觉模型 `qwen3-vl-plus`（原 `qwen2.5-vl-72b-instruct` 在该空间未授权返回 403）在 `VLM_JSON_MODE=true`（`input=1430 / output=322 / latency=15246ms`）与 `VLM_JSON_MODE=false`（`input=1427 / output=311 / latency=12843ms`）下均直接返回合法 `VLMResult`

- [x] **T23 工具层测试 + 分层依赖检查** `tests/conftest.py` + `tests/unit/test_layering.py`
  - 依赖：T20、T21、T22（T12 只需提供 FakeClassifier）
  - 产出：实现 `tests/conftest.py`（`tmp_path` 程序化生成 `1×1`、灰度 `L`、`RGBA` PNG、带 `parameters` chunk 的 SD PNG、带相机 `Make`/`Model` EXIF 的 JPEG、超 2048px 大图与超 8000px 边界图 fixture；可配置 `fake_prob`/延迟/并发计数的 `FakeClassifier` 与符合 `VLMClient` 协议固定抛 `VLMError` 的 `FailingVLM`）及对应工具单测夹具验证用例；实现 `tests/unit/test_layering.py`（基于 `ast` 动态递归扫描 `app/` 与 `eval/` 全部 `.py` 的绝对/相对/延迟导入，强制四层单向依赖、叶子层禁入上层与 Web/Graph 框架、`graph/fusion.py` 与 `graph/report.py` 纯函数零 IO、`eval/` 禁入 `app.api`）
  - 验收（SPEC Phase 1）：`pytest tests/unit -m "not gpu" -v` 共 **122 passed**（其中工具层单测 **69 个**：`images` 19 + `metadata` 13 + `artifacts` 11 + `vlm` 26，远超 ≥ 12 下限；分层依赖检查 **28 个**，覆盖真实仓库扫描、空目录平滑通过、新增模块自动受检及四条架构规则违规精确定位文件/行号/目标），`ruff check app tests` 全通过，全程零 GPU、零网络、零真实权重且项目内无 `.venv`

- [x] **D02 扰动脚本** `eval/make_perturb.py`
  - 依赖：T00
  - 产出：实现 `eval/make_perturb.py`（`discover_raw_images`、`encode_jpeg_q70`、`encode_resize_q75`、`encode_crop80`、`generate_perturbations`、`verify_determinism` 及 CLI 入口：默认递归镜像 `data/eval/raw/` 全部子目录并支持 `--exclude`，自动跳过 `.csv`/隐藏文件并检测同目录同 `stem` 冲突；复用 `load_oriented_rgb` 安全解码、校正 EXIF 方向、转 RGB 并彻底剥离 EXIF 与 PNG `parameters` 元数据；`jpeg_q70` 与 50% LANCZOS `resize_q75` 固定 `4:2:0` + `optimize=True` 输出 `.jpg`，中心 80% `crop80` 输出无损 `.png` 以解耦几何裁剪与有损压缩伪影；默认生成前清理目标 group 目录杜绝孤儿残留）及单元测试 `tests/unit/test_make_perturb.py`（6 个用例）
  - 验收：`python -m eval.make_perturb --verify-determinism` 在 `data/eval/raw/` 24 张实图（JPEG/PNG/WEBP）上生成 `data/eval/perturbed/{jpeg_q70,resize_q75,crop80}/` 共 72 个文件，跨进程重复运行与 PowerShell `Get-FileHash` 全量对拍 72/72 文件 SHA-256 100% 完全一致；`pytest tests/unit/test_make_perturb.py -v` 6 passed、全量非 GPU 单测 128 passed（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，原图零修改且项目内无 `.venv`

- [x] **D03 manifest 脚本** `eval/make_manifest.py`
  - 依赖：T00、D02
  - 产出：实现 `eval/make_manifest.py`（扫描 `data/eval/raw/` 与 `data/eval/perturbed/`，结合子目录 `manifest.csv` 生成含 SPEC §8.1 全部 8 列的 `data/eval/manifest.csv`，按 `base_id` 粒度与 `label` 分层以固定种子 `42` 划分 `dev:test = 3:7`，内置文件存在性、ID 唯一性、必填列非空与同 `base_id` 同 `split` 断言校验）及离线单元测试 `tests/unit/test_make_manifest.py`（4 个用例）
  - 验收：`python eval/make_manifest.py` 输出 `total_rows=352, clean=88 (real=44, fake=44), split_base=(dev=26, test=62)`，manifest 校验 `rows= 352 base_ids= 88 splits= {'test': 248, 'dev': 104} repo_venv= False`；`pytest tests/unit -m "not gpu" -v`（132 passed，含 `test_make_manifest.py` 4 passed 与 `test_layering.py` 28 passed）及 `ruff check app eval tests scripts` 全通过

- [x] **D04a 原图 ≥ 80 张**（D4 晚检查点）
  - 依赖：D03（验收用 manifest 统计；收集本身从 D1 起并行进行）
  - 产出：在 `D01` 烟雾集（24 张：real 12 + ai 12）基础上于 `data/eval/raw/ext/{real,ai}/` 新增 64 张去重原图（real 32 + fake 32，保留原始字节零重编码，来源直链记录于 `data/eval/raw/ext/manifest.csv`），并已同步生成 `D02` 扰动产物（264 张）与 `D03` 清单（352 行）
  - 验收：`manifest.csv` 仅原图口径（`group=clean`）实测：**真实原图 `44` 张**（≥ 40）、**伪造原图 `44` 张**（≥ 40）、**总原图 `88` 张**（≥ 80），覆盖 **3 种**明确不同的生成器（`DALL-E 3` ×14、`Midjourney` ×15、`Stable Diffusion` ×15），项目内无 `.venv`（`repo_venv= False`）

> 💡 **建议提前做**：T31/T32（纯函数）只依赖 T00–T02，可以放在 D3–D4 的空档里做，给 Phase 2 留出缓冲。（T30 已移到 Phase 0 末尾，D2–D3 完成。）

---

## Phase 2（D5–D6）：LangGraph 图 + CLI

> T30 spike 已提前到 D2–D3（见 Phase 0），Phase 2 直接使用它的结论。

- [x] **T31 融合与报告纯函数** `app/graph/fusion.py` + `app/graph/report.py`
  - 依赖：T01、T02
  - 产出：实现 `app/graph/fusion.py`（`decide_route`、`fuse`、`confidence`）与 `app/graph/report.py`（`build_result` 与 `build_timing`，按 A13 与 SPEC §6.4 组装 `Result`，支持从 `trace` 汇总各内层节点 `per_node_ms` 并注入外层真实墙钟 `total_ms`）及单元测试 `tests/unit/test_fusion_report.py`
  - 验收：对 SPEC §6.4 示例输入（含 `total_ms=6420` 与 7 个内层节点耗时）round-trip 校验一致；AST 校验两文件零 IO/网络/推理/Web 框架导入（仅依赖 `app.schemas` 及纯内存标准库），项目内无 `.venv`（`repo_venv= False`）

- [x] **T32 融合表驱动测试** `tests/unit/test_fusion.py`
  - 依赖：T31
  - 产出：新增纯内存表驱动单测 `tests/unit/test_fusion.py`（展开共 **46 个用例**：`decide_route` 12 例、`fuse` 21 例、`confidence` 9 例、A9/D10 阈值嵌套不变量 4 例，含 IEEE 754 浮点尾数边界回归用例，并在 `fusion.py` 中对融合分数取小数点后 5 位消除浮点漂移），同时将 `tests/unit/test_fusion_report.py` 整理去重为专注于 `report.build_result`、内层节点耗时/外层墙钟总耗时与零 IO AST 校验（5 个用例）
  - 验收：`pytest tests/unit/test_fusion.py -v` **46 passed**（远超 ≥ 15 下限，完整覆盖 ARCHITECTURE §9 全部路由/融合分支：硬证据、`force_deep`、`local=None`、`>=hi`、`<=lo`、模糊区间、deep 两路齐全/仅 local/仅 vlm/两路皆无、三种标签临界边界 `0.35`/`0.65` 及 D10 不出 `uncertain` 约束）；`pytest tests/unit -m "not gpu" -q` **183 passed**、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T33 追踪与上下文** `app/graph/tracing.py` + `app/graph/context.py`
  - 依赖：T02
  - 产出：实现 `app/graph/context.py`（`RunContext`、`ClassifierProtocol`、`DetectionRepoProtocol`、`make_runnable_config`、`get_ctx`，含 `use_cache` 与 `started_perf` 字段对齐 A4/A7/A10）与 `app/graph/tracing.py`（`@traced` 与 `NodeSkipped`，对齐 SPEC §6.3/D8/A6，单调时钟计时并显式锁定双参 `__signature__` 规避 T30 spike 坑点 3）及离线单测 `tests/unit/test_tracing.py`（7 个用例）
  - 验收：`pytest tests/unit -m "not gpu" -v` **190 passed**（含 `test_tracing.py` 7 passed 与 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过；节点抛异常时吞并异常正常返回并写入 `errors` + `trace(status="error")`，`emit` 严格按序收到 `node_start` → `node_end`，项目内无 `.venv`（`repo_venv= False`）

- [x] **T40 数据库** `app/db.py`
  - 依赖：T01、T02
  - 产出：实现叶子层 SQLite 仓储 `app/db.py`（`DetectionRepository` 与模块级 `init`、`insert`、`update`、`find_cached`、`get`、`list`，`insert`/`update` 统一接收 `result` 入参并序列化写入 `result_json` 列；按 SPEC §7 创建 `detections` 表、`idx_cache` 联合索引与 `feedback` 空表，开启 `WAL` 模式并显式关闭连接防 Windows 句柄锁；兼容 `RunContext.repo` 的 `DetectionRepoProtocol`）及离线单测 `tests/unit/test_db.py`（6 个用例）
  - 验收：`pytest tests/unit/test_db.py -v` **6 passed**（覆盖建表与 WAL 模式、增改查/分页与 `ensure_ascii=False` 落盘、正常记录命中缓存、**降级结果 `degraded=1` 不命中缓存**、**`pipeline_version` 变化后不命中缓存**及 `force_deep` 隔离）；全量非 GPU 单测 `pytest tests/unit -m "not gpu" -q` **196 passed**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T34 七个节点** `app/graph/nodes.py`
  - 依赖：T12、T20、T21、T22、T31、T33、T40
  - 产出：实现 `app/graph/nodes.py`（`intake`、`metadata_tool`、`local_classifier`、`router`、`artifact_tool`、`vlm_review`、`synthesizer`，全部统一双参 `(state, config)` 签名并配齐 SPEC §6.3 `node_end.summary`；`intake` 支持 `use_cache` 开关并在缓存命中时严格按 A10 回填 `task_id`、`cache_hit=True`、本次墙钟 `timing` 与 `cost=0` 同时保留原任务证据图 URL；`local_classifier` 严格先取 `ctx.gpu_sem` 再进 `asyncio.to_thread`；`router` 在 `node_start` 与 `node_end` 之间额外发射 `route_decision`；`vlm_review` 对 `OffVLM`/`VLM_MODE=off` 抛 `NodeSkipped` 标 `skipped` 且不计 `errors`）及离线单测 `tests/unit/test_nodes.py`（9 个用例）
  - 验收：AST + 运行时 code review 清单核验 7 个节点严格只写 SPEC §5.2 各自负责的专属 key 且两组并行分支写键零交集；`pytest tests/unit/test_nodes.py -v` **9 passed**、全量非 GPU 单测 `pytest tests/unit -m "not gpu" -q` **205 passed**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T35 图构建** `app/graph/builder.py`
  - 依赖：T30、T34
  - 产出：实现 `app/graph/builder.py`（`build_graph`、`export_mermaid` 及 CLI 导出入口：按 T30 定案正式采用 SPEC §4.1/§5.3 并行扇出与屏障汇合拓扑，**未启用 Plan B 串行**；两处条件边均显式传入目标列表 `path_map`，两处并行汇合采用列表入参 `add_edge([...], target)`），并同步将 `app/graph/tracing.py` 与 `app/graph/nodes.py` 中节点 `config` 参数注解统一修正为 `RunnableConfig` 以消除 `langgraph==1.3.0` 注入识别缺失与 `UserWarning`，新增离线单测 `tests/unit/test_builder.py`（3 个用例）
  - 验收：`python -m app.graph.builder` 零警告成功编译并导出完整 Mermaid 拓扑（完整包含 `__start__`/`__end__`、7 个节点及 SPEC §4.1 全部 12 条有向边）；`pytest tests/unit/test_builder.py -v` **3 passed**（验证快路径 `short_circuit`、深路径 `deep` 7 节点并行汇合与缓存命中 `cache_hit` 直达 `END`）；全量非 GPU 单测 `pytest tests/unit -m "not gpu" -q` **208 passed**（零警告）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T36 检测服务核心** `app/services/detection_service.py::run_detection`
  - 依赖：T35、T40
  - 产出：实现 `app/services/detection_service.py`（`DetectionError`、`run_detection`、`PipelineConfig` 快照与 `pipeline_version` 计算及默认编译图懒单例复用）：跑图前按 `use_cache=True` 写库 `status="running"` 并发射 `task_started`；图成功产出合法 `verdict` 后先写库 `status="succeeded"`（含 `degraded` 与 `result_json`）再发 `final`；图崩溃或未产生 `verdict` 时先写库 `status="failed"` 再发 `error(code="INTERNAL")` 并抛出 `DetectionError`；`use_cache=False`（A7）不读也不写数据库；新增离线单测 `tests/unit/test_detection_service.py`（6 个用例）
  - 验收：`pytest tests/unit/test_detection_service.py -v` **6 passed**（验证先落库后发 `final`、缓存命中同样发 `final`、降级记录不进缓存、`use_cache=False` 零 DB 读写、图崩溃/缺 `verdict` 发 `error` 且数据库写入 `status="failed"` 及 26 位 ULID 自动生成）；全量非 GPU 单测 `pytest tests/unit -m "not gpu" -q` **214 passed**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T37 CLI** `app/cli.py`
  - 依赖：T36
  - 产出：实现独立 CLI 入口 `app/cli.py`（`uv run python -m app.cli detect <img> [--deep] [--no-cache] [--vlm-mode ...] [--json] [--quiet]`）：脱离 FastAPI 独立调用 `run_detection()`；通过 `LazyLocalClassifier` 按需延迟导入并加载本地模型，确保缓存命中路径零权重加载与零 `torch` 导入开销；内置单行事件输出 `_make_cli_emit` 与终端结论摘要 `_format_verdict_summary`；新增离线单测 `tests/unit/test_cli.py`（5 个用例）
  - 验收（SPEC Phase 2）：`pytest tests/unit/test_cli.py -v` **5 passed**（全覆盖四类样本路径并打印 `route`/`reason`：① SD PNG → `short_circuit`、② 本地高置信 → `short_circuit`、③ 模糊区间 → `deep`、④ `--deep` → `deep`；`VLM_MODE=live` 且 `VLM_API_KEY=""` 时正常出结果且 `degraded=True`；二次检测同图 `cache_hit=True`、耗时 `< 100 ms` 且不重复调用本地分类器；`--no-cache` 绕过缓存）；真实 GPU CLI 端到端实测 `ai_01_midjourney.jpg` 首次 `short_circuit`（`fake_prob=0.999939`, `cuda/fp16`），第二次命中缓存 `cache_hit=True`、实测 **`total_ms=38 ms`**（`< 100 ms`），`--deep` 深路径端到端全通；全量非 GPU 单测 `pytest tests/unit -m "not gpu" -q` **219 passed in 7.22s**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）

- [x] **T38 图级黄金路径测试** `tests/integration/test_graph_paths.py`
  - 依赖：T36、T23
  - 产出：新增端到端图级集成测试 `tests/integration/test_graph_paths.py`（8 个用例，通过 `run_detection()` + `build_graph()` + `FakeClassifier` / `monkeypatch` 注入本地分数 + `MockVLM` / `FailingVLM` / `OffVLM` + 临时 SQLite 仓储）：覆盖 ① SD PNG 元数据硬证据短路、② 本地高置信（`0.96 >= hi` 判 `fake` 与 `0.04 <= lo` 判 `real`）短路、③ 模糊区间 `0.55` 深路径并行扇出汇合与证据图落盘、④ `force_deep=True` 覆盖高置信本地分数走深路径、⑤ `FailingVLM` 降级出结果且不入缓存与 `OffVLM` 标记 `skipped`、⑥ 二次检测同图精确去重缓存命中 `< 100 ms` 且按 A10 回填
  - 验收：`pytest tests/integration/test_graph_paths.py -v` **8 passed in 2.07s**；全量非 GPU 测试 `.\scripts\tasks.ps1 test -q` **227 passed, 8 deselected in 15.93s**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，项目内无 `.venv`（`repo_venv= False`）；**里程碑 M2（图可独立运行）全部达成**

- [x] **D04b 原图 ≥ 100 张**（D6 晚检查点，SPEC 硬性要求）
  - 验收：已在 `D04c` 一并扩充至 **128 张**去重原图（`real=64`, `fake=64`），满足 `>= 100` 检查点要求

---

## Phase 3（D7–D8）：API + SSE + UI → Gate 1

- [x] **T50 任务管理器** `app/services/task_manager.py`
  - 依赖：T02
  - 产出：实现 `app/services/task_manager.py`（`TaskRun`、`TaskManager`、`TaskNotFoundError`：按任务维护单调递增 `seq`、内存缓冲 `events`/`buffer`、`asyncio.Condition`、`done`、`finished_at` 与后台任务强引用 `runner`；`emit()` 校验事件循环线程亲和性、自动补全 `seq`/`task_id`/`ts` 信封并在终态 `final`/`error` 时自动标记完成；`subscribe(after_seq)` 支持晚订阅全量补齐、`after_seq` 断线续传且不在持锁期间 `yield`；`TaskManager` 提供 `cleanup_expired()` 与后台周期性 TTL 清理协程启停生命周期）及离线单测 `tests/unit/test_task_manager.py`（7 个用例）
  - 验收：`pytest tests/unit/test_task_manager.py -v` **7 passed**（覆盖 T02 事件信封补全、运行中与结束后晚订阅完整补齐事件、`after_seq=0` 等边界续传、`done`/`mark_done` 后多并发及慢消费者退出、TTL 过期任务清理且保留未超期/运行中任务、后台清理协程启停及跨线程调用 `emit` 拦截）；全量非 GPU 测试 `.\scripts\tasks.ps1 test -q` **234 passed, 8 deselected**（含 `test_layering.py` 28 passed）、`ruff check app eval tests scripts` 全通过，未引入 FastAPI/LangGraph 代码且项目内无 `.venv`（`repo_venv=False`）

- [x] **T51 应用入口** `app/main.py` + `api/errors.py` + `logging_setup.py`（最小可用版本）
  - 依赖：T01、T12、T22、T35、T40、T50
  - 产出：实现 `app/logging_setup.py`（叶子层单行 `kv`/`json` 日志与 `task_id` contextvar）、`app/api/errors.py`（`APIError` 与全局异常处理器，统一 SPEC §6.2 错误体）、`app/main.py`（`create_app` + lifespan 按 ARCHITECTURE §5.1 顺序初始化 DB、本地分类器加载预热、VLM、GPU 信号量、LangGraph 编译图与 `TaskManager` TTL 清理，挂载 `/artifacts`、`/`、`/healthz`）
  - 验收：`tests/api/test_demo_flow.py` 与 `tests/unit/test_layering.py` 全绿；`/healthz` 返回 `model_id`、`device`、`precision`、`pipeline_version`、`vlm_mode`

- [x] **T52 检测路由** `api/routes.py`
  - 依赖：T36、T50、T51
  - 产出：实现 `POST /api/v1/detections`（流式分块限额 413、A14 MIME + Pillow 格式校验 415、`verify()` 与长边上限 422、按 `data/uploads/{sha256}.{ext}` 原子落盘、`TaskManager.create` + 后台 `run_detection` 挂载 `runner` 强引用返回 202）与 `GET /api/v1/detections/{id}`（先查 TaskManager 再查 DB，未知返回 404 `TASK_NOT_FOUND`）
  - 验收：`tests/api/test_demo_flow.py` 验证 202/413/415/422/404 与落盘结果查询全通

- [x] **T53 SSE 端点** `api/sse.py`
  - 依赖：T50、T51
  - 产出：基于 `sse-starlette` 实现 `GET /api/v1/detections/{task_id}/events`（支持 `Last-Event-ID` 请求头与 `?last_event_id=` 续传重放、`: ping` 心跳、收到 `final`/`error` 关闭流、未知任务返回 404 JSON）
  - 验收：`tests/api/test_demo_flow.py` 验证 `seq` 连续无缺、`Last-Event-ID` 精确补齐后续事件与终态自动关闭

- [x] **T54 单页 UI** `app/static/index.html`
  - 依赖：T52、T53（只依赖接口契约，可以先对照 SPEC 6.3 的事件样例写）
  - 产出：132 行零依赖原生 HTML/CSS/JS + `EventSource` 单页应用：展示 `/healthz` 状态、图片上传与 `force_deep` 开关、7 节点实时流转（跳过节点灰显）、路由决策、结论与 `confidence`（标注"未校准，非概率"）、`reasons` 及原图 / ELA / FFT 三图并排对比
  - 验收：代码 132 行（≤ 150 行），`GET /` 返回 200 UTF-8 HTML，`ruff check app eval tests scripts` 与全量非 GPU 测试（235 passed）通过

- [ ] **T55 API 测试** `tests/api/*`
  - 依赖：T52、T53
  - 验收：上传校验、SSE 顺序、重连重放、并发提交 5 张图（用 FakeClassifier 验证信号量串行生效、无死锁）全部通过

- [ ] **T56 Gate 1 验收**
  - 依赖：T38、T54、T55
  - 验收：SPEC Phase 3 的全部勾选项通过，包括真 GPU 下并发 5 张不 OOM；录一段 ≤ 60 秒的演示 GIF
  - **未通过时**：前端缩减为 Swagger + curl，直接进入 Phase 4

- [x] **D04c 原图 ≥ 120 张**（P0 下限，最晚在 D9 跑评测前达到）
  - 产出：在 `data/eval/raw/ext/{real,ai}/` 新增 40 张去重原图（`real +20`, `fake +20`，保留原始字节零重编码，来源直链追加记录于 `data/eval/raw/ext/manifest.csv`），并已同步重新生成 `D02` 扰动产物（384 张：`jpeg_q70=128`, `resize_q75=128`, `crop80=128`）与 `D03` 主清单 `data/eval/manifest.csv`（512 行）
  - 验收：`manifest.csv` 仅原图口径（`group=clean`）实测：**真实原图 `64` 张**（`>= 60`：Canon EOS R5 ×13、SONY ILCE-7M3 ×15、Google Pixel 8 Pro ×13、Nikon Z 7 ×11、iPhone 15 Pro ×6、Canon EOS 5D Mark IV ×3、Nikon D850 ×2、Xiaomi 15 Ultra ×1）、**伪造原图 `64` 张**（`>= 60`：Midjourney ×22、Stable Diffusion ×22、DALL-E 3 ×20，覆盖 3 种生成器）、**总原图 `128` 张**（`>= 120`），按 `base_id` 划分 `dev=38, test=90`，全量 128 张通过 `open_safe` 解码与 SHA-256 唯一性校验（`bad=0`）

---

## Phase 4（D9–D11）：离线评测

- [x] **T60 评测基础模式** `eval/modes.py` + `eval/run.py`（local_only、vlm_only）
  - 依赖：T12、T22、D03、D04c
  - 产出：实现 `eval/modes.py` 与 `eval/run.py`（支持 `local_only` / `vlm_only`、`--vlm live|replay|mock|off`、缓存优先断点续传 + `RecordingVLM` 自动录制、`per_sample.jsonl` 与 `config.json` 落盘）
  - 验收：`dev` 集 152 张实测跑通并录制 148/152 VLM 缓存（4 条触发服务端内容审核 400 优雅降级），`replay` 模式零 API 调用全通

- [x] **T61 agent 与 agent_no_vlm 模式**
  - 依赖：T60、T36、T56（或已决定降级）
  - 产出：在 `eval/modes.py` 中接入 `run_detection(use_cache=False)`（A7）、`OffVLM`（A6）、`--force-deep-all` 与 replay 延迟 `recorded` 口径计算
  - 验收：`eval/results/dev_final_replay/summary.md` 在 `dev` 集 152 张上用 `--vlm replay` 跑通全部 4 种模式

- [x] **T62 指标与报告** `eval/metrics.py` + `eval/report.py`（与 T61 可并行）
  - 依赖：T60（只需要 per_sample 的格式）
  - 产出：实现 `eval/metrics.py`（Acc 双口径、P/R/F1、abstain rate、95% Wilson CI、整体及分路径 p50/p95、VLM 调用率、成本降幅、group/source 分组及 < 3pt 显著性标注）与 `eval/report.py`（`summary.md` 渲染）
  - 验收：`tests/integration/test_eval_metrics.py` 手算小样本对拍通过，`tests/unit/test_layering.py` 28 passed

- [x] **T63 阈值扫描** `eval/sweep.py`
  - 依赖：T61、T62
  - 产出：实现 `eval/sweep.py`（离线回放 `decide_route` + `fuse`，覆盖 5×4 阈值 × 6 组权重共 120 组组合，输出 `sweep.csv` 与 `pareto.png`）及选型说明 `docs/sweep_dev_selection.md`
  - 验收：在 `dev` 集选定最优参数 `ROUTER_LO=0.02`, `ROUTER_HI=0.97`, `FUSE_W_LOCAL=0.2`, `FUSE_W_VLM=0.8`（F1=`0.8391`, Acc=`80.26%`, VLM 调用率=`30.26%`），已写入 `.env` 与 `.env.example`

- [ ] **T64 test 冻结运行**
  - 依赖：T63
  - 验收（D11）：`python -m eval.run --split test --modes local_only,vlm_only,agent,agent_no_vlm` 只跑一次，生成 `.test_lock`；`summary.md` 包含 SPEC 8.4 的全部指标
  - 兜底：跑不出来时改用 dev 结果，并在 README 注明"未在冻结 test 上验证"

- [ ] **T65 Failure Analysis** `docs/failure_analysis.md`
  - 依赖：T64（来不及时可以先用 dev）
  - 验收：≥ 5 个 badcase，附截图和原因假设；"高置信但判错"的情况单独成节

---

## Phase 5（D12–D13）：打磨与文档

- [ ] **T70 结构化日志补全**
  - 依赖：T36
  - 验收：任意一个任务都能用 `task_id` 串起所有节点的耗时

- [ ] **T71 README**
  - 依赖：T56、T64、T65
  - 验收：包含架构图、LangGraph 流程图、结果表与 Pareto 图、局限性、Future Work、演示 GIF；**每个量化数字都能在 `eval/results/` 中找到出处**

- [ ] **T72 一键命令与新机验证**
  - 依赖：T56、T64、T71
  - 验收：`.\scripts\tasks.ps1 test` / `.\scripts\tasks.ps1 run` 一次成功；在全新克隆上（Windows 原生）照着 README 操作，15 分钟内能跑起来

- [ ] **T73 面试材料**
  - 依赖：T71
  - 产出：演示脚本、3 分钟讲稿、SPEC 10.2 中 10 道题的书面答案（每题都对应到代码或数据）

### P1（只在 Gate 1 提前通过时做；按下面顺序，每项 ≤ 半天）
- [ ] **P10 FP16 vs FP32 对比**（F10）：依赖 T12
- [ ] **P11 blind vs informed prompt 消融**（F11）：依赖 T63（基于 replay，需额外录制一次 informed 的结果）
- [ ] **P09 `GET /detections` 历史列表**（F9）：依赖 T40、T52
- [ ] **P13 CPU-only Dockerfile + compose**（F13）：依赖 T72
- [ ] **P12 C2PA 读取**（F12）：依赖 T20，使用 `try-import`，失败时跳过

---

## D14：缓冲
只修 bug、补 README、模拟面试。**不开新功能。**

---

## 附：日程对照

| 天 | 主线 | 支线 / 可插空 |
|---|---|---|
| D1 | T00、T01、T02、T03、T10 | D01 |
| D2 | T11、T12 → **M0** | **T30 spike** |
| D3 | T20、T21 | **T30 收尾并给出结论**、D02、T31 |
| D4 | T22、T23 → **M1** | D03、T32、D04a |
| D5 | T33、T40、T34 | — |
| D6 | T35、T36、T37、T38 → **M2** | D04b |
| D7 | T50、T51、T52、T53 | — |
| D8 | T54、T55、T56 → **Gate 1** | D04c |
| D9 | T60、T62 | — |
| D10 | T61、T63 | — |
| D11 | T64、T65 → **M3** | — |
| D12 | T70、T71、P1 | — |
| D13 | T72、T73 | — |
| D14 | 缓冲 | — |
