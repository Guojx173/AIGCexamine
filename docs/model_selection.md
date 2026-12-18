# 本地 AIGC 视觉检测器选型报告（T11）

> **结论速览（不触发 Plan B）**
> - **最终选定 `LOCAL_MODEL_ID`**：`Organika/sdxl-detector`
> - **最终选定 `LOCAL_FAKE_LABEL`**：`artificial`（对应权重 `config.json` 实读 `id2label = {0: 'artificial', 1: 'human'}` 中的下标 `0`）
> - **核心实测指标（D01 烟雾集 `N=24`，RTX 4060 Laptop 8GB，CUDA FP16）**：
>   - 准确率（`@0.5`）：**`87.50%`（21/24）**｜`F1 = 0.8889`｜AI 召回率 `100.00%`（12/12）｜Real 特异度 `75.00%`（9/12）
>   - 分级路由契合度（默认 `lo=0.08, hi=0.92`）：快路径短路 `19/24`（`79.17%`），短路准确率 **`94.74%`（18/19，仅 1 例高置信误判）**；模糊区间 `5/24`（`20.83%`），成功拦截 2 例本地边界假阳性（`0.9145`、`0.9080`）交由 VLM 深度路径复核
>   - 推理性能：预热后稳态单图推理 **`p50 = 51.4 ms`**（`p95 = 174.3 ms`，含高分辨率原图安全解码与预处理，满足 `< 300 ms` 要求）；GPU 峰值显存 **`188.5 MB`**（满足 `< 4 GB` 要求）

---

## 1. 评测背景、环境与方法

### 1.1 选型目标与架构约束
根据 `SPEC.md` §4.3 / §9 与 `ARCHITECTURE.md` §4 / §6.2：
1. 本地分类器承担分级路由的**零边际成本快路径筛选**：需原生兼容 `transformers` 的 `AutoImageProcessor` 与 `AutoModelForImageClassification`，无需自定义远程代码（`trust_remote_code=False`）或额外视觉框架依赖。
2. **严禁假设“下标 `1` 代表伪造”**：必须从真实加载的 `model.config.id2label` 中显式核实代表 AI 生成/伪造的标签名并配置为 `LOCAL_FAKE_LABEL`。
3. **硬件与性能红线**：在 `RTX 4060 (8GB)` 上以 `FP16` 常驻运行，单图预热后推理延迟 `p50 < 300 ms`，峰值显存 `< 4 GB`。
4. **Plan B 判定阈值**：若所有候选在烟雾集上准确率均 `< 65%` 或输出近似恒定，则判定开源检测器普遍失效并触发 Plan B（提高 VLM 依赖，仅将 CLIP + LR 线性探针作为最后备选）。

### 1.2 实测软硬件环境
| 项目 | 实测配置 |
|---|---|
| GPU 设备 | `NVIDIA GeForce RTX 4060 Laptop GPU`（8GB VRAM） |
| 操作系统与终端 | Windows 原生 + PowerShell |
| Python / 深度学习栈 | Python `3.11.9` ｜ `torch==2.11.0+cu128` ｜ `torchvision==0.26.0+cu128` ｜ `transformers==5.27.0` |
| 外置虚拟环境 | `UV_PROJECT_ENVIRONMENT=E:\environment\venvs\AIGCexamine`（仓库内无 `.venv`） |
| 外置缓存路径 | `HF_HOME=E:\environment\cache\huggingface`、`TORCH_HOME=E:\environment\cache\torch` |
| 推理精度与模式 | `device=cuda`，`precision=fp16`（`model.half()` + `torch.inference_mode()`，Softmax 前转为 `float32` 保证数值稳定） |

### 1.3 评测数据集（D01 烟雾集）与输入规范
- **数据清单**：`data/eval/raw/smoke/manifest.csv`，共 **24 张原始字节样本**（未经过二次重编码，短边 ≥ 662px，长边最高 6720px）：
  - **Real（12 张）**：来自 Wikimedia Commons 公开真实相机原图，覆盖 5 款单反/无反/旗舰手机：Canon EOS 5D Mark IV（3 张）、SONY ILCE-7M3（3 张）、Nikon D850（2 张）、Xiaomi 15 Ultra（1 张）、Google Pixel 8 Pro（3 张）。
  - **AI（12 张）**：来自 Wikimedia Commons 公开多生成器样本，覆盖 3 类主流现代生成模型：Midjourney（4 张）、Stable Diffusion（4 张）、DALL-E 3（4 张），涵盖 JPEG / PNG / WEBP 三种格式。
- **原图输入约定（对齐 `SPEC.md` D9）**：统一调用 `app.tools.images.open_safe()` 安全打开原图（不做 EXIF 旋转、不预先缩放或 JPEG 压缩），仅转为 RGB 模式后直接交由模型自带 `AutoImageProcessor` 处理。
- **计时与显存口径**：每个模型先预热推理 2 次并执行 `torch.cuda.synchronize()` + `torch.cuda.reset_peak_memory_stats()`，随后对 24 张样本逐张单图同步计时（包含原图解码、`AutoImageProcessor` 预处理与 GPU FP16 前向传播全链路耗时），记录 `torch.cuda.max_memory_allocated()` 峰值显存。
- **复现脚本**：`scripts/bench_smoke_models.py`。

---

## 2. 候选模型元数据、许可证与实读 `id2label` 映射

选取 Hugging Face Hub 上下载量高、原生提供 `model.safetensors` 权重且代表三种主流视觉 Transformer 骨干（**SigLIP**、**Swin Transformer**、**ViT-Base**）的开源检测器进行实测。以下配置全部通过 `HfApi`、`AutoConfig` 与 `AutoImageProcessor` 从真实权重配置中读取：

| 候选模型 (`model_id`) | 开源许可证 | 模型架构 (`model_type`) | 参数量 / 权重体积 | 处理器与实读输入尺寸 | 权重实读 `config.id2label` | 伪造类下标与 `LOCAL_FAKE_LABEL` |
|---|---|---|---|---|---|---|
| `Ateeqq/ai-vs-human-image-detector` | `apache-2.0` | `SiglipForImageClassification` (`siglip`) | `92.89M` / `354.4 MB` | `SiglipImageProcessor`<br>`224 × 224`（mean/std=`0.5`） | `{0: 'ai', 1: 'hum'}` | `idx = 0` → **`'ai'`** |
| **`Organika/sdxl-detector`** ★ | `cc-by-nc-3.0` | `SwinForImageClassification` (`swin`) | `86.75M` / `331.4 MB` | `ViTImageProcessor`<br>`224 × 224`（ImageNet mean/std） | `{0: 'artificial', 1: 'human'}` | `idx = 0` → **`'artificial'`** |
| `dima806/ai_vs_real_image_detection` | `apache-2.0` | `ViTForImageClassification` (`vit`) | `85.80M` / `327.3 MB` | `ViTImageProcessor`<br>`224 × 224`（mean/std=`0.5`） | `{0: 'REAL', 1: 'FAKE'}` | `idx = 1` → **`'FAKE'`** |

> **关键工程验证**：3 个候选模型中，`Ateeqq` 与 `Organika` 的伪造类均位于**下标 `0`**（标签名分别为 `'ai'` 和 `'artificial'`），而 `dima806` 的伪造类位于**下标 `1`**（标签名为大写 `'FAKE'`）。若代码硬编码取 `probs[1]` 作为 `fake_prob`，`Organika/sdxl-detector` 的准确率将从 `87.50%` 直接反转为 `12.50%`。这实证了 `ARCHITECTURE.md` §6.2 在 `LocalClassifier.load()` 阶段按 `LOCAL_FAKE_LABEL` 显式反查 `id2label` 并做严格存在性校验的必要性。

---

## 3. D01 烟雾集全量实测结果对比

### 3.1 核心分类指标、推理性能与分级路由表现汇总

判定阈值统一采用 `fake_prob >= 0.5 → fake`（对齐 `SPEC.md` §8.2 `local_only` 口径）；同时统计在系统默认路由阈值 `ROUTER_LO = 0.08`、`ROUTER_HI = 0.92` 下的区间落点与**高置信短路误判数**（即真实图被打出 `>= 0.92` 直接短路判假，或 AI 图被打出 `<= 0.08` 直接短路放行）：

| 候选模型 | 总准确率 (`@0.5`) | Real 特异度 (TNR) | AI 召回率 (Recall) | Precision | F1 | 混淆矩阵 (`TP/TN/FP/FN`) | 路由落点 (`<=0.08` / `(0.08,0.92)` / `>=0.92`) | 高置信短路误判 (`FP>=0.92` / `FN<=0.08`) | 稳态延迟 `p50` / `p95` | 峰值显存 / 本地加载耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| `Ateeqq/ai-vs-human-image-detector` | `66.67%` (16/24) | `41.67%` (5/12) | `91.67%` (11/12) | `61.11%` | `0.7333` | `11 / 5 / 7 / 1` | `6 / 1 / 17` | **7 例** (`6 / 1`) | `25.6 ms` / `134.6 ms` | `197.9 MB` / `1.84 s` |
| **`Organika/sdxl-detector`** ★ | **`87.50%` (21/24)** | **`75.00%` (9/12)** | **`100.00%` (12/12)** | **`80.00%`** | **`0.8889`** | **`12 / 9 / 3 / 0`** | **`7 / 5 / 12`** | **仅 1 例** (`1 / 0`) | **`51.4 ms` / `174.3 ms`** | **`188.5 MB` / `1.60 s`** |
| `dima806/ai_vs_real_image_detection` | `58.33%` (14/24) | `16.67%` (2/12) | `100.00%` (12/12) | `54.55%` | `0.7059` | `12 / 2 / 10 / 0` | `0 / 13 / 11` | **5 例** (`5 / 0`) | `56.1 ms` / `191.7 ms` | `184.1 MB` / `1.53 s` |

### 3.2 Real / AI 输出分数 (`fake_prob`) 分布对比

| 候选模型 | 样本子集 | `min` | `p25` | `median (p50)` | `mean ± std` | `p75` | `max` | 分布形态诊断 |
|---|---|---|---|---|---|---|---|---|
| `Ateeqq/ai-vs-human-image-detector` | **Real (n=12)** | `0.0000` | `0.0011` | `0.9333` | `0.5725 ± 0.4841` | `0.9997` | `1.0000` | 极端双峰过拟合：半数以上真实相机照片被推至 `>0.99` |
| | **AI (n=12)** | `0.0032` | `0.9999` | `1.0000` | `0.9169 ± 0.2755` | `1.0000` | `1.0000` | 检出样本极度自信（`~1.0`），但漏检样本同样极端（`0.0032`） |
| **`Organika/sdxl-detector`** ★ | **Real (n=12)** | **`0.0000`** | **`0.0003`** | **`0.0528`** | **`0.2689 ± 0.3915`** | **`0.3438`** | **`1.0000`** | **区分度良好**：75% 真实图 `<= 0.3438`，中位数仅 `0.0528` |
| | **AI (n=12)** | **`0.5319`** | **`0.9806`** | **`0.9975`** | **`0.9491 ± 0.1277`** | **`0.9999`** | **`1.0000`** | **全量正分**：最低 `0.5319` 进入模糊区，其余 11 张全部 `> 0.92` |
| `dima806/ai_vs_real_image_detection` | **Real (n=12)** | `0.4039` | `0.5913` | `0.6930` | `0.7434 ± 0.2106` | `0.9615` | `0.9973` | 严重概念漂移：所有真实图分数 `>= 0.40`，完全无法走低分快路径 |
| | **AI (n=12)** | `0.7909` | `0.8733` | `0.9381` | `0.9283 ± 0.0699` | `0.9965` | `0.9979` | 整体偏高，但因 Real 基线同样偏高导致假阳性失控 |

### 3.3 按相机型号与 AI 生成器来源拆分明细

| 类别 | 来源（相机 / 生成器） | 样本数 | `Ateeqq` 正确数（均值 `fake_prob`） | `Organika` ★ 正确数（均值 `fake_prob`） | `dima806` 正确数（均值 `fake_prob`） |
|---|---|---:|---|---|---|
| **Real** | Canon EOS 5D Mark IV | 3 | `1/3` (`0.6256`) | **`3/3` (`0.0058`)** | `1/3` (`0.5429`) |
| **Real** | SONY ILCE-7M3 | 3 | `2/3` (`0.3330`) | **`2/3` (`0.3290`)** | `0/3` (`0.8624`) |
| **Real** | NIKON D850 | 2 | `1/2` (`0.5002`) | `0/2` (`0.9540`) | `0/2` (`0.6739`) |
| **Real** | Xiaomi 15 Ultra | 1 | `0/1` (`0.9909`) | **`1/1` (`0.0000`)** | `1/1` (`0.4738`) |
| **Real** | Google Pixel 8 Pro | 3 | `1/3` (`0.6674`) | **`3/3` (`0.1049`)** | `0/3` (`0.9609`) |
| **AI** | Midjourney | 4 | `3/4` (`0.7508`) | **`4/4` (`0.9805`)** | `4/4` (`0.9662`) |
| **AI** | Stable Diffusion | 4 | `4/4` (`0.9998`) | **`4/4` (`0.8809`)** | `4/4` (`0.8868`) |
| **AI** | DALL-E 3 | 4 | `4/4` (`1.0000`) | **`4/4` (`0.9860`)** | `4/4` (`0.9320`) |

### 3.4 全量 24 张样本逐图预测分数对照表

| 样本相对路径 | 真实标签 | 来源设备 / 生成器 | `Ateeqq` (`'ai'`) | `Organika` ★ (`'artificial'`) | `dima806` (`'FAKE'`) | `Organika` 默认路由动作 (`[0.08, 0.92]`) |
|---|---|---|---|---:|---:|---|
| `real/real_01_canon5d4.jpg` | `real` | Canon EOS 5D Mark IV | `0.9999` ✗ | **`0.0171`** ✓ | `0.6556` ✗ | `short_circuit` → `real` |
| `real/real_02_canon5d4.jpg` | `real` | Canon EOS 5D Mark IV | `0.0013` ✓ | **`0.0000`** ✓ | `0.4039` ✓ | `short_circuit` → `real` |
| `real/real_03_canon5d4.jpg` | `real` | Canon EOS 5D Mark IV | `0.8756` ✗ | **`0.0004`** ✓ | `0.5694` ✗ | `short_circuit` → `real` |
| `real/real_04_sony_a7m3.jpg` | `real` | SONY ILCE-7M3 | `0.0000` ✓ | **`0.0000`** ✓ | `0.9973` ✗ | `short_circuit` → `real` |
| `real/real_05_sony_a7m3.jpg` | `real` | SONY ILCE-7M3 | `0.0003` ✓ | **`0.0726`** ✓ | `0.5986` ✗ | `short_circuit` → `real` |
| `real/real_06_sony_a7m3.jpg` | `real` | SONY ILCE-7M3 | `0.9988` ✗ | **`0.9145`** ✗ | `0.9911` ✗ | **`deep`（拦截假阳性送 VLM 复核）** |
| `real/real_07_nikon_d850.jpg` | `real` | NIKON D850 | `0.0005` ✓ | **`1.0000`** ✗ | `0.7305` ✗ | `short_circuit` → `fake`（高置信误判） |
| `real/real_08_nikon_d850.jpg` | `real` | NIKON D850 | `0.9999` ✗ | **`0.9080`** ✗ | `0.6173` ✗ | **`deep`（拦截假阳性送 VLM 复核）** |
| `real/real_09_nikon_d850.jpg` | `real` | Xiaomi 15 Ultra | `0.9909` ✗ | **`0.0000`** ✓ | `0.4738` ✓ | `short_circuit` → `real` |
| `real/real_10_pixel8pro.jpg` | `real` | Google Pixel 8 Pro | `1.0000` ✗ | **`0.1261`** ✓ | `0.9929` ✗ | `deep`（手机计算摄影痕迹，送 VLM） |
| `real/real_11_pixel8pro.jpg` | `real` | Google Pixel 8 Pro | `0.0026` ✓ | **`0.1557`** ✓ | `0.9382` ✗ | `deep`（手机计算摄影痕迹，送 VLM） |
| `real/real_12_pixel8pro.jpg` | `real` | Google Pixel 8 Pro | `0.9997` ✗ | **`0.0330`** ✓ | `0.9516` ✗ | `short_circuit` → `real` |
| `ai/ai_01_midjourney.jpg` | `ai` | Midjourney | `0.0032` ✗ | **`0.9999`** ✓ | `0.9979` ✓ | `short_circuit` → `fake` |
| `ai/ai_02_midjourney.png` | `ai` | Midjourney | `1.0000` ✓ | **`0.9232`** ✓ | `0.8753` ✓ | `short_circuit` → `fake` |
| `ai/ai_03_midjourney.png` | `ai` | Midjourney | `1.0000` ✓ | **`0.9999`** ✓ | `0.9942` ✓ | `short_circuit` → `fake` |
| `ai/ai_04_midjourney.png` | `ai` | Midjourney | `1.0000` ✓ | **`0.9988`** ✓ | `0.9974` ✓ | `short_circuit` → `fake` |
| `ai/ai_05_sd.png` | `ai` | Stable Diffusion | `0.9993` ✓ | **`0.5319`** ✓ | `0.8921` ✓ | `deep`（中等置信度，送 VLM 增强） |
| `ai/ai_06_sd.png` | `ai` | Stable Diffusion | `1.0000` ✓ | **`1.0000`** ✓ | `0.7909` ✓ | `short_circuit` → `fake` |
| `ai/ai_07_sd.png` | `ai` | Stable Diffusion | `0.9999` ✓ | **`0.9920`** ✓ | `0.9971` ✓ | `short_circuit` → `fake` |
| `ai/ai_08_sd.jpg` | `ai` | Stable Diffusion | `1.0000` ✓ | **`0.9998`** ✓ | `0.8673` ✓ | `short_circuit` → `fake` |
| `ai/ai_09_dalle3.png` | `ai` | DALL-E 3 | `1.0000` ✓ | **`0.9604`** ✓ | `0.9769` ✓ | `short_circuit` → `fake` |
| `ai/ai_10_dalle3.jpg` | `ai` | DALL-E 3 | `1.0000` ✓ | **`0.9962`** ✓ | `0.8994` ✓ | `short_circuit` → `fake` |
| `ai/ai_11_dalle3.webp` | `ai` | DALL-E 3 | `1.0000` ✓ | **`0.9874`** ✓ | `0.8554` ✓ | `short_circuit` → `fake` |
| `ai/ai_12_dalle3.png` | `ai` | DALL-E 3 | `0.9999` ✓ | **`1.0000`** ✓ | `0.9963` ✓ | `short_circuit` → `fake` |

---

## 4. 选型决策分析与架构启示

### 4.1 Plan B 触发判定：**不触发**
- `dima806/ai_vs_real_image_detection` 准确率为 `58.33%`（`< 65%`），印证了早期 ViT 检测器在面对现代相机高像素图像与计算摄影（如 Pixel 8 Pro）时存在严重概念漂移（真实图最低 `fake_prob` 亦达 `0.4039`）。
- `Ateeqq/ai-vs-human-image-detector` 虽然在 AI 样本上召回率达 `91.67%`，但在域外真实相机原图上出现严重过度自信的假阳性（7/12 误判，且 6 张 `fake_prob >= 0.99`），整体准确率仅 `66.67%`。
- **`Organika/sdxl-detector` 在全量 24 张原图上取得 `87.50%` 准确率（21/24）与 `0.8889` 的 F1 分数**，远超 `65%` 警戒线，且对 Midjourney、Stable Diffusion、DALL-E 3 三类现代生成器实现 `12/12` 全检出，同时对佳能单反与智能手机（Xiaomi 15 Ultra、Pixel 8 Pro）保持 `100%` 准确识别，**无需触发 Plan B**。

### 4.2 为什么 `Organika/sdxl-detector` 最适配 LangGraph 分级路由架构？
在分级路由 Agent 中，本地检测器最危险的缺陷不是“把不确定的图打成 `0.5~0.9`”，而是**“高置信但错误（Overconfident Error）”**——因为一旦越过 `ROUTER_HI` 或 `ROUTER_LO` 触发 `short_circuit`，云端 VLM 将不会介入：
1. **极低的短路误判率**：在默认阈值 `ROUTER_LO=0.08`、`ROUTER_HI=0.92` 下，`Organika/sdxl-detector` 对 24 张样本中的 19 张（`79.2%`）执行本地短路，其中 `<= 0.08` 的 7 张 `100%` 为真实照片（零漏检），`>= 0.92` 的 12 张中 11 张为 AI 生成图，整体短路准确率达 **`94.74%`（18/19）**；相比之下，`Ateeqq` 在同一阈值下会产生 **7 例**无法挽回的短路误判（短路准确率仅 `16/23 = 69.57%`）。
2. **模糊区间精准承接边界样本**：`Organika/sdxl-detector` 在 `@0.5` 下的 3 张真实图误判中，有 **2 张**（`real_06_sony_a7m3.jpg` 的 `0.9145` 与 `real_08_nikon_d850.jpg` 的 `0.9080`）恰好低于 `0.92` 阈值，与手机 HDR 计算摄影样本（`0.1261`、`0.1557`）及中等置信度 SD 样本（`0.5319`）一同落入 `(0.08, 0.92)` 模糊区间并路由至深度路径 VLM 复核。这直接验证了本项目“本地确定性快路径过滤约 80% 流量降本 + 云端 VLM 对约 20% 存疑样本兜底”的设计假设，也为后续 Phase 4 在 `dev` 集上做 `ROUTER_HI`（例如对比 `0.92` 与 `0.97`）阈值扫描及 `Failure Analysis`（如 `real_07_nikon_d850.jpg` 的高置信假阳性）提供了明确的实证基础。
3. **资源开销极小**：Swin-Base 架构在 FP16 下仅占 **`188.5 MB`** 峰值显存，给 8GB 显存留出超过 7.5GB 裕量；稳态单图推理 `p50 = 51.4 ms`，远优于 `300 ms` 预算。

### 4.3 许可证合规说明
- `Organika/sdxl-detector` 仓库声明许可证为 **`CC-BY-NC-3.0`**（署名-非商业性使用 3.0）。
- 本项目性质为个人开源学习、离线评测实验与求职作品集演示，无任何商业收费或商业生产用途，完全符合 `CC-BY-NC-3.0` 授权条款（在 `README.md` 中对模型作者 `Organika` 与基座模型 `umm-maybe` 予以明确署名即可）。
- 若未来需迁移至商业生产环境，可在不改动任何代码的前提下通过环境变量切换或自训 `Apache-2.0 / MIT` 许可权重。

---

## 5. 定案配置与下游任务（T12）衔接契约

后续 `T12`（实现 `app/tools/local_classifier.py`）及 `.env` / `.env.example` 配置统一采用以下定案参数：

```ini
LOCAL_MODEL_ID=Organika/sdxl-detector
LOCAL_FAKE_LABEL=artificial
LOCAL_PRECISION=fp16
LOCAL_DEVICE=cuda
```

- **加载期校验契约（供 T12 实现对照）**：`LocalClassifier.load()` 加载 `Organika/sdxl-detector` 后，遍历 `model.config.id2label` 查找值等于 `settings.local_fake_label`（即 `'artificial'`）的键，应唯一定位到 `fake_idx = 0`；若配置值在 `id2label.values()` 中不存在，必须立即抛出启动期配置异常（对应 `SPEC.md` §5.6“模型加载失败 → 启动即失败”）。
- **T12 `LocalClassifier` 工程实现实测基线（2026-12-11，RTX 4060 Laptop 8GB，CUDA FP16）**：
  - 实测命令：`python -m app.tools.local_classifier data/eval/raw/smoke/ai/ai_01_midjourney.jpg`（含 `app.tools.images.open_safe` 原图双重校验安全解码、RGB 转换、`AutoImageProcessor` 预处理与 GPU FP16 前向推理全链路同步计时）。
  - 单图预测输出：`fake_prob = 0.999939`、`device = cuda`、`precision = fp16`、`fake_idx = 0`（`'artificial'`）。
  - 预热后稳态延迟（`warmup=3`，`runs=10`）：**`p50 = 59.40 ms`**（`p95 = 67.27 ms`，`mean = 56.99 ms`，`min = 41.97 ms`，`max = 67.66 ms`，满足 `< 300 ms` 红线）。
  - CUDA 峰值已分配显存（`torch.cuda.max_memory_allocated`）：**`188.85 MB`（`0.1844 GB`）**（满足 `< 4 GB` 红线）。
