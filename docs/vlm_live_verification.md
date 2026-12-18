# 云端 VLM 百炼实网验收记录（T22）

- **验收时间**：`2026-12-13 00:50:14 +0800`
- **服务端点（`VLM_BASE_URL`）**：`https://ws-qa4bzaenuwuhpgy9.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`
- **模型标识（`VLM_MODEL`）**：`qwen3-vl-plus`（注：原定 `qwen2.5-vl-72b-instruct` 在当前专属业务空间未授权返回 HTTP 403 `access_denied`，经 `/models` 实测确认该空间可用的视觉模型为 `qwen3-vl-plus`）
- **提示词版本（`PROMPT_VERSION`）**：`blind_v1`（`app/prompts/vlm_blind_v1.txt`，含 `JSON` 关键字）
- **测试样本**：`data/eval/raw/smoke/ai/ai_01_midjourney.jpg`（SHA-256: `043a829bddd3fb866483c38d4792c2ee61778444d2d913bc56ff0bdce6bf3547`）
- **凭证脱敏状态**：`VLM_API_KEY=[REDACTED]`（仅从本地环境变量 / `.env` 读取，未入库）

## 1. `VLM_JSON_MODE` 开 / 关实测对比与 Token 用量

| `VLM_JSON_MODE` | 请求携带 `response_format` | `VLMResult` 校验 | `suspicion` | 发现项数 | `input_tokens` | `output_tokens` | 总 Tokens | `latency_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `true`（开启） | `{"type": "json_object"}` | 通过 | `0.2500` | `3` | `1430` | `322` | `1752` | `15246` |
| `false`（关闭） | 未携带（仅靠 Prompt 约束） | 通过 | `0.2500` | `3` | `1427` | `311` | `1738` | `12843` |

## 2. 结构化返回明细

### 2.1 `VLM_JSON_MODE=true`

```json
{
  "model": "qwen3-vl-plus",
  "prompt_variant": "blind",
  "suspicion": 0.25,
  "findings": [
    {
      "category": "lighting",
      "description": "斜向光束边界异常锐利且呈完美直线，与混凝土墙面交接处无渐变过渡或散射晕轮；阴影边缘在地面与墙面交界处出现不自然的硬切口，不符合真实环境中漫反射导致的软化效应。",
      "severity": "medium"
    },
    {
      "category": "geometry",
      "description": "墙体表面规则排列的圆形小孔（疑似螺栓孔）在透视收缩下仍保持近乎一致的尺寸与形状，缺乏随深度变化的合理形变；部分孔位在阴影覆盖区域仍清晰可见，但未受光照衰减影响，违背遮挡与亮度衰减规律。",
      "severity": "medium"
    },
    {
      "category": "texture",
      "description": "混凝土墙面整体呈现高度均匀的颗粒感，缺乏真实浇筑结构中常见的微尺度不规则性（如气泡、接缝色差、局部浮浆差异），呈现轻微‘涂抹式’均质纹理，疑似生成模型的纹理平滑化处理痕迹。",
      "severity": "low"
    }
  ],
  "summary": "图像整体构图与光影逻辑基本自洽，但存在若干细微的光学与几何异常，指向可能经过AI增强或生成；尚不足以确证为纯AI生成，但可疑程度中等偏低。",
  "input_tokens": 1430,
  "output_tokens": 322,
  "latency_ms": 15246
}
```

### 2.2 `VLM_JSON_MODE=false`

```json
{
  "model": "qwen3-vl-plus",
  "prompt_variant": "blind",
  "suspicion": 0.25,
  "findings": [
    {
      "category": "lighting",
      "description": "斜向光束边界异常锐利且呈完美直线，与混凝土墙面交接处无渐变过渡或散射晕轮；阴影边缘在地面与墙面交界处出现不自然的硬切口，不符合真实环境中漫反射导致的软化效应。",
      "severity": "medium"
    },
    {
      "category": "geometry",
      "description": "墙面由规则矩形面板构成，但面板接缝线在强光照射区域呈现轻微波浪形畸变（尤其在光斑覆盖区），而未被照亮区域仍保持笔直，暗示局部几何结构可能受生成模型纹理引导影响而非真实物理构造。",
      "severity": "medium"
    },
    {
      "category": "texture",
      "description": "人物衣物质感高度均匀平滑，缺乏真实织物应有的微褶皱、纤维方向性及光照下的细微高光变化；与周围粗糙混凝土墙面形成不协调的‘塑料感’对比。",
      "severity": "low"
    }
  ],
  "summary": "图像整体构图与光影逻辑基本自洽，但存在若干细微的光学与几何异常，提示可能经过AI增强或生成辅助；尚不足以判定为纯AI生成，更倾向为真实摄影经后期合成或扩散模型局部重绘。",
  "input_tokens": 1427,
  "output_tokens": 311,
  "latency_ms": 12843
}
```
