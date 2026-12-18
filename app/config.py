"""应用配置模块（叶子层，严禁反向依赖上层模块或 Web/Graph 框架）。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import CODE_VERSION

# 浮点权重求和比较容差
_WEIGHT_SUM_TOL = 1e-6


def _validate_threshold_and_weights(
    *,
    router_hi: float,
    router_lo: float,
    label_fake_ge: float,
    label_real_le: float,
    w_local: float,
    w_vlm: float,
) -> None:
    """校验路由阈值、标签阈值与融合权重之间的数学约束。"""
    thresholds = {
        "router_hi": router_hi,
        "router_lo": router_lo,
        "label_fake_ge": label_fake_ge,
        "label_real_le": label_real_le,
        "fuse_w_local": w_local,
        "fuse_w_vlm": w_vlm,
    }
    for name, value in thresholds.items():
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name}={value} 超出 [0, 1] 范围")

    if not (router_lo < router_hi):
        raise ValueError(f"必须满足 router_lo < router_hi，当前 lo={router_lo}, hi={router_hi}")

    if label_real_le > label_fake_ge:
        raise ValueError(
            "必须满足 label_real_le <= label_fake_ge，"
            f"当前 real_le={label_real_le}, fake_ge={label_fake_ge}"
        )

    # A9 约束：确保 short_circuit 与 LABEL_* 判定一致
    if router_hi < label_fake_ge:
        raise ValueError(
            "违反 A9 约束：必须满足 ROUTER_HI >= LABEL_FAKE_GE，"
            f"当前 ROUTER_HI={router_hi}, LABEL_FAKE_GE={label_fake_ge}"
        )
    if router_lo > label_real_le:
        raise ValueError(
            "违反 A9 约束：必须满足 ROUTER_LO <= LABEL_REAL_LE，"
            f"当前 ROUTER_LO={router_lo}, LABEL_REAL_LE={label_real_le}"
        )

    if not math.isclose(w_local + w_vlm, 1.0, rel_tol=0.0, abs_tol=_WEIGHT_SUM_TOL):
        raise ValueError(
            "融合权重之和必须等于 1.0，"
            f"当前 w_local={w_local}, w_vlm={w_vlm}, sum={w_local + w_vlm}"
        )


class Settings(BaseSettings):
    """全局运行配置，读取自环境变量与 `.env` 文件（对应 ARCHITECTURE §8）。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 本地检测模型配置（对齐 T11 选型定案与 .env.example 默认值）
    local_model_id: str = "Organika/sdxl-detector"
    local_fake_label: str = "artificial"
    local_precision: Literal["fp16", "fp32"] = "fp16"
    local_device: Literal["cuda", "cpu"] = "cuda"

    # 云端 VLM 配置（默认阿里云百炼 OpenAI 兼容模式，T22 实测定案 qwen3-vl-plus，开发期默认 mock）
    vlm_mode: Literal["live", "mock", "replay", "off"] = "mock"
    vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_api_key: str = ""
    vlm_model: str = "qwen3-vl-plus"
    vlm_json_mode: bool = True
    vlm_prompt_variant: Literal["blind", "informed"] = "blind"
    prompt_version: str = "blind_v1"
    vlm_price_in_per_m: float = Field(default=0.0, ge=0.0)
    vlm_price_out_per_m: float = Field(default=0.0, ge=0.0)
    vlm_timeout_s: float = Field(default=30.0, gt=0.0)
    vlm_max_side: int = Field(default=1024, gt=0)
    vlm_jpeg_q: int = Field(default=85, ge=1, le=100)

    # 路由、融合与标签阈值
    router_hi: float = Field(default=0.92, ge=0.0, le=1.0)
    router_lo: float = Field(default=0.08, ge=0.0, le=1.0)
    fuse_w_local: float = Field(default=0.6, ge=0.0, le=1.0)
    fuse_w_vlm: float = Field(default=0.4, ge=0.0, le=1.0)
    label_fake_ge: float = Field(default=0.65, ge=0.0, le=1.0)
    label_real_le: float = Field(default=0.35, ge=0.0, le=1.0)

    # 上传、存储与服务运行期参数
    max_upload_mb: int = Field(default=10, gt=0)
    max_image_side: int = Field(default=8000, gt=0)
    data_dir: Path = Path("./data")
    task_ttl_s: int = Field(default=600, gt=0)
    sse_ping_s: int = Field(default=15, gt=0)

    # 日志配置
    log_level: str = "INFO"
    log_format: Literal["kv", "json"] = "kv"

    @model_validator(mode="after")
    def _validate_consistency(self) -> Settings:
        """校验跨字段的阈值区间、A9 约束与融合权重和约束。"""
        _validate_threshold_and_weights(
            router_hi=self.router_hi,
            router_lo=self.router_lo,
            label_fake_ge=self.label_fake_ge,
            label_real_le=self.label_real_le,
            w_local=self.fuse_w_local,
            w_vlm=self.fuse_w_vlm,
        )
        return self

    @property
    def db_path(self) -> Path:
        """SQLite 数据库文件路径。"""
        return self.data_dir / "app.db"

    @property
    def uploads_dir(self) -> Path:
        """上传图片落盘目录。"""
        return self.data_dir / "uploads"

    @property
    def artifacts_dir(self) -> Path:
        """ELA / FFT 证据图输出目录。"""
        return self.data_dir / "artifacts"

    @property
    def eval_dir(self) -> Path:
        """离线评测数据目录。"""
        return self.data_dir / "eval"

    def to_pipeline_config(self) -> PipelineConfig:
        """生成不可变的单次运行流水线配置快照。"""
        return PipelineConfig.from_settings(self)


class PipelineConfig(BaseModel):
    """单次检测任务使用的不可变核心参数快照，写入 state['cfg'] 以保证可复现。"""

    model_config = ConfigDict(frozen=True)

    hi: float = Field(ge=0.0, le=1.0)
    lo: float = Field(ge=0.0, le=1.0)
    w_local: float = Field(ge=0.0, le=1.0)
    w_vlm: float = Field(ge=0.0, le=1.0)
    label_fake_ge: float = Field(ge=0.0, le=1.0)
    label_real_le: float = Field(ge=0.0, le=1.0)
    prompt_variant: Literal["blind", "informed"] = "blind"
    price_in: float = Field(default=0.0, ge=0.0)
    price_out: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_consistency(self) -> PipelineConfig:
        """确保手动构造或从 dict 重建的 PipelineConfig 同样满足所有阈值与权重约束。"""
        _validate_threshold_and_weights(
            router_hi=self.hi,
            router_lo=self.lo,
            label_fake_ge=self.label_fake_ge,
            label_real_le=self.label_real_le,
            w_local=self.w_local,
            w_vlm=self.w_vlm,
        )
        return self

    @classmethod
    def from_settings(cls, settings: Settings) -> PipelineConfig:
        """从全局 Settings 提取流水线快照配置。"""
        return cls(
            hi=settings.router_hi,
            lo=settings.router_lo,
            w_local=settings.fuse_w_local,
            w_vlm=settings.fuse_w_vlm,
            label_fake_ge=settings.label_fake_ge,
            label_real_le=settings.label_real_le,
            prompt_variant=settings.vlm_prompt_variant,
            price_in=settings.vlm_price_in_per_m,
            price_out=settings.vlm_price_out_per_m,
        )

    def to_dict(self) -> dict[str, Any]:
        """导出为可写入 ForensicState['cfg'] 的纯 JSON 字典。"""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        """从 ForensicState['cfg'] 字典重建不可变 PipelineConfig。"""
        return cls.model_validate(data)


def pipeline_version(settings: Settings) -> str:
    """按 A5 规则计算流水线版本标识 `v{CODE_VERSION}+{hash6}`，不依赖 git sha。"""
    canonical_payload = {
        "router_hi": settings.router_hi,
        "router_lo": settings.router_lo,
        "fuse_w_local": settings.fuse_w_local,
        "fuse_w_vlm": settings.fuse_w_vlm,
        "label_fake_ge": settings.label_fake_ge,
        "label_real_le": settings.label_real_le,
        "local_model_id": settings.local_model_id,
        "local_precision": settings.local_precision,
        "vlm_model": settings.vlm_model,
        "prompt_version": settings.prompt_version,
        "prompt_variant": settings.vlm_prompt_variant,
    }
    serialized = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
    hash6 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:6]
    return f"v{CODE_VERSION}+{hash6}"
