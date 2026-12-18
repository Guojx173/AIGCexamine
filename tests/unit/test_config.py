"""配置模块（app/config.py）单元测试。"""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from app import CODE_VERSION
from app.config import PipelineConfig, Settings, pipeline_version


def _make_settings(**overrides: object) -> Settings:
    """构建不读取本地 .env 文件的确定性 Settings 实例。"""
    return Settings(_env_file=None, **overrides)


def test_default_settings_and_pipeline_config_roundtrip() -> None:
    """默认配置合法，且 PipelineConfig 支持冻结不可变与 dict 往返重建。"""
    settings = _make_settings()
    assert settings.local_model_id == "Organika/sdxl-detector"
    assert settings.local_fake_label == "artificial"
    assert settings.vlm_mode == "mock"
    assert settings.vlm_model == "qwen3-vl-plus"
    assert settings.vlm_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"

    cfg = settings.to_pipeline_config()
    restored = PipelineConfig.from_dict(cfg.to_dict())
    assert restored == cfg

    with pytest.raises(ValidationError):
        cfg.hi = 0.95  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"router_hi": 1.2}, "阈值超过 1"),
        ({"router_lo": -0.1}, "阈值小于 0"),
        (
            {"router_lo": 0.5, "router_hi": 0.5, "label_real_le": 0.5, "label_fake_ge": 0.5},
            "lo == hi",
        ),
        ({"router_lo": 0.7, "router_hi": 0.6}, "lo > hi"),
        ({"router_hi": 0.60, "label_fake_ge": 0.65}, "违反 A9：ROUTER_HI < LABEL_FAKE_GE"),
        ({"router_lo": 0.40, "label_real_le": 0.35}, "违反 A9：ROUTER_LO > LABEL_REAL_LE"),
        ({"label_real_le": 0.70, "label_fake_ge": 0.65}, "LABEL_REAL_LE > LABEL_FAKE_GE"),
        ({"fuse_w_local": 0.7, "fuse_w_vlm": 0.4}, "融合权重之和不为 1"),
    ],
)
def test_invalid_thresholds_or_weights_raise(kwargs: dict[str, object], reason: str) -> None:
    """非法阈值组合、违反 A9 或权重之和不为 1 时必须抛出校验异常。"""
    with pytest.raises(ValidationError, match="."):
        _make_settings(**kwargs)


@pytest.mark.parametrize(
    ("field", "new_value"),
    [
        ("router_hi", 0.90),
        ("router_lo", 0.10),
        ("fuse_w_local", 0.5),  # 搭配 fuse_w_vlm=0.5
        ("label_fake_ge", 0.70),
        ("label_real_le", 0.30),
        ("local_model_id", "org/aigc-detector-v1"),
        ("local_precision", "fp32"),
        ("vlm_model", "qwen2.5-vl-32b-instruct"),
        ("prompt_version", "blind_v2"),
        ("vlm_prompt_variant", "informed"),
    ],
)
def test_pipeline_version_changes_on_any_core_param(field: str, new_value: object) -> None:
    """改动 A5 规定的任意一个核心参数，pipeline_version 都必须发生变化。"""
    base_settings = _make_settings()
    base_ver = pipeline_version(base_settings)
    assert re.fullmatch(rf"v{re.escape(CODE_VERSION)}\+[0-9a-f]{{6}}", base_ver)

    overrides: dict[str, object] = {field: new_value}
    if field == "fuse_w_local":
        overrides["fuse_w_vlm"] = 0.5

    changed_settings = _make_settings(**overrides)
    assert pipeline_version(changed_settings) != base_ver


def test_pipeline_version_ignores_non_semantic_fields() -> None:
    """VLM_JSON_MODE、超时、API Key、路径等非核心字段变化不影响 pipeline_version。"""
    base = _make_settings()
    modified = _make_settings(
        vlm_json_mode=False,
        vlm_api_key="sk-test-key",
        vlm_timeout_s=60.0,
        vlm_mode="live",
        max_upload_mb=20,
        log_level="DEBUG",
    )
    assert pipeline_version(modified) == pipeline_version(base)
