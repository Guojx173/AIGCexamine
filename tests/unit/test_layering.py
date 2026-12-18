"""架构分层与依赖方向 AST 静态检查测试（对齐 SPEC §4.2 与 ARCHITECTURE §3）。

强制执行以下全部架构规则（无需引入外部 import-linter）：
1. 四层单向依赖：`Entry (api/, cli.py, main.py)` -> `Services (services/)` ->
   `Graph (graph/)` -> `Leaf (tools/, db.py, schemas.py, config.py, logging_setup.py)`，
   严禁反向导入，且 `app/` 下任何模块严禁反向导入 `eval/`。
2. 叶子层隔离：`Leaf` 层严禁导入 `fastapi`、`starlette`、`sse_starlette`、`uvicorn`、
   `langgraph` 及 `app.graph`、`app.services`、`app.api`、`app.main`、`app.cli`；
   `Graph` 层同样严禁导入 Web 框架（`fastapi`、`starlette`、`sse_starlette`、`uvicorn`）。
3. 纯函数约束：`app/graph/fusion.py` 与 `app/graph/report.py` 不做任何 IO，严禁导入
   `app.db`、`app.tools`、非纯图模块（`nodes`/`builder`/`context`/`tracing`）、`os`、
   `pathlib`、`io`、`sqlite3`、网络/框架/图像库或直接调用内置 `open()`。
4. 离线评测隔离：`eval/` 可导入 `app.services`、`app.graph`（如 `fusion`）、`app.tools`、
   `app.schemas`、`app.config`，但严禁导入 `app.api`、`app.main` 及 Web 框架。

特性：
- 动态递归扫描 `app/` 与 `eval/` 下全部 `.py` 文件，目录为空或模块尚未创建时平滑通过，
  未来新增模块自动纳入受检；
- 基于 `ast.walk` 完整覆盖顶层导入、函数内延迟导入、`if TYPE_CHECKING` / `try` 分支导入、
  相对导入（`from .` / `from ..`）以及字面量 `importlib.import_module` / `__import__`。
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


class AppLayer(IntEnum):
    """`app/` 内部四层单向依赖等级（数值越小层级越高，仅允许向同层或数值更大的下层依赖）。"""

    ENTRY = 1
    SERVICES = 2
    GRAPH = 3
    LEAF = 4


LAYER_LABELS: dict[AppLayer, str] = {
    AppLayer.ENTRY: "Entry 入口层",
    AppLayer.SERVICES: "Services 服务层",
    AppLayer.GRAPH: "Graph 图编排层",
    AppLayer.LEAF: "Leaf 叶子层",
}

# 架构规划中的已知包与模块集合（即便部分文件尚未创建，也能精确解析 `from app import xxx`）
_KNOWN_APP_PACKAGES: frozenset[str] = frozenset(
    {
        "app",
        "app.api",
        "app.services",
        "app.graph",
        "app.tools",
    }
)
_KNOWN_APP_MODULES: frozenset[str] = frozenset(
    {
        *_KNOWN_APP_PACKAGES,
        "app.main",
        "app.cli",
        "app.config",
        "app.schemas",
        "app.db",
        "app.logging_setup",
        "app.api.routes",
        "app.api.sse",
        "app.api.errors",
        "app.services.detection_service",
        "app.services.task_manager",
        "app.graph.state",
        "app.graph.context",
        "app.graph.tracing",
        "app.graph.nodes",
        "app.graph.builder",
        "app.graph.fusion",
        "app.graph.report",
        "app.tools.images",
        "app.tools.metadata",
        "app.tools.local_classifier",
        "app.tools.artifacts",
        "app.tools.vlm",
    }
)

# 框架与外部包黑名单定义
_WEB_FRAMEWORK_ROOTS: frozenset[str] = frozenset(
    {"fastapi", "starlette", "sse_starlette", "uvicorn"}
)
_LEAF_FORBIDDEN_FRAMEWORK_ROOTS: frozenset[str] = _WEB_FRAMEWORK_ROOTS | {"langgraph"}

# `graph/fusion.py` 与 `graph/report.py` 纯函数模块禁止导入的外部 / 标准库 IO 模块根名
_PURE_FORBIDDEN_EXTERNAL_ROOTS: frozenset[str] = frozenset(
    {
        # 标准库文件系统 / OS / 数据库 / 网络 / 进程 / 并发 IO
        "os",
        "sys",
        "io",
        "pathlib",
        "shutil",
        "tempfile",
        "glob",
        "fnmatch",
        "fileinput",
        "sqlite3",
        "dbm",
        "shelve",
        "pickle",
        "socket",
        "ssl",
        "select",
        "selectors",
        "asyncio",
        "threading",
        "multiprocessing",
        "concurrent",
        "subprocess",
        "http",
        "urllib",
        "ftplib",
        "poplib",
        "imaplib",
        "smtplib",
        "ctypes",
        "mmap",
        "logging",
        "webbrowser",
        # Web / Graph / 网络客户端 / 图像 / 深度学习 / 配置环境读取库
        *_LEAF_FORBIDDEN_FRAMEWORK_ROOTS,
        "langchain",
        "langchain_core",
        "openai",
        "httpx",
        "httpx2",
        "requests",
        "aiohttp",
        "urllib3",
        "anyio",
        "PIL",
        "torch",
        "torchvision",
        "transformers",
        "matplotlib",
        "pandas",
        "pydantic_settings",
    }
)

# 纯函数模块允许的内部纯数据依赖白名单
_PURE_ALLOWED_INTERNAL_MODULES: dict[str, frozenset[str]] = {
    "app/graph/fusion.py": frozenset({"app", "app.schemas", "app.config", "app.graph.state"}),
    "app/graph/report.py": frozenset(
        {"app", "app.schemas", "app.config", "app.graph.state", "app.graph.fusion"}
    ),
}


@dataclass(frozen=True)
class ResolvedImport:
    """单条解析后的导入记录。"""

    lineno: int
    module: str
    symbol: str | None
    display_target: str


@dataclass(frozen=True)
class LayerViolation:
    """单条架构分层或纯函数依赖违规记录。"""

    file: str
    lineno: int
    target: str
    rule: str
    detail: str

    def format(self) -> str:
        """格式化为包含违规文件、行号、非法导入目标与规则说明的可读报错行。"""
        return f"{self.file}:{self.lineno} -> 非法导入 '{self.target}' [{self.rule}]: {self.detail}"


def format_violations(violations: list[LayerViolation]) -> str:
    """汇总全部违规项用于 pytest 断言输出。"""
    if not violations:
        return ""
    header = f"检测到 {len(violations)} 处架构分层依赖违规（ARCHITECTURE.md §3）："
    lines = [header, *(f"  - {item.format()}" for item in violations)]
    return "\n".join(lines)


def iter_python_files(base_dir: Path) -> list[Path]:
    """递归枚举目录下的 `.py` 文件（忽略 `__pycache__` 与隐藏目录；缺失或为空时返回空列表）。"""
    if not base_dir.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(base_dir.rglob("*.py")):
        rel_parts = path.relative_to(base_dir).parts
        if "__pycache__" in rel_parts or any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def classify_app_module(dotted_module: str) -> AppLayer | None:
    """将 `app` 命名空间下的点分模块路径映射到对应架构层；非 `app` 模块返回 `None`。"""
    if dotted_module == "app":
        return AppLayer.LEAF
    if not dotted_module.startswith("app."):
        return None

    parts = dotted_module.split(".")
    second = parts[1]

    if second in {"api", "main", "cli"}:
        return AppLayer.ENTRY
    if second == "services":
        return AppLayer.SERVICES
    if second == "graph":
        return AppLayer.GRAPH
    # tools/、db.py、schemas.py、config.py、logging_setup.py 及新增顶层模块默认归入最严格叶子层
    return AppLayer.LEAF


def _file_to_dotted_module(rel_posix: str) -> str:
    """将相对仓库根目录的 POSIX 文件路径转换为 Python 点分模块名。"""
    rel_path = Path(rel_posix)
    parts = list(rel_path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_module_or_package(repo_root: Path, candidate_dotted: str) -> bool:
    """判断 `candidate_dotted`（如 `app.api` 或 `app.tools.images`）是否对应子模块或子包。"""
    if candidate_dotted in _KNOWN_APP_MODULES:
        return True
    rel_target = Path(*candidate_dotted.split("."))
    if (repo_root / rel_target.with_suffix(".py")).is_file():
        return True
    target_dir = repo_root / rel_target
    if target_dir.is_dir():
        return True
    return False


def _is_package_module(repo_root: Path, dotted_module: str) -> bool:
    """判断 `dotted_module` 是否是一个包目录（而非普通单文件 `.py` 模块）。"""
    if dotted_module in _KNOWN_APP_PACKAGES or dotted_module == "eval":
        return True
    rel_target = Path(*dotted_module.split("."))
    return (repo_root / rel_target).is_dir()


def _resolve_from_target(
    repo_root: Path,
    base_module: str,
    imported_name: str,
    lineno: int,
) -> ResolvedImport:
    """解析 `from <base_module> import <imported_name>` 的真实目标模块与符号。"""
    if imported_name == "*":
        return ResolvedImport(
            lineno=lineno,
            module=base_module,
            symbol="*",
            display_target=f"{base_module}.*",
        )

    candidate = f"{base_module}.{imported_name}"
    if _is_module_or_package(repo_root, candidate):
        return ResolvedImport(
            lineno=lineno,
            module=candidate,
            symbol=None,
            display_target=candidate,
        )

    # 若 base_module 是子包目录（如 app.api / app.services / app.tools）且导入非常量名，
    # 展示目标保留完整点分路径以便清晰定位（如 `app.api.routes`），同时保留 base_module 供层级判定
    is_pkg = _is_package_module(repo_root, base_module)
    is_upper_const = imported_name.isupper()
    display = candidate if (is_pkg and not is_upper_const) else f"{base_module}.{imported_name}"
    return ResolvedImport(
        lineno=lineno,
        module=base_module,
        symbol=imported_name,
        display_target=display if base_module in {"app", "app.config"} else base_module
        if not is_pkg
        else display,
    )


def extract_imports_and_calls(
    tree: ast.AST,
    *,
    rel_posix: str,
    repo_root: Path,
) -> tuple[list[ResolvedImport], list[LayerViolation], list[int]]:
    """遍历语法树（含延迟导入），提取全部绝对/相对/动态字面量导入及直接 `open()` 调用行号。"""
    resolved: list[ResolvedImport] = []
    syntax_violations: list[LayerViolation] = []
    builtin_open_lines: list[int] = []

    pkg_parts = list(Path(rel_posix).parent.parts)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved.append(
                    ResolvedImport(
                        lineno=node.lineno,
                        module=alias.name,
                        symbol=None,
                        display_target=alias.name,
                    )
                )

        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if not node.module:
                    continue
                for alias in node.names:
                    resolved.append(
                        _resolve_from_target(repo_root, node.module, alias.name, node.lineno)
                    )
            else:
                # 解析相对导入：`level=1` 表示当前所在包，`level=2` 表示上一级父包，以此类推
                keep = len(pkg_parts) - (node.level - 1)
                if keep < 1:
                    raw_rel = "." * node.level + (node.module or "")
                    syntax_violations.append(
                        LayerViolation(
                            file=rel_posix,
                            lineno=node.lineno,
                            target=raw_rel,
                            rule="非法越界相对导入",
                            detail="相对导入越过了顶层包边界",
                        )
                    )
                    continue

                base_parts = pkg_parts[:keep]
                if node.module:
                    base_parts = [*base_parts, *node.module.split(".")]
                base_module = ".".join(base_parts)

                for alias in node.names:
                    resolved.append(
                        _resolve_from_target(repo_root, base_module, alias.name, node.lineno)
                    )

        elif isinstance(node, ast.Call):
            # 1) 捕获字面量动态导入：__import__("...") 或 importlib.import_module("...")
            is_dunder_import = isinstance(node.func, ast.Name) and node.func.id == "__import__"
            is_import_module = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
            ) or (isinstance(node.func, ast.Name) and node.func.id == "import_module")

            if (is_dunder_import or is_import_module) and node.args:
                first_arg = node.args[0]
                if (
                    isinstance(first_arg, ast.Constant)
                    and isinstance(first_arg.value, str)
                    and first_arg.value
                ):
                    target_str = first_arg.value
                    if not target_str.startswith("."):
                        resolved.append(
                            ResolvedImport(
                                lineno=node.lineno,
                                module=target_str,
                                symbol=None,
                                display_target=target_str,
                            )
                        )

            # 2) 记录直接调用内置 `open(...)` 的位置（供纯函数模块检查）
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                builtin_open_lines.append(node.lineno)

    return resolved, syntax_violations, builtin_open_lines


def _check_pure_module_constraints(
    *,
    rel_posix: str,
    imports: list[ResolvedImport],
    builtin_open_lines: list[int],
) -> list[LayerViolation]:
    """检查 `app/graph/fusion.py` 与 `app/graph/report.py` 的纯函数零 IO 约束（Rule 3）。"""
    violations: list[LayerViolation] = []
    allowed_internal = _PURE_ALLOWED_INTERNAL_MODULES[rel_posix]

    for imp in imports:
        root_pkg = imp.module.split(".")[0]

        if root_pkg == "eval":
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 3 纯函数模块约束",
                    detail="纯函数模块禁止依赖离线评测包 eval",
                )
            )
            continue

        if root_pkg == "app":
            if imp.module not in allowed_internal:
                violations.append(
                    LayerViolation(
                        file=rel_posix,
                        lineno=imp.lineno,
                        target=imp.display_target,
                        rule="Rule 3 纯函数模块约束",
                        detail=(
                            f"{rel_posix} 为纯函数模块，禁止导入含 IO 或运行时状态的内部模块 "
                            f"'{imp.module}'（仅允许 schemas 与纯配置快照）"
                        ),
                    )
                )
                continue

            # 若从 app.config 导入，仅允许纯冻结快照 PipelineConfig，禁止读取 .env 的 Settings
            if imp.module == "app.config" and (imp.symbol is None or imp.symbol == "Settings"):
                bad_target = "app.config.Settings" if imp.symbol == "Settings" else "app.config"
                violations.append(
                    LayerViolation(
                        file=rel_posix,
                        lineno=imp.lineno,
                        target=bad_target,
                        rule="Rule 3 纯函数模块约束",
                        detail=(
                            f"{rel_posix} 禁止导入带磁盘 `.env` 读取副作用的 Settings "
                            "（请显式导入 `from app.config import PipelineConfig`）"
                        ),
                    )
                )
            continue

        if root_pkg in _PURE_FORBIDDEN_EXTERNAL_ROOTS:
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 3 纯函数模块约束",
                    detail=(
                        f"{rel_posix} 为纯函数模块，严禁导入 IO / 框架 / 外部库 '{root_pkg}'"
                    ),
                )
            )

    for lineno in builtin_open_lines:
        violations.append(
            LayerViolation(
                file=rel_posix,
                lineno=lineno,
                target="builtins.open",
                rule="Rule 3 纯函数模块约束",
                detail=f"{rel_posix} 为纯函数模块，严禁直接调用内置文件 IO 函数 open()",
            )
        )

    return violations


def _check_app_file(
    *,
    rel_posix: str,
    source_module: str,
    imports: list[ResolvedImport],
    builtin_open_lines: list[int],
) -> list[LayerViolation]:
    """校验 `app/` 下单个 Python 模块的全部架构分层与框架隔离约束（Rule 1 / Rule 2 / Rule 3）。"""
    violations: list[LayerViolation] = []
    source_layer = classify_app_module(source_module)
    assert source_layer is not None

    for imp in imports:
        root_pkg = imp.module.split(".")[0]

        # 任何 app 模块严禁反向依赖离线评测包 eval
        if root_pkg == "eval":
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 1 单向依赖约束",
                    detail="app/ 业务与工具代码严禁反向导入离线评测包 eval/",
                )
            )
            continue

        # Rule 2: 叶子层严禁导入 Web / Graph 框架；Graph 层严禁导入 Web 框架
        if source_layer == AppLayer.LEAF and root_pkg in _LEAF_FORBIDDEN_FRAMEWORK_ROOTS:
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 2 叶子层框架隔离",
                    detail=f"{LAYER_LABELS[source_layer]}严禁导入上层 Web/Graph 框架 '{root_pkg}'",
                )
            )
            continue

        if source_layer == AppLayer.GRAPH and root_pkg in _WEB_FRAMEWORK_ROOTS:
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 1/2 Graph 层脱离 Web 框架",
                    detail=(
                        f"{LAYER_LABELS[source_layer]}必须可脱离 FastAPI 独立运行，"
                        f"严禁导入 '{root_pkg}'"
                    ),
                )
            )
            continue

        # Rule 1 (& Rule 2 内部模块部分): Entry(1) -> Services(2) -> Graph(3) -> Leaf(4) 单向依赖
        target_layer = classify_app_module(imp.module)
        if target_layer is not None and target_layer < source_layer:
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 1 四层单向依赖",
                    detail=(
                        f"{LAYER_LABELS[source_layer]}禁止反向导入上层 "
                        f"{LAYER_LABELS[target_layer]}模块 '{imp.module}'"
                    ),
                )
            )

    # Rule 3: graph/fusion.py 与 graph/report.py 额外叠加纯函数零 IO 约束
    if rel_posix in _PURE_ALLOWED_INTERNAL_MODULES:
        pure_violations = _check_pure_module_constraints(
            rel_posix=rel_posix,
            imports=imports,
            builtin_open_lines=builtin_open_lines,
        )
        # 避免与上方已报过的同一行同一目标重复报错
        existing_keys = {(v.file, v.lineno, v.target) for v in violations}
        for pv in pure_violations:
            if (pv.file, pv.lineno, pv.target) not in existing_keys:
                violations.append(pv)

    return violations


def _check_eval_file(
    *,
    rel_posix: str,
    imports: list[ResolvedImport],
) -> list[LayerViolation]:
    """校验 `eval/` 模块依赖约束（Rule 4：禁入 `app.api`、`app.main` 与 Web 框架）。"""
    violations: list[LayerViolation] = []

    for imp in imports:
        root_pkg = imp.module.split(".")[0]

        if imp.module == "app.api" or imp.module.startswith("app.api."):
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 4 eval 禁入 app.api",
                    detail="离线评测包 eval/ 严禁导入 HTTP 接口层 app.api",
                )
            )
            continue

        if imp.module == "app.main" or imp.module.startswith("app.main."):
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 4 eval 禁入 Web 入口",
                    detail="离线评测包 eval/ 严禁导入 FastAPI 服务入口 app.main",
                )
            )
            continue

        if root_pkg in _WEB_FRAMEWORK_ROOTS:
            violations.append(
                LayerViolation(
                    file=rel_posix,
                    lineno=imp.lineno,
                    target=imp.display_target,
                    rule="Rule 4 eval 脱离 Web 框架",
                    detail=f"离线评测包 eval/ 严禁导入 Web 框架 '{root_pkg}'",
                )
            )

    return violations


def scan_layering_violations(repo_root: Path = REPO_ROOT) -> list[LayerViolation]:
    """动态扫描 `repo_root` 下 `app/` 与 `eval/` 的全部 `.py` 文件并返回所有架构违规项。"""
    violations: list[LayerViolation] = []

    for pkg_name in ("app", "eval"):
        for py_file in iter_python_files(repo_root / pkg_name):
            rel_posix = py_file.relative_to(repo_root).as_posix()
            source_text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source_text, filename=rel_posix)

            imports, syntax_violations, builtin_open_lines = extract_imports_and_calls(
                tree,
                rel_posix=rel_posix,
                repo_root=repo_root,
            )
            violations.extend(syntax_violations)

            if pkg_name == "app":
                source_module = _file_to_dotted_module(rel_posix)
                violations.extend(
                    _check_app_file(
                        rel_posix=rel_posix,
                        source_module=source_module,
                        imports=imports,
                        builtin_open_lines=builtin_open_lines,
                    )
                )
            else:
                violations.extend(
                    _check_eval_file(
                        rel_posix=rel_posix,
                        imports=imports,
                    )
                )

    return violations


# ---------------------------------------------------------------------------
# 1) 真实工作区全量扫描测试（app/ + eval/ 未来每新增文件均自动受检）
# ---------------------------------------------------------------------------


def test_repository_respects_all_architecture_layering_rules() -> None:
    """扫描仓库真实 `app/` 与 `eval/` 目录，确保零违反 ARCHITECTURE.md §3 分层依赖规则。"""
    app_files = iter_python_files(REPO_ROOT / "app")
    assert len(app_files) >= 8, "应至少扫描到当前已实现的 app/ 核心与工具层模块"

    violations = scan_layering_violations(REPO_ROOT)
    assert not violations, format_violations(violations)


# ---------------------------------------------------------------------------
# 2) 扫描器自身的完备性自测（空目录、四层逆向、框架禁令、纯函数、eval 隔离、延迟/相对导入）
# ---------------------------------------------------------------------------


def _write_py(root: Path, rel_posix: str, code: str) -> Path:
    """在临时模拟仓库下写入 UTF-8 Python 源码文件。"""
    target = root / Path(rel_posix)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return target


def test_empty_or_unpopulated_directories_pass_smoothly(tmp_path: Path) -> None:
    """当目录尚不存在或包目录为空时，扫描器应平滑通过且不报错。"""
    assert scan_layering_violations(tmp_path) == []

    (tmp_path / "app" / "api").mkdir(parents=True)
    (tmp_path / "app" / "services").mkdir(parents=True)
    (tmp_path / "app" / "graph").mkdir(parents=True)
    (tmp_path / "app" / "tools").mkdir(parents=True)
    (tmp_path / "eval").mkdir(parents=True)
    assert scan_layering_violations(tmp_path) == []


def test_valid_four_layer_forward_imports_and_future_modules_pass(tmp_path: Path) -> None:
    """合法的向下单向依赖（含未来新增模块、纯函数模块与 eval 复用）应全部通过。"""
    _write_py(tmp_path, "app/__init__.py", 'CODE_VERSION = "0.1"\n')
    _write_py(tmp_path, "app/schemas.py", "from pydantic import BaseModel\n")
    _write_py(
        tmp_path,
        "app/config.py",
        "from app import CODE_VERSION\nclass PipelineConfig: ...\n",
    )
    _write_py(tmp_path, "app/db.py", "import sqlite3\nfrom app.schemas import DetectionResult\n")
    _write_py(
        tmp_path,
        "app/tools/future_sensor.py",
        "from . import images\nfrom ..schemas import MetadataResult\n",
    )
    _write_py(tmp_path, "app/tools/images.py", "from app.schemas import ImageInfo\n")
    _write_py(
        tmp_path,
        "app/graph/fusion.py",
        "import math\nfrom app.config import PipelineConfig\nfrom app.schemas import Fusion\n",
    )
    _write_py(
        tmp_path,
        "app/graph/report.py",
        "from .fusion import confidence\nfrom ..schemas import DetectionResult\n",
    )
    _write_py(
        tmp_path,
        "app/graph/nodes.py",
        "import langgraph\nfrom app import db\n"
        "from app.tools import images\nfrom . import fusion\n",
    )
    _write_py(
        tmp_path,
        "app/services/detection_service.py",
        "from app import db\nfrom app.graph import nodes\n",
    )
    _write_py(
        tmp_path,
        "app/api/routes.py",
        "import fastapi\nfrom app.services import detection_service\n",
    )
    _write_py(
        tmp_path,
        "app/cli.py",
        "from app.services import detection_service\nfrom app.tools import images\n",
    )
    _write_py(
        tmp_path,
        "eval/sweep.py",
        "from app.services import detection_service\n"
        "from app.graph import fusion\n"
        "from app.tools import vlm\n",
    )

    assert scan_layering_violations(tmp_path) == []


@pytest.mark.parametrize(
    ("rel_posix", "bad_code", "expected_line", "expected_target_substr"),
    [
        # 叶子层反向导入上层（含相对导入、from app import xxx 与函数内延迟导入）
        (
            "app/tools/future_tool.py",
            "import math\n\ndef run():\n    from app.graph import state\n",
            4,
            "app.graph",
        ),
        (
            "app/tools/rel_leak.py",
            "from ..services import detection_service\n",
            1,
            "app.services",
        ),
        (
            "app/db.py",
            "from app import api\n",
            1,
            "app.api",
        ),
        (
            "app/schemas.py",
            "import app.main\n",
            1,
            "app.main",
        ),
        # 叶子层禁入 Web / Graph 框架
        (
            "app/config.py",
            "def lazy():\n    import fastapi\n",
            2,
            "fastapi",
        ),
        (
            "app/tools/bad_graph_pkg.py",
            "from langgraph.graph import StateGraph\n",
            1,
            "langgraph",
        ),
        (
            "app/db.py",
            "from starlette.responses import JSONResponse\n",
            1,
            "starlette",
        ),
        # Graph 层反向导入 Services / Entry 或引入 FastAPI
        (
            "app/graph/nodes.py",
            "async def intake(state, config):\n    from app.services.task_manager import TaskRun\n",
            2,
            "app.services",
        ),
        (
            "app/graph/builder.py",
            "from ..api import sse\n",
            1,
            "app.api",
        ),
        (
            "app/graph/tracing.py",
            "import fastapi\n",
            1,
            "fastapi",
        ),
        # Services 层反向导入 Entry（api / main / cli）
        (
            "app/services/detection_service.py",
            "from app.api.errors import APIError\n",
            1,
            "app.api",
        ),
        (
            "app/services/task_manager.py",
            "from .. import cli\n",
            1,
            "app.cli",
        ),
        # app 任意层反向导入 eval
        (
            "app/services/detection_service.py",
            "import eval.metrics\n",
            1,
            "eval.metrics",
        ),
    ],
)
def test_detects_reverse_layer_and_framework_violations(
    tmp_path: Path,
    rel_posix: str,
    bad_code: str,
    expected_line: int,
    expected_target_substr: str,
) -> None:
    """四层逆向导入与叶子层框架禁令（含延迟导入与相对导入）均须精准定位文件、行号与目标。"""
    _write_py(tmp_path, rel_posix, bad_code)

    violations = scan_layering_violations(tmp_path)
    assert len(violations) == 1
    v = violations[0]
    assert v.file == rel_posix
    assert v.lineno == expected_line
    assert expected_target_substr in v.target

    rendered = format_violations(violations)
    assert f"{rel_posix}:{expected_line}" in rendered
    assert expected_target_substr in rendered


@pytest.mark.parametrize(
    ("rel_posix", "bad_code", "expected_line", "expected_target_substr"),
    [
        ("app/graph/fusion.py", "from app import db\n", 1, "app.db"),
        ("app/graph/fusion.py", "from app.tools.images import open_safe\n", 1, "app.tools.images"),
        ("app/graph/fusion.py", "import os\n", 1, "os"),
        ("app/graph/report.py", "from pathlib import Path\n", 1, "pathlib"),
        ("app/graph/report.py", "import sqlite3\n", 1, "sqlite3"),
        ("app/graph/report.py", "from . import nodes\n", 1, "app.graph.nodes"),
        ("app/graph/fusion.py", "from app.config import Settings\n", 1, "app.config.Settings"),
        (
            "app/graph/report.py",
            "def dump():\n"
            "    with open('out.txt', 'w', encoding='utf-8') as f:\n"
            "        f.write('x')\n",
            2,
            "builtins.open",
        ),
    ],
)
def test_detects_pure_function_io_violations_in_fusion_and_report(
    tmp_path: Path,
    rel_posix: str,
    bad_code: str,
    expected_line: int,
    expected_target_substr: str,
) -> None:
    """`graph/fusion.py` 与 `graph/report.py` 引入 db/tools/os/pathlib 或文件 IO 必须报错。"""
    _write_py(tmp_path, rel_posix, bad_code)

    violations = scan_layering_violations(tmp_path)
    assert len(violations) == 1
    v = violations[0]
    assert v.file == rel_posix
    assert v.lineno == expected_line
    assert expected_target_substr in v.target


@pytest.mark.parametrize(
    ("rel_posix", "bad_code", "expected_line", "expected_target_substr"),
    [
        ("eval/run.py", "from app.api import routes\n", 1, "app.api"),
        ("eval/modes.py", "def run():\n    from app import api\n", 2, "app.api"),
        ("eval/report.py", "import app.main\n", 1, "app.main"),
        ("eval/sweep.py", "import fastapi\n", 1, "fastapi"),
    ],
)
def test_detects_eval_importing_api_or_web_entrypoint(
    tmp_path: Path,
    rel_posix: str,
    bad_code: str,
    expected_line: int,
    expected_target_substr: str,
) -> None:
    """`eval/` 导入 `app.api`、`app.main` 或 Web 框架（含延迟导入）必须报错并指出位置。"""
    _write_py(tmp_path, rel_posix, bad_code)

    violations = scan_layering_violations(tmp_path)
    assert len(violations) == 1
    v = violations[0]
    assert v.file == rel_posix
    assert v.lineno == expected_line
    assert expected_target_substr in v.target
