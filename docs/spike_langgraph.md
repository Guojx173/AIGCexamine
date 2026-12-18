# LangGraph 并行扇出与双入边汇合 Spike 报告（T30）

> **唯一明确结论（T35 直接输入）**
> - **最终决策**：**采用 `SPEC.md` §5.3 并行连边方案**（**不启用** Plan B 串行降级）。
> - **判定依据**：在当前精确锁定环境（`langgraph==1.3.0`）下，基于最小空壳拓扑实测验证：
>   1. **双入边共存完全正常**：“条件边直达 `synthesizer`”与“`["a", "b"]` 列表汇合到 `synthesizer`”共存时，快路径（`short_circuit`）与深路径（`deep`，含异速分支及单分支异常降级）下 `synthesizer` 均**严格只执行 1 次**，无屏障死锁、无重复触发、状态合并准确。
>   2. **非序列化上下文原样透传**：节点通过 `config["configurable"]["ctx"]` 读取含 `asyncio.Semaphore(1)`、闭包回调 `emit` 与内存 `sqlite3.Connection` 的自定义对象时，全程**零拷贝引用透传**（`id(ctx)` 完全一致），无任何序列化报错。
>   3. **条件边返回 `list` 真并发扇出**：`add_conditional_edges` 返回 `["a", "b"]` 时两分支在同一事件循环周期内并发启动，实测异速分支（`120ms` vs `220ms`）并发时间重叠达 **`125.8 ms`**，总墙钟耗时 **`236.1 ms`**（贴近慢分支单路耗时，远低于串行和 `~371 ms`）。
> - **`T35` 关键落地修正**：调用 `add_conditional_edges` 时**必须显式传入第 3 个参数 `path_map`（目标节点列表）**，否则 `compiled.get_graph().draw_mermaid()` 会因无法静态解析匿名 `lambda` 返回值而剪枝丢失后续全部边（详见 §4 坑点 1）。

---

## 1. 实测环境与精确库版本

所有验证均在外置虚拟环境 `E:\environment\venvs\AIGCexamine` 中实跑，未改动 `pyproject.toml` 与任何 `app/` 生产代码：

| 组件 / 依赖包 | 实测精确版本 | 说明 |
|---|---|---|
| Python | `3.11.9` | Windows AMD64 (MSC v.1938 64 bit) |
| `langgraph` | **`1.3.0`** | `pyproject.toml` 精确锁定 `==1.3.0` |
| `langchain-core` | `1.9.2` | `RunnableConfig` 与底层 Runnable 协议 |
| `langgraph-prebuilt` | `1.1.3` | `uv.lock` 锁定传递依赖 |
| `langgraph-checkpoint` | `4.3.2` | 本项目不使用 checkpointer（保持内存态） |
| `pydantic` | `2.14.4` | 领域模型基座 |

- **可复现脚本**：`scripts/spike_langgraph.py`

---

## 2. 最小空壳测试拓扑

仅使用 **1 个入口路由节点（`router`）+ 3 个核心测试节点（`a`、`b`、`synthesizer`）** 复刻 `SPEC.md` §5.3 的核心拓扑结构与 §6.3 的 `@traced` 异步节点包装模式：

```mermaid
graph TD
    S((START)) --> R{router}
    R -->|short_circuit| Y[synthesizer]
    R -->|deep| A[a: sleep 120ms]
    R -->|deep| B[b: sleep 220ms]
    A --> Y
    B --> Y
    Y --> E((END))
```

核心连边代码（对应 `scripts/spike_langgraph.py`）：

```python
builder = StateGraph(SpikeState)
builder.add_node("router", router)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_node("synthesizer", synthesizer)

builder.add_edge(START, "router")
builder.add_conditional_edges(
    "router",
    lambda s: "synthesizer" if s["route"] == "short_circuit" else ["a", "b"],
    ["synthesizer", "a", "b"],
)
builder.add_edge(["a", "b"], "synthesizer")
builder.add_edge("synthesizer", END)
graph = builder.compile()
```

状态定义对齐 `app/graph/state.py`：
- 并行分支各自写独占字段：`a_val: str | None`、`b_val: str | None`；
- 多节点共写字段采用 `Annotated[list[...], operator.add]` reducer：`artifacts`、`errors`、`trace`；
- 汇合节点唯一写：`verdict`、`degraded`。

---

## 3. 三项核心行为实跑证据与调用时序

### 3.1 验证一：双入边共存（快路径 vs 深路径 vs 分支异常降级）

| 场景 | 输入状态 | 实测节点调用次数 (`counts`) | `synthesizer` 触发时机与读取到的状态 | 是否报错 |
|---|---|---|---|---|
| **Test 1：快路径短路** | `{"route": "short_circuit"}` | `{'router': 1, 'a': 0, 'b': 0, 'synthesizer': 1}` | `router` 结束后立即执行 **1 次**；`a_val=None, b_val=None, artifacts=[]`（未被 `[a, b]` 汇合边阻塞） | 无报错 |
| **Test 2：深路径异速汇合** | `{"route": "deep"}` | `{'router': 1, 'a': 1, 'b': 1, 'synthesizer': 1}` | `a` 在 `+138.7ms` 提前结束时**未抢跑**；严格等到慢分支 `b` 在 `+235.4ms` 结束后，于 `+235.9ms` 执行 **1 次**，同时读到 `a_val='ok_from_a'`、`b_val='ok_from_b'` 及 `artifacts=['ela.png', 'fft.png']` | 无报错 |
| **Test 3：深路径单路异常降级** | `{"route": "deep", "fail_b": True}` | `{'router': 1, 'a': 1, 'b': 1, 'synthesizer': 1}` | `b` 抛 `TimeoutError` 被 `@traced` 捕获转为写 `errors`（未写 `b_val`）；汇合屏障正常放行，`synthesizer` 执行 **1 次**并产出 `degraded=True` | 节点内捕获，图无崩溃 |

### 3.2 验证二：非序列化上下文透传（`config["configurable"]["ctx"]`）

构造 `NonSerializableCtx(emit=<closure>, gpu_sem=asyncio.Semaphore(1), sqlite_conn=sqlite3.connect(":memory:"))`，通过 `graph.ainvoke(state, config={"configurable": {"ctx": ctx}})` 传入：
- **对象同一性**：快路径（2 个节点）与深路径（4 个节点）实测 `all_same=True`，各节点读取到的 `id(ctx)` 与外部传入实例完全相同（原样内存引用传递，未发生 `pickle` 或 `copy.deepcopy`）。
- **句柄可用性**：在节点 `a` 内直接执行 `ctx.sqlite_conn.execute("SELECT 1")`、在节点 `b` 内执行 `async with ctx.gpu_sem:`、在装饰器与 `router` 内调用 `ctx.emit(...)`，全部正常执行。
- **签名兼容性**：未加类型注解的 `async def wrapper(state: SpikeState, config)`（`SPEC.md` §6.3 原样写法）与显式注解 `config: RunnableConfig` 均能被 `langgraph==1.3.0` 正确识别并注入 `config`。

### 3.3 验证三：条件边返回 `list` 的真实并发扇出时序

在 Test 2（`route="deep"`，`a` 睡眠 `120ms`，`b` 睡眠 `220ms` + `10ms` 信号量持有）中记录的真实事件时间戳如下：

```text
  Wall-clock     : 236.1 ms (serial sum ~350 ms vs parallel max ~230 ms)
  Exec windows   : a=[1.1ms, 138.7ms], b=[12.9ms, 235.4ms]
  Overlap        : 125.8 ms (true concurrent fan-out=True)
  Event order    :
    +   0.4ms | node_start     | {'node': 'router'}
    +   0.4ms | route_decision | {'route': 'deep'}
    +   0.4ms | node_end       | {'node': 'router', 'status': 'ok', 'elapsed_ms': 0, 'error': None}
    +   1.0ms | node_start     | {'node': 'a'}
    +   1.1ms | node_start     | {'node': 'b'}
    + 138.7ms | node_end       | {'node': 'a', 'status': 'ok', 'elapsed_ms': 137, 'error': None}
    + 235.4ms | node_end       | {'node': 'b', 'status': 'ok', 'elapsed_ms': 234, 'error': None}
    + 235.9ms | node_start     | {'node': 'synthesizer'}
    + 236.0ms | node_end       | {'node': 'synthesizer', 'status': 'ok', 'elapsed_ms': 0, 'error': None}
```

- `a` 与 `b` 的 `node_start` 仅相差 `0.1 ms`（`+1.0ms` vs `+1.1ms`），并发重叠窗口达 `125.8 ms`，总耗时 `236.1 ms`，证实 `add_conditional_edges` 返回节点名 `list` 在 `ainvoke` 下实现了真正的异步并行扇出与屏障汇合。

---

## 4. `T35`（及 `T33` / `T34`）落地必须避开的 4 个写法坑点

通过反例实测，定位到以下在 `langgraph==1.3.0` 下极易踩中的坑点，供 `T33`、`T34`、`T35` 实现时严格规避：

### 坑点 1：`add_conditional_edges` 省略 `path_map` 会导致 `draw_mermaid()` 丢失后续全部边（阻塞 T35 验收）

- **实测现象**：若直接照抄 `SPEC.md` §5.3 的双参数 `lambda` 写法而不传第 3 个参数 `path_map`，运行期 `ainvoke` 虽可工作，但 `compiled.get_graph().draw_mermaid()` 无法从无类型注解的 `lambda` 静态推断目标节点，导出的 Mermaid 图仅剩两条边，后续拓扑全部被剪枝丢失：
  ```text
  --- use_path_map=False ---
    __start__ --> router;
    router --> __end__;
  --- use_path_map=True ---
    __start__ --> router;
    a --> synthesizer;
    b --> synthesizer;
    router -.-> a;
    router -.-> b;
    router -.-> synthesizer;
    synthesizer --> __end__;
  ```
- **`T35` 强制规范**：`app/graph/builder.py` 中的两处 `add_conditional_edges` **必须显式传入第 3 个参数目标列表**：
  ```python
  g.add_conditional_edges(
      "intake",
      lambda s: END if s.get("cache_hit") else ["metadata_tool", "local_classifier"],
      [END, "metadata_tool", "local_classifier"],
  )
  g.add_edge(["metadata_tool", "local_classifier"], "router")
  g.add_conditional_edges(
      "router",
      lambda s: "synthesizer" if s["route"] == "short_circuit" else ["artifact_tool", "vlm_review"],
      ["synthesizer", "artifact_tool", "vlm_review"],
  )
  g.add_edge(["artifact_tool", "vlm_review"], "synthesizer")
  ```

### 坑点 2：并行分支严禁同时写入任何非 `Annotated[..., add]` 的字段

- **实测报错**：当并行节点 `a` 与 `b` 同时返回 `{"degraded": False}`（即使赋相同值）时，`langgraph==1.3.0` 立即抛出：
  ```text
  InvalidUpdateError: At key 'degraded': Can receive only one value per step. Use an Annotated key to handle multiple values.
  ```
- **`T34` 强制规范**：`metadata_tool` 只能写 `metadata_result`，`local_classifier` 只能写 `local_result`；`artifact_tool` 只能写 `artifacts`（已带 `add` reducer），`vlm_review` 只能写 `vlm_result`；`@traced` 只能写 `trace` 与异常时的 `errors`（均带 `add` reducer）。任何普通标量字段（如 `degraded`、`verdict`）严禁出现在并行分支返回字典中。

### 坑点 3：`@traced` 若使用 `@functools.wraps(fn)` 包装单参数节点，会导致 `config` 参数注入丢失

- **实测报错**：`langgraph==1.3.0` 内部通过 `inspect.signature`（默认沿 `__wrapped__` 穿透）检查节点函数是否接收第 2 个参数 `config`。若某个不需要上下文的节点被写成单参数 `async def node(state)`，而外层 `@traced` 的双参数 `wrapper(state, config)` 使用了 `@functools.wraps(fn)`，LangGraph 将只传入 `(state,)`，触发：
  ```text
  TypeError: single_arg_node() missing 1 required positional argument: 'config'
  ```
- **`T33` / `T34` 强制规范**：全部 7 个节点函数统一保持双参数签名 `async def <node>(state: ForensicState, config: RunnableConfig) -> dict[str, Any]`（即使节点体内不使用 `config`，外层 `@traced` 也可安全使用 `@functools.wraps` 并稳定接收 `config` 注入）。

### 坑点 4：并行汇合必须使用列表入参 `add_edge(["a", "b"], "target")`，禁止拆成两条单边

- **原理与规范**：`g.add_edge(["a", "b"], "synthesizer")` 会在 Pregel 底层创建 `NamedBarrierValue` 通道，严格等待列表中所有上游分支均到达后才触发一次下游节点；若拆写为 `g.add_edge("a", "synthesizer")` 与 `g.add_edge("b", "synthesizer")` 两条独立单边，一旦某条分支未来扩展为多步（跨 superstep 完成），`synthesizer` 将被重复触发两次。`T35` 必须保持 `SPEC.md` §5.3 的列表入参汇合写法。
