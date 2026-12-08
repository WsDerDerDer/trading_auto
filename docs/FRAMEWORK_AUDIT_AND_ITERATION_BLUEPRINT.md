# 量化交易框架全量审计报告与迭代改造蓝图

**文档版本**：v1.0

**审计基线**：`trading_auto`（`exdata` / `exexec` / `exbot` / `exbacktest` / `configs` / `tests` / `scripts`）

**审计范围**：仅覆盖框架底座、执行引擎、实盘编排与风控、数据层、回测引擎与工程运维体系，**不包含任何具体策略逻辑**（已排除 `src/strategies/soxl_*` 策略内容）。

**文档定位**：作为后续全量落地优化与多策略/多 API 账号架构演进的唯一技术依据（Single Source of Truth），所有任务均附源码精准定位、改造约束与验收门禁，防止迭代走偏。

## 1. 审计总结与架构演进原则

### 1.1 框架现状总评

本框架当前由四个核心包组成，整体工程基线较高：全链路使用 `Decimal` 防浮点精度漂移、`TradeIntent` 不可变设计、实盘三重门控、`exdata` 直连原生 REST 统一“张/币”口径、`exbot/ws_state.py` 坚持只读内存缓存防双写脑裂、SQLite WAL + 追加式审计事件表。

但在全量源码审计与测试实跑后，核心结论如下：

1. **当前适用边界**：仅适合**单交易所、单账号、单策略**的轻度实盘。源码中存在 **14 类 P0 级高危缺陷**（涉及风控反转、裸仓、撤单丢仓位、合约面值漏乘、密钥日志泄露、缺优雅停机、回测严重失真等），上线前必须逐项清零。

2. **多策略稳定运行能力**：**当前不支持**。单进程受限于单 `strategy_scanner`、全局串行大锁 `_op_lock` 与同步 CPU/SQLite 阻塞；多进程共享 SQLite 会引发锁竞争、进程间互相对账强平彼此意图以及 Telegram `409 Conflict`。

3. **多策略绑定不同 API 账号**：**完全可以实现**。`exexec` 底层交易所适配器已是每实例独立 `self._ex` 连接，无全局客户端单例；阻塞点主要集中在 `exbot` 层的单账号隐含假设与硬编码环境变量，按第 5 章架构蓝图改造即可完整支持。

### 1.2 现有测试套件基线（审计实测）

实测环境：Python `3.11.2` / `pytest 9.2.0` / `pytest-asyncio 1.5.0`；全库共 34 个测试文件、556 个 `test_*` 用例（沙箱环境缺少 `ccxt`、`websockets`、`mcp` 依赖）：

| 执行范围 | Passed | Failed | Collection Errors | 关键归因 | 
| ----- | ----- | ----- | ----- | ----- | 
| 全量 `pytest` | 0 | 0 | 4 | 4 个文件顶层导入 `ccxt` / `websockets` / `mcp` 中断收集 | 
| 忽略上述 4 文件全跑 | 488 | 105 | 0 | 95 项缺 `ccxt`；**8 项伪离线测试真实触网**（`tests/test_regressions.py`）；1 项 `pythonpath` 缺 `.`；**1 项真实配置漂移**（`policy_live.yaml` 已改为 `allow_live: true` 违反安全不变量测试） | 
| 离线核心子集（`exbot`/`exbacktest`） | 75 | 0 | 0 | 0 warnings，耗时 0.42s | 

此外，`tests/test_exbot_strategy_scanner.py` 中 `test_scanner_forwards_dmrr_optimized_overrides` 在 L1115 与 L1472 重复定义，前者被静默覆盖从未执行；`src/exexec/`（6 个文件）与 `tests/exexec/`（14 个文件）带有 UTF-8 BOM。

### 1.3 后续迭代必须遵守的五条铁律

1. **Fail-Closed 优先**：任何余额、持仓、精度、条件单查询失败都不得静默降级为“安全/空仓/默认精度/回退权益”，必须保持未知态或触发拒单/熔断。

2. **幂等先落库、后发单**：所有交易所写操作必须在发单前持久化确定性 `client_id` 与意图状态，超时或崩溃后一律凭 `client_id` 反查终态，严禁盲目重发。

3. **契约全链路统一**：`exdata`、`exexec`、`exbot`、`exbacktest` 必须统一规范符号格式（ccxt canonical symbol）、`contract_size` 折算口径、`MarginMode` 枚举与 `time_in_force` 语义。

4. **账号与策略正交隔离**：策略只绑定 `account_id` 而不接触密钥；私有状态、风控配额、并发锁、熔断器、私有 WS 一律按 `account_id` 隔离，公共行情按 `exchange` 共享。

5. **不破坏既有回归测试**：每完成一项改造必须补充对应回归单测，严禁为了图省事弱化既有断言（如 `tests/test_regressions.py` 与 `tests/test_exbot_audit_fixes.py` 锁定的历史修复）。

## 2. 全量改造任务清单总览（Task ID 索引）

所有迭代任务按优先级与依赖关系统一编号，后续 PR/Commit 建议直接引用 Task ID（如 `[P0-01]`）：

| Task ID | 优先级 | 所属模块 | 任务名称 | 核心源码定位 | 前置依赖 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **P0-01** | P0 | `exexec` | 修复 `fetch_margin_info` 吞错伪造 `999999` 保证金率 | `binance.py:1343-1359`, `okx.py:1509-1526` | 无 | 
| **P0-02** | P0 | `exexec` | 消除 Binance 账户级持仓模式强切与误吞 `-4048` | `binance.py:91-100, 1255-1263` | 无 | 
| **P0-03** | P0 | `exbot` | 修复 `cancel_intent` 无仓位校验直接撤止损造裸仓 | `runner.py:2695-2708`, `telegram.py:2095` | 无 | 
| **P0-04** | P0 | `exbot`/`exexec` | 补齐全链路 `contract_size` 折算与追价挂止损裸仓兜底 | `runner.py:3370,3446,3559,3621,3795`, `binance.py:466`, `okx.py:713`, `models.py:432,631` | 无 | 
| **P0-05** | P0 | `exexec` | 修复 `cancel_order` 竞态覆写终态与旧缓存返回 | `binance.py:728-785`, `okx.py:1117-1160` | 无 | 
| **P0-06** | P0 | `exexec` | 修复 OKX Post-Only 回退撞号、异常分类与 `fetch_order_by_client_id` | `okx.py:694,773`, `common.py:599-650`, `base.py:97-135,328` | 无 | 
| **P0-07** | P0 | `exbot` | 实现下单前持久化 `client_id`、事务原子化与崩溃反查 | `runner.py:1509-1675`, `store.py:107-124,194-264` | P0-06 | 
| **P0-08** | P0 | `exbot` | 修复余额查询失败导致风控静默失效与伪造 `equity_fallback` | `runner.py:1387-1416`, `risk.py:145-155,221-230`, `strategy_scanner.py:716-719` | 无 | 
| **P0-09** | P0 | `exexec` | 修复 Binance 吞 Algo 异常与现货/杠杆止损及紧急平仓参数 | `binance.py:554,560,629,691,863-871`, `okx.py:831,919,1045-1055` | 无 | 
| **P0-10** | P0 | `exbot` | 修复 CLI 硬编码 Binance 路由并补齐 `SIGTERM`/`SIGINT` 优雅停机 | `cli.py:231,341,543`, `live.py:247-380` | 无 | 
| **P0-11** | P0 | `exexec`/`scripts` | 补齐 Binance 日志密钥脱敏与密钥写入脚本权限/注入加固 | `binance.py:154-160`, `okx.py:168-230`, `scripts/set_binance_secrets.py` | 无 | 
| **P0-12** | P0 | `exdata` | 修复 OKX WS 丢消息（`rows[0]`）与跨模块符号规范分裂 | `ws.py:234-239`, `symbols.py:60-96`, `exchanges.py:251,305` | 无 | 
| **P0-13** | P0 | `exbacktest` | 修复 `exdata` 桥接断层（`volume=0`/`is_inverse=False`）及撮合/强平/资金费/IOC 失真 | `data.py:58,151`, `broker.py:246-419,704-1031,1353-1449` | P0-12 | 
| **P0-14** | P0 | 工程/配置 | 锁定依赖版本（`uv.lock`/`requirements.lock`）并恢复 `policy_live.yaml` 安全基线 | `pyproject.toml`, `configs/weekly/2026-w50/policy_live.yaml` | 无 | 
| **P1-01** | P1 | `exbot`/`exexec` | 消除守护进程 `summaries` OOM 与多处无界字典泄漏 | `runner.py:902,4694,4791`, `binance.py:155`, `okx.py:363`, `ws_state.py:168`, `telegram.py:639` | 无 | 
| **P1-02** | P1 | `exbot`/`exdata` | 修复 WS 断线永不重连、单标的不连坐、动态订阅与心跳验活 | `ws_state.py:91-165`, `runner.py:976,4745-4781`, `exdata/ws.py:112,128,267,338-379` | P0-12 | 
| **P1-03** | P1 | `exbot` | 修复多 TP `zip` 错位、归档单误判撤单、孤儿仓位核对与 `active_count` 隔离 | `runner.py:1958-2000,2100,2275,2851-2860`, `store.py:371-381`, `strategy_scanner.py:962` | P0-07 | 
| **P1-04** | P1 | `exexec` | 启用时间同步/`recvWindow`/`timeout`，修复 OKX 参数忽略与状态误映射 | `binance.py:145,729,826,863,1533`, `okx.py:340,691,770,1251,1656,1968`, `common.py:723` | P0-05 | 
| **P1-05** | P1 | `exbot` | 加固 Telegram 鉴权（`from.id`）、并发锁、对账精度与连接池 | `telegram.py:104,453,700,1670,1690`, `runner.py:1209,4852` | 无 | 
| **P1-06** | P1 | `exdata` | 重构 `transport.py`（OKX `50011`/Binance `418` 重试、权重感知、LRU、线程安全） | `transport.py:21-173`, `exchanges.py:49,169,319,591,835` | 无 | 
| **P1-07** | P1 | `exdata` | 修复 `macro.py` 对齐与空值、`news.py` 安全/XML/锁、`server.py` 异步化 | `macro.py:36,193,337,437,495`, `news.py:46,102,137,330`, `server.py:40-370` | P1-06 | 
| **P1-08** | P1 | `exbacktest` | 补齐 `BacktestExchangeAdapter` 实盘契约与 `broker.py` 边界校验 | `adapter.py:63-288`, `broker.py:449,550,1087,1122,1387`, `metrics.py:40-58` | P0-13 | 
| **P1-09** | P1 | 工程/运维 | 建立结构化日志、轮转与全局脱敏，暴露 CLI 缺失参数与 `pyproject.toml` 修复 | `cli.py`, `pyproject.toml`, `common.py` | P0-10, P0-11 | 
| **P1-10** | P1 | 测试/CI | 修复伪离线测试与重复用例，清理 BOM，补齐重启/超时/漂移测试并建 CI | `tests/test_regressions.py`, `tests/test_exbot_strategy_scanner.py`, `.github/workflows/` | P0-14 | 
| **P2-01** | P2 | `exexec` | 解耦通用执行层与网格模型，补齐 `OrderRequest`/`OrderResult` 字段与精度 fail-closed | `exexec/models.py`, `exexec/config.py`, `binance.py:326`, `okx.py:550` | P1-04 | 
| **P2-02** | P2 | `exbot` | 拆分 4,963 行 `runner.py` 为 5 个独立子模块并清理业务硬编码 | `src/exbot/runner.py` | P1-01, P1-03 | 
| **P2-03** | P2 | `exexec` | 落地多账号底座：`accounts.yaml` + `AccountRegistry` + `AdapterPool` + 双层限流 | `src/exexec/accounts.py`, `exchanges/__init__.py`, `binance.py`, `okx.py` | P0-02, P0-11 | 
| **P2-04** | P2 | `exbot` | 落地多账号状态与风控：`store.py` 迁移、`AccountContext`、`PortfolioRiskGuard` | `intent.py`, `store.py`, `risk.py`, `guards.py`, `live.py`, `runner.py` | P2-02, P2-03 | 
| **P2-05** | P2 | `exbot` | 落地多策略并发调度：`strategies.yaml`、多 `StrategyScanner` 并发与线程池卸载 | `strategy_scanner.py`, `runner.py`, `cli.py` | P2-04 | 
| **P2-06** | P2 | `exbot`/`exdata` | 落地公私分离共享 WS 总线（`PublicMarketWsPool` + `PrivateAccountWsBridge`） | `ws_state.py`, `exdata/ws.py`, `runner.py` | P1-02, P2-04 | 
| **P2-07** | P2 | `exbot`/`scripts` | Telegram 按账号聚合控制与通用多账号密钥脚本 | `telegram.py`, `scripts/set_account_secrets.py` | P1-05, P2-04 | 
| **P2-08** | P2 | `exbacktest` | 回测引擎升级支持多策略虚拟账本、多账号模拟与双向持仓 | `engine.py`, `broker.py`, `adapter.py`, `data.py` | P1-08 | 
| **P2-09** | P2 | 工程/运维 | 部署配置代码化（systemd/Docker/`.env.example`）、`/healthz`/Prometheus 监控与文档清理 | `deploy/`, `AGENTS.md`, `docs/` | P1-09, P2-04 | 

## 3. Phase 0（P0）：实盘资金安全与阻断性漏洞修复详设

本阶段目标：**彻底清除所有会导致裸仓、风控失明、误撤单、重复下单、密钥泄露与回测严重失真的高危 Bug**。未完成 Phase 0 之前严禁扩大实盘资金。

### P0-01：修复 `fetch_margin_info` 吞错伪造 `999999` 保证金率

* **现状与证据**：`src/exexec/exchanges/binance.py:1343-1359` 与 `src/exexec/exchanges/okx.py:1509-1526` 在合约模式下调用 `fetch_positions(symbol)` 遇 `GridExchangeError` 时执行 `except GridExchangeError: pass`，导致 `positions = []`；随后命中 `margin_ratio is None and equity > 0 and not any(p.contracts != ZERO for p in positions)`，将 `margin_ratio` 强行赋值为 `Decimal("999999")`。

* **改造方案**：

  1. 新增布尔标记 `positions_fetched = False`，仅在 `fetch_positions` 成功返回后置 `True`。

  2. 捕获异常时记录 `WARNING` 日志并保持 `positions_fetched = False`；**仅当 `positions_fetched is True` 且确认无非零持仓时**，才允许按空仓处理；查询失败时保持 `margin_ratio = None`（fail-closed）或在返回对象上标注 `degraded=True`。

* **验收标准**：单测模拟 `fetch_positions` 抛 `GridExchangeError`，断言 `fetch_margin_info` 返回的 `margin_ratio is None`（绝不为 `999999`）。

### P0-02：消除 Binance 账户级持仓模式强切与误吞 `-4048`

* **现状与证据**：`src/exexec/exchanges/binance.py:1255-1256` 无条件执行 `set_position_mode(False, symbol)`，会修改整个合约账户的 `dualSidePosition`；`binance.py:97, 1261-1263` 的 `_ALREADY_SET_HINTS` 包含 `"margin type cannot be changed"`，导致 Binance 持仓期间报 `-4048 Margin type cannot be changed if there exists position` 时被误判为“已是目标模式”而静默吞错。

* **改造方案**：

  1. 从 `_ALREADY_SET_HINTS` 中**彻底删除** `"margin type cannot be changed"`，仅保留明确表示已是目标模式的文案（如 `"no need to change margin type"` / 错误码 `-4046`）。

  2. 参考 `okx.py:1751-1790` 实现 Binance 侧的 `_ensure_net_position_mode`：先查询当前 `dualSidePosition` 状态，若非目标模式且未显式开启 `allow_position_mode_switch=True`，直接抛出 `GridExchangeError` 拒启而非强切。

* **验收标准**：单测验证 `-4048` 抛出 `GridExchangeError` 不被吞掉；验证双向持仓账户下默认拒绝强切，仅当配置允许且无持仓时才切换。

### P0-03：修复 `cancel_intent` 无仓位校验直接撤止损造裸仓

* **现状与证据**：`src/exbot/runner.py:2695-2708`（`_cancel_intent_impl`）直接撤销 `entry_order_id`、`stop_order_id`、`tp_order_ids` 并置 `IntentStatus.CLOSED`，未检查 `filled_qty > 0`。Telegram `icd:` 回调（`telegram.py:2095-2099`）与 CLI `exbot cancel`（`cli.py:356`）均直连该方法。

* **改造方案**：

  1. `_cancel_intent_impl` 入口先执行实时查单确认最新 `filled_qty`。

  2. 若 `filled_qty > ZERO` 或当前状态为 `ACTIVE`/`CLOSING`：仅允许撤销尚未成交的入场挂单（若有），**严禁撤销 `stop_order_id` 及将意图置为 `CLOSED`**，抛出明确错误提示调用方改走 `force_exit_intent`。

  3. Telegram 对 `ACTIVE` 意图隐藏“撤单”按钮，仅展示“平仓/强平”按钮。

* **验收标准**：单测对 `ACTIVE`（`filled_qty > 0`）与部分成交中的 `ENTERING` 意图调用 `cancel_intent`，断言止损单不被撤销且意图保持 `ACTIVE`。

### P0-04：补齐全链路 `contract_size` 折算与追价挂止损裸仓兜底

* **现状与证据**：

  * `src/exbot/runner.py:3370-3371, 3559-3560` 追价计算 `risk_qty`、`cap_qty` 漏除以 `precision.contract_size`。

  * `src/exexec/exchanges/binance.py:466`、`okx.py:713`、`models.py:432, 631` 计算名义价值漏乘 `contract_size`（OKX BTC-USDT-SWAP 1 张 = 0.01 BTC，名义额虚高 100 倍）。

  * `runner.py:3446, 3621, 3795, 3817` 追价成交后补挂/扩容止损失败时无 `try/except` 兜底平仓，且 `missing_stop_loss_policy` 默认值为 `"none"`（`runner.py:137`、`live.py:275`）。

* **改造方案**：

  1. 在 `exexec/models.py` 与 `common.py` 抽离统一的名义价值计算辅助函数 `calc_notional_quote(price, qty, contract_size, is_inverse)`，全链路（`exexec._place`、`OrderRequest`、`Fill`、`exbot.risk`、`exbot.runner._chase_entering_intents`）强制复用。

  2. 追价路径重新算量统一复用 `RiskGuard` 或相同的量化函数，消除口径分叉。

  3. 追价成交后所有挂止损/扩容止损调用必须包裹 `try/except`：失败即刻调用 `_emergency_close_unprotected` 并计入 `_record_api_error`。

  4. 实盘模式下将 `missing_stop_loss_policy` 默认值改为 `"replace"`（补挂失败升级为 `"close"` 紧急市价平仓）。

* **验收标准**：以 `contract_size=Decimal("0.01")` 的 OKX 合约构造追价与下单单测，校验张数与名义额完全一致；模拟追价成交后止损挂单失败，断言自动触发紧急平仓。

### P0-05：修复 `cancel_order` 竞态覆写终态与旧缓存返回

* **现状与证据**：`binance.py:728-785` 与 `okx.py:1117-1160` 在撤单遇 `OrderNotFound` 时不查终态，直接读 `_order_cache`（下单时的旧快照 `filled=0`）并强制覆写 `status=CANCELED`；`binance.py:764` 甚至在交易所正常返回后仍无条件调 `_cancelled_from` 覆写状态；`okx.py:1147-1160` 漏拷贝 `stop_price`；无缓存时 `_synthesized_cancelled` 硬编码 `side=Side.BUY, amount=0, filled=0`。

* **改造方案**：

  1. 撤单正常返回时直接解析交易所最新快照（保留真实的 `filled`、`average`、`status`，如 `CLOSED` 或部分成交后的 `CANCELED`），不得被旧缓存覆盖，也不得把已 `CLOSED` 强改回 `CANCELED`。

  2. 撤单遇 `OrderNotFound` 时，**必须先调用 `fetch_order(order_id, symbol)` 核实终态**；仅当 `fetch_order` 也确认不存在且本地无成交记录时，才允许返回带明确标记的未找到/已撤销结果。

  3. 修复 `okx.py` `_cancelled_from` 补全 `stop_price` 拷贝。

* **验收标准**：单测模拟“撤单前瞬间全成触发 `OrderNotFound`”与“部分成交后撤单”，断言返回 `CLOSED`/`CANCELED` 及真实 `filled > 0`。

### P0-06：修复 OKX Post-Only 回退撞号、异常分类与 `fetch_order_by_client_id`

* **现状与证据**：`okx.py:694-695, 773-775` 回退普通限价单时原样复用 `req.client_id`，在 OKX 上必撞 `51016`；`common.py:599-650` 将 `RequestTimeout`、`NetworkError`、`RateLimitExceeded` 全部压扁为 `GridExchangeError`；`base.py:328` 缺少按 `client_id` 反查订单的方法。

* **改造方案**：

  1. OKX Post-Only 回退普通限价时派生新 `client_id`（例如基于原 `client_id` 通过 `make_client_id` 追加 `xf` 后缀并保证总长 ≤ 32 字符）。

  2. 在 `exexec/exchanges/base.py` 细化异常层级：`GridRateLimitError`（429/50011/418）、`GridNetworkTimeoutError`（超时/状态未知，需按 `client_id` 对账）、`GridTemporaryNetworkError`、`GridOrderNotFoundError`，在 `common.py:translate_error` 精确映射。

  3. 在 `ExchangeAdapter` 基类新增抽象方法 `async fetch_order_by_client_id(self, client_id: str, symbol: str) -> Optional[OrderResult]`，在 Binance（`origClientOrderId`）与 OKX（`clOrdId`，含普通单与 Algo 单）实现。

* **验收标准**：单测验证 OKX Post-Only 回退生成不重复 `client_id`；验证超时异常抛出 `GridNetworkTimeoutError` 且可通过 `fetch_order_by_client_id` 反查。

### P0-07：实现下单前持久化 `client_id`、事务原子化与崩溃反查

* **现状与证据**：`runner.py:1509-1537` 先向交易所下单再 `upsert_intent`，且 `store.py:107-124` 的 `intents` 表未存 `client_id`；`upsert_intent` 与 `record_event` 分属两次事务；`submit_intent` 挂 TP 失败（`runner.py:1563-1675`）仅撤 TP 后 `raise`，留下无止盈的 `ACTIVE` 仓位。

* **改造方案**：

  1. `store.py` 在 `intents` 表新增 `client_order_ids_json TEXT NOT NULL DEFAULT '{}'`（记录 `entry_cids`、`sl_cid`、`tp_cids` 列表），并提供单事务方法 `upsert_intent_with_event(rec, event)`。

  2. **落库先于发单**：`submit_intent` 在向交易所发第一笔单之前，先将意图状态置为 `ENTERING` 并把生成的全部 `client_id` 原子落库。

  3. 下单遇到 `GridNetworkTimeoutError` 或重启后发现 `entry_order_id is None` 但 `entry_cids` 非空时，`reconcile_intent` 先调用 `fetch_order_by_client_id` 反查，确认未落地再决定取消或重试。

  4. 多笔入场子单改为结构化 JSON 列 `entry_order_ids_json`（替代逗号拼接），限价强平单独立存放于 `close_order_id` 列，禁止再借用 `tp_order_ids`。

* **验收标准**：端到端重启测试：模拟发单后落库前崩溃（或超时），重启新 `ExecutionRunner` 实例后能凭 `client_id` 自动认领交易所订单并补齐止损。

### P0-08：修复余额查询失败导致风控静默失效与伪造 `equity_fallback`

* **现状与证据**：`runner.py:1387-1399, 1416` 实盘拉取余额失败时 `except Exception: pass` 并传 `equity_quote=None`/`available_margin_quote=None`，导致 `risk.py:145-155, 221-230` 跳过复利与保证金检查；`strategy_scanner.py:716-719` 余额拉取失败或为 0 时回退 `equity_fallback=20`。

* **改造方案**：

  1. 实盘模式下（`not intent.dry_run`），`fetch_balance` 失败或返回 `equity <= 0` 时**直接拒绝提交意图**（fail-closed）并计入 `_record_api_error`，严禁静默跳过风控。

  2. 仅在 `dry_run=True` 演练模式下才允许使用显式配置的模拟权益 `equity_fallback`；实盘配置中若触发回退路径直接抛 `RiskViolation`。

* **验收标准**：单测模拟实盘 `fetch_balance` 抛异常或返回 0，断言 `submit_intent` 与 `strategy_scanner` 均拒绝下单且计数 API 错误。

### P0-09：修复 Binance 吞 Algo 异常与现货/杠杆止损及紧急平仓参数

* **现状与证据**：`binance.py:863-871` 查合约 Algo 条件单时 `except Exception: pass` 静默吞错；`okx.py:1045-1055` `create_market_order` 漏掉现货杠杆 `tdMode`（错发 `"cash"`）；`okx.py:831, 919` 与 `binance.py:554, 629, 691` 未判断现货市场即传 `reduceOnly=True`；`binance.py:560` 对现货也硬编码 `STOP_MARKET` 且 `margin` 参数未使用。

* **改造方案**：

  1. `binance.py:863-871` 查 Algo 失败时记录错误并向上抛出 `GridExchangeError`（不得吞错返回不完整挂单列表）。

  2. 两家适配器的 `create_stop_*`、`create_market_order` 仅在合约市场下传递 `reduceOnly`；`OkxAdapter.create_market_order` 补齐现货杠杆 `tdMode`（`isolated`/`cross`）；`BinanceAdapter` 对现货止损按交易所支持类型映射（如 `STOP_LOSS_LIMIT`）或显式抛 `GridNotSupported`。

* **验收标准**：单测覆盖 Binance Algo 查单异常上抛、OKX 现货杠杆市价平仓 `tdMode` 正确、现货止损不传 `reduceOnly`。

### P0-10：修复 CLI 硬编码 Binance 路由并补齐 `SIGTERM`/`SIGINT` 优雅停机

* **现状与证据**：`src/exbot/cli.py:231, 341, 543` 全部硬编码 `build_live_binance_backend`，无视 `intent.exchange`；`cli.py` 与 `live.py` 未注册 `SIGTERM`/`SIGINT` 信号处理器，`systemctl restart` 时直接中断进程。

* **改造方案**：

  1. 将 `cli.py` 3 处后端构造统一替换为 `live.py:153` 已实现的 `build_live_backend(exchange, ...)`（后续在 P2-03 进一步升级为 `AccountBackendRouter`）。

  2. 在 `cli.py` 异步入口中通过 `loop.add_signal_handler(signal.SIGTERM/SIGINT, stop_event.set)` 绑定 `run_loop(stop_event=stop_event)`，收到信号后等待当前 `_exclusive()` 操作原子完成、依次 `await backend.close()`、`store.close()`、发送停机通知后退出（exit code 0）。

* **验收标准**：单测验证 `intent.exchange="okx"` 经 CLI 路由到 OKX 适配器；集成测试向运行中的守护循环发送 `SIGTERM`，验证在途对账完成落库且资源关闭无异常。

### P0-11：补齐 Binance 日志密钥脱敏与密钥写入脚本权限/注入加固

* **现状与证据**：`binance.py:154-160` 未挂载 ccxt 日志脱敏过滤器，且 `okx.py:168-172` 的正则未覆盖 Binance 的 `X-MBX-APIKEY` 与查询串 `signature=`；`scripts/set_binance_secrets.py:21-46, 139-156` 写 `.env` 未设 `0600` 权限、未校验变量名含 `=` 或换行符、无 `Content-Length` 上限。

* **改造方案**：

  1. 将 `_CcxtSecretLogScrubber` 提炼至 `src/exexec/exchanges/common.py`，同时覆盖 `OK-ACCESS-(KEY|SIGN|PASSPHRASE)`、`X-MBX-APIKEY`、`signature=` 及 Telegram `bot<token>` URL 模式，在 `ExchangeAdapter.__init__` 统一挂载。

  2. `scripts/set_binance_secrets.py` 写入后强制 `os.chmod(env_path, 0o600)`、使用正则 `^[A-Z][A-Z0-9_]{1,63}$` 校验变量名、拒绝含 `\r`/`\n` 的值、限制请求体 ≤ 64KB 并用 `tempfile.NamedTemporaryFile` 原子替换。

* **验收标准**：开启 `logging.DEBUG` 模拟 Binance/OKX 请求日志，断言输出中零明文 API Key/Secret/Signature；测试脚本生成文件权限为 `0o600` 且拒绝换行符注入。

### P0-12：修复 OKX WS 丢消息（`rows[0]`）与跨模块符号规范分裂

* **现状与证据**：`src/exdata/ws.py:234-239` `parse_message()` 仅读取 `rows[0]`，丢失 OKX 批量推送中的后续成交/K 线；`src/exdata/symbols.py:60-65` 输出 OKX 符号为 `BTC-USDT-SWAP`，传入 `exexec.exchanges.common.is_contract_symbol` 返回 `False`；Binance 交割合约在 `exdata/exchanges.py:251` 与永续撞名；`symbols.py:88-96` 连字符默认市场与注释冲突。

* **改造方案**：

  1. `exdata/ws.py` 重构 `parse_message` 为 `parse_messages(...) -> list[dict]`，遍历 `msg["data"]` 中所有记录逐条 yield。

  2. 统一全库规范符号为 ccxt 标准（永续 `BTC/USDT:USDT`、现货 `BTC/USDT`、交割合约带 `-YYMMDD` 后缀），或在 `exdata/symbols.py` 中明确提供 `to_ccxt_symbol(inst)` 并在所有跨模块边界（`exdata -> exbacktest/exexec/exbot`）强制转换；修正 `symbols.py` 连字符解析与文档一致。

* **验收标准**：构造含 5 条成交的 OKX WS 帧，断言全部 5 条被产出；断言 OKX 永续与 Binance 交割合约经规范化后传入 `exexec.common.is_contract_symbol` 均返回 `True`。

### P0-13：修复 `exbacktest` 桥接断层与撮合/强平/资金费/IOC 严重失真

* **现状与证据**：

  * `src/exbacktest/data.py:58` 读 `row.get("volume", 0)` 但 `exdata.klines()` 返回 `base_volume`，导致 `Bar.volume` 恒为 0；`data.py:151` 写死 `is_inverse=(spec.get("contract_type") == "inverse")` 恒为 `False`。

  * `src/exbacktest/broker.py:704-738, 914-1022`：Stop-Limit 触发后原地转普通限价单，单边暴跌 K 线无上行段导致 SELL 止损永不成交，且成交时错按 Maker 费率 + 零滑点算。

  * `broker.py:780-1031, 1410-1449`：强平检查滞后于 K 线内止盈撮合（暴跌穿仓后反弹止盈会绕过强平）；强平不产生 `Fill`/`RoundTrip` 导致 `metrics.py` 胜率与盈亏比遗漏爆仓亏损；全仓可穿仓为负。

  * `broker.py:1368`：`evt.ts == bar.ts` 时取 `bar.close` 结算资金费，存在 1 根 K 线前视偏差。

  * `broker.py:246-419`：忽略 `OrderRequest.time_in_force="IOC"` 与 `fallback`，将未立即吃单的 IOC 单留作 GTC 挂单。

* **改造方案**：

  1. `data.py:58` 优先读 `volume` 回退 `base_volume`；`data.py:151` 优先读 `spec.get("is_inverse")`，缺失时传 `None` 由 `InstrumentConfig.__post_init__` 推断。

  2. `broker.py` Stop-Limit 触发后在**当前子段**立即按触发价与限价撮合（满足可立即成交条件按 Taker 费率 + 滑点成交，否则再挂限价单）。

  3. 将 `_check_liquidation` 内嵌进每个价格子段 `(p_start, p_end)`，按价格路径顺序判定强平与止盈/止损先后；强平生成正式 `Fill` 与 `RoundTrip` 并触发 `on_fill`，全仓记录穿仓负债并截断可用余额。

  4. 资金费率 `evt.ts == bar.ts` 改用 `bar.open` 结算；完整实现 `IOC`/`FOK` 与 `fallback` 语义。

* **验收标准**：新增回归单测覆盖：① `bars_from_exdata` 成交量非 0 与币本位合约 `is_inverse=True`；② 单边暴跌 K 线 SELL Stop-Limit 正常成交且计 Taker 费；③ 先穿爆仓价后反弹触止盈的 K 线必须先强平并计入 `metrics`；④ 未吃单 IOC 立即撤单。

### P0-14：锁定依赖版本并恢复 `policy_live.yaml` 安全基线

* **现状与证据**：`pyproject.toml:10-17` 全为宽松下界无锁文件；`configs/weekly/2026-w50/policy_live.yaml` 入库 `allow_live: true` 导致 `test_weekly_strategy_2026w50.py::test_weekly_policy_and_intents_safety_invariants` 失败。

* **改造方案**：

  1. 生成并提交 `uv.lock`（或 `requirements.lock`），锁死 `ccxt`、`websockets`、`mcp` 等精确版本及哈希。

  2. 将 Git 仓库中的 `policy_live.yaml` 恢复为 `allow_live: false` 安全基线；实盘覆盖参数通过非入库的部署期覆写文件（如 `configs/local/policy_override.yaml`，加入 `.gitignore`）注入。

* **验收标准**：`test_weekly_policy_and_intents_safety_invariants` 恢复通过；锁文件可在全新虚拟环境一键复现全量依赖。

## 4. Phase 1（P1）：7×24 长稳运行、数据韧性与一致性详设

本阶段目标：**消除长期运行的内存/连接/断线隐患，修复对账与数据层边缘 Bug，补齐回测-实盘契约与工程可观测性**。

### P1-01：消除守护进程 OOM 与无界字典泄漏

* **定位**：`runner.py:902-903, 917, 4694, 4791, 4877`；`binance.py:155`；`okx.py:363`；`ws_state.py:168-171`；`telegram.py:639-646`。

* **改造方案**：

  1. `run_loop` 在守护模式（`max_iterations=None`）下不再无限追加 `summaries`，改为定长环形缓冲 `collections.deque(maxlen=200)`（仅单测传 `max_iterations` 时保留全量返回）。

  2. 意图进入 `CLOSED`/`FAILED` 终态时，立即清理 `_chase_counts`、`_last_chase_ts_ms`、`_not_found_counts` 中的对应键。

  3. `_order_cache`、`ws_state._orders`/`_order_ts_ms`、`telegram._intent_id_by_token` 统一改为有界 LRU 缓存（如 `OrderedDict` 上限 2,000 条 + TTL 清理）。

### P1-02：WebSocket 断线自动重连、单标的不连坐与心跳验活

* **定位**：`ws_state.py:91-165`；`runner.py:976-1005, 4745-4781`；`exdata/ws.py:88-90, 112-129, 267-288, 338-379`。

* **改造方案**：

  1. `ws_state.py` 移除单标的异常即 `_cancel_siblings` 杀死全桥的逻辑，改为**单 symbol 独立协程 + 指数退避带随机 jitter 无限重连**，并提供 `add_symbol`/`remove_symbol` 动态订阅接口；时间基准统一使用单调时钟 `time.monotonic()` 或统一逻辑时钟。

  2. `exdata/ws.py` 支持 `max_reconnects=None`、仅在收到首条有效业务消息后重置退避计数、显式检查 Binance 订阅错误帧、记录 OKX `pong` 活跃时间戳（超时自动断线重连）、对 OKX `books` 频道维护本地有序盘口并校验 `seqId`。

### P1-03：修复对账、归档单与配额统计漏洞

* **定位**：`runner.py:1958-2000, 2100-2107, 2275, 2851-2860`；`store.py:371-381`；`strategy_scanner.py:962`。

* **改造方案**：

  1. `reconcile_intent` 拉取多 TP 订单时改为字典映射 `tp_ord_by_id: dict[str, Optional[OrderResult]]`，彻底废除 `zip(rec.tp_order_ids, tp_ords)`，防止单个查单失败导致撤错或漏撤。

  2. `_handle_order_not_found` 在连续未找到时，先核对交易所当前净持仓变化与近期成交记录（`fetch_my_trades`），确认无新增成交再判为撤单，严禁直接合成 `CANCELED(filled=0)` 导致已成交仓位脱管。

  3. `reconcile_all` 的孤儿仓位检测升级为**核对 `(symbol, side, qty)` 三元组**，将本地非终态意图聚合持仓与交易所实际持仓做差值比对，超容差立即告警。

  4. `store.active_count(dry_run=...)` 与 `strategy_scanner` 严格按 `dry_run` 隔离统计，避免演练记录占满实盘持仓上限。

### P1-04：交易所适配器时间同步、参数对齐与解析修复

* **定位**：`binance.py:145-153, 729, 826, 863, 1533`；`okx.py:340-350, 691-698, 770, 1251-1264, 1653-1659, 1968`；`common.py:723-729`。

* **改造方案**：

  1. 两家适配器构造 ccxt 时统一开启 `options["adjustForTimeDifference"] = True`，透传可配置的 `recvWindow`（默认 5000ms）与 `timeout`（默认 10000ms），并在 `load_markets` 中校准时间偏移。

  2. `BinanceAdapter` 的 `cancel_order`/`fetch_order`/`fetch_open_orders` 将 `self._is_contract` 改为按调用参数动态判断 `self._is_contract_market(symbol)`；`OkxAdapter.fetch_open_orders` 补齐 `seen_ids` 去重；`OkxAdapter.create_order` 尊重 `req.fallback` 与 `req.time_in_force`（`IOC`/`FOK` 映射为 `ordType`）；`okx.py:1656` 将死代码 `except GridNotSupported:` 改为 `except ccxt.NotSupported:`。

  3. `common.py:parse_order_result` 不再把未知状态 + `sCode=="0"` 一律判为 `OPEN`；`watch_orders` 缺 `side` 时查缓存或抛异常，不再默认 `Side.BUY`；`close()` 吞掉清理异常以满足 `base.py:190` 契约并清空缓存。

### P1-05：Telegram 控制面鉴权、锁与连接加固

* **定位**：`telegram.py:104-106, 453, 700, 1670, 1690-1729`；`runner.py:1209, 4852-4868`。

* **改造方案**：

  1. `TelegramConfig` 新增 `allowed_user_ids: set[int]`，所有敏感指令（`/panic`、`/exit`、`/cancel`、`/pause`、`/resume`）同时校验 `chat_id` 与 `from.id`。

  2. `_execute_panic` 与 `strategy_scanner.scan_and_submit` 统一纳入 `_exclusive()` 锁保护，`pause()` 改为锁内状态变更。

  3. Telegram 手动 `/reconcile` 复用 runner 已缓存的 `precision_by_symbol` 与 `symbols`，禁止回退 `0.1` 硬编码精度。

  4. 改用复用的 `requests.Session`（或迁移至 `httpx.AsyncClient`），退出时通过短超时/关闭会话立即终止长轮询线程。

### P1-06：`exdata/transport.py` 传输层容错与并发重构

* **定位**：`src/exdata/transport.py:21-173`；`src/exdata/exchanges.py:49, 169-180, 319, 591-606, 835-876`。

* **改造方案**：

  1. 识别 OKX HTTP `200 + code="50011"` 与 Binance HTTP `418` 并触发带随机 jitter 的指数退避重试；解析 `X-MBX-USED-WEIGHT-1M` 实现权重感知限流；兼容 HTTP-date 格式 `Retry-After`。

  2. `TTL` 缓存改为 `OrderedDict` LRU + 过期清理（严禁超 512 键全清），缓存键同时纳入 `params` 与 `json_body`，读取时返回浅/深拷贝，并增加 Single-flight 防止并发击穿。

  3. 为 `_LIMITERS`、`_CACHE`、`_CATALOG_CACHE` 加锁，`requests.Session` 改用 `threading.local()` 隔离并调大连接池上限；将 `TTL_KLINE_OPEN` 从 20s 降至 ≤ 2s；修复 OKX `klines()` 指定远期 `start_time` 时反向翻页耗尽返回空列表的问题。

### P1-07：`exdata` 宏观/新闻/MCP 服务稳定性加固

* **定位**：`macro.py:36-54, 193-214, 337-355, 437-445, 495-496`；`news.py:46-70, 102-188, 330-339`；`server.py:40-370`。

* **改造方案**：

  1. `macro.py`：跨资产相关性计算前先按日期/时间戳内连接对齐；过滤 `change_pct is None` 后再求 `best`/`worst`；拆分盘中与收盘口径；并发拉取篮子行情与资金费；支持按交易所过滤篮子标的。

  2. `news.py`：接入 `transport.py` 限流/重试、限制响应体上限（如 5MB）、给 `_CACHE` 加锁、使用 `xml.etree.ElementTree` 替代正则解析 XML、支持 `K/M/B` 数值解析与显式 UTC 时区（直接服务 `exbot/guards.py`）。

  3. `server.py`：所有 `@server.tool` 改为 `async def` 并用 `asyncio.to_thread` 卸载同步 I/O；`_wrap` 补充异常日志记录；校验 `symbols` 列表长度上限；补暴露 `ex_orderbook` 的 `notional` 参数。

### P1-08：补齐 `exbacktest` 实盘适配器契约与边界校验

* **定位**：`adapter.py:63-288`；`broker.py:449-456, 550-702, 1087-1092, 1122-1123, 1387-1396`；`metrics.py:40-58`。

* **改造方案**：

  1. `BacktestExchangeAdapter` 实现无前视的 `fetch_ohlcv`；`prepare_margin` 中调用 `MarginMode.from_value(mode)` 归一化并校验最大杠杆；`fetch_balance` 在合约模式下正确计算并扣减冻结保证金 `used` 与可用 `free`；`fetch_positions` 默认过滤零持仓对齐实盘；`fetch_my_trades` 改用按 `symbol`/`order_id` 索引消除 $O(N^2)$ 扫描。

  2. `SimulatedBroker` 为非 `reduce_only` 条件单补齐资金预检、市价单补齐 `min_notional`、`reduce_only` 截断后立即撤销剩余挂单、拆分正向/反向合约费用统计单位、同 `ts` 批次先统一更新所有标的 `last_prices` 再做强平检查消除字典序依赖。

  3. `metrics.py` 支持配置年化周期（美股 252 交易日 vs 加密 365 天），并在 `record_equity_curve=False` 时仍增量维护 `max_drawdown`。

### P1-09：统一结构化日志与 CLI 参数补全

* **定位**：`src/exbot/cli.py`、`pyproject.toml`。

* **改造方案**：

  1. 在 `exbot` 入口初始化 JSON 结构化日志（字段：`ts`, `level`, `logger`, `account_id`, `strategy_id`, `intent_id`, `symbol`, `msg`），配置 `RotatingFileHandler` + stdout，并挂载全局脱敏过滤器。

  2. 在 `cli.py` 暴露 `--exchange`、`--ws-enabled`、`--missing-stop-loss-policy`、`--max-capital-quote`、`--api-error-pause-threshold`。

  3. 在 `pyproject.toml` 补齐 `[project.scripts]`（`exbot = "exbot.cli:main"`）与 `pythonpath = [".", "src"]`。

### P1-10：测试套件治理与 CI 门禁搭建

* **定位**：`tests/test_regressions.py`、`tests/test_exbot_strategy_scanner.py`、`src/exexec/`、`tests/exexec/`。

* **改造方案**：

  1. 为 `tests/test_regressions.py` 8 个触网用例注入离线 mock 或加 `@pytest.mark.network` 隔离，确保默认 `pytest -m "not network"` 100% 离线通过。

  2. 删除 `tests/test_exbot_strategy_scanner.py:1115` 重复定义用例；清理 20 个 `exexec` 相关文件的 UTF-8 BOM。

  3. 补齐三类高价值集成测试：真实重启 SQLite 恢复测试、下单超时幂等反查测试、交易所持仓数量漂移对账测试。

  4. 新增 `.github/workflows/ci.yml`，配置离线 `pytest` + `ruff` + `mypy` 门禁。

## 5. Phase 2（P2）：多策略并发与多 API 账号隔离架构蓝图

本阶段目标是**让框架原生支持多策略 7×24 并发稳定运行，并实现“不同策略绑定不同 API 账号进行独立仓位与风控管理”**。

### 5.1 总体目标架构（推荐：单进程多 `AccountContext` + 公私分离总线）

采用**单进程异步编排 + 按 `account_id` 完全隔离的执行上下文**模式（而非多进程共享同一 SQLite 与 Telegram Bot），核心原因：

* **避免多进程踩踏**：规避 SQLite 多进程写锁竞争、Telegram Bot `getUpdates` 的 `409 Conflict` 以及进程间内存态不同步导致的互平仓位。

* **公共行情复用、私有执行隔离**：同一交易所下多个账号共享一套公共行情与 K 线缓存，大幅节省出口 IP 权重；私有下单、持仓、风控、锁与熔断器按 `account_id` 彻底隔离，互不阻塞、互不连坐。

* 若未来策略规模超过单进程承载，再按 `account_id` 组拆分为多进程（每进程独立 SQLite + 独立配置文件 + 仅主控进程或独立 Bot 接管 Telegram）。

### 5.2 配置体系拆分规范（P2-03 / P2-04 / P2-05）

将“账号凭据与账户风控”和“策略参数与运行绑定”彻底解耦为两份配置：

#### 1. 账号注册表（`configs/accounts.yaml`）

```
accounts:
  bn_sub_trend:
    exchange: binance
    environment: live                  # live | sandbox（强绑定，防误连）
    env_file: ".secrets/bn_sub_trend.env"  # 可选，强制 0600 权限独立文件
    api_key_env: BN_SUB_TREND_API_KEY
    secret_env: BN_SUB_TREND_API_SECRET
    margin_mode: isolated              # isolated | cross
    allow_position_mode_switch: false
    recv_window_ms: 5000
    timeout_ms: 10000
    client_id_prefix: "bnt"            # 2-4 位唯一前缀，防跨账号 client_id 碰撞
    policy:
      max_single_risk_quote: "300.00"
      max_single_risk_pct: "0.10"
      max_daily_loss_quote: "100.00"
      max_open_positions: 2
      max_leverage: "2.5"
      allow_live: false                # Git 基线恒为 false，部署期本地覆写

  okx_sub_mr:
    exchange: okx
    environment: sandbox
    env_file: ".secrets/okx_sub_mr.env"
    api_key_env: OKX_SUB_MR_API_KEY
    secret_env: OKX_SUB_MR_API_SECRET
    password_env: OKX_SUB_MR_PASSPHRASE
    margin_mode: isolated
    allow_position_mode_switch: false
    client_id_prefix: "oxm"
    policy:
      max_single_risk_quote: "200.00"
      max_daily_loss_quote: "50.00"
      max_open_positions: 1
      max_leverage: "2.0"
      allow_live: false

```

#### 2. 策略绑定表（`configs/strategies.yaml`）

```
portfolio_risk:
  max_total_open_positions: 6
  max_total_daily_loss_quote: "300.00"
  global_kill_switch_enabled: true

strategies:
  - strategy_id: "strat_trend_soxl"
    enabled: true
    account_id: "bn_sub_trend"         # 绑定独立 API 账号
    environment: live                  # 必须与 account.environment 严格一致
    strategy_name: "StrategyA"
    symbol: "SOXL/USDT:USDT"
    max_capital_quote: "1000.00"
    scan_interval_sec: 60

  - strategy_id: "strat_mr_btc"
    enabled: true
    account_id: "okx_sub_mr"
    environment: sandbox
    strategy_name: "StrategyB"
    symbol: "BTC/USDT:USDT"
    max_capital_quote: "500.00"
    scan_interval_sec: 60

```

#### 3. `TradeIntent` 模型扩展（`src/exbot/intent.py`）

* 新增字段：`account_id: str = "default"`、`strategy_id: Optional[str] = None`、`position_side: Optional[str] = None`（预留 Hedge Mode 支持）。

* 保持向后兼容：老版本 YAML 缺省 `account_id` 时回退 `"default"`，但在多账号模式下启动校验强制要求 `account_id` 在 `accounts.yaml` 中已注册。

### 5.3 执行层多账号底座改造（`exexec`，P2-01 & P2-03）

1. **新增 `src/exexec/accounts.py`**：

   * `AccountProfile`（frozen dataclass）：承载单账号全部元数据、环境标识、风控与超时参数。

   * `SecretProvider`：使用 `dotenv.dotenv_values(profile.env_file)` 读取局部字典并与 `os.environ` 只读合并，**彻底废弃 `_load_workspace_dotenv` 污染全局 `os.environ` 的做法**；校验 `.env` 文件权限（非 `0600` 发出强告警或拒绝加载）；返回的 `Secrets` 增加 `account_id` 字段。

   * `AccountRegistry`：加载并校验 `accounts.yaml`，保证 `account_id` 与 `client_id_prefix` 全局唯一。

2. **新增 `AdapterPool`（`src/exexec/exchanges/__init__.py`）**：

   * 缓存键为 `(account_id, default_type)`：不同 `account_id` 完全隔离，同一 `account_id` 复用连接与 `load_markets` 缓存。

   * **环境强校验防串台**：`get_adapter(account_id, expect_sandbox=...)` 强制断言 `profile.sandbox == expect_sandbox`，不匹配直接抛 `ConfigError` 拒启。

   * **双层限流器（避开 IP 权重封禁坑）**：

     * 出口 IP 共享层：按 `(exchange, egress_ip)` 维护共享的权重令牌桶（根据 Binance `X-MBX-USED-WEIGHT-1M` 动态降速）。

     * 账号独立层：按 `account_id` 维护独立的下单频次令牌桶。

3. **消除适配器进程级共享状态**：

   * `binance.py:170, 175` 与 `okx.py:376, 381`：`supports_ws_flag` 改为实例属性 `self.supports_ws_flag`。

   * `okx.py:131`：废弃全局 `OKX_ALLOW_POSITION_MODE_SWITCH`，两家适配器统一读取 `AccountProfile.allow_position_mode_switch`。

4. **解耦网格历史模型（P2-01）**：

   * 将 `GridSpec`/`Level`/`GridPlan`/`LevelState`/`LevelAction` 移出 `exexec/models.py` 至独立子模块；为 `OrderRequest` 补齐 `order_type`/`stop_price`，为 `OrderResult` 补齐 `symbol`/`order_type`/`time_in_force`/`reduce_only`/`raw`；`market_precision` 缺失步长时 fail-closed 报错，不再静默回退 `1e-8`。

### 5.4 `exbot` 编排拆分与按账号隔离（P2-02, P2-04, P2-05）

1. **拆分 4,963 行 `src/exbot/runner.py`**：

   * `src/exbot/state_machine.py`：显式状态转移矩阵（`ALLOWED_TRANSITIONS`）与状态变更校验，清理未使用的死状态或正式赋予语义。

   * `src/exbot/planner.py`：执行计划、拆单、止损/止盈单构造与 `client_id` 派生（含 `account_id` 前缀）。

   * `src/exbot/reconciler.py`：单意图对账、全账号对账、裸仓自愈、数量/方向漂移检测。

   * `src/exbot/chaser.py`：Maker/Taker 追价引擎（复用统一 `RiskGuard` 与 `contract_size` 计算）。

   * `src/exbot/trailing.py`：追踪止损、保本位迁移与自动退出评估。

   * `src/exbot/account_context.py` + `src/exbot/supervisor.py`：每个 `account_id` 持有独立的 `AccountContext(account_id, exchange, backend, risk_guard, op_lock, private_ws, paused, api_error_breaker)`；顶层 `Supervisor` 并发驱动所有 `AccountContext` 与 `StrategyScanner`，并剥离 `"SOXL/QQQ"` 等业务硬编码。

2. **`store.py` SQLite Schema 升级与迁移**：

   * `intents` 表新增列：`account_id TEXT NOT NULL DEFAULT 'default'`、`strategy_id TEXT`、`client_order_ids_json TEXT NOT NULL DEFAULT '{}'`、`entry_order_ids_json TEXT NOT NULL DEFAULT '[]'`、`close_order_id TEXT`、`version INTEGER NOT NULL DEFAULT 0`（乐观锁）。

   * `audit_events` 表新增列：`account_id TEXT NOT NULL DEFAULT 'default'`、`strategy_id TEXT`。

   * 新增复合索引：`idx_intents_acc_status (account_id, status)`、`idx_intents_acc_pnl (account_id, dry_run, updated_ts_ms)`、`idx_audit_intent_id (intent_id, id)`。

   * 所有查询与统计方法增加 `account_id: Optional[str] = None` 过滤；守护进程定期执行 `PRAGMA wal_checkpoint(TRUNCATE)` 并按保留天数归档旧 `audit_events`。

3. **双层风控与同账号冲突防护**：

   * 账号层：`AccountRiskPolicy` + `RiskGuard` 按 `account_id` 独立校验余额、日内亏损、持仓数。

   * 组合层：新增可选 `PortfolioRiskGuard` 聚合跨账号总持仓数、总日内亏损与全局 Kill-Switch。

   * 同账号同标的互斥：**强推荐“1 策略 = 1 子账号”**；若同一账号下配置了多策略，默认在 `RiskGuard` 增加 `(account_id, symbol)` 互斥锁（单账号同标的同时最多 1 个活跃意图），仅当账户明确启用 Hedge Mode 且 `position_side` 隔离时才允许反向并发。

4. **多策略并发调度（`strategy_scanner.py`）**：

   * `StrategyScannerConfig` 新增 `strategy_id`、`account_id`、`environment`。

   * `_make_intent_id` 升级为 `f"auto-{account_id}-{strategy_id}-{symbol_slug}-{tf}-{bar_ts}"`，彻底消除碰撞；冷却期 `_resolve_last_exit_ts` 按 `(account_id, strategy_id, symbol)` 过滤。

   * 将同步的 `CausalMarketFeed` 构造与技术指标计算放入 `await asyncio.to_thread(...)`，防止阻塞主事件循环。

### 5.5 WebSocket 公私频道分离（P2-06）

将现有 `WsStateBridge` 拆分为两层，彻底解耦公共行情与私有账号状态：

* **`PublicMarketWsPool`（按 `exchange` 隔离）**：所有绑定同一交易所的账号共享一套公开行情流（支持 Binance Combined Streams / OKX 单连接多 `args` 订阅），缓存键 `(exchange, symbol)`，单标的独立退避重连，避免连接数爆炸与连坐降级。

* **`PrivateAccountWsBridge`（按 `account_id` 隔离）**：每个 `AccountContext` 独立持有私有订单/账户流，缓存键 `(account_id, order_id)`，带 LRU 上限，单账号 WS 断线只降级该账号自身回退 REST，不影响其他账号。

### 5.6 Telegram 控制面、CLI 与回测/运维升级（P2-07 \~ P2-09）

* **Telegram 控制面（P2-07）**：保持单进程单 Bot 轮询；`/status`、`/positions`、`/intents` 按 `account_id` 分组展示（同时展示账号环境标签 `[LIVE]` / `[SANDBOX]`）；`/pause [account_id]`、`/resume [account_id]`、`/panic [account_id|all]` 支持精准单账号控制与二次确认。同步将 `scripts/set_binance_secrets.py` 升级为通用 `scripts/set_account_secrets.py`（支持 `--exchange`、`--account-id`、OKX passphrase、`0600` 权限）。

* **多策略/多账号回测（P2-08）**：`BacktestEngine` 支持传入策略列表（按 `strategy_id` 维护虚拟账本与独立绩效归因）、多 `SimulatedBroker` 实例（模拟多账号独立保证金池）以及合约 Hedge Mode；`FillConfig` 推荐预设改为 `NEXT_OPEN` + 真实滑点/价差档位。

* **运维标准化（P2-09）**：新增 `deploy/exbot.service`（systemd 模板，配置 `TimeoutStopSec=30` 配合优雅停机）、`Dockerfile`、`.env.example`；暴露轻量级 `/healthz`（检查主循环心跳、SQLite 连通性、各账号熔断状态）与 Prometheus `/metrics`（下单延迟、API 错误率、WS 新鲜度、对账耗时、活跃仓位数）；从 `AGENTS.md:130` 清除生产 ECS 实例 ID 等敏感运维信息，并同步归档过期的 `docs/EXECUTION_BASE_AUDIT_AND_OPTIMIZATION.md`。

## 6. 分阶段里程碑与防走偏门禁（Iteration Guardrails）

建议按以下 6 个独立里程碑顺序推进，**上一里程碑验收门禁未全部通过前，严禁开启下一里程碑**：

| 里程碑 | 包含任务 | 预计工作量 | 强制验收门禁（Go / No-Go） | 
| ----- | ----- | ----- | ----- | 
| **M1：安全止血** | P0-01 \~ P0-05, P0-08 \~ P0-11, P0-14 | 3–4 天 | 所有 P0 资金/风控/裸仓/脱敏/停机回归单测 100% 通过；依赖锁文件生成；`policy_live.yaml` 恢复安全基线且既有安全不变量测试全绿 | 
| **M2：幂等与回测纠偏** | P0-06, P0-07, P0-12, P0-13 | 3–4 天 | 崩溃重启凭 `client_id` 反查测试通过；OKX WS 批量帧不丢消息；`exbacktest` 成交量/反向合约/Stop-Limit/强平顺序/IOC 单测全绿 | 
| **M3：长稳与数据韧性** | P1-01 \~ P1-08 | 4–5 天 | 模拟 10 万轮循环内存稳定无泄漏；WS 断线自动重连且单标的故障不连坐；OKX `50011` 限频重试与 `BacktestExchangeAdapter` 实盘契约全对齐 | 
| **M4：工程与 CI 门禁** | P1-09, P1-10 | 2 天 | `pytest -m "not network"` 100% 离线通过；结构化日志 + 全局脱敏验证通过；GitHub Actions CI（pytest/ruff/mypy）全绿 | 
| **M5：多账号与多策略核心** | P2-01 \~ P2-06 | 5–7 天 | `runner.py` 拆分完成且全量旧单测零回归；2 个以上账号（Binance + OKX 混合）在沙盒同进程并发运行 24h，验证锁隔离、风控隔离、WS 公私分离、环境串台拒启 | 
| **M6：控制面与运维闭环** | P2-07 \~ P2-09 | 3–4 天 | Telegram 按账号精准暂停/急停与 `from.id` 鉴权验证通过；`/healthz` 与指标可用；systemd 优雅停机实测通过；多策略组合回测跑通 | 

### 防止迭代走偏的 4 条审查红线

1. **禁止大爆炸式重写**：M1/M2 先在原文件上做精准最小修复并锁住回归测试，**必须在 M1\~M4 全绿之后再执行 M5 的 `runner.py` 模块拆分**，否则排障极难定位回归来源。

2. **禁止在代码或配置中混用实盘与沙盒凭据**：任何 PR 引入新配置项时，必须检查是否破坏了“默认 `dry_run=True` + `allow_live=False` + `account.environment == strategy.environment`”三重约束。

3. **禁止新增无测试覆盖的静默 `except Exception: pass`**：CI 中应通过 `ruff`（规则 `S110`/`BLE001`）拦截静默吞错，所有异常捕获必须有明确分类、日志记录与安全降级策略。

4. **禁止在框架核心层写入策略/标的硬编码**：后续任何与具体标的（如 `SOXL`/`QQQ`）或单一策略参数相关的逻辑只能留在 `src/strategies/` 与 `configs/` 中，不得渗入 `exexec`/`exbot`/`exdata`/`exbacktest`。