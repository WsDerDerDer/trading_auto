> **[已归档 / ARCHIVED]** 本文档为早期执行底座审计快照，已由最新全仓架构审计与迭代蓝图取代。  
> 请以最新基准文档为准：[`docs/FRAMEWORK_AUDIT_AND_ITERATION_BLUEPRINT.md`](./FRAMEWORK_AUDIT_AND_ITERATION_BLUEPRINT.md)

# 量化执行底座审计与优化路线图

> **审计范围**：`exdata` / `exexec` / `exbot` / `exbacktest`（只读审计，未修改业务代码）  
> **审计日期**：2026-12-08  
> **测试基线**：`exbot` 核心离线单测 `242 passed in 12.67s`；`exexec` 契约与适配器测试 `189 passed in 30.07s`

---

## 一、总体评估结论

| 定位维度 | 成熟度 | 说明 |
| :--- | :--- | :--- |
| **Binance USD-M 单向永续受控扫盘执行底座** | **已具备主链路** | 具备 `StrategyScanner` → `TradeIntent` → `RiskGuard` → `ExecutionRunner` → `BinanceAdapter` 全链路，含 Maker 限价追逐、限价止盈止损、Telegram 交互与三重实盘安全门控；`BinanceAdapter.prepare_margin`（`src/exexec/exchanges/binance.py:1255-1256`）会强制切换单向持仓。 |
| **通用、多交易所、高可用量化执行底座** | **尚未完善** | 存在 **4 项 P0 级风控/资金/安全断层** 与 **3 项 P1 级并发/契约/持久化缺口**；OKX 无法接入 `exbot` 实盘，`BacktestExchangeAdapter` 与 `ExecutionRunner` 契约未对齐。 |

---

## 二、详细问题清单（按严重程度分级）

### P0-1：日内亏损熔断 `total_realized_pnl()` 无日期与演练隔离
- **位置**：`src/exbot/store.py:279-284`
- **现状**：
  ```python
  def total_realized_pnl(self) -> Decimal:
      cur = self._conn.execute("SELECT realized_pnl FROM intents")
  ```
- **根因与影响**：
  1. 未按交易日（UTC 或美股日界）过滤，跨日历史盈亏会永久累加进「日内亏损」。
  2. 未过滤 `dry_run = 0`，若同一 SQLite 数据库中曾运行过模拟演练，其 `realized_pnl` 会直接污染实盘 `max_daily_loss_quote` 熔断判断。

### P0-2：硬编码宏观黑窗事件表即将于 2026-12-10 过期
- **位置**：`src/exbot/guards.py:101-146`；`src/exbot/live.py:219`；`src/exbot/runner.py:827`
- **现状**：`DEFAULT_MACRO_EVENTS_2026` 最后一个已排期事件为 `2026-12-10` CPI（距离 2026-12-08 仅剩 2 天），且执行层未对接 `ex_econ_calendar`。
- **根因与影响**：2026-12-10 之后高影响宏观事件（FOMC/CPI/NFP/PPI/PCE）前后 ±2h 禁开护栏会静默失效（无任何报错但返回空事件）。

### P0-3：异步入场成交后的「防裸仓位」保护断层
- **位置**：`src/exbot/runner.py:1444-1506`（对比同步路径 `runner.py:1293-1333`）
- **现状**：
  - 同步路径 `_submit_intent_impl` 在已成交但挂止损失败时，会触发 `close_position_market` 紧急市价平仓。
  - 异步限价/TWAP 路径 `reconcile_intent` 在 `ENTERING -> ACTIVE`（`just_activated=True`）时，在 `L1449` 先将 `ACTIVE` 状态落库，随后在 `L1497` 调用 `await self.backend.place_order(sl_req)`，**此处无 `try/except` 触发紧急平仓**。
- **根因与影响**：若 `place_order(sl_req)` 因拒单、精度或网络超时抛异常，数据库已为 `ACTIVE`；下一轮 `just_activated` 变为 `False` 不再补挂，而 `reconcile_all` 检测到 `missing_stop_loss_detected` 后仅写审计事件与告警，不会自动平仓或补挂，导致实盘裸仓。

### P0-4：OKX 接入 `exbot` 实盘与合约折算存在多处断层
- **位置**：
  - 实盘工厂：`src/exbot/live.py:72-93` 与 CLI 硬编码 `build_live_binance_backend`
  - 适配器：`src/exexec/exchanges/okx.py`（`prepare_margin`、`cancel_order`、`fetch_order`、`fetch_open_orders`）
  - 风控与盈亏：`src/exbot/risk.py:183-189`、`src/exbot/runner.py` `_calc_realized_pnl`
- **根因与影响**：
  1. `exbot` 实盘入口强绑定 Binance，无法配置切换 OKX。
  2. `OkxAdapter` 缺少 `create_market_order`，条件单查询/撤单缺少 `trigger: True` Algo 回退，且 `prepare_margin` 剥离了 `posSide`，无法校验或兼容 OKX 合约双向持仓模式。
  3. `RiskGuard.validate` 与盈亏结算未乘合约面值 `contract_size`（OKX 原生按张报单）。

### P1-1：事件循环内 `run_loop` 与 Telegram 控制存在并发竞态
- **位置**：`src/exbot/runner.py`（`run_loop` 启动 `tg_task`、`_inflight_intents` 锁范围）
- **现状**：`_inflight_intents` 仅保护 `submit_intent` 与 `_chase_entering_intents`，未覆盖 `reconcile_all`、追踪止损调单与 Telegram 触发的 `/panic`（`panic_close_all`）或 `/reconcile`。
- **影响**：在 `await` 让出控制权期间，后台对账/追踪止损调单可能与 `/panic` 全撤强平交叉并发执行，导致撤单后又补挂或状态覆盖。

### P1-2：SQLite 并发锁与纯 REST 轮询瓶颈
- **位置**：`src/exbot/store.py`（`sqlite3.connect` 默认配置）；`src/exbot/runner.py`（全量 REST 轮询）
- **现状**：
  1. SQLite 未启用 `PRAGMA journal_mode=WAL` 与 `busy_timeout`，CLI / 外部只读工具与守护进程并发访问易触发 `database is locked`。
  2. 订单与行情全依赖 REST 轮询，`reconcile_intent` 对单笔 `fetch_order` 无独立异常容错，极端行情下延迟高且单笔查单报错会中断整条意图对账。

### P1-3：`ExchangeAdapter` 基类与回测适配器契约断裂
- **位置**：`src/exexec/exchanges/base.py:232-277`；`src/exbacktest/adapter.py`；`src/exbacktest/broker.py`
- **现状**：`ExchangeAdapter` 未声明 `create_market_order`，但 `AdapterBackend` 直接调用 `create_market_order`（仅 `BinanceAdapter` 实现）与 `create_stop_limit_order`；`BacktestExchangeAdapter` 与 `SimulatedBroker` 均未实现这两种订单。
- **影响**：回测适配器无法直接驱动 `ExecutionRunner` 的紧急市价平仓与默认 `stop_limit` 止损路径，导致实盘执行路径无法在回测中端到端验证。

### P2-1：紧急市价平仓与固定资金隔离缺口
- **位置**：`src/exbot/runner.py`（`emergency_close_executed` 分支）；`src/exbot/strategy_scanner.py:687-712`；`src/exbot/risk.py`
- **现状**：
  1. `emergency_close_executed` 后直接置 `CLOSED`，未结算并回写 `rec.realized_pnl`。
  2. `StrategyScanner._resolve_equity()` 直接取账户全部 `total` 余额，缺少 `max_capital_quote` 资金隔离上限；`AccountRiskPolicy.max_single_risk_quote` 为固定绝对金额，缺少按权益百分比（`max_single_risk_pct`）的复利风控字段。

---

## 三、分阶段优化方案

### 阶段一：立即修复（2026-12-10 前）

| 目标项 | 具体优化方案 | 涉及模块 |
| :--- | :--- | :--- |
| **1. 修复日内熔断统计** | `IntentStore.total_realized_pnl(since_ts_ms=..., dry_run=False)` 增加 `WHERE dry_run = ? AND updated_ts_ms >= ?`；在 `ExecutionRunner` 传入当日 UTC 0 点（或美东开盘日界）时间戳，彻底隔离历史与模拟盘盈亏。 | `src/exbot/store.py`<br>`src/exbot/runner.py` |
| **2. 宏观黑窗自动续期** | 短期先补齐 2027 年 FOMC/CPI/NFP/PPI/PCE 排期；中期在 `ExecutionGuard` 增加动态事件刷新钩子，每日定时从 `ex_econ_calendar(impact="High")` 拉取未来 7 天事件并缓存到内存/SQLite，拉取失败时保留内置兜底表并告警。 | `src/exbot/guards.py`<br>`src/exbot/live.py` |

### 阶段二：短期高可用加固（本周内）

| 目标项 | 具体优化方案 | 涉及模块 |
| :--- | :--- | :--- |
| **3. 补齐异步裸仓保护** | 在 `reconcile_intent` 的 `just_activated` 挂止损分支加上 `try/except`：挂止损失败时立即调用 `close_position_market` 紧急平仓并记录 `emergency_close_executed`；同时在 `reconcile_all` 检测到 `missing_stop_loss_detected` 时增加可配置自愈策略（自动补挂止损或强制平仓）。 | `src/exbot/runner.py` |
| **4. 消除并发与锁冲突** | 在 `IntentStore.__init__` 显式开启 `PRAGMA journal_mode=WAL;` 与 `PRAGMA busy_timeout=5000;`；在 `ExecutionRunner` 增加全局操作锁（或按 symbol 维度的 `asyncio.Lock`），让 `reconcile_all`、追踪调单与 Telegram `/panic`、`/reconcile` 互斥串行。 | `src/exbot/store.py`<br>`src/exbot/runner.py` |
| **5. 单笔对账容错与熔断** | 为 `reconcile_intent` 内每笔 `fetch_order` 增加独立异常捕获与计数，避免单笔查单失败中断整个周期；增加连续 API 异常计数器，超过阈值自动触发 `paused` 并推送 Telegram 告警。 | `src/exbot/runner.py`<br>`src/exbot/telegram.py` |
| **6. 完善紧急平仓结算** | `emergency_close_executed` 成交后根据成交均价（或最新 ticker）计算并回写 `rec.realized_pnl`，确保日内亏损统计闭环。 | `src/exbot/runner.py` |

### 阶段三：中期架构扩展（多所 & 回测一致 & 资金管理）

| 目标项 | 具体优化方案 | 涉及模块 |
| :--- | :--- | :--- |
| **7. 统一 `ExchangeAdapter` 与回测契约** | 将 `create_market_order` 提升为 `ExchangeAdapter` 抽象/标准方法；在 `BacktestExchangeAdapter` 与 `SimulatedBroker` 中补齐 `create_market_order` 与 `stop_limit` 撮合模拟，使回测可直接复用 `ExecutionRunner`。 | `src/exexec/exchanges/base.py`<br>`src/exbacktest/` |
| **8. 补齐 OKX 实盘适配** | 在 `live.py` 抽象交易所工厂（按 `exchange` 路由 Binance/OKX）；在 `OkxAdapter` 补齐 `create_market_order`、Algo 条件单 `trigger: True` 查询/撤单、单向/双向持仓校验与 `contract_size` 折算。 | `src/exbot/live.py`<br>`src/exexec/exchanges/okx.py`<br>`src/exbot/risk.py` |
| **9. 增强资金隔离与复利模型** | 在 `StrategyScannerConfig` 增加 `max_capital_quote: Optional[Decimal] = None`（固定最大分配资金封顶）；在 `AccountRiskPolicy` 增加可选 `max_single_risk_pct`（按实时权益百分比定损），同时保留 `max_single_risk_quote` 作为硬上限。 | `src/exbot/strategy_scanner.py`<br>`src/exbot/risk.py` |
| **10. 接入 WebSocket 增量状态** | 对接交易所私有订单流与公开 ticker 流，降低止损/追单反应延迟，REST 轮询退化为低频兜底对账。 | `src/exexec/exchanges/`<br>`src/exbot/runner.py` |
