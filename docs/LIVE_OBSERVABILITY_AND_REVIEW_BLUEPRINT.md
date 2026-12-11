# 实盘可观测性、全链路数据沉淀与定期复盘落地蓝图

**文档版本**：v1.0

**适用基线**：`trading_auto`（`src/exbot` / `src/exexec` / `src/routing` / `src/strategies` / `deploy`）

**文档定位**：作为实盘运行数据沉淀与定期复盘体系建设的唯一技术规范（Single Source of Truth）。所有表结构、埋点位置、口径定义、隔离约束与验收门禁均已锁定，后续开发必须严格按本文档执行，避免字段漂移、口径分裂或侵入主交易链路。

## 1. 背景、目标与五大架构铁律

### 1.1 现状核心痛点

当前实盘系统已具备较强的**单笔订单执行审计**（`exbot_state.sqlite` 的 `intents` / `audit_events`）与**异常漂移保护**（`state/self_audit.db` 的 `L1_WARN` / `L2_PROTECT`），但面向“定期、全方位的系统稳定性与交易模型回顾”存在六类结构性缺口：

1. **状态覆盖导致无历史序列**：`self_audit_state`（按 `account_id` 覆盖单行）、`regime_bridge`、`virtual_ledger`、`portfolio_allocator`（均 `os.replace` 覆盖单 JSON 文件）只保存最新状态，无法回溯每日净值曲线、回撤曲线、保证金率、HMM 概率分布与动态杠杆变化。

2. **真实交易成本缺失**：`exexec/models.py` 的 `OrderResult` 已解析 `fee_cost` / `fee_currency`，但 `src/exbot/` 全链路零引用；`runner._calc_realized_pnl()` 仅计算毛价差，未扣除手续费且未记录 8h 资金费率（Funding）流水。

3. **策略决策漏斗未落盘**：`StrategyScanner._last_signal_snapshot` 仅驻留内存，每次收盘 bar 的特征值、未触发原因（`no_signal` / `invalid_geometry`）与风控/时段拦截记录均未入库，无法做实盘与离线回测的逐 bar 信号一致性核对（Signal Parity）。

4. **执行质量统计截断且遗漏出场滑点**：`SelfAuditMonitor` 仅用 `deque(maxlen=20)` 记录入场滑点与追单结果，且止损/止盈/强平单的出场滑点完全未统计。

5. **稳定性监控指标空壳化**：`health.py` 中定义的 5 个核心指标（下单延迟、对账耗时、API 错误数、WS 新鲜度、活跃仓位数）在生产代码中零调用，且纯内存存储，重启即清零。

6. **生产运维配置断层**：`deploy/exbot.service` 运行 `multi-watch` 时未启用 `--log-file`，未接入行情归档（`--collect-db` 仅存在于单账号 `watch`），`store.archive_old_audit_events()` 未被任何调度器触发。

### 1.2 落地目标

在不改动任何策略 Alpha 逻辑、不降低实盘执行性能与安全性的前提下，构建一套**低侵入、强隔离、可回放、可自动化出报**的数据沉淀与复盘闭环，使系统能够定期（日/周/月）回答三类核心问题：

* **系统是否稳定**：主循环与对账延迟分布、API 错误与限流频次、WS 断连/降级时长、异常自愈次数、进程资源占用。

* **执行是否失真**：入场/止盈/止损/强平分维度滑点（bps）、追单成功率、Post-Only 占比、手续费与资金费率对毛利的真实拖拽。

* **模型是否偏移**：实盘 vs 离线回测信号匹配率（Signal Parity）、净值/夏普/回撤/PF 演变、HMM 状态切换与驻留分布、各策略 Sleeve 收益与风险贡献。

### 1.3 五大架构铁律（防偏移红线）

任何 PR 或迭代违反以下任一条款均视为不通过：

1. **异常完全隔离（Zero-Interference）**：遥测与复盘落盘（`TelemetryStore`）的所有写入调用必须在内部 `try/except` 捕获所有异常并仅记录 `logger.warning`，**严禁**向 `ExecutionRunner`、`MultiAccountSupervisor`、`StrategyScanner` 抛出异常或阻塞下单/撤单/止损保护路径。

2. **交易库与遥测库物理隔离（DB Isolation）**：核心状态机仍独占 `data/exbot_state.sqlite`；高频遥测、成交明细、扫盘漏斗、每日快照统一写入独立 SQLite 文件 `state/telemetry.db`（WAL 模式 + `busy_timeout=5000` + `synchronous=NORMAL`），杜绝复盘大查询或高频写入造成交易事务锁竞争。

3. **资金字段严禁浮点（Decimal-as-TEXT）**：所有价格、数量、手续费、资金费率、毛/净盈亏、账户净值、保证金余额在 SQLite 中一律存为 `TEXT`（`Decimal` 字符串，延续 `src/exbot/store.py` 规范）；仅比率（bps/%）、耗时（ms/s）、概率（0\~1）、计数使用 `REAL` / `INTEGER`。

4. **只追加不覆盖（Append-Only History）**：保留现有覆盖式 JSON 快照供秒级冷启动恢复，所有用于回顾的分析数据一律使用追加式表结构，严禁再使用有界 `deque` 作为长期统计数据源。

5. **多账号与环境严格隔离（Scope Isolation）**：所有新表必须包含 `account_id TEXT NOT NULL` 与 `dry_run INTEGER NOT NULL` 列，并建立组合索引；所有复盘查询默认按 `(account_id, dry_run)` 分组，严禁 `sandbox` 与 `live` 混算。

## 2. 存储架构与完整 SQLite DDL 规范

### 2.1 四库分离拓扑

| 数据库 / 文件路径 | 定位与职责 | 写入频率 | 生命周期与维护 | 
| ----- | ----- | ----- | ----- | 
| `data/exbot_state.sqlite` | 交易意图状态机与不可变执行审计（现有） | 中（订单事件驱动） | 定期 WAL TRUNCATE；超过 30 天的 `audit_events` 归档至 `.jsonl.gz` | 
| `state/self_audit.db` | L1/L2 自审计状态与异常事件（现有） | 低（日更 + 异常驱动） | 定期 WAL PASSIVE；永久保留异常事件 | 
| `state/telemetry.db` | **新增**：实盘全量回顾时序库（7 张核心表） | 中高（分钟级心跳 + bar 级评估 + 成交） | 定期 WAL PASSIVE；`system_health_samples` 保留 90 天，`signal_evaluations` 保留 180 天，账本类表永久保留 | 
| `data/market_archive.sqlite` | 行情、OI、资金费率、多空比冷热归档（现有 `SOXLArchiveStore`） | 中（独立伴生进程） | 由独立 systemd 服务运行，自带冷归档压缩 | 

### 2.2 `state/telemetry.db` 完整 DDL 规范

所有表结构由新建模块 `src/exbot/telemetry_store.py` 在启动时幂等初始化（`CREATE TABLE IF NOT EXISTS`），并维护 `schema_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)` 记录 `schema_version = "1"`。

#### 表 1：`trade_fills`（逐笔真实成交明细，含手续费与全链路滑点）

```
CREATE TABLE IF NOT EXISTS trade_fills (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    account_id          TEXT NOT NULL,
    dry_run             INTEGER NOT NULL,
    exchange            TEXT NOT NULL,
    symbol              TEXT NOT NULL,
    strategy_id         TEXT,
    intent_id           TEXT NOT NULL,
    order_id            TEXT NOT NULL,
    client_order_id     TEXT,
    fill_role           TEXT NOT NULL, -- 'ENTRY' | 'TP' | 'SL' | 'TRAIL_SL' | 'FORCE_EXIT' | 'EMERGENCY_CLOSE' | 'SL_FAILSAFE'
    side                TEXT NOT NULL, -- 'buy' | 'sell'
    direction           TEXT NOT NULL, -- 'long' | 'short'
    order_type          TEXT,          -- 'limit' | 'market' | 'stop_market' | 'stop_limit'
    maker_taker         TEXT,          -- 'maker' | 'taker' | 'unknown'
    qty                 TEXT NOT NULL, -- Decimal 字符串（成交张数/币数）
    contract_size       TEXT NOT NULL DEFAULT '1',
    ref_price           TEXT,          -- 下单/触发参考价（入场为信号价，止损为触发价，止盈为目标价）
    fill_price          TEXT NOT NULL, -- 实际成交均价
    slippage_bps        REAL,          -- 正值=不利滑点，负值=价格改善；公式见 2.3 节
    fee_cost            TEXT NOT NULL DEFAULT '0',
    fee_currency        TEXT,
    fee_quote           TEXT NOT NULL DEFAULT '0', -- 折算计价币（USDT）手续费
    realized_pnl_gross  TEXT,          -- 仅出场腿填写：毛价差盈亏
    realized_pnl_net    TEXT,          -- 仅出场腿填写：扣除本笔及分摊入场手续费后的净盈亏
    order_latency_ms    REAL,          -- 下单请求发出到交易所 ACK 的毫秒耗时（仅主动下单腿）
    chase_attempts      INTEGER DEFAULT 0,
    extra_json          TEXT NOT NULL DEFAULT '{}',
    UNIQUE(account_id, order_id, fill_role)
);

CREATE INDEX IF NOT EXISTS idx_fills_acc_ts ON trade_fills(account_id, dry_run, ts_ms);
CREATE INDEX IF NOT EXISTS idx_fills_intent ON trade_fills(intent_id);
CREATE INDEX IF NOT EXISTS idx_fills_strat_ts ON trade_fills(account_id, strategy_id, ts_ms);

```

#### 表 2：`funding_payments`（永续合约资金费率实际结算流水）

```
CREATE TABLE IF NOT EXISTS funding_payments (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    account_id          TEXT NOT NULL,
    dry_run             INTEGER NOT NULL,
    exchange            TEXT NOT NULL,
    symbol              TEXT NOT NULL,
    exchange_bill_id    TEXT NOT NULL, -- 交易所流水 ID；估算模式为 '{symbol}:{ts_ms}:est'
    funding_rate        TEXT,          -- 当期资金费率（如 '0.0001'）
    position_notional   TEXT,          -- 结算时名义持仓（可选）
    payment_quote       TEXT NOT NULL, -- 计价币净收支（负=支付，正=收入）
    currency            TEXT NOT NULL DEFAULT 'USDT',
    source              TEXT NOT NULL, -- 'exchange_bill' | 'estimated'
    raw_json            TEXT NOT NULL DEFAULT '{}',
    UNIQUE(account_id, exchange, exchange_bill_id)
);

CREATE INDEX IF NOT EXISTS idx_funding_acc_ts ON funding_payments(account_id, dry_run, ts_ms);
CREATE INDEX IF NOT EXISTS idx_funding_sym_ts ON funding_payments(account_id, symbol, ts_ms);

```

#### 表 3：`daily_account_snapshots`（每日账户净值与组合风险基线）

```
CREATE TABLE IF NOT EXISTS daily_account_snapshots (
    utc_date                TEXT NOT NULL, -- 'YYYY-MM-DD'
    account_id              TEXT NOT NULL,
    dry_run                 INTEGER NOT NULL,
    ts_ms                   INTEGER NOT NULL,
    exchange                TEXT NOT NULL,
    equity_quote            TEXT NOT NULL, -- 交易所账户总权益
    available_balance_quote TEXT,          -- 可用余额
    unrealized_pnl_quote    TEXT,          -- 未实现盈亏
    daily_realized_gross    TEXT NOT NULL DEFAULT '0',
    daily_fee_quote         TEXT NOT NULL DEFAULT '0',
    daily_funding_quote     TEXT NOT NULL DEFAULT '0',
    daily_realized_net      TEXT NOT NULL DEFAULT '0',
    peak_equity_quote       TEXT NOT NULL,
    drawdown_pct            REAL NOT NULL DEFAULT 0.0,
    cusum_sigma             REAL NOT NULL DEFAULT 0.0,
    underwater_days         INTEGER NOT NULL DEFAULT 0,
    margin_ratio_pct        REAL,          -- 全仓保证金覆盖率 (equity/maint_margin*100)
    min_liq_distance_pct    REAL,          -- 活跃持仓最小强平距离 (%)
    active_positions_count  INTEGER NOT NULL DEFAULT 0,
    leverage_tier           TEXT,          -- 动态杠杆挡位 / 回撤阶梯
    effective_leverage_max  REAL,          -- 当日最大有效杠杆
    audit_level             TEXT NOT NULL DEFAULT 'OK', -- 'OK' | 'L1_WARN' | 'L2_PROTECT'
    draining_active         INTEGER NOT NULL DEFAULT 0,
    sleeve_breakdown_json   TEXT NOT NULL DEFAULT '{}', -- 各策略虚拟子账本持仓与权益归因
    PRIMARY KEY (utc_date, account_id, dry_run)
);

CREATE INDEX IF NOT EXISTS idx_daily_snap_acc_date ON daily_account_snapshots(account_id, dry_run, utc_date);

```

#### 表 4：`regime_allocation_history`（模型体制识别、权重分配与动态杠杆历史）

```
CREATE TABLE IF NOT EXISTS regime_allocation_history (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms                   INTEGER NOT NULL,
    utc_date                TEXT NOT NULL,
    account_id              TEXT NOT NULL,
    dry_run                 INTEGER NOT NULL,
    symbol                  TEXT NOT NULL,
    source                  TEXT NOT NULL, -- 'regime_bridge' | 'portfolio_allocator' | 'manual_override' | 'degraded_overlay'
    regime                  TEXT,          -- 如 'BULL' | 'BEAR' | 'NORMAL' | 'HIGH_VOL'
    prev_regime             TEXT,
    regime_switched         INTEGER NOT NULL DEFAULT 0,
    alpha_probs_json        TEXT NOT NULL DEFAULT '{}', -- HMM 后验概率分布
    min_diag_a              REAL,
    active_strategies_json  TEXT NOT NULL DEFAULT '[]',
    strategy_weights_json   TEXT NOT NULL DEFAULT '{}',
    portfolio_weights_json  TEXT NOT NULL DEFAULT '{}',
    leverage_mult           REAL,
    rv20_ann_pct            REAL,
    manual_override         TEXT,
    reason                  TEXT
);

CREATE INDEX IF NOT EXISTS idx_regime_hist_acc_sym_ts ON regime_allocation_history(account_id, symbol, ts_ms);
CREATE INDEX IF NOT EXISTS idx_regime_hist_date ON regime_allocation_history(account_id, utc_date);

```

#### 表 5：`signal_evaluations`（策略扫盘决策漏斗，用于 Signal Parity 核对）

```
CREATE TABLE IF NOT EXISTS signal_evaluations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL, -- 实际扫盘评估时间
    bar_ts_ms           INTEGER NOT NULL, -- 严格已收盘 bar 的开盘时间戳
    account_id          TEXT NOT NULL,
    dry_run             INTEGER NOT NULL,
    exchange            TEXT NOT NULL,
    symbol              TEXT NOT NULL,
    strategy_id         TEXT NOT NULL,
    strategy_name       TEXT NOT NULL,
    exec_timeframe      TEXT NOT NULL,
    close_price         TEXT NOT NULL,
    status              TEXT NOT NULL, -- ScanResult.status: 'submitted' | 'no_signal' | 'rejected' | 'invalid_geometry' | 'max_positions' | ...
    direction           TEXT,          -- 'long' | 'short' | NULL
    intent_id           TEXT,          -- 仅 status='submitted'/'rejected' 时关联
    blocked_session     INTEGER NOT NULL DEFAULT 0,
    regime_at_eval      TEXT,
    weight_at_eval      REAL,
    leverage_at_eval    REAL,
    detail              TEXT,          -- 拦截/拒绝/无信号具体原因
    features_json       TEXT NOT NULL DEFAULT '{}', -- _compute_signal_snapshot 的核心 metrics & scores
    UNIQUE(account_id, dry_run, strategy_id, symbol, bar_ts_ms)
);

CREATE INDEX IF NOT EXISTS idx_sig_eval_acc_strat_bar ON signal_evaluations(account_id, strategy_id, bar_ts_ms);
CREATE INDEX IF NOT EXISTS idx_sig_eval_status ON signal_evaluations(account_id, status, bar_ts_ms);

```

#### 表 6：`system_health_samples`（系统稳定性周期遥测，默认每 60s 采样一次）

```
CREATE TABLE IF NOT EXISTS system_health_samples (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms                   INTEGER NOT NULL,
    account_id              TEXT NOT NULL, -- 进程级全局指标使用 '__global__'
    exchange                TEXT,
    loop_duration_ms        REAL,          -- 本轮主循环总耗时
    reconcile_duration_ms   REAL,          -- 最近一次对账耗时
    api_errors_delta        INTEGER NOT NULL DEFAULT 0,
    rate_limit_429_delta    INTEGER NOT NULL DEFAULT 0,
    ws_public_age_sec       REAL,
    ws_private_age_sec      REAL,
    ws_reconnects_delta     INTEGER NOT NULL DEFAULT 0,
    active_positions        INTEGER NOT NULL DEFAULT 0,
    account_status          TEXT NOT NULL DEFAULT 'ok', -- 'ok' | 'degraded' | 'paused' | 'unhealthy'
    circuit_breaker_state   TEXT NOT NULL DEFAULT 'closed', -- 'closed' | 'open'
    audit_draining          INTEGER NOT NULL DEFAULT 0,
    process_rss_mb          REAL,          -- 进程常驻内存（仅 '__global__' 行填写）
    open_fds                INTEGER        -- 打开文件描述符数（仅 '__global__' 行填写）
);

CREATE INDEX IF NOT EXISTS idx_sys_health_acc_ts ON system_health_samples(account_id, ts_ms);

```

#### 表 7：`review_runs`（定期复盘执行台账）

```
CREATE TABLE IF NOT EXISTS review_runs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ts_ms       INTEGER NOT NULL,
    window_start_ts_ms  INTEGER NOT NULL,
    window_end_ts_ms    INTEGER NOT NULL,
    account_scope       TEXT NOT NULL, -- 'all' 或具体 account_id
    dry_run             INTEGER NOT NULL,
    report_path         TEXT,
    warnings_count      INTEGER NOT NULL DEFAULT 0,
    criticals_count     INTEGER NOT NULL DEFAULT 0,
    kpi_summary_json    TEXT NOT NULL
);

```

### 2.3 统一计算口径（严禁各模块自行发明公式）

* **不利滑点（`slippage_bps`，单位：基点 bp，正值=不利滑点，负值=价格改善）**：

  * 买入成交（`side == 'buy'`，含多头入场、空头止损/止盈/平仓）：$\text{slippage\_bps} = \frac{\text{fill\_price} - \text{ref\_price}}{\text{ref\_price}} \times 10000$

  * 卖出成交（`side == 'sell'`，含空头入场、多头止损/止盈/平仓）：$\text{slippage\_bps} = \frac{\text{ref\_price} - \text{fill\_price}}{\text{ref\_price}} \times 10000$

* **单笔真实净盈亏（`realized_pnl_net`）**：

  * $\text{realized\_pnl\_net} = \text{realized\_pnl\_gross} - \text{exit\_fee\_quote} - \text{allocated\_entry\_fee\_quote}$

  * 其中 $\text{allocated\_entry\_fee\_quote} = \text{total\_entry\_fee\_quote} \times \frac{\text{exit\_qty}}{\text{total\_filled\_qty}}$（支持分批止盈按成交量比例分摊入场手续费）。

* **账户级周期净盈亏（周/月报口径）**：

  * $\text{Account Net PnL} = \sum \text{realized\_pnl\_gross} - \sum \text{fee\_quote} + \sum \text{funding\_payments.payment\_quote} + \Delta \text{unrealized\_pnl}$

  * 必须与 `daily_account_snapshots` 的首尾 `equity_quote` 差值（剔除出入金后）做交叉核对，偏差超过 0.5% 时在复盘报告中标黄预警。

## 3. 分阶段改造任务清单（精确到文件与函数）

### Phase 0（P0 — 补齐硬账本与模型路由历史，优先上线）

| 任务 ID | 目标文件与锚点 | 改造要求 | 验收门禁 | 
| ----- | ----- | ----- | ----- | 
| **OBS-P0-1** | 新增 `src/exbot/telemetry_store.py` | 实现 `TelemetryStore`：线程安全单连接（`threading.RLock` + `check_same_thread=False`）、WAL 模式、7 张表幂等建表、7 个 `record_*` 写入方法、异常完全隔离（失败仅 `logger.warning` 返回 `False`）、`wal_checkpoint("PASSIVE")` 与 `prune_old_records(health_days=90, signal_days=180)`。 | 单元测试覆盖建表、幂等去重、并发写入、只读库异常隔离不抛错。 | 
| **OBS-P0-2** | `src/exbot/runner.py`（`__init__`、`submit_intent`、`reconcile_intent`、8 条平仓路径） | 为 `ExecutionRunner` 增加可选参数 `telemetry_store: Optional[TelemetryStore] = None`。1) 下单前 `time.perf_counter()` 计时，下单返回后记录 `order_latency_ms`；2) 入场成交与 8 条平仓路径（止盈/止损/追踪止损/强平/紧急平仓/SL failsafe）统一提取 `OrderResult.fee_cost`、`fee_currency`、实际 `avg_price`、参考价 `ref_price` 写入 `trade_fills`；3) 若交易所 `fetch_order` 未返回手续费，按 `fetch_my_trades(order_id)` 补查一次（失败不阻塞，写 `fee_cost='0'` 并标记 `extra_json.fee_missing=true`）。 | 模拟入场 + 分批止盈 + 止损 3 条链路，`trade_fills` 手续费分摊与滑点计算精确到 `Decimal`，且 `telemetry_store` 抛异常时主交易流程 100% 正常完成。 | 
| **OBS-P0-3** | `src/exexec/exchanges/{base,binance,okx}.py`、`src/exbot/supervisor.py` | 在 `ExecutionBackend` 基类增加默认可选方法 `async def fetch_funding_payments(self, symbol: Optional[str] = None, since_ms: Optional[int] = None) -> List[Dict[str, Any]]`（默认返回 `[]`）。Binance 接入 `fapiPrivateGetIncome(incomeType="FUNDING_FEE")`；OKX 接入 `privateGetAccountBills(type="8")`。在 `supervisor.py` 增加每 1 小时同步一次的 `_sync_account_funding_payments(ctx, ts)` 写入 `funding_payments`。 | Mock Binance/OKX 响应验证幂等入库，重复拉取不产生重复行。 | 
| **OBS-P0-4** | `src/exbot/supervisor.py`（`_sample_account_daily_audit` L710、`_sample_account_margin_audit` L632） | 在 `_sample_account_daily_audit` 采样完毕后，汇总当日 `trade_fills` 费用与 `funding_payments` 流水、当前 `virtual_ledger` 各 Sleeve 持仓、动态杠杆挡位与自审计状态，调用 `telemetry_store.record_daily_snapshot(...)` 写入 `daily_account_snapshots`（按 `(utc_date, account_id, dry_run)` 幂等 upsert）。 | 连续模拟 3 天 UTC 跨日采样，`daily_account_snapshots` 生成 3 条独立记录，净值与回撤连续可查。 | 
| **OBS-P0-5** | `src/exbot/regime_bridge.py`（`refresh_if_due` L578、`set_degraded_strategies` L783）、`src/routing/portfolio_allocator.py`（`refresh_if_due` L679） | 为两个类增加可选回调 `on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = None`（在 `live.py` 装配时绑定到 `telemetry_store.record_regime_allocation`）。每次体制刷新、降级叠加、人工覆盖或组合权重刷新后，在原有 `save_snapshot()`/`save()` 之外追加写入 `regime_allocation_history`。 | 模拟体制从 `NORMAL` 切换至 `BEAR` 及权重重平衡，`regime_allocation_history` 完整保留两次完整概率与权重记录。 | 

### Phase 1（P1 — 模型决策漏斗与全链路滑点闭环）

| 任务 ID | 目标文件与锚点 | 改造要求 | 验收门禁 | 
| ----- | ----- | ----- | ----- | 
| **OBS-P1-1** | `src/exbot/strategy_scanner.py`（`__init__`、扫盘主函数、`_compute_signal_snapshot` L481） | 为 `StrategyScanner` 增加可选参数 `telemetry_store: Optional[TelemetryStore] = None`。每次遇到**新的已收盘 bar**（`bar_ts != self._last_eval_bar_ts`）完成评估后，无论最终 `ScanResult.status` 是 `submitted`、`no_signal`、`invalid_geometry` 还是被时段/仓位/风控拦截，均将 `bar_ts`、`close_price`、`status`、`direction`、`intent_id`、当前 `regime`/`weight`/`leverage` 以及精简后的 `features_json` 写入 `signal_evaluations`（单条 JSON 控制在 4KB 内，不存整段历史 K 线数组）。 | 验证 `no_signal`、`blocked_session`、`submitted` 三种路径均落库，同一 `bar_ts` 重复轮询不会产生重复行。 | 
| **OBS-P1-2** | `src/exbot/runner.py`（`_notify_audit_entry_outcome` L765 及平仓路径）、`src/exbot/audit_monitor.py`（`record_execution_fill` L1849） | 扩展 `SelfAuditMonitor.record_execution_fill` 增加 `is_exit: bool = False` 与 `fill_role: str = "ENTRY"` 参数，区分监控入场滑点与出场（止损/强平）滑点；长期滑点分析改从 `telemetry.db` 的 `trade_fills` 查询，不再受 `deque(maxlen=20)` 限制。 | 止损单滑点超阈值时能正确写入 `trade_fills` 并触发 `SelfAuditMonitor` 预警。 | 

### Phase 2（P2 — 系统稳定性埋点、生产运维与自动化复盘 CLI）

| 任务 ID | 目标文件与锚点 | 改造要求 | 验收门禁 | 
| ----- | ----- | ----- | ----- | 
| **OBS-P2-1** | `src/exbot/health.py`、`src/exbot/runner.py`、`src/exbot/supervisor.py`、`src/exbot/live.py` | 1) 将 `health.py` 中 5 个空壳指标真正埋点：`runner.py` 下单调用 `observe_order_latency`、API 报错调用 `inc_api_errors`；`supervisor.py` 每轮对账调用 `observe_reconcile_duration`、`set_active_positions`，从 `public_ws_pool` / `private_ws` 读取新鲜度调用 `set_ws_freshness`，账号暂停/熔断/恢复时实时调用 `set_account_status`；2) 在 `supervisor.py` 主循环增加 60s 节流采样器，将每账号与 `__global__`（含 `resource.getrusage` RSS 内存与 `/proc/self/fd` FD 数）写入 `system_health_samples`。 | 运行多轮模拟主循环后，`/metrics` 输出 7 个指标均有非零真实样本，`system_health_samples` 正常落盘。 | 
| **OBS-P2-2** | `deploy/exbot.service`、新增 `deploy/exbot-collector.service`、`deploy/logrotate-exbot`、`src/exbot/supervisor.py`（L1249 维护协程）、`src/exbot/cli.py` | 1) `exbot.service` 启动参数补充 `--log-file /opt/trading_auto/logs/exbot.jsonl` 与 `--telemetry-db /opt/trading_auto/state/telemetry.db`；2) 配套 `logrotate-exbot`（按日轮转、保留 30 天、gzip 压缩、`copytruncate`）；3) 新增 `exbot-collector.service` 独立运行 `scripts/collect_market_data.py`（或 `exbot collect`），与交易进程解耦；4) `supervisor.py` 维护协程每 24h 执行一次 `store.archive_old_audit_events(older_than_30d)` 与 `telemetry_store.prune_old_records()`，并每 5 分钟对 `telemetry_store` 执行 `wal_checkpoint("PASSIVE")`。 | 验证 CLI 参数解析、维护协程定时归档与 WAL 收缩正常执行且无锁冲突。 | 
| **OBS-P2-3** | 新增 `src/exbot/review.py`、`src/exbot/cli.py`（新增 `review` 子命令）、新增 `deploy/exbot-review.service` & `deploy/exbot-review.timer` | 实现自动化定期复盘引擎：`exbot review --window 7d --account all --state-db ... --telemetry-db ... --audit-db ... --out reports/review_YYYYMMDD.md --tg-notify`。自动查询三个 SQLite 库，输出标准化 Markdown/JSON 复盘报告并写入 `review_runs` 台账，可选通过 Telegram 发送核心摘要与预警项。配置 `systemd timer` 每周一 UTC 00:30 自动执行周报、每月 1 日自动执行月报。 | 构造包含多笔成交、滑点、资金费率、体制切换与系统错误的夹具库，运行 `exbot review` 产出完整无 NaN/除零报错的 Markdown 与 JSON 报告。 | 

## 4. 定期复盘指标体系与健康门槛（周报 / 月报统一口径）

`src/exbot/review.py` 必须严格按照以下三大板块和阈值生成报告，避免人工复盘遗漏关键信号：

### 4.1 系统稳定性板块（数据源：`system_health_samples` + `audit_events`）

| 指标项 | 计算方式 | 正常基线 | 黄色预警（WARN） | 红色异常（CRITICAL） | 
| ----- | ----- | ----- | ----- | ----- | 
| 心跳可用率 | 窗口内实际采样点数 / 理论分钟数 | $\ge 99.5\%$ | $98.0\% \sim 99.5\%$ | $< 98.0\%$ | 
| 主循环耗时 P95 | `loop_duration_ms` 95 分位 | $< 1500\text{ ms}$ | $1500 \sim 3000\text{ ms}$ | $> 3000\text{ ms}$ | 
| 对账耗时 P95 | `reconcile_duration_ms` 95 分位 | $< 1000\text{ ms}$ | $1000 \sim 2500\text{ ms}$ | $> 2500\text{ ms}$ | 
| 下单延迟 P95 | `trade_fills.order_latency_ms` 95 分位 | $< 500\text{ ms}$ | $500 \sim 1200\text{ ms}$ | $> 1200\text{ ms}$ | 
| API 限流（429）次数 | `SUM(rate_limit_429_delta)` | $0$ | $1 \sim 5$ 次/周 | $> 5$ 次/周 | 
| 熔断 / 缺止损 / 孤儿仓 | `audit_events` 对应事件计数 | $0$ | 出现自愈成功事件 $\ge 1$ | 出现自愈失败或人工介入 $\ge 1$ | 
| 进程内存趋势 | `process_rss_mb` 首尾增幅 | $< +15\%$ | $+15\% \sim +30\%$ | $> +30\%$（疑似泄漏） | 

### 4.2 执行质量与成本归因板块（数据源：`trade_fills` + `funding_payments`）

| 指标项 | 计算方式 | 说明与复盘动作 | 
| ----- | ----- | ----- | 
| 分角色平均滑点（bp） | 按 `fill_role`（`ENTRY` / `TP` / `SL` / `EMERGENCY_CLOSE`）分组求均值与 P95 | 若 `SL` 平均滑点显著高于回测假设（默认 5 bp），需评估是否切换止损类型或调整波动过滤 | 
| 追单成功率与重试均值 | `audit_events` 中 `entry_chased` / `entry_chase_failed` 及 `chase_attempts` | 追踪限价追单是否频繁踏空或被迫退化为 Taker | 
| Post-Only 成交占比 | `maker_taker == 'maker'` 成交量占比 | 评估挂单费率优化是否生效 | 
| 交易成本拖拽比 | $(\sum \text{fee\_quote} - \sum \text{funding\_quote}) / \vert{}\sum \text{realized\_pnl\_gross}\vert{}$ | 量化手续费与资金费率对策略毛利的真实侵蚀 | 
| 净值勾稽偏差 | 对比 `daily_account_snapshots` 权益变化与 `毛利 - 手续费 + Funding + Δ浮盈` | 偏差 $> 0.5\%$ 自动标红，排查漏记成交或手动操作 | 

### 4.3 交易模型与路由板块（数据源：`daily_account_snapshots` + `regime_allocation_history` + `signal_evaluations` + `self_audit_events`）

| 指标项 | 计算方式 | 说明与复盘动作 | 
| ----- | ----- | ----- | 
| 组合与分策略绩效 | 窗口收益率、最大回撤、年化夏普、PF、胜率、盈亏比、连亏数 | 与 `SelfAuditConfig` 中 6 年回测基线（如 RBOT 胜率 48.6%、BBSS 胜率 56.7%）直接横向对比 | 
| 信号漏斗分布 | 按 `signal_evaluations.status` 统计各状态占比与拦截原因 Top 5 | 检查是否存在时段过滤、仓位上限或几何校验异常频繁拦截 | 
| 实盘 vs 回测 Signal Parity | 用同期归档 K 线（`market_archive.sqlite`）离线重跑策略，与 `signal_evaluations` 逐 `bar_ts_ms` 核对方向与价格 | 任何非预期分歧（如指标滞后、缺失 TBV/Funding、未收盘 bar 污染）必须立刻排查 | 
| 体制切换与驻留期 | `regime_allocation_history` 中切换次数、各 regime 占比与平均 `min_diag_a` | 监控 HMM 是否出现高频抖动（14d 切换 $> 5$ 次或 30d $> 7$ 次） | 
| 风险敞口与杠杆利用率 | `daily_account_snapshots` 中最低 `margin_ratio_pct`、最小 `min_liq_distance_pct`、杠杆挡位分布 | 验证动态降杠杆与 `PortfolioRiskAllocator` 是否在回撤期按设计生效 | 

## 5. 测试矩阵、资源预算与安全回滚方案

### 5.1 必须配套的自动化测试（新增 `tests/test_exbot_telemetry_and_review.py`）

1. **Schema 与幂等测试**：验证 `TelemetryStore` 首次建表、重复建表、7 张表唯一键去重（重复写同一 `order_id`、`exchange_bill_id`、`bar_ts_ms` 不报错且不重复）。

2. **故障注入隔离测试（关键门禁）**：将 `telemetry.db` 所在目录设为只读或模拟 `sqlite3.OperationalError: database is locked`，验证 `ExecutionRunner.submit_intent`、`reconcile_intent`、`StrategyScanner`、`MultiAccountSupervisor` 均**不抛异常、不中断交易、不触发 API 熔断**。

3. **精度与净盈亏勾稽测试**：覆盖多头/空头、合约面值 `contract_size != 1`、分批止盈按比例分摊入场手续费、正负资金费率，断言 `Decimal` 精确无浮点误差。

4. **信号漏斗与指标埋点测试**：验证 `StrategyScanner` 在 `no_signal`、`invalid_geometry`、`submitted` 均写入 `signal_evaluations`；验证 `/metrics` 导出全部 7 个 Prometheus 指标且数值与 `system_health_samples` 一致。

5. **复盘报告端到端测试**：构造 7 天完整夹具（含空数据边界、零成交边界、单边亏损边界），验证 `exbot review` 正常产出 Markdown 与 JSON 报告，无除零异常。

### 5.2 存储与性能预算

* **写入耗时预算**：单次 `TelemetryStore` 写入（WAL + `synchronous=NORMAL`）目标 $< 2\text{ ms}$；`system_health_samples` 每 60s 写一次，对 5s 主循环开销可忽略不计。

* **磁盘空间估算**（按 3 账号、6 策略、每分钟 1 次健康采样计算）：

  * `system_health_samples`：约 5,760 行/天 ≈ 1 MB/天（90 天自动清理，稳定在 \~90 MB）。

  * `signal_evaluations`：约 200\~300 行/天 ≈ 0.5 MB/天（180 天自动清理，稳定在 \~90 MB）。

  * `trade_fills` / `funding_payments` / `daily_account_snapshots` / `regime_allocation_history`：全年合计 $< 20\text{ MB}$，可永久保留。

### 5.3 安全上线与一键回滚策略

* **向后兼容默认值**：所有新参数（`telemetry_store`、`on_snapshot_recorded`）均默认为 `None`；现有测试套件与调用方零破坏。

* **独立开关控制**：`exbot multi-watch` 新增 `--telemetry-db`（默认 `state/telemetry.db`），传入 `--telemetry-db ""` 或 `--no-telemetry` 即可秒级关闭全部遥测落盘，回退至改造前行为，不影响 `exbot_state.sqlite` 与 `self_audit.db`。

* **灰度顺序**：先在 `sandbox` 账号运行 48 小时，验证 `exbot review --window 2d` 净值勾稽误差 $< 0.1\%$ 且 WAL 文件无膨胀后，再滚动更新 `live` 账号配置。