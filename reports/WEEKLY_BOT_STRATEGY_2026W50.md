# SOXL/USDT:USDT 周度 Bot 执行策略（2026-W50：2026-12-07 ~ 2026-12-11）

## 1. 适用范围与账户硬约束

- **交易所与合约**：Binance USD-M 永续合约 `SOXL/USDT:USDT`（单向持仓 One-Way Mode）
- **子账户净值**：`20 USDT`（全仓 `cross`，`max_leverage: "1.5"`，单笔最大名义额 `max_notional_quote: "30.00"`；美股开盘 `09:00–10:00 ET` 由 `ExecutionGuard` 自动封顶 `1.0x`）
- **交易精度**：`tick_size = 0.01`，`step_size = 0.01`，`min_notional = 5.0 USDT`（`reduce_only=True` 平仓/止盈/止损单豁免 `min_notional`）
- **安全默认**：所有配置与测试默认 `dry_run: true` 与 `allow_live: false`；严禁在未人工三重确认前触碰实盘下单
- **账户风控策略**：[configs/weekly/2026-w50/policy_20u.yaml](../../configs/weekly/2026-w50/policy_20u.yaml)
  - `max_single_risk_quote: "1.00"`（单笔最大亏损 5%）
  - `max_daily_loss_quote: "2.00"`（日内亏损熔断 10%）
  - `max_open_positions: 1`（同一时间最多 1 笔持仓）
  - `max_leverage: "1.5"`

---

## 2. 本周宏观状态与事件护栏

- **周度宏观基调**：`risk_off_broad`（`ai_valuation_reset`），周一盘中 `regime_live = liquidity_squeeze`
- **关键参考位**（SOXL）：
  - 上周收盘 `$39.74`（`1D ATR = $7.78`，`4H ATR = $2.23`），周一盘中 `$38.525`
  - 上方阻力：`$42.40~$42.76` / `$45.43~$45.48` / `$48.80~$49.26`
  - 下方支撑：`$35.45~$35.65` / `$30.50` / `$29.88`
- **高影响事件禁开窗（`ExecutionGuard` ±2h 自动拦截新开仓）**：
  - **FOMC**：`2026-12-09 19:00 UTC`（禁开窗 `17:00 ~ 21:00 UTC`，`1796835600000` 起）
  - **CPI**：`2026-12-10 13:30 UTC`（禁开窗 `11:30 ~ 15:30 UTC`，`1796902200000` 起）
- **美股开盘时段护栏**：工作日 `09:00–10:00 ET` 自动封顶 `1.0x` 杠杆
- **退出/失效统一护栏**：
  - `macro_regime: null`（不在周度意图上硬编码单一宏观标签，避免盘中切换误平；由 `watch` 人工/外层风控按已收盘口径决策）
  - `invalidation_max_atr: "5.60"`（约 `2.5 × 4H ATR`，仅在 `watch` 传入 `atr_fn` / `--atr` 时生效；未传时不触发）
  - `max_hold_ms: 172800000`（最长持仓 48 小时，超时自动平仓）
  - 价格结构失效线（`watch` 传入 `--ref-price` / `price_fn` 时生效）：剧本 A `invalidation_price_low: "38.00"`；剧本 C `invalidation_price_high: "42.76"`
  - **动态追踪止损**：`run_loop` 在传入 `atr_fn` 与 `price_fn` 时自动调用 `update_trailing_stop()`（`trailing_atr_mult: "1.5"`，只向有利方向零空窗移动）

---

## 3. 本周执行剧本（4 份独立 `TradeIntent` YAML）

| 剧本 | 配置文件 | 方向 | 入场价 | 止损价 | 止盈目标（单笔 `ratio: "1.00"`） | 盈亏比 | 风险预算 | 预计数量 / 名义额 | 过期时间 (`expires_at_ms`) |
|---|---|---|---|---|---|---|---|---|---|
| **A：CPI 后右侧突破多** | `intent_a_post_event_long.yaml` | LONG | `$42.40` | `$39.55` (`-$2.85`) | `$48.80` (100%) | `2.25:1` | `$1.00` | `0.35` / `$14.84` | `2026-12-11 21:00 UTC` (`1797022800000`) |
| **B1：FOMC 前左侧回踩多** | `intent_b1_dip_long_3545.yaml` | LONG | `$35.65` | `$33.05` (`-$2.60`) | `$41.50` (100%) | `2.25:1` | `$1.00` | `0.38` / `$13.55` | `2026-12-09 17:00 UTC` (`1796835600000`) |
| **B2：FOMC 前深蹲需求区多** | `intent_b2_deep_dip_long_3050.yaml` | LONG | `$30.50` | `$27.15` (`-$3.35`) | `$37.25` (100%) | `2.01:1` | `$1.00` | `0.29` / `$8.85` | `2026-12-09 17:00 UTC` (`1796835600000`) |
| **C1：破位空（正期望重构）** | `intent_c_breakdown_short.yaml` | SHORT | `$35.25` | `$37.35` (`+$2.10`) | `$30.50` (100%) | `2.26:1` | `$1.00` | `0.47` / `$16.57` | `2026-12-11 21:00 UTC` (`1797022800000`) |
| **C2：阻力位反抽空（备选）** | 文档方案（按需替换 C1） | SHORT | `$39.10` | `$41.10` (`+$2.00`) | `$34.30` (100%) | `2.40:1` | `$1.00` | `0.50` / `$19.55` | `2026-12-11 21:00 UTC` (`1797022800000`) |

> **精度与最小名义额说明**：所有剧本均采用单笔全额止盈（`ratio: "1.00"`），避免拆单后单腿低于 `$5.0`；同时 `BinanceAdapter._place()` 已对 `reduce_only=True` 订单豁免 `min_notional`，保障部分成交场景下的止盈/平仓单顺利挂出。
>
> **触发前置条件与互斥约束（关键）**：
> 1. **`BRACKET` (`post_only=true`) 挂单方向约束**：`exbot` 的 `bracket` 模式使用 `post_only=True` 限价挂单（无 `stop_market` 突破追单）。因此：
>    - **剧本 A（`$42.40` 做多）** 仅在 **CPI 禁开窗结束之后（`2026-12-10 15:30 UTC` 后）** 且 **现价 `> $42.40`** 时再提交，作为突破回踩 Maker 挂单；FOMC/CPI 禁开窗内会被 `ExecutionGuard` 拦截。
>    - **剧本 C1（`$35.25` 做空）** 必须在 **价格跌破 `$35.45`（现价 `< $35.25`）** 时再提交；若选择阻力反抽 **C2（`$39.10` 做空）**，可在现价 `< $39.10` 时挂阻力位 Maker 空单。
>    - **剧本 B1 / B2（`$35.65` / `$30.50` 做多）** 位于现价下方，可直接挂 Maker 限价接针，且 `expires_at_ms` 会在 `2026-12-09 17:00 UTC`（FOMC 禁开窗前）自动撤单。
> 2. **单仓互斥（`max_open_positions: 1`）**：`IntentStore.active_count()` 同时统计 `ENTERING`（未成交挂单）与 `ACTIVE`（持仓中）。同一时间只能提交 **1 份** 剧本。

---

## 4. 执行与巡检命令（Dry-Run）

```powershell
$env:PYTHONPATH = "src"
$PY = ".venv\Scripts\python.exe"
$POLICY = "configs\weekly\2026-w50\policy_20u.yaml"

# 1. 离线风控预检（任选剧本）
& $PY -m exbot check --intent configs\weekly\2026-w50\intent_a_post_event_long.yaml --policy $POLICY --json

# 2. 生成含交易所原生 Stop-Market 止损的执行计划
& $PY -m exbot plan --intent configs\weekly\2026-w50\intent_c_breakdown_short.yaml --policy $POLICY --json

# 3. 提交 Dry-Run 仿真执行（状态落盘至临时库）
& $PY -m exbot run --intent configs\weekly\2026-w50\intent_b1_dip_long_3545.yaml --policy $POLICY --state-db .tmp_w50.sqlite --json

# 4. 巡检与自动退出/追踪止损护栏（传入当前 4H ATR 与参考价）
& $PY -m exbot watch --state-db .tmp_w50.sqlite --policy $POLICY --max-iterations 1 --atr 2.23 --ref-price 36.50 --json
```
