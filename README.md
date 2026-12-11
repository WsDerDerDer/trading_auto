## 实盘唯一推荐方案：BTC TIER_3.0X + ETH_2.5X 联合策略（v4.5）

> **生产部署必读（人工 & 本地 Agent）：**
> - **唯一获批生产配置**：[`configs/examples/btc_eth_joint_single_account_v45.yaml`](configs/examples/btc_eth_joint_single_account_v45.yaml)（所有其他独立/旧版/多资产模板均已清除以防误选）。
> - **完整部署与运维手册**：[`LIVE_DEPLOYMENT_V45_BTC_ETH_JOINT.md`](LIVE_DEPLOYMENT_V45_BTC_ETH_JOINT.md)
> - **核心架构**：单 Binance 全仓 + 双向持仓子账号（`btc_eth_joint_prod`）+ 6 策略虚拟子账本（3 BTC `TIER_3.0X` + 3 ETH `ETH_2.5X`）+ 周度 90d InvVol `PortfolioRiskAllocator` + P1-1 校准账号级 `SelfAuditMonitor`（`dd_protect=30.0%`, `std=0.01759`, `cusum_protect=10.63σ`）。
> - **5.92 年生产代码 Hedge-Mode 实测**：累计 `+2,104.22%` / CAGR `+68.69%` / Sharpe `1.780` / MaxDD `23.76%` / OOS `+109.81%`（Sharpe `1.077`）/ `6/6` 正收益年 / `0` 强平 / `0` L2 误报。

### 快速启动（Shadow → Canary → Live）

```bash
# 1. 配置子账号密钥（强制 0600 权限）
mkdir -p .secrets && chmod 600 .secrets/btc_eth_joint_prod.env

# 2. 复制唯一官方模板为本地配置并核验账号（切勿直接改模板）
cp configs/examples/btc_eth_joint_single_account_v45.yaml configs/live_btc_eth_joint_v45.yaml
python -m exbot accounts --accounts-config configs/live_btc_eth_joint_v45.yaml

# 3. 阶段 1：Shadow Mode 影子运行 >= 72h（默认 allow_live=false, shadow_mode=true）
python -m exbot multi-watch \
  --accounts-config configs/live_btc_eth_joint_v45.yaml \
  --strategies-config configs/live_btc_eth_joint_v45.yaml \
  --state-db state/btc_eth_joint_shadow.sqlite

# 4. 日常复盘
python -m exbot review --state-db state/btc_eth_joint_live.sqlite
```

### 四条硬红线（DO NOT MODIFY）

1. **严禁**在 `policy` 中设置 `max_account_gross_leverage` / `max_symbol_gross_leverage` / `correlated_group_max_leverage`。
2. **必须保留** ETH `max_alloc_stop_risk_pct: 0.30` 与 `policy.max_single_risk_pct: "0.30"`。
3. **必须保留** `hedge_mode: true`、`allow_virtual_subledger_concurrency: true`、`forbid_spot_ohlcv_fallback: true`、`chase_fallback_to_taker: false`。
4. **延迟 SLA 与硬熔断**：4h 收线到下单 ACK `<5m` 目标 / `>15m` 告警 / `<1h` 硬停（`+1h` 会砍掉 `33.3%` OOS Sharpe）；账号回撤 `28–30%`、单日亏损 `-10%`、`Eq/MM < 10x` 或连续 `>3` 根 4h TBV 降级立即熔断。

---

# 交易所数据工具（MCP: `exchange-data`）

只读的 Binance / OKX 行情与衍生数据工具集，供 agent 在交易类任务中直接取数。
**不碰账户、不下单**，全部走公开 REST 端点。

## 快速开始

```bash
# 离线单测（不触网，49 项）
python -m pytest tests/test_units.py tests/test_regressions.py -q

# 端到端（真的以 stdio 起 MCP 服务器，像 ZCode 那样握手调用，5 项）
python -m pytest tests/test_mcp_e2e.py -q

# 全部
python -m pytest tests/ -q
```

配置已写入 `.zcode/config.json`（项目级），重启会话后可用。工具名以 `ex_` 开头。

## 工具清单

| 工具 | 用途 | 关键点 |
|---|---|---|
| `ex_list_instruments` | 列标的（可按 base/quote/关键字/合约类型过滤） | 不传 exchange 则两家都列 |
| `ex_instrument_spec` | **下单规格**：tick/step/minNotional/合约面值/最大杠杆 | 下单前必调，别凭印象假设精度 |
| `ex_tickers` | 24h 行情（合约另带标记价/资金费/下次结算） | 传 symbols 精确查；否则出榜单 |
| `ex_orderbook` | 盘口前 N 档 + spread(bp) + 走完滑点 | 可指定 `notional` 探测你自己的下单额 |
| `ex_klines` | K 线 OHLCV，正序 | 成交量合约已折成币数 |
| `ex_funding` | 当前费率 + 结算倒计时 + 可选历史统计 | 结算间隔查真实值，不假定 8h |
| `ex_open_interest` | 当前 OI（三口径）+ 可选历史 | |
| `ex_long_short` | 全局/大户账户比、大户持仓比、主动买卖比 | 仅合约 |
| `ex_leverage_tiers` | 风险限额档位（最大杠杆/名义区间/imr/mmr） | 算强平价用真实 mmr |
| `ex_macro_regime` | **跨资产宏观状态**：regime、广度、传导链、杠杆拥挤度 | 判「系统性还是轮动」 |
| `ex_news_search` | **新闻搜索**（Google News RSS + 财经源） | 只返回标题，无正文；用于给读数找叙事 |
| `ex_econ_calendar` | **本周宏观事件日历**（议息/CPI/非农） | 前瞻；含 actual/forecast/surprise |
| `ex_verify_narrative` | **叙事校验**：新闻 vs 行情是否自洽 | 区分挤兑与加息冲击，两者操作相反 |
| `ex_health` | 三家上游延迟 + 时钟偏差 | 数据可疑时先跑这个 |

## 标的写法

四种写法都能用，解析**一律拿真实目录核对**，不会靠字符串猜：

```
BTCUSDT            → 币安永续 BTC/USDT:USDT
BTC/USDT           → 币安现货 BTC/USDT
BTC/USDT:USDT      → 币安永续
BTC-USDT-SWAP      → OKX 永续（写法自带场所，会覆盖 exchange 参数）
BTC-USDT           + exchange=okx → OKX 现货
```

## 单位口径（最易出错的地方）

这套工具花最多力气的是**单位统一**。不同市场的原始单位不一样，混用会让仓位算错 100 倍甚至 1e7 倍：

| 市场 | 交易所原始 size 单位 | 本工具输出 |
|---|---|---|
| 币安现货 | 币 | 币 |
| 币安合约 | **币**（交易所层面没有"张"） | 币 |
| OKX 正向合约 | **张**（`ctVal` 个币/张） | 币 |
| OKX 反向合约 | **张**（`ctVal` 美元名义/张） | 币（已按价格折算） |

规则：
- `ex_orderbook` 的每档是 `[价格, 币数, 计价金额]`，`size_unit` 恒为 `base`。
- `ex_tickers` 的 `bid_qty`/`ask_qty`/`base_volume_24h` **都已是币数**，`size_unit` 为 `base`。
- `ex_klines` 的 `base_volume` 是币数，`quote_volume` 是计价金额。
- `ex_instrument_spec` 返回的 `size_unit` 说明**下单时的数量单位**，这个和上面不同：
  OKX 下单要按张数报，所以那里会写 `contracts(1=0.01 BTC)`。

> 币安 `1000PEPE` 这类符号的 base 是 "1000PEPE"，成交量的"币数"单位是 1000PEPE 枚。
> 跨所比较成交量前先确认这一点。

## 已知边界

| 项 | 限制 | 说明 |
|---|---|---|
| 币安合约 depth | 只接受 1/5/10/20/50/100/200/500/1000 | 传其他值会自动就近向下取，不会报错 |
| 币安现货 depth | 服务端 7500 封顶 | |
| OKX depth | 400 | 超过报 `bad_argument` |
| 币安 K 线 | 合约 1500 / 现货 1000 根 | 超限报错 |
| OKX K 线 | 300 根 | |
| OKX OI 历史 | 100 条 | |
| OKX 多空比 | 100 条 | |
| 币安杠杆档位 | 走 web bapi（边公开接口） | REST 端点需签名，实测 401 |

**榜单模式不返回资金费率**：OKX 的资金费只能逐标的查，531 个标的 = 531 次请求 / 75 秒，
会把限频配额和缓存全吃光。要看资金费用 `ex_funding` 或传 `symbols`。

## 错误契约

业务错误返回 `{"ok": false, "error": {"code", "message", "hint"}}`，**协议层不报错**，
agent 能读到 hint 自行纠正。`code` 取值：

`bad_argument`（参数非法）/ `not_found`（标的或资源不存在）/ `unsupported`（该市场没这项数据）/
`upstream_error`（上游拒绝或数据结构异常）/ `rate_limited`（限频，已退避重试过）/ `internal_error`（本工具 bug）

另外 `Optional[Literal[...]]` 参数（`exchange`/`market_type`）在 schema 层就带 enum，
传错会在调用前被挡下，报错里会列出允许值。

## 实现要点

- **不用 ccxt**：ccxt 会抹平各家单位（也偶尔抹错），而这套工具的目标是给出可直接下单的精确规格，
  所以直连原生 REST，自己控制口径。
- 限频按 host 令牌桶（币安 20/s、OKX 10/s）+ TTL 缓存 + 429/5xx 退避重试。
- OKX 用 `200 + code!=0` 报错，必须显式检查，否则会把错误当数据。
- 目录缓存进程内 30s；行情缓存 1–2s；多空比 30s；标的目录 300s；杠杆档位 1h。

## 改代码前请先看

- `tests/test_regressions.py`：每一条都对应独立审计实测发现的**真实缺陷**（不是理论风险）。
  例如 `ARBUSD` 曾被静默解析成 `AR`（价差 20 倍）、OKX 资金费间隔曾硬编码 8h
  （WIF 年化少算一半）、OKX K 线 `closed` 曾恒为 True（未收线的那根被当定稿）。
  这些修复都有测试锁住，别在没有新证据的情况下"简化"掉。
- `src/exdata/exchanges.py` 顶部的实测口径说明（四条硬规则）。
