# trading_auto

交易自动化工作区。本文件是本仓库给 agent 的项目说明。

## 交易所数据

需要 Binance / OKX 的行情、盘口、K 线、资金费率、持仓量、多空比、杠杆档位、下单规格时，
**直接用 `ex_*` 系列工具**（MCP 服务 `exchange-data`），不要另写临时脚本去抓。

```
ex_list_instruments   定位标的（可按 base/quote/contract_type 过滤）
ex_instrument_spec    下单规格：tick_size / step_size / min_notional / 合约面值 / 最大杠杆
ex_tickers            24h 行情 + 标记价 + 资金费（传 symbols 精确查，否则出榜单）
ex_orderbook          盘口 + spread(bp) + 指定名义额的走完滑点
ex_klines             K 线（正序，合约成交量已折成币数）
ex_technicals         技术指标（EMA/ADX/RSI/MACD/ATR/布林/量能/POC/斐波/支撑阻力），默认只用已收盘 bar
ex_funding            资金费 + 结算倒计时 + 可选历史统计
ex_open_interest      持仓量（三口径）+ 可选历史
ex_long_short         多空比四件套（仅合约）
ex_leverage_tiers     风险限额档位（真实 imr/mmr，算强平价用它）
ex_macro_regime       跨资产宏观状态：regime 标签 + 广度 + 传导链 + 杠杆拥挤度
ex_news_search        新闻搜索（Google News RSS）：标题/来源/时间/链接，无正文
ex_econ_calendar      本周宏观事件日历：议息/CPI/非农 + actual/forecast/surprise
ex_verify_narrative   叙事校验：新闻标题 vs 行情读数是否自洽
ex_health             上游延迟与时钟偏差
```

### 宏观分析怎么做

四步，**缺一不可**——只跑行情会得出错的结论：

```
① 行情  ex_macro_regime()
② 叙事  ex_news_search(preset=...)        至少 3 个 preset
③ 前瞻  ex_econ_calendar(impact="High")
④ 对撞  ex_verify_narrative(②的items, ①的返回)
```

真实教训（2026-11-20）：仅看行情判成 `liquidity_squeeze`（挤兑，结论=清仓避险资产），
搜新闻才发现真实驱动是 Fed 转鹰（`rate_shock`，结论=不必清仓避险资产）。
同一个「黄金与股票同跌」表象，操作完全相反。区分靠**金融股相对表现**：
GS/JPM 跌得比科技核心狠 = 信用端先坏 = 挤兑；相对抗跌 = 息差改善 = 加息冲击。

不变式：

1. **不能只跑行情就下宏观结论**。必须搜新闻并做对撞。
2. **默认用 `breadth`（已收盘），不用 `breadth_live`**。未收盘 bar 还在变，
   引用盘中口径必须在报告里写明。实测差距可达 2 倍以上（SOXL 盘中 -13% → 收盘 -29%）。
3. **新闻只有标题，没有正文**。标题判断事件是否存在，引用数字必须开原文核对。
   转载与标题党普遍，同一事件多源出现才可信。
4. **至少搜 3 个 preset**，且要包含反向假设。
5. **不给方向预测，给可证伪的信号**。六项企稳信号全绿才谈反转。
6. `regime` 为 `liquidity_squeeze` 或 `rate_shock` 时都表现为「黄金与股票同跌」，
   但操作相反，**不要混为一谈**。

### 用这些工具时的不变式

1. **下单前先 `ex_instrument_spec`**。tick/step/最小名义额各标的都不同，币安 BTC 永续最小名义
   是 50 USDC、ETH 是 20、tradifi 标的（CL/XAU/SOXL/SOXS/SMH）是 5。不要凭印象。
2. **xStocks 现货的 base 带 X 前缀**。`ex_list_instruments(base="SOXL")` 查不到现货，
   必须用 `base="XSOXL"`。而且 `XSOXL-USDT` 这种连字符写法**不会**被自动认成 OKX 现货——
   默认是币安合约，裸写会报 `not_found`。取现货一律显式传
   `exchange="okx", market_type="spot"`。对比：合约带 `-SWAP` 后缀时会被自动识别。
3. **单位已经统一成币**。`ex_orderbook` 每档是 `[价格, 币数, 计价金额]`；`ex_tickers` 的
   `bid_qty`/`base_volume_24h` 也都是币。OKX 原生盘口是"张"，工具内部已乘 ctVal 折好。
   **但 `ex_instrument_spec` 的 `size_unit` 说的是下单数量单位**（OKX 要按张报），两者不是一回事。
3. **资金费结算间隔不恒为 8h**。OKX 实测约 1/3 标的是 4h，币安有 1h/4h/8h。
   一律看返回的 `funding_interval_hours`，不要自己按 8h 摊。
4. **`closed=false` 的 K 线还在变**，别拿它当收盘信号。OKX 的该字段来自 `confirm` 列，
   币安来自 closeTime 与当前时间比较。
5. **现货没有资金费/持仓量/杠杆档位**，工具会返回 `unsupported`，不要重试。
   **但技术指标现货有**——`ex_technicals` 对 OKX xStocks 现货（XSOXL/XSOXS）完全可用。
6. **榜单模式不返回资金费率**（避免 531 次请求打爆限频）。要资金费就传 `symbols` 或调 `ex_funding`。
7. **`ex_technicals` 默认只用已收盘 bar**，返回的 `basis` 是 `closed_bars_only`。
   要盘中就显式传 `include_unclosed=True`，此时 `basis` 变 `includes_unclosed_bar`——
   引用这些数字必须写明口径，未收盘 bar 的读数下一分钟就失效。
8. **`warmup` 与 `converged` 不是一回事**。`warmup=false` 表示算不出来（值是 None）；
   `converged=false` 表示算得出但种子没脱开（EMA 要 3n 根）。实测 XSOXL 现货日线
   只有 130 根（2026-07-15 起），日线 EMA200 算不出来；要长期均线得换 4h/1h。
9. **日线切点两家不同**：币安 00:00 UTC，OKX 16:00 UTC。跨所比较日线必须先按 `ts` 对齐，
   直接拿两边 `datetime` 相同的两根比会造出 8 小时的假价差。
10. **现货不要套用合约的仓位框架**。现货无强平、无杠杆、无资金费，
    不存在"强平价"这回事。止损距离用 ATR 倍数而不是固定百分比
    （3 倍产品 ATR% 常年 10%–32%，固定 10% 止损只有 0.3–1.0 ATR）。
    仓位与成本是简单算术，直接算，判据见 `docs/lessons.md` A3–A5 与 C2。

### 报告与文档

- **宏观报告**：写之前先读 `docs/macro-playbook.md`。四步流程缺一不可，`drawdown_onset`
  必须报起点（哪天开始跌、谁先见顶）。
- **改代码前**：先读 `docs/lessons.md`。里面的每一条都是实测踩出来的，
  尤其 D1（日线切点）与 A1（波动分位归一）。
- **调 OKX 原生网格/马丁机器人前**：先读 `docs/okx-bots-api.md`。里面有全部端点、
  实测过的参数约束（`algoClOrdId` 不能带连字符、停止条件不能事后改、马丁只吃 `cross_down`）
  与错误码处置。配套只读脚本 `scripts/okx_bots.py`。

### 失败处理

返回 `{"ok": false, "error": {"code", "message", "hint"}}` 时按 `code` 决定动作：

- `not_found` → 标的写错了。看 `hint` 里的候选（工具会列出同 base 的真实标的），别猜。
- `bad_argument` → 参数越界，`hint` 里有合法范围。
- `unsupported` → 该市场确实没这项数据，换成 futures 或换指标。
- `no_data` → 标的在，但过滤后没有可用 K 线（例如全部未收盘）。提高 limit 或传 `include_unclosed`。
- `rate_limited` → 已经退避重试过仍失败，等几秒再来，或减少 symbols/limit。
- `upstream_error` → 上游拒绝或返回结构异常；先 `ex_health` 看是不是网络/时钟问题。

## 测试

```bash
.venv\Scripts\python.exe -m pytest tests/ -q          # 全量测试（先确认无外部挂起测试）
.venv\Scripts\python.exe -m pytest tests/test_exbot_intent_risk.py tests/test_exbot_execution.py tests/test_exbot_live_telegram.py -q  # exbot 核心单测
.venv\Scripts\python.exe -m pytest tests/test_units.py tests/test_regressions.py tests/test_technicals.py -q  # 离线，不触网
.venv\Scripts\python.exe -m pytest tests/test_mcp_e2e.py -q    # 起真实 MCP stdio 子进程
```

`tests/test_regressions.py` 里每条都对应一次真实审计发现并修复的缺陷，改动相关代码前先跑它。

## 其它

- `gridbot/` 是独立子项目（如存在，自带 .venv），与上面的数据工具和 `exbot` 无关。
- 本仓库已启用 Git 版本控制（`main` 分支），远端为私有 GitHub 仓库 `https://github.com/WsDerDerDer/trading_auto`。
- `.gitignore` 已屏蔽 `.env`、`.venv/`、`*.sqlite`/`*.db`、`*.log` 与缓存目录；**严禁提交或打印 `.env` 中的任何密钥**。

## exbot 实盘、Telegram 与服务器运维（必读）

- **当前专注范围**：中短线交易，当前专注标的为 Binance USD-M 永续合约 `SOXL/USDT:USDT`（One-Way Mode 单向持仓，`20 USDT` 子账户，策略与风控配置位于 `configs/weekly/`）。后续可能扩展标普/黄金，当前不考虑。
- **Telegram Bot 控制**：`src/exbot/telegram.py` 对接 `@soxl_quantlab_bot`（凭据在 `.env`：`TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`），支持全链路事件通知与 `/menu`、`/status`、`/positions`、`/pnl`、`/reconcile`、`/pause`、`/resume`、`/panic` 内联按钮操作；`exbot tg-menu --send-menu` 可同步菜单并推送主控面板。
- **香港 ECS 服务器（阿里云 `workbench` CLI）**：
  - 实例 ID：`<ECS_INSTANCE_ID>`（区域 `cn-hongkong`，CentOS 7.9；真实实例 ID 仅保存在本地运维环境，严禁写入仓库），本机 CLI：`<WORKBENCH_CLI_PATH>`。
  - 部署路径：`/opt/trading_auto`（通过只读 SSH Deploy Key 从 GitHub `main` 拉取；CentOS 7.9 自带 `git 1.8.3` 不支持 `git -C`，需先 `cd /opt/trading_auto`）。
  - 运行环境：`/opt/trading_auto/.venv`（基于 `/opt/miniconda3` Python `3.11.10`），`.env` 单独通过 `workbench upload` 传输并保持 `chmod 600`。
  - 守护进程：`systemd` 服务 `/etc/systemd/system/exbot.service`（状态库 `/opt/trading_auto/data/exbot_state.sqlite`）。
  - **标准更新流程**：本地验证并通过 `git push origin main` 推送 → 服务器执行 `cd /opt/trading_auto && git pull origin main && systemctl restart exbot`。
  - **注意**：`workbench exec` 单次默认超时 `30s`（长命令加 `--timeout 180`），且该实例并发会话数有上限，避免同时打开过多交互会话。
- **实盘安全门控**：
  - `exbot watch --live --confirm-live` 仅负责实时对账、止损/追踪止损与自动退出保护，**不会自动读取 YAML 下单**。
  - 提交新意图下单（`exbot run --live --confirm-live`）前必须先确认目标 YAML 的 `dry_run: false` 与 `policy.allow_live: true`，且不得在未经用户明确授权时自动下达实盘委托。
- **多账号管理与监控运维（P2-09）**：
  - `exbot accounts`：列出多账号注册表配置、交易所归属与隔离凭据环境变量校验状态（环境变量模板见 `.env.example`）。
  - `exbot multi-watch`：按账号隔离状态库并发启动受控对账、风控与自动退出守护循环，支持与单账号 `exbot watch` 一致的实盘安全门控。
  - **健康检查与指标服务**：`src/exbot/health.py`（`HealthMetricsServer`，默认监听 `127.0.0.1:9108`，可通过 `EXBOT_HEALTH_HOST`/`EXBOT_HEALTH_PORT` 配置）提供 `GET /healthz`（返回主循环心跳年龄、SQLite 连通性、各账号与熔断器状态；降级/异常返回 HTTP `503`）与 `GET /metrics`（Prometheus 0.0.4 文本格式指标）。
  - **部署模板**：生产 `systemd` 单元见 `deploy/exbot.service`（已配置 `KillSignal=SIGTERM`、`TimeoutStopSec=30` 与安全加固），容器化镜像见 `Dockerfile`（内置 `/healthz` `HEALTHCHECK`）。

## gridbot CLI（agent 调用）

`gridbot/` 自带一套适配 agent 的 CLI，规格与 `--json` 键清单见
`gridbot/docs/CLI_AGENT_SPEC.md`，用法见 `gridbot/README.md` §3 与 §11。
从**任意工作目录**都可以调（只读状态库路径按 CWD → 配置文件目录 → 其父目录回退解析）：

```bash
P=gridbot/.venv/Scripts/python.exe
$P -m gridbot --version
$P -m gridbot check  --config gridbot/configs/examples/okx_btc_spot.yaml --json   # 纯离线校验
$P -m gridbot grids list --config gridbot/configs/examples/demo.yaml --json       # 枚举状态库网格
$P -m gridbot status --config gridbot/configs/examples/demo.yaml --grid-id 1 --json
$P -m gridbot report --config gridbot/configs/examples/demo.yaml --since 2026-11-01 --json
$P -m gridbot init   --exchange okx --mode spot --lower 100 --upper 200 --out gridbot/.tmp/x.yaml
```

- 退出码：`0` 成功 / `1` 校验或用法错误（含 argparse 报错）/ `2` 运行错误。
- `--json` 输出单行 JSON（`schema_version: 1`，Decimal 一律字符串，键清单封闭）；
  失败时 stdout 为空，原因走 stderr + 退出码，agent 不需要解析中文表格。
- `status/report` 必须用 `--grid-id` 精确选网格：同一 symbol 有多个 active 网格且
  不给 id 时 exit 1 并列出候选，不会静默挑一个。
- `report --since` 同时过滤成交与借币利息，时间口径一致。

## gridbot 实盘禁令（强制）

**任何 agent 都不得执行会让 `gridbot` 进入 live 模式的命令。** 包括但不限于：

- `gridbot run --live`
- `gridbot run` 配 `confirm_live: true` 的配置
- 直接构造 `Runner(cfg, live=True)` 或调用 `adapter.create_order`

只允许：`gridbot check`（纯离线）、`grids list`、`gridbot status`、`gridbot report`、
`gridbot init`（只写配置模板）、`--version`、`pytest`、以及 `webapp/` 只读 API。
`run`（含 paper 与 `--duration`）不在允许清单里。

原因：2026-11-20 一个前端建设子 agent 越界执行了 `--live`，虽因无密钥而未成交，
但已违反用户"后端仍在评审、不要做侵入性动作"的要求。取证见
`gridbot/.tmp/incident-20261120/INCIDENT.md`。

任务确实需要验证实盘链路时，先问用户，由用户在真实环境手动执行。

