# OKX 模拟盘（demo trading）行为笔记

> 2026-11-22 前后端拉通与全生命周期测试的取证结论。模拟盘 ≠ 实盘，差异逐条列出。
> 最初结论是"适配层无需为这些差异改代码"；**形态 2 的异步撤销在复核后已确认为真实
> 产品缺陷**（该格会挂着注定被撤的 post-only 单），已在模拟盘路径上修复（见下）。

## 行为差异与取证

1. **拒单形态 2 异步落地**：会立即成交的 post-only（marketable），OKX 文档语义是
   "受理即撤"（sCode=0 受理、state 已是 canceled）。demo 实测：受理瞬间返回
   `live/open`，**≤0.2s 内**才过渡到 `canceled`。适配器原先只能在受理瞬间判断
   （`_is_post_only_placed_then_canceled`），因此会把这类单以 open 返回。

   **2026-11-22 已修**：`OkxAdapter.create_order` 在**模拟盘**（`sandbox=True`）
   下对"受理成功、看着还活着、零成交"的 post-only 结果做短复查（3 次、间隔 0.1s，
   `_confirm_post_only_canceled`），查到 `canceled` 就按第二形态回退普通限价；
   复查失败不改变返回值（交给对账）。实盘按文档同步撤销，**不复查**（避免给每张
   正常挂单加延迟与限频开销）。回归测试 `tests/test_regression_okx_p20_2.py`。
   取证：`.tmp/diag_postonly.py` 轮询时间线 `canceled@0.2s`；探针阶段 4 新增
   "回退单已成交" 一项实测通过（`scripts/lifecycle_okx_demo.py`）。
2. **行情秒级摆动数十 USDT**：demo 的 BTC/USDT 盘口秒级摆动可达 ±30 USDT。
   依赖"挂单瞬间必穿越"的测试必须用深 offset（实测 +2000 tick ≈ 200 USDT）+ 重试，
   浅 offset 会撞上"挂单瞬间盘口已移开"的假阴性。
3. **fills-history 有延迟**：`fetch_my_trades(since=ms)` 走 `/trade/fills-history`，
   成交后数秒内可能查不到；工具脚本应轮询（实测 30s 内必出）。
4. **BTC/USDT 规格**：tick 0.1、amount step 1e-8、minSz **0.00002 BTC**、
   `limits.cost.min = None`（最小名义额字段为空）。
   minSz 现由 `MarketPrecision.min_amount` 带出（`market_precision()` 填充），
   `build_plan` 建格时就校验，报错信息带格号/数量/最小量——不再等下单一刻才被
   交易所拒（回归 `tests/test_regression_precision_p20_1.py`）。
5. **本机代理会劫持 127.0.0.1**：系统代理开启时，httpx 默认 `trust_env=True` 会把
   localhost 请求交给代理、拿到 502。所有打本机 webapp 的脚本一律 `trust_env=False`；
   webapp 掉线时用 `scripts\start_webapp.bat` 拉起。
6. **`quick-margin-borrow-repay(-history)` 已下线**：两个端点实测都返回
   HTTP 404 `Not Found`（ccxt 源码里它们本来就被标为 `# not documented`）。
   适配器原先直接把它当致命错误上抛，后果是：逐仓借/还 100% 失效、
   `fetch_borrow_interest` 永远拿不到利息（`runner` 每 60s 刷一条告警）。

   **2026-11-22 已修**：逐仓遇到 404 降级到文档化的
   `POST /api/v5/account/borrow-repay`（参数形态相同：`instId`+`ccy`+`side`+`amt`）；
   利息端点 404 降级到 `interest-accrued`（ccxt `fetch_borrow_interest`），
   且不再对第二个币种重试同一个 404。非 404 错误照常上抛——不能拿降级掩盖业务拒绝。
   回归 `tests/test_regression_okx_p20_3.py`（14 条）。
7. **demo 账户未开通现货借贷（借贷实测的真实阻塞）**：`GET /account/config` 实测
   `acctLv=2`（单币种保证金）、`enableSpotBorrow=false`、`perm=read_only,trade`、
   `interest-limits` 的 `potentialBorrowingAmt=0`。真实借 USDT 得到
   `59307 You are not eligible for VIP loan`；`spot-manual-borrow-repay` 得到
   `59410`（该币种未开通借贷）；切账户模式的只读预检得 `51070`（不满足升级条件）。
   **这不是代码缺陷**：`max-loan` 接口本身能返回额度（isolated/USDT
   41.3 万），说明链路通、只是账户没开功能。要真跑通借贷，需在 OKX 官网或 App
   开通"现货借贷"并给 API key 加借贷权限，然后在真实环境手动执行一次。

## 工具

| 命令 | 用途 |
|---|---|
| `.venv/Scripts/python.exe scripts/check_okx_demo.py .tmp/okx-demo.env` | 只读连通性（鉴权/行情/规格/余额/挂单） |
| `.venv/Scripts/python.exe scripts/lifecycle_okx_demo.py .tmp/okx-demo.env` | 全生命周期（创建→挂单→对账→拒单→回退成交→撤单清场，24 项） |
| `.venv/Scripts/python.exe scripts/lifecycle_okx_demo.py --cleanup` | 把测试残留的 BTC 卖回 USDT |
| `.venv/Scripts/python.exe scripts/borrow_okx_demo.py .tmp/okx-demo.env` | 真借币借/还（逐仓 quick-margin）；账户未开通时逐项 SKIP 并说明原因 |
| `scripts\start_webapp.bat` | webapp 掉线后一键拉起（端口 8000） |

密钥只在 `gridbot/.tmp/okx-demo.env`（不入库、不进 YAML，后端从环境变量读）。

## 红线不变

模拟盘测试结论不改变实盘禁令：任何 agent 不得执行会让 gridbot 进入 live 模式的命令
（AGENTS.md）。

借贷已在 2026-11-22 经用户明确点头，在模拟盘上实测过（见上面第 7 条）：
**代码链路全通，真实借出被账户设置挡住**（`enableSpotBorrow=false`）。
要验证真实成交，需在 OKX 官网开通现货借贷并由用户在真实环境手动执行一次。
