# OKX 现货网格 / 马丁机器人：API 手册

被验证过的 OKX V5 `tradingBot` 接口规格，面向"要用代码控制欧意原生机器人"的场景。

**覆盖范围**：现货网格与现货马丁写全（每个端点、每个参数）；
合约版只写差异（第 5 节），因为合约网格/马丁与现货共用同一套端点，只是多了
`direction`/`lever`/`sz` 等字段。要逐字段读合约部分，查官方文档对应章节。

所有条目都在 OKX **模拟盘**（`x-simulated-trading: 1`）实调过。标注 `[实测]` 的是
我亲眼看到的行为；没有标注的是从官方文档读到、但未逐一触发的分支。

- 文档版本：OKX V5，抓取于 2026-11-23
- 验证环境：demo 账户 `acctLv=2`、`posMode=long_short_mode`、`perm=read_only,trade`
- 凭据位置：`gridbot/.tmp/okx-demo.env`（不提交、不写进 configs）
- 配套脚本：`scripts/okx_bots.py`，只读查询 + 带 `--yes` 守卫的停止操作

---

## 0.0 配套脚本速用

```bash
set -a && . gridbot/.tmp/okx-demo.env && set +a        # 载入 demo 凭据

P=gridbot/.venv/Scripts/python.exe
$P -I scripts/okx_bots.py list                        # 四类机器人各几个、什么状态
$P -I scripts/okx_bots.py detail grid <algoId>        # 网格详情（含 triggerParams）
$P -I scripts/okx_bots.py detail dca  <algoId>        # 马丁持仓 + 周期
$P -I scripts/okx_bots.py stop  grid <algoId> [1|2]   # 默认只停不卖，需 --yes 才发

```

脚本默认 `OKX_DEMO=1`（模拟盘）。实盘要显式 `OKX_DEMO=0`。
写操作一律先打印再等 `--yes`，`stopType` 默认 `2`（不卖出）。

---

## 0. 三分钟决策表

| 你的需求 | 用什么 | 关键限制 |
|---|---|---|
| 区间震荡里低买高卖 | 现货网格 `algoOrdType=grid` | 无杠杆、无借币 |
| 杠杆做网格 | 合约网格 `contract_grid` | 只能合约，现货网格没有 `lever` 字段 |
| 跌了分批加仓摊平成本 | 现货马丁 `spot_dca` | 只有百分比止盈，无自定义停止条件 |
| 杠杆马丁 | 合约马丁 `contract_dca` | 同上，多一个 `price` 触发和 `allowReinvest` |
| 机器人跑在自己进程里 | 不要用本节接口 | 官方机器人跑在交易所侧子账户，断网不停 |

**两组接口完全不通用**：网格是 `tradingBot/grid/*`，马丁是 `tradingBot/dca/*`。
马丁在中文文档里叫「马丁交易」，英文目录叫 DCA Trading，是同一套东西。

---

## 1. 制造签名请求

### 1.1 必要 header

```
OK-ACCESS-KEY        你的 api key
OK-ACCESS-SIGN       base64(hmac_sha256(secret, ts + method + path_with_query + body))
OK-ACCESS-TIMESTAMP  ISO8601 带毫秒，如 2026-11-23T12:36:02.123Z
OK-ACCESS-PASSPHRASE 创建 key 时的口令
x-simulated-trading  1 = 模拟盘，实盘不传
Content-Type         application/json
```

### 1.2 签名串的三处易错点

1. **`path` 必须带上 query string**，GET 请求尤其容易漏。`GET /a/b?x=1` 签的是 `/a/b?x=1`。
2. **`body` 用紧凑 JSON**（`separators=(",", ":")`，无空格）。用 `json.dumps` 默认参数会得到带空格的串，签名对不上。
3. **时间戳必须 UTC**，偏差超过 30 秒报 `50102`。

可复用的完整实现见 `scripts/okx_bots.py` 的 `Okx` 类（含签名、demo header、只读命令）。

---

## 2. 现货网格（`algoOrdType=grid`）

### 2.1 创建

```
POST /api/v5/tradingBot/grid/order-algo
限速 20次/2s，User ID + Instrument ID
```

**通用参数**

| 参数 | 类型 | 必须 | 取值 / 说明 |
|---|---|---|---|
| `instId` | String | 是 | 如 `BTC-USDT` |
| `algoOrdType` | String | 是 | 固定 `grid` |
| `maxPx` | String | 是 | 区间最高价 |
| `minPx` | String | 是 | 区间最低价 |
| `gridNum` | String | 是 | 网格数量 |
| `runType` | String | 否 | `1` 等差（默认）、`2` 等比 |
| `tpTriggerPx` | String | 否 | 止盈触发价，触达即平仓并停止 |
| `slTriggerPx` | String | 否 | 止损触发价，同上 |
| `algoClOrdId` | String | 否 | 自定义 ID。**只能字母数字，1–32 位，不能带连字符** `[实测]` |
| `tag` | String | 否 | 订单标签 |
| `triggerParams` | Array | 否 | 见 2.2 |

**现货独占参数**（`quoteSz` 与 `baseSz` 至少给一个）

| 参数 | 说明 |
|---|---|
| `quoteSz` | 投入计价币数量，如 50 USDT |
| `baseSz` | 投入交易币数量，如 0.001 BTC |
| `tradeQuoteCcy` | 计价币种，默认取 `instId` 的后半段 |

`profitSharingRatio` 是带单员分润，普通用户不传。

### 2.2 triggerParams：启动与停止条件

`triggerParams` 是数组，**启动条件和停止条件可以各放一条，也可以放多条停止条件** `[实测]`。

| 子字段 | 必须 | 取值 |
|---|---|---|
| `triggerAction` | 是 | `start` 网格启动 / `stop` 网格停止 |
| `triggerStrategy` | 是 | `instant` / `price` / `rsi` |
| `delaySeconds` | 否 | 延迟秒数，默认 0 |
| `triggerPx` | 否 | 仅 `price` 有效 |
| `timeframe` | 否 | 仅 `rsi`：`3m` `5m` `15m` `30m` `1H` `4H` `1D` |
| `thold` | 否 | 仅 `rsi`：阈值 1–100 整数 |
| `triggerCond` | 否 | 仅 `rsi`：`cross_up` `cross_down` `above` `below` `cross` |
| `timePeriod` | 否 | 仅 `rsi`：RSI 周期，文档示例都是 `14` |
| `stopType` | 否 | 仅 `stop`：`1` 卖出交易币 / `2` 不卖出 |

**三条实测结论**

- **RSI 只在 K 线收盘时判定**。设 3m `cross_down` 45，盘中 RSI 跌破不算，等那根 3m 收盘（RSI 落到 44.84）才停，`triggerTime` 留下毫秒时间戳。
- **`above` / `below` 也是收盘判定**，不是实时。
- **价格条件是实时判定**。设比市价低 0.05 的 `triggerPx`，6 秒内 `state=stopped`。

### 2.3 价格区间与停止条件的关系

`triggerPx` 必须**高于** `slTriggerPx`，否则报：

```
51391 Trigger price should be higher than the SL price
```

`[实测]` 我第一次把 stop trigger 设在止损价下方，直接被拒。
止盈止损价与网格区间本身不强制嵌套，但 `triggerPx` 与 `slTriggerPx` 之间有这个约束。

### 2.4 改参数

**改区间和格数**

```
POST /api/v5/tradingBot/grid/amend-algo-basic-param
```

| 参数 | 必须 | 说明 |
|---|---|---|
| `algoId` | 是 | |
| `minPx` / `maxPx` / `gridNum` | 是 | |
| `topupAmount` | 否 | 仅合约网格，追加投资额 |

失败时返回 `55186`，`data` 里带 `requiredTopupAmount` 和 `maxTopupAmount`，可以直接拿来提示用户。

**改止盈止损与停止条件**

```
POST /api/v5/tradingBot/grid/amend-order-algo
```

| 参数 | 说明 |
|---|---|
| `algoId` / `instId` | 必须 |
| `slTriggerPx` / `tpTriggerPx` | 传 `""` 表示取消该项；两者至少传一个 |
| `tpRatio` / `slRatio` | 合约网格的比率版，传 `""` 取消 |
| `topUpAmt` | 仅现货网格，加投资额 |
| `triggerParams` | 但**编辑停止条件不支持** |

`[实测]` 改 `triggerParams` 报：

```
51339 Stop condition editing isn't available for now
```

也就是说：**限价止盈止损能改，RSI/价格停止条件只能创建时设定，想改必须停掉重建。**

注意改名时 `triggerParams` 里没有 `timeframe` / `thold` / `triggerCond` / `timePeriod` 这些子字段，
文档的 amend 表格只列了 `triggerAction` / `triggerStrategy` / `triggerPx` / `stopType`。

### 2.5 停止

```
POST /api/v5/tradingBot/grid/stop-order-algo
```

body 是**数组**，一次最多 10 个：

```json
[{"algoId":"...","instId":"ETH-USDT","algoOrdType":"grid","stopType":"1"}]
```

`stopType`：`1` 卖出交易币 / `2` 不卖出。

已停止的再调会报 `51291 The bot doesn't exist or has already stopped` `[实测]`。

### 2.6 立即触发

```
POST /api/v5/tradingBot/grid/order-instant-trigger
```

用于创建时设了 `rsi` 或 `price` 启动条件的网格（状态 `pending_signal`），跳过等待直接启动。
可选 `topUpAmt` 追加投资。

### 2.7 查询

| 用途 | 请求 | 关键参数 |
|---|---|---|
| 进行中列表 | `GET /grid/orders-algo-pending` | `algoOrdType` 必须；`algoId`/`instId` 可选 |
| 历史列表 | `GET /grid/orders-algo-history` | 同上 |
| 单个详情 | `GET /grid/orders-algo-details` | `algoOrdType` + `algoId` |
| 子订单 | `GET /grid/sub-orders` | 见下方坑 |
| 合约持仓 | `GET /grid/positions` | 仅 `contract_grid` |

**`sub-orders` 的 `type` 坑** `[实测]`：文档写 `live` / `filled`，但传 `1` / `2` 会报
`51000 Parameter type error`。要用字符串 `type=live` 或 `type=filled`。

**`state` 的全部取值**：

| 值 | 含义 |
|---|---|
| `starting` | 启动中（瞬时态，**不是**停止） |
| `running` | 运行中 |
| `stopping` | 终止中 |
| `no_close_position` | 已停止未平仓（仅合约网格） |
| `stopped` | 已停止 |

**`cancelType` 能区分停止来源**（重要，比 `state` 信息量大）：

| 值 | 原因 |
|---|---|
| `0` | 无 |
| `1` | 手动停止 |
| `2` | 止盈停止 |
| `3` | 止损停止 |
| `4` | 风控停止 |
| `5` | 交割停止 |
| `6` | **信号停止**（RSI/价格条件触发） |

`[实测]` RSI 触发那次 `cancelType=6`，手动测试那次 `cancelType=0`。

**详情接口里有用的派生字段**

| 字段 | 含义 |
|---|---|
| `gridProfit` | 已完成网格套利利润 |
| `floatProfit` | 浮动盈亏 |
| `totalPnl` | 总收益 |
| `tradeNum` / `arbitrageNum` | 挂单成交次数 / 网格套利次数 |
| `singleAmt` | 单网格买卖量 |
| `runPx` | 启动时价格 |
| `activeOrdNum` | 当前挂单数量 |
| `curQuoteSz` / `curBaseSz` | 当前持有的计价币 / 交易币 |
| `profit` | 当前可提取利润（仅现货网格） |
| `stopResult` | `0` 默认 / `1` 市价卖币成功 / `-1` 失败 |
| `tpslTriggerParam` | 结构化止盈止损，文档未列但实际返回 |

`tpslTriggerParam` 是文档表格里没有的字段，实际返回形如：

```json
{"delaySeconds":"0","stopType":"1",
 "triggers":[{"indicator":"price","type":"tp","value":"66000"},
             {"indicator":"price","type":"sl","value":"56000"}]}
```

读止盈止损时这个比 `tpTriggerPx` / `slTriggerPx` 更全，两个都读更稳妥。

### 2.8 资金类操作（仅现货网格）

| 操作 | 请求 | 参数 |
|---|---|---|
| 提取利润 | `POST /grid/withdraw-income` | `algoId` |
| 加仓 | `POST /grid/adjust-investment` | `algoId` `amt` `allowReinvestProfit` |

`[实测]` 提取利润时如果 `profit=0`，报

```
51347 Exceeds the currently withdrawable profit
```

`[实测]` `adjust-investment` 加 10 USDT 后，详情里 `investment` 从 20 变 30。

**保证金类接口对现货网格是 `unsupported`** `[实测]`：

```
POST /grid/compute-margin-balance  ->  {"code":"3","msg":"Operation not supported"}
```

`compute-margin-balance` / `margin-balance` 只对合约网格有意义。

---

## 3. 现货马丁（`algoOrdType=spot_dca`）

### 3.1 创建

```
POST /api/v5/tradingBot/dca/create
限速 20次/2s，User ID + Instrument ID
```

| 参数 | 类型 | 必须 | 说明 |
|---|---|---|---|
| `instId` | String | 是 | 如 `BTC-USDT` |
| `algoOrdType` | String | 是 | 固定 `spot_dca` |
| `initOrdAmt` | String | 是 | 首单金额 |
| `maxSafetyOrds` | String | 是 | 最大加仓次数，`0` 表示不加仓 |
| `safetyOrdAmt` | String | 条件 | `maxSafetyOrds >= 1` 时必传，每次加仓金额 |
| `pxSteps` | String | 条件 | 跌多少加仓，如 `0.02` = 2% |
| `pxStepsMult` | String | 条件 | 加仓价差倍数，如 `1.5` |
| `volMult` | String | 条件 | 加仓金额倍数，如 `1.5` |
| `tpPct` | String | 是 | 单周期止盈比例，`0.05` = 5% |
| `slPct` | String | 否 | 止损比例 |
| `slMode` | String | 否 | `limit` 限价 / `market` 市价 |
| `triggerParams` | Array | 是 | 见 3.2 |
| `algoClOrdId` | String | 否 | 同样只能字母数字 |
| `tradeQuoteCcy` | String | 否 | 指定计价币 |

`direction` / `lever` / `allowReinvest` / `profitSharingRatio` / `trackingMode` 在现货马丁上
要么无意义要么只适用于合约，传了也可能被忽略。

**加仓金额的实际算法**：第 n 次加仓额 = `safetyOrdAmt × volMult^(n-1)`，
第 n 次的价差 = `pxSteps × pxStepsMult^(n-1)`。官方文档只给了字段说明，这两个公式是从
`volMult` / `pxStepsMult` 的定义推出来的，未逐次实测。

### 3.2 triggerParams：只有启动

| 子字段 | 说明 |
|---|---|
| `triggerAction` | **只能是 `start`** |
| `triggerStrategy` | `instant` 或 `rsi` |
| `triggerCond` | 仅 `rsi` 有效，**实测只接受 `cross_down`** |

`[实测]` 三条失败记录：

```
triggerAction=stop                          -> 51000 Parameter triggerAction error
triggerCond=above / below / cross           -> 51000 Parameter triggerCond error
triggerCond=cross_up                        -> sCode 51000 Parameter triggerCond error
triggerCond=cross_down                      -> code 0，创建成功
```

现货马丁的 RSI 启动只支持"向下跌破阈值时启动"，这与马丁"等跌了再进"的逻辑一致。

**合约马丁反而接受 `cross_up` 和 `cross_down` 两种** `[实测]`：

```
contract_dca cond=cross_up    -> code 0，创建成功
contract_dca cond=cross_down  -> code 0，创建成功
contract_dca cond=above/below/cross -> 51000 Parameter triggerCond error
```

也就是说文档列的五个 `triggerCond` 值，实际只有 `cross_up` / `cross_down` 可用，
且现货马丁仅 `cross_down`、合约马丁两者皆可。

### 3.3 改参数

```
POST /api/v5/tradingBot/dca/amend-order-algo
```

参数**全部必填**，不是增量修改，缺一个就报错：

`algoId` `pxSteps` `pxStepsMult` `volMult` `tpPct` `slPct` `initOrdAmt` `safetyOrdAmt`
`maxSafetyOrds` `reserveFunds` `triggerParams`

`[实测]` 把 `tpPct` 从 5% 改 4%：接口返回 `code 0`，但**当前周期止盈价不变**，
`cycle-list` 里 `tpPx` 仍是按 5% 算的 `64376.6`（均价 61311.05 × 1.05）。
改动从**下一个周期**开始生效。

### 3.4 让当前周期立刻改止盈价

```
POST /api/v5/tradingBot/dca/settings/take-profit
```

| 参数 | 必须 | 说明 |
|---|---|---|
| `algoId` | 是 | |
| `algoOrdType` | 是 | 文档写仅 `contract_dca`，**但 `spot_dca` 实测也接受** `[实测]` |
| `tpPrice` | 是 | 直接给止盈价 |

`[实测]` 现货马丁传 `tpPrice=63000`，`code 0`，随后 `cycle-list` 的 `tpPx` 立刻变 63000。
这是修改**当前周期**止盈价的唯一途径。

搭配的另一个接口是复投设置，**只对合约马丁有效** `[实测]`：

```
POST /api/v5/tradingBot/dca/settings/reinvestment
body: {"algoId":"...","algoOrdType":"contract_dca","allowReinvest":true}
```

给 `spot_dca` 传这个接口报 `51000 Parameter algoOrdType error`，现货马丁的 `allowReinvest`
在创建时也是无效字段。

### 3.5 停止

```
POST /api/v5/tradingBot/dca/stop
```

| 参数 | 必须 | 说明 |
|---|---|---|
| `algoId` | 是 | |
| `algoOrdType` | 是 | |
| `stopType` | 是 | `1` 停止并卖出币 / `2` 停止但不卖 |

注意**马丁的 stop 是单个对象，网格的 stop 是数组**，两者不通用。

### 3.6 查询

| 用途 | 请求 | 必须参数 |
|---|---|---|
| 进行中 | `GET /dca/ongoing-list` | `algoOrdType` |
| 历史 | `GET /dca/history-list` | `algoOrdType` |
| 持仓 | `GET /dca/position-details` | `algoId` + `algoOrdType` |
| 周期列表 | `GET /dca/cycle-list` | `algoId` + `algoOrdType` |
| 子订单 | `GET /dca/orders` | `algoId` + `algoOrdType` + **`cycleId` 必传** `[实测]` |

`[实测]` `dca/orders` 不传 `cycleId` 报 `51000 Parameter cycleId error`。
要先从 `cycle-list` 拿到 `cycleId`（首周期通常是 `"1"`）。

**`position-details` 的关键字段**

| 字段 | 含义 |
|---|---|
| `avgPx` | 持仓均价 |
| `initPx` | 首单价格 |
| `tpPx` | 当前止盈价 |
| `slPx` | 当前止损价 |
| `sz` / `quoteSz` | 成交量 / 成交额 |
| `upl` | 浮动盈亏 |
| `fee` | 手续费 |
| `fillSafetyOrds` | 已触发的自动加仓次数 |
| `fillManualOrds` | 手动加仓次数 |
| `notionalUsd` | 名义价值（合约） |
| `liqPx` | 强平价（合约） |

**`cycle-list` 的关键字段**：`cycleId` `cycleStatus`（`running` 等）`avgPx` `tpPx`
`startTime` `endTime` `realizedPnl` `fee` `currentCycle`。

**`ongoing-list` 的字段与创建参数同名**，可以直接对照确认自己传的值有没有生效：
`maxSafetyOrds` `safetyOrdAmt` `pxSteps` `pxStepsMult` `volMult` `reserveFunds`
`allowReinvest` `investmentAmt` `totalPnl` `pnlRatio`。

注意 `ongoing-list` 里的 `tpPct` 在实测中返回 `null`，读止盈要看 `cycle-list.tpPx` 或
`position-details.tpPx`，不要指望从列表读百分比。

### 3.7 手动加仓与保证金

```
POST /api/v5/tradingBot/dca/orders/manual-buy
body: {"algoId":"...","algoOrdType":"spot_dca","price":"...","amt":"..."}
```

可选 `ordType`（`limit`/`market`）与 `tradeQuoteCcy`，仅 `spot_dca`。

保证金加减（文档标仅合约）：

```
POST /api/v5/tradingBot/dca/margin/add     body: {"algoId":"...","amt":"..."}
POST /api/v5/tradingBot/dca/margin/reduce  body: {"algoId":"...","amt":"..."}
```

---

## 4. 公共端点（免签名，可直接用）

这三个不需要 API key，限速也更松，适合做参数预检。

| 用途 | 请求 | 必须参数 |
|---|---|---|
| 最小投入 | `POST /grid/min-investment` | `instId` `algoOrdType` `maxPx` `minPx` `gridNum` `runType` |
| 最大网格数 | `GET /grid/grid-quantity` | `instId` `runType` `algoOrdType` `maxPx` `minPx` |
| 智能回测 | `GET /grid/ai-param` | `algoOrdType` `instId`，可选 `direction` `duration` |

`[实测]` 三条真实返回：

```
POST /grid/min-investment  BTC-USDT 58000–65000 10格
  -> minInvestmentData: [{amt:"12.3", ccy:"USDT"}, {amt:"0.00019787", ccy:"BTC"}]

GET /grid/grid-quantity  BTC-USDT maxPx=65000 minPx=58000 runType=1
  -> maxGridQty: "43"

GET /grid/ai-param  grid BTC-USDT duration=7D
  -> gridNum=77 minPx=49349.4 maxPx=72392.3 runType=1
     annualizedRate=0.3326 minInvestment=91.8 ccy=USDT
```

`minInvestmentData` **可能返回两个币种**（计价币和交易币），因为现货网格可以用任一边投入。
`ai-param` 的 `duration`：现货网格 `7D` / `30D` / `180D`，合约网格 `7D` / `14D` / `30D`。

`min-investment` 也接受 `investmentType`（`quote`/`base`/`dual`）和 `triggerStrategy`，
用于更精确地算不同投入方式的门槛。

---

## 5. 合约版差异速查

这里只列与现货不同的地方，其余字段两边一致。

| 维度 | 现货网格 `grid` | 合约网格 `contract_grid` |
|---|---|---|
| 资金参数 | `quoteSz` 或 `baseSz` | `sz`（USDT 保证金，必填） |
| 方向 | 无 | `direction`：`long`/`short`/`neutral`（必填） |
| 杠杆 | **无此参数** | `lever`（必填） |
| 底仓 | 无 | `basePos`，默认 `false`，中性网格忽略 |
| 止盈止损 | `tpTriggerPx`/`slTriggerPx` 价格 | 价格版 + `tpRatio`/`slRatio` 比率版 |
| 保证金操作 | `unsupported` | `compute-margin-balance` / `margin-balance` 可用 |
| 持仓查询 | 无 | `GET /grid/positions` |
| 平仓 | 无 | `POST /grid/close-position` |
| 停止类型 | `1` 卖币 / `2` 不卖 | `1` 市价全平 / `2` 停止不平仓 |

合约网格 `close-position` 只能对 `no_close_position` 状态的机器人用：

```
body: {"algoId":"...","mktClose":true}              市价全平
body: {"algoId":"...","mktClose":false,"sz":"...","px":"..."}  部分平仓，sz 单位是张
```

有未成交的平仓单时用 `POST /grid/cancel-close-order` 撤，body `{"algoId":"...","ordId":"..."}`。

合约马丁与现货马丁的差异：

| 维度 | `spot_dca` | `contract_dca` |
|---|---|---|
| `direction` | 忽略 | `long`/`short`，必填 |
| `lever` | 忽略 | 必填 |
| `triggerStrategy` | `instant`/`rsi` | `instant`/`price`/`rsi`（多一个价格触发） |
| `triggerCond` | 实测仅 `cross_down` | 实测 `cross_up` 与 `cross_down` 都可用，`above`/`below`/`cross` 报错 |
| `allowReinvest` | 无效字段，`settings/reinvestment` 也拒绝 | 默认 `true`，且可用该接口修改 |
| `triggerPx` | 不支持 | 支持（`price` 策略时） |

---

## 6. 错误码与处置

| code | 消息 | 原因 / 处置 |
|---|---|---|
| `50103` | `Request header OK-ACCESS-KEY can not be empty` | 没带签名头。也说明这个端点确实需要鉴权 |
| `51000` | `Parameter algoClOrdId error` | 自定义 ID 含非法字符（连字符不行） |
| `51000` | `Parameter triggerAction error` | 马丁不接受 `stop` |
| `51000` | `Parameter triggerCond error` | 马丁只接受 `cross_down` |
| `51000` | `Parameter cycleId error` | `dca/orders` 缺 `cycleId` |
| `51000` | `Parameter type error` | `grid/sub-orders` 的 `type` 传了数字 |
| `51339` | `Stop condition editing isn't available for now` | 停止条件不能改，只能重建 |
| `51347` | `Exceeds the currently withdrawable profit` | `profit=0` 时不能提取 |
| `51391` | `Trigger price should be higher than the SL price` | `triggerPx` 必须高于 `slTriggerPx` |
| `51291` | `The bot doesn't exist or has already stopped` | 已停止的再停 |
| `55186` | `Due to market fluctuations, your investment amount is too large...` | 改区间要补钱，`data` 里有 `requiredTopupAmount` |
| `3` | `Operation not supported` | 该市场没这个功能，如现货网格调保证金接口 |

返回结构一律是 `{"code","msg","data"}`。**注意 `code` 与 `data[].sCode` 要分开看**：
批量或部分失败时 `code` 可能是 `"1"` 而单个条目的 `sCode` 给出真实原因。

---

## 7. 完整可跑示例

以下都是实调通过的参数组合，直接改金额就能用。

### 7.1 现货网格（等差，带止盈止损 + RSI 停止）

```python
POST /api/v5/tradingBot/grid/order-algo
{
  "instId": "BTC-USDT",
  "algoOrdType": "grid",
  "maxPx": "65000",
  "minPx": "58000",
  "gridNum": "10",
  "runType": "1",
  "quoteSz": "50",
  "tpTriggerPx": "66000",
  "slTriggerPx": "56000",
  "algoClOrdId": "spg20261123",
  "triggerParams": [
    {"triggerAction": "stop", "triggerStrategy": "price",
     "triggerPx": "57500", "stopType": "2"},
    {"triggerAction": "stop", "triggerStrategy": "rsi",
     "timeframe": "15m", "thold": "70",
     "triggerCond": "cross_up", "timePeriod": "14", "stopType": "2"}
  ]
}
```

### 7.2 现货网格（等比，RSI 启动 + 只停不卖）

```python
{
  "instId": "ETH-USDT", "algoOrdType": "grid",
  "maxPx": "1850", "minPx": "1600", "gridNum": "6",
  "runType": "2", "quoteSz": "20", "algoClOrdId": "doctest1123",
  "triggerParams": [
    {"triggerAction": "start", "triggerStrategy": "rsi",
     "timeframe": "15m", "thold": "35",
     "triggerCond": "cross_down", "timePeriod": "14"},
    {"triggerAction": "stop", "triggerStrategy": "price",
     "triggerPx": "1550", "stopType": "2"}
  ]
}
```

启动前 `state=pending_signal`，等信号或调 `order-instant-trigger` 强制启动。

### 7.3 合约网格

```python
{
  "instId": "ETH-USDT-SWAP", "algoOrdType": "contract_grid",
  "maxPx": "1850", "minPx": "1600", "gridNum": "10", "runType": "1",
  "sz": "50", "direction": "long", "lever": "2", "basePos": true,
  "tpRatio": "0.15", "slRatio": "0.10", "algoClOrdId": "ctg20261123"
}
```

### 7.4 现货马丁

```python
POST /api/v5/tradingBot/dca/create
{
  "instId": "BTC-USDT", "algoOrdType": "spot_dca",
  "initOrdAmt": "50", "maxSafetyOrds": "3",
  "safetyOrdAmt": "30", "pxSteps": "0.02",
  "pxStepsMult": "1.5", "volMult": "1.5",
  "tpPct": "0.05", "slPct": "0.15", "slMode": "market",
  "algoClOrdId": "spd20261123",
  "triggerParams": [{"triggerAction": "start", "triggerStrategy": "instant"}]
}
```

### 7.5 合约马丁（RSI 启动）

```python
{
  "instId": "ETH-USDT-SWAP", "algoOrdType": "contract_dca",
  "direction": "long", "lever": "2",
  "initOrdAmt": "50", "maxSafetyOrds": "3",
  "safetyOrdAmt": "30", "pxSteps": "0.02",
  "pxStepsMult": "1.5", "volMult": "1.5",
  "tpPct": "0.05", "slPct": "0.15", "slMode": "market",
  "allowReinvest": true, "algoClOrdId": "ctd20261123",
  "triggerParams": [
    {"triggerAction": "start", "triggerStrategy": "rsi",
     "timeframe": "15m", "thold": "30",
     "triggerCond": "cross_down", "timePeriod": "14"}
  ]
}
```

### 7.6 日常运维片段

```python
# 列进行中
GET /api/v5/tradingBot/grid/orders-algo-pending?algoOrdType=grid
GET /api/v5/tradingBot/dca/ongoing-list?algoOrdType=spot_dca

# 看单个详情（判断是否停止看 state + triggerTime + cancelType）
GET /api/v5/tradingBot/grid/orders-algo-details?algoOrdType=grid&algoId=xxx

# 看已成交的子单
GET /api/v5/tradingBot/grid/sub-orders?algoOrdType=grid&algoId=xxx&type=filled

# 停止现货网格并卖币
POST /api/v5/tradingBot/grid/stop-order-algo
[{"algoId":"xxx","instId":"BTC-USDT","algoOrdType":"grid","stopType":"1"}]

# 停止现货马丁并卖出
POST /api/v5/tradingBot/dca/stop
{"algoId":"xxx","algoOrdType":"spot_dca","stopType":"1"}
```

---

## 8. 与自建 gridbot 的边界

| 维度 | OKX 原生 | 本仓库 `gridbot/` |
|---|---|---|
| 现货杠杆网格 | 做不到（无借币字段） | 走 quick-margin 真借币 |
| 网格形态 | 等差 / 等比 | 任意档位 |
| 加仓曲线 | 线性倍数（`pxStepsMult`/`volMult`） | 任意 |
| 常驻 | 交易所侧，断网不停 | 需自己保活 |
| 风控 | 固定百分比 + RSI | 可接 ATR、regime |
| 成交明细 | 周期/子单口径较粗 | 本地库完整 |

要用原生机器人就接受它的参数形状；要自由形态就自己实现。两者可以并存，
但同一个 `instId` 上同时跑原生网格和自建网格会互相吃单，需要分开标的或用子账户。

---

## 9. 未验证项（用前自己确认）

- `pxSteps × pxStepsMult^(n-1)` 与 `safetyOrdAmt × volMult^(n-1)` 的实际加仓序列：
  公式是按字段定义推的，未等真实加仓触发核对。
- `delaySeconds` 的实际行为：`[实测]` 值被原样存下（`delaySeconds:"30"`），
  但没有等一场真实触发去核对"是否真的晚 30 秒执行"。
- `grid/copy-order-algo`（网格跟单）与 `profitSharingRatio` 分润链路：涉及带单资质，未测。
- 实盘与模拟盘的参数门槛是否一致：全部测试在 demo 完成。
- `triggerCond` 在**网格**上五个值是否都能触发：只实测了 `cross_down` 真触发、
  `above` 真触发，`cross_up` / `below` / `cross` 仅确认被接受，未等触发。
