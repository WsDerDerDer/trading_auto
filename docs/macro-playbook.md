# 宏观 / 时政分析（macro playbook）

本文件是本仓库的宏观分析规范，工具全部来自 MCP 服务 `exchange-data`。

核心四件套：

| 工具 | 作用 |
|---|---|
| `ex_macro_regime` | 行情侧：从横截面结构读出市场处于什么状态 |
| `ex_news_search` | 叙事侧：搜新闻标题，找「为什么」 |
| `ex_econ_calendar` | 前瞻侧：本周事件（议息/CPI/非农），看「接下来会发生什么」 |
| `ex_verify_narrative` | **对撞**：检验叙事有没有行情支撑 |

技术面（2026-11-22 内化进本仓库，原属 `trading-desk`）：

| 工具 | 作用 |
|---|---|
| `ex_technicals` | 技术读数：趋势/动量/波动/量能/结构位，默认只用已收盘 bar |

判据的原始依据与实测踩坑见 `docs/lessons.md`。

## 0. 这个工具链解决什么问题

宏观分析最常见的三种错误：

1. **把板块轮动误判成系统性崩盘**（或反过来），于是仓位方向对、节奏全错。
2. **把读到的新闻当成市场已定价的事实**。新闻说得再吓人，如果横截面没有同步反应，
   那就是市场还没信、或者叙事是错的。
3. **只看行情不看叙事**，于是把「为什么跌」猜错，操作方向也跟着错。

第 3 条是最贵的。真实案例（2026-11-20）：

- 行情读数：黄金 -4.35% 跌得比风险资产 -3.51% 更深 → 判为 `liquidity_squeeze`（挤兑）
- 新闻一搜：**Fed 转鹰**（Waller 提 0.5 个基点加息）+ **11/18 FOMC 纪要显示多数官员
  预期继续加息** + AI 交易估值崩塌
- 真实机制是**折现率冲击**，不是挤兑

两者操作完全相反：

| | 流动性挤兑 | 折现率冲击 |
|---|---|---|
| 卖出动机 | 补保证金，被迫卖一切 | 无风险利率上行，重估久期 |
| 黄金 | 同跌（被卖掉换现金） | 同跌（零息资产被折现） |
| 银行股 | 跌更狠（信用端先坏） | 相对抗跌（息差改善） |
| 结论 | 无资产可避险，**清仓避险资产** | 结构性调整，**不必清仓避险资产** |

同一个「黄金与股票同跌」的表象，结论相反。**光看行情会得出错的结论。**
这就是为什么必须搜新闻，也必须做对撞校验。

## 1. 标准流程（四步，缺一不可）

```
① ex_macro_regime()                    行情：regime、广度、拥挤度、传导链
② ex_news_search(preset=...)           叙事：为什么？多个 preset 各搜一轮
③ ex_econ_calendar(impact="High")      前瞻：本周哪些事件能改变状态
④ ex_verify_narrative(headlines, ①)    对撞：叙事与行情是否自洽
```

### ① 行情侧

```
ex_macro_regime(
    baskets=None,          # None = 全部六个篮子
    timeframe="1d",
    limit=120,             # 取多少根 K 线算回撤与相关性
    lookback=1,            # 1=当日，5=近一周，20=近一月
    include_funding=True,  # 关掉提速，但失去杠杆拥挤度
)
```

耗时：全部篮子约 8 秒（24 标的 × K 线 + 资金费）。只要一个篮子约 2 秒。

### ② 叙事侧

```
ex_news_search(preset="fed")          # 货币政策
ex_news_search(preset="gold")         # 黄金/美元
ex_news_search(preset="ai_trade")     # AI 估值
ex_news_search(preset="crypto")       # 加密
ex_news_search(preset="us_equities")  # 美股大盘
ex_news_search(preset="oil")          # 原油
ex_news_search(preset="geopolitics")  # 地缘
ex_news_search(preset="semis")        # 半导体
ex_news_search(preset="china")        # 中国
ex_news_search(query="...")           # 自由查询，建议 include_feeds=False
```

**至少搜 3 个 preset**，只搜一个会得到片面的因果。`locale="cn"` 可搜中文源。

局限要记住：只返回标题，**没有正文**。标题只能判断「有没有这件事」，
要引用具体数字必须打开 `link` 核对原文。

### ③ 前瞻侧

```
ex_econ_calendar(impact="High", country="USD", limit=40)
```

给出本周事件的日期/时间/重要度/实际值/预期值，并算 `surprise = actual - forecast`。
**这是行情和新闻都给不了的信息**：还没发生的事。

### ④ 对撞（最关键的一步）

```
ex_verify_narrative(headlines=<②的 items>, macro_result=<①的返回值>)
```

输出 `verdict`：

- `narrative_consistent_with_price` — 叙事与行情完全自洽，可写入报告
- `narrative_conflicts_with_price` — 有判据冲突。**冲突本身是信息**：
  要么市场还没定价该叙事，要么叙事是错的（或标题党）
- `unverified` — 只给了新闻没给行情，未校验
- `no_known_mechanism` — 标题未命中任何已知机制，不要强行套框架

## 2. 篮子（按「对流动性的敏感度」分组，不按行业）
| 篮子 | 成员 | 它回答什么 |
|---|---|---|
| `risk_high_beta` | BTC ETH SOL SOXL TQQQ MSTR COIN | 流动性收缩时最先被卖的是谁 |
| `equity_core` | QQQ NVDA MSFT AAPL GOOGL META | 机构底仓，代表真实配置意愿 |
| `funding_stress` | GS JPM | 融资端。跌得比科技还狠 = 信用问题 |
| `haven` | XAU GDX | 传统避险。与风险资产同跌 = 避险失效 |
| `commodity` | CL COPPER NATGAS | 需求侧定价 |
| `intl_equity` | EWJ EWY EWZ IWM | 全球性还是美国局部 |

**QQQ 是纳指大盘的场内代理**（TRADIFI 永续，锚定 QQQ 现货指数），
配套 `TQQQ`（3x 多）、`SQQQ`（-3x）、`IWM`（罗素 2000）。
QQQ 稳而 SOXL 崩 = 板块问题；两者同步跌 = 系统性。

同一标的不出现在两个篮子（有测试守着），否则广度会被重复加权。

## 3. 五个行情读数怎么用

### 3.1 `breadth` — 系统性还是轮动

```
down_ratio >= 0.75 且 median_change_pct <= -2.0   → 普跌
stdev / |median| <= 1.2                            → 一齐跌（离散度低）= 系统性
stdev / |median| >= 1.5                            → 分化式普跌
```

**最关键的一条**：系统性事件里所有资产同向、离散度低；轮动里有涨有跌、离散度高。
「跌得多」不等于「系统性」，「跌得齐」才是。

### 3.2 `flight_to_quality` — 避险还有没有用

`haven_median_pct - risk_median_pct`：

- `>= 0` → 避险有效，常规风险偏好切换。
- `< 0` → 避险失效。但**必须再分**：是折现率冲击还是流动性挤兑（看下面 3.3）。

### 3.3 `liquidity_stress` — 区分折现率冲击与挤兑（核心判别器）

比较 `funding_stress`（GS/JPM）与 `equity_core`（QQQ/NVDA...）的中位跌幅：

| 金融股相对表现 | 机制 | regime | 操作 |
|---|---|---|---|
| **跌得更狠** | 信用端先坏 | `liquidity_squeeze` | 清仓避险资产，持现金 |
| **相对抗跌** | 息差改善 | `rate_shock` | 不必清仓避险资产 |
| 缺数据 | 无法区分 | 保持 `risk_off_*` | 不下结论，去搜新闻 |

**这是 2026-11-20 一次真实误判换来的判别器**。当时仅凭「黄金与股票同跌」
就判成挤兑，而当日 GS/JPM -2.57% 优于科技核心 -3.59%，是加息冲击的指纹。

### 3.4 `leverage_crowding` — 谁还在扛单

- `still_paying_longs`：**下跌中仍付高额正资金费**（年化 >5%）的标的。
  这是多头没投降的证据，也是下一段下跌的燃料。名单越长，底越远。
- `capitulated_longs`：资金费深度为负（年化 <-5%），多头已投降。

**判顶判底看这个，不看价格。** 价格新低但资金费还是正的 = 还有人在接刀。

投降有顺序：**加密先、美股和黄金后**。所以聚合拥挤度时必须把加密单独看，
否则会把「股票端还在扛单」读成「已出清」——`verify_narrative` 的
`equity_funding_negative` 只统计非加密篮子，就是为此。

### 3.5 `cross_asset_corr` — 是不是同一个因子

`QQQ_vs_XAU` 是核心：`> 0.2` 同一流动性因子（避险失效）；`< -0.2` 避险关系正常。

### 3.6 `drawdown_onset` — 起点在哪天，谁先被折现

**这是最容易漏掉、也最容易被骂「分析不全面」的一节。** 只报「跌了多少」不报
「哪天开始跌」，等于没回答因果。

`drawdown_onset.ladder` 是每个标的在最近 `ONSET_WINDOW_BARS`（120 根 ≈6 个月）
内的峰值日期，按日期排序。**阶梯的形状比日期本身重要**：

| 阶梯形状 | 机制 | 说明 |
|---|---|---|
| 高贝塔先见顶、科技核心后见顶 | 长端折现率先打久期 | 加息周期典型形状 |
| 金融股先见顶（早于科技核心） | 信用端先于盈利端定价 | 与纯估值下杀不同 |
| 全部同一天见顶 | 单一事件冲击 | 不是渐进折现 |
| 峰值横跨 ≥3 个日期 | 逐层折现 | 不是一次性崩盘 |

`reading` 字段已经把形状翻译成结论，直接引用。三个必须知道的坑（都有测试守着）：

1. **窗口不能太大**。实测把窗口放到 400 根，会把 2025-10 的加密顶部和 2026-10
   的股票顶部混进同一阶梯，算出「起点横跨 20 个日期」的假结论。
2. **峰值贴着窗口起点会截断**。此时 `truncated=True`，`peak_date` 不可信。
   实测 SOXL 用 150 根算出峰值 6/30，扩到 400 根才是真实的 6/22。
3. **用篮子内中位数，不用最早那个成员**。实测 GOOGL 在 2026-08-05 单独见顶，
   而 QQQ/NVDA 到 10-06 才见顶；取最早值会得出「科技核心先于高贝塔见顶」——
   那是离群值，不是篮子形态。

`excluded_flat` 列出回撤 <5% 的标的，它们没参与这轮下跌，峰值日期是噪声。

**写报告时必须给起点**：`first_peak` / `last_peak` / `reading` 三个字段直接引用，
不要只写「近半个月科技股大跌」。

## 4. 叙事校验的五个机制

`verify_narrative` 内置机制库，每个机制有自己的「行情指纹」：

| 机制 | 关键特征 | 黄金 | 金融股 | 股票端资金费 |
|---|---|---|---|---|
| `discount_rate_shock` 加息/鹰派 | 利率上行折现 | 跌 | 抗跌 | 未转负 |
| `liquidity_squeeze` 挤兑 | 被迫卖 / 信用紧 | 跌 | 跌更狠 | 转负 |
| `ai_valuation_reset` AI 重定价 | 杀久期最长 | **不跌** | 抗跌 | 未转负 |
| `recession_demand` 衰退 | 需求走弱 | **涨** | 先跌 | 转负 |
| `geopolitical` 地缘 | 供给/避险 | **涨** | 抗跌 | 未转负 |

三个判别器全部来自 `macro_regime` 已有读数，不需要额外取数：
`haven_down`、`financials_lead_down`、`equity_funding_negative`。

**关键词用词边界匹配**（`war` 不会命中 `award`/`software`/`warehouse`），
中文用子串。这条有回归测试守着。

## 5. 两个口径：closed 与 live

```
breadth        basis="closed"                      只用已收盘 K 线
breadth_live   basis="live_including_unclosed_bar" 含当前未收盘 bar
```

**默认看 `breadth`（closed）**。未收盘 bar 还在变，拿它当收盘信号会误判
（实测：盘中 SOXL 显示 -13%，收盘后才是 -29%）。

要描述「此刻正在发生什么」时才看 `breadth_live`。
两者 regime 不一致 = 今天这根 bar 正在改变市场状态。

## 6. regime 标签

| 标签 | 含义 | 操作含义 |
|---|---|---|
| `risk_off_systemic` | 广度 + 低离散度 | 系统性抛售，减仓不加仓 |
| `risk_off_broad` | 广度高但分化大 | 普跌但有结构亮点，找相对强势 |
| `risk_off_mild` | 下跌略占多数 | 常规回调 |
| `liquidity_squeeze` | risk_off + 避险失效 + 金融股领跌 | 保证金追缴，卖一切换现金 |
| `rate_shock` | risk_off + 避险失效 + 金融股抗跌 | 折现率冲击，不必清仓避险资产 |
| `risk_on` | 多数上涨 | — |
| `mixed` | 涨跌参半 | 证据不足，不下强判断 |

`liquidity_squeeze` 与 `rate_shock` 的区分是本工具最重要的判断。

## 7. 企稳信号清单（每份报告都要给）

| 信号 | 判据 | 为什么 |
|---|---|---|
| 日线放量止跌 | 长下影/吞没 + 成交额高于 20 日均值 | 抛压被吸收 |
| 资金费转负 | `ex_funding` 年化 < -10% | 多头已付钱离场 |
| 散户多空比回落 | `ex_long_short` 全局账户比 < 2 | 拥挤度出清 |
| 大户持仓比 < 1 | `top_position_ratio` 空头占优 | 聪明钱不再扛多 |
| 避险回升 | XAU 与 QQQ 相关性转负 | flight-to-quality 恢复 |
| 振幅收敛 | 日振幅 < 3% | 波动率见顶 |

**六项全绿才谈反转；部分满足只算反弹。** 特殊情形：如果是 `rate_shock`，
加密的资金费转负**不算**股票端的企稳信号——投降顺序是加密先、股票后。

## 8. 数据口径陷阱

1. **`change_pct` vs `change_pct_live`**：前者只算已收盘 bar。
   引用后者必须写明「盘中」。
2. **资金费结算间隔不是恒定 8h**。看 `funding_interval_hours`：
   XAU 是 4h，BTC/ETH/SOL/QQQ/SOXL 是 8h。年化已按真实间隔折算。
3. **新闻只有标题，没有正文**。标题可判断事件是否存在，细节必须打开原文核对。
   转载与标题党普遍，**同一事件多源出现才可信**。
4. **事件日历只覆盖本周**，且 `date`/`time` 无时区标注（按源站本地时间理解）。
   历史事件用 `news_search` 回溯。
5. **ForexFactory 限流很硬**（约每分钟数次就 429）。本工具内部有 10 分钟 TTL 缓存，
   但不要在同一分钟反复调用。
6. **`failed` 列表**：个别标的取数失败不影响整体，但报告里要说明样本缺了谁。
7. **OI 名义额随价格缩水**，跨日比较看币数口径（`oi_base`），不看 `oi_quote`。
8. **美股标的只在币安 TRADIFI 永续上**，夜间/周末流动性低，价格信号可信但深度不可依赖。

## 9. 不要做的事

- **不要只跑行情就下宏观结论**。必须搜新闻并做对撞——这是本 playbook 的第 0 节教训。
- **不要只搜一个 preset 就当因果找全了**。至少三个，且要包含反向假设。
- **不要用未收盘 bar 算收盘信号**。
- **不要假定「黄金必然避险」**。它会在挤兑里跟跌，在加息里被折现——
  但两者后续走势完全不同，必须靠金融股表现区分。
- **不要把反弹当反转**。除非企稳清单全绿。
- **不要编造宏观事件**。没搜到的就不要写。写「据 X 报道」比写「因为美联储降息」安全。
- **不要给单一方向的目标价**。给场景 + 触发条件 + 失效条件。
- **不要忽略 `narrative_conflicts_with_price`**。冲突往往是最有价值的信号。
