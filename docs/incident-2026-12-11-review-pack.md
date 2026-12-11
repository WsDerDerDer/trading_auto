# 复查包：虚拟子账本漂移（SOXL / BBSS_C1，2026-12-11）

> 供第三方 agent 复查。包含：事件、现场、根因、补丁、人工处置、验证证据、可疑点。
> 代码基线：`43d46b7` → 修复后 `907e0b2`（`main`）。
> 环境：`/opt/trading_auto`，进程 `exbot multi-watch`，systemd 单元 `exbot.service`。
> 本文所有时间除特别标注外为 **UTC**（CST = UTC+8）。

---

## 1. 一句话摘要

同一策略（BBSS_C1）在已有 0.77 空仓时又开了一笔 0.95 空单；成交后账本写入被「intent 归属守卫」静默跳过，账本停在 -0.77 而交易所变成 -1.72；对账发现 0.95 漂移后按设计自动暂停账号。

**不是下单失败，不是交易所拒单，是「持仓检测失效 + 账本静默丢写」的组合缺陷。**

---

## 2. 告警原文与现场

```
⏸️ 系统已暂停｜[LIVE] 虚拟子账本与交易所仓位漂移，已自动暂停执行
📌 [bn_sub_trackc] · SOXL
原因：virtual_ledger_drift:oneway_net_drift: virtual=-0.77 vs exchange=-1.72 (diff=0.95 > 0.01)
ok: False   auto_paused: True   hedge_mode: False
virtual_short_qty: 0.77   exchange_short_qty: 1.72
net_drift: 0.95   amount_step: 0.01
```

现场（2026-12-11 03:05）：

| 项 | 值 |
|---|---|
| 持仓 | short 1.72 @ 30.4538372093（cross，lev=1，强平价 85.07） |
| 账本 | `BBSS_C1 = -0.77`，`entry 30.73`，`intent_id=...1796936400000` |
| intent 表 | 两条同时 `active`：`...1796936400000`（0.77）、`...1796947200000`（0.95） |
| 交易所挂单 | 2 张条件单 SL（0.95@32.41、0.77@33.73）+ 2 张 reduceOnly TP（24.21、23.71） |
| 持仓模式 | `dualSidePosition=false`（单向），`marginType=cross` |

**仓位自始至终有止损**，这一点早期被误判（见 §9.1）。

---

## 3. 时间线

| UTC | CST | 事件 |
|---|---|---|
| 12-10 21:30:03 | 12-11 05:30 | intent `...1796936400000` 生成（0.77，plan entry 30.71，SL 33.73，TP 23.71） |
| 12-10 21:30:33 | 05:30 | 成交 0.77 @30.73，SL/TP 挂出，账本写入 `-0.77` |
| 12-11 00:30–00:55 | 08:30–08:55 | 多次 `prepare_margin 失败 -4067`（旧版本噪声，见 §9.4） |
| 00:57:31 | 08:57 | **intent `...1796947200000` 生成**（plan 0.96，entry 29.94，SL 32.41，TP 24.21） |
| 00:57:36 | 08:57 | 账本被 `save()` 一次，内容仍是旧仓 `-0.77`（mtime 证明） |
| 00:59:24 | 08:59 | 新单成交 **0.95 @30.23**；SL/TP 挂出；**账本未写入** |
| 01:09:05 | 09:09 | 对账 `net_drift=0.95` → `runner.pause("virtual_ledger_drift")` → Telegram 告警 |
| 02:55:07 | 10:55 | 复核仍暂停（drift 未消） |
| 03:46:35 | 11:46 | 部署 `907e0b2` 并重启（本次修复） |
| 03:46:55 | 11:46 | 人工状态归并：旧 intent → closed，新 intent 接管 1.72，账本改 -1.72 |
| 03:47:24 | 11:47 | 首次扫盘（此时 DB 里 filled 仍被重算为 0.95，见 §7.3） |
| 03:48:38 | 11:48 | 补入旧入场单号后，`filled_qty` 重算为 **1.72**，`avg=30.4538` |
| 03:48:40 | 11:48 | `orphan_position_resolved`（1.72 vs 1.72，漂移归零） |

注：08:40–09:09（CST）共 5 次重启，journald 全是人工 `Stopping → Stopped → Started`，**不是崩溃循环**。

---

## 4. 直接原因链（现象层）

1. 00:57:31，30m 收盘后 BBSS_C1 产出同向（short）信号。扫描器认为账户是空仓，于是生成新意图。
2. 00:59:24 新单成交 0.95，交易所净空变为 1.72。
3. 成交处理调用 `_sync_virtual_ledger_open()`，其中 `pos.intent_id`（旧单）≠ `rec.intent_id`（新单）→ 函数直接 `return`，账本没写。
4. 01:09:05 周期对账 `reconcile_with_exchange()` 比较账本 -0.77 与交易所 -1.72，差值 0.95 > `amount_step` 0.01 → `auto_paused=True` → `runner.pause()`。

---

## 5. 代码级根因

### D1（主因）持仓发现被「持仓评估能力」门控

```python
# src/exbot/strategy_scanner.py:327
self._supports_open_pos_eval: bool = hasattr(self._factory, "evaluate_open_position")

# src/exbot/strategy_scanner.py:2224-2229（修复前）
open_pos: Optional[Any] = None
if self._supports_open_pos_eval:                      # False → 整段跳过
    open_pos, active_intent_id = self._resolve_open_strategy_position(runner, strat_key)
```

`_resolve_open_strategy_position()` 内部包含两道防线，全部被跳过：

- `strategy_scanner.py:1886-1890`：账本 `pos.is_open` → 直接返回该持仓（**本次本该在这里拦下**）
- `strategy_scanner.py:1896-1937`：store 中仍存在 ACTIVE/ENTERING 意图时，用 intent 合成持仓兜底

随后：

- `strategy_scanner.py:2334`：`if cur_open >= runner.policy.max_open_positions and open_pos is None` —— `cur_open=1 < 3`，放行
- `strategy_scanner.py:2453 / 2477`：新开仓前置条件均以 `open_pos is None` 为前提，恒成立
- `strategy_scanner.py:2860 / 2869`：`evaluate_open_position` 处置分支不会进入

**能力矩阵（实测 `hasattr`）**

| 策略 | evaluate_open_position |
|---|---|
| Regime_Breakout_OI_Trend（RBOT） | ❌ |
| Dual_Mode_Regime_Router | ❌ |
| Bear_BounceShort_30m | ❌ |
| BBSS_C1_4hEMA50_Gate | ❌ |
| MTF_SR_Flow_Reversal | ❌ |
| BMOM_B2_Session_ORB_1h | ✅（`soxl_bull_orb.py:464`） |
| BTC 3 个 / ETH 7 个策略 | ✅ |

结论：**通用缺陷**，SOXL 6 个策略中 5 个中招；BTC/ETH 因为都实现了该接口，长期掩盖了问题。

### D2（放大器）账本写入静默丢弃

```python
# src/exbot/runner.py:693-697（修复前）
pos = self.virtual_ledger.get_position(sid)
if pos.intent_id not in (None, rec.intent_id):
    return          # 无日志、无告警、无事件
```

`record_fill()` 本身支持同向加权合并（`virtual_ledger.py:349-359`），但根本走不到。

后果：一次「多开一层」被升级为「账本与实盘失配 → 整账号暂停」。

### D3 缺策略级单仓互斥

`max_open_positions: 3` 是**账号级**配额（`configs/local/accounts.yaml`）。策略级没有「同策略仅一条非终态 intent」约束，`open_pos=None` 时同一策略可反复叠加，直到占满账号配额。本次 BBSS 占掉 2/3。

### D4 positionSide 与持仓模式不同步（附带，非本次主因）

```python
# src/exexec/exchanges/binance.py:495-497
if position_side:
    params["positionSide"] = str(position_side).strip().upper()   # 不看 self._hedge_mode

# src/exbot/planner.py:307-317
def _resolve_order_position_side(intent, *, hedge_mode: bool = False):
    raw_ps = getattr(intent, "position_side", None)
    if raw_ps is not None and str(raw_ps).strip():
        return str(raw_ps).strip().upper()      # 单向模式也会返回 SHORT/LONG
    if hedge_mode: ...
    return None
```

而 `runner.py:1622-1628` 的 `_effective_position_side()` 在单向模式返回 `None` —— 两套实现口径不一致。单向账户收到 `positionSide=SHORT` 会被 `-4061` 拒单，对应 09:09 的 `chase_place_order` / `chase_fetch_order` 失败。

---

## 6. 补丁内容（commit `907e0b2`）

统计：8 files changed, 1452 insertions(+), 86 deletions(-)（含文档与测试）。

### 6.1 `src/exbot/strategy_scanner.py`
- 持仓解析改为**无条件执行**：`open_pos, active_intent_id = self._resolve_open_strategy_position(...)`，不再受 `_supports_open_pos_eval` 门控。
- `_supports_open_pos_eval` 只保留用于「拿到持仓后如何处置」。
- 无 evaluator 时的兜底 HOLD（`strategy_scanner.py:2860-2871`）：
  ```python
  if open_pos is not None:
      eval_fn = getattr(strategy, "evaluate_open_position", None)
      if callable(eval_fn):
          return sig_snapshot, None, eval_fn(ctx, latest_bar, snap, open_pos)
      return sig_snapshot, None, SimpleNamespace(action="HOLD", reason="open_position_no_evaluator")
  ```
- 目的：让「检测」与「决策」解耦，缺少决策能力的策略默认保守（持有），而不是被当成空仓。
- 说明：因 §6.2 给基类加了默认实现，SOXL 全部策略在补丁后 `_supports_open_pos_eval` 都为 True，走的是基类默认 `HOLD`，`detail` 显示为 `default_hold_open_position`；`open_position_no_evaluator` 仅作为「连基类都没有」的最后兜底。

### 6.2 `src/strategies/soxl_common.py`
- `PositionAction` dataclass 从 `btc_perp_strategies.py` 上移到 `soxl_common.py`（共享）。
- `SOXLBaseStrategy` 新增默认实现：
  ```python
  def evaluate_open_position(self, ctx, bar, snap, pos) -> PositionAction:
      return PositionAction(action="HOLD", reason="default_hold_open_position")
  ```
- `btc_perp_strategies.py` 改为从 `soxl_common` 导入并保留模块级别名（向后兼容）。

### 6.3 `src/exbot/runner.py`
- `_sync_virtual_ledger_open()` 改为 `async`（4 处调用点已同步加 `await`：`2574`、`3370`、`3489`、`4462`）；冲突分支不再静默：
  - 写 `ledger_intent_conflict` 审计事件（`stage=ledger_intent_conflict`，含 `pos.intent_id`、`rec.intent_id`）
  - `self.pause(reason="ledger_intent_conflict")`
  - 发 Telegram 通知
  - **不写账本**（保守，交人工）
- `_sync_virtual_ledger_close()` 仍为同步函数（`runner.py:767`），intent 不一致时写 `ledger_close_intent_mismatch` 事件而不是静默跳过。
- `submit_intent()` 增加**同策略互斥**：同一 `(account_id, symbol, canonical_strategy_id)` 已存在非终态 intent，或账本上已有属于其它 intent 的开仓时，直接判 `REJECTED`，事件类型 `rejected`、`stage=strategy_mutex`、`reason` 为 `strategy_active_intent_exists:<sid>:<iid>` 或 `strategy_open_position_exists:<sid>:<iid>`，并发 Telegram `signal_rejected`。

### 6.4 `src/exbot/planner.py`
- `_resolve_order_position_side` 更名 `resolve_order_position_side` 并改为单一真源：
  ```python
  if not hedge_mode:
      return None          # 单向模式绝不发 LONG/SHORT
  ```
- 旧名保留别名，避免外部引用断裂。

### 6.5 `src/exexec/exchanges/binance.py`
- `_apply_position_mode_params()` 仅在 `self._hedge_mode` 为真时设置 `positionSide`；单向模式下落 `reduceOnly`。
- 防止调用方误传 `position_side` 造成 `-4061`。

### 6.6 `tests/test_ledger_intent_conflict.py`（新增，12 例）
覆盖：无 evaluator 时不重复开仓、账本冲突必须 pause+event、同策略互斥、单向模式不传 positionSide、hedge 模式仍正确传 positionSide、`PositionAction` 兼容性等。

---

## 7. 事故处置（人工状态归并）

由我（agent）在用户授权「保持仓位 + 让策略重新接管」后执行。**这不是补丁内容，属一次性数据修复**，复查时应重点看这一节。

### 7.1 前提

- 停服：`systemctl stop exbot`（`_paused` 是内存态，重启即解除，因此必须在停服窗口里改）
- 备份：
  - `data/exbot_state.sqlite.bak-20261211-114621`
  - `state/soxl_v43/virtual_ledger.json.bak-20261211-114621`

### 7.2 交易所挂单改造（先挂后撤，无裸仓窗口）

1. 新建全量止损：`POST /fapi/v1/algoOrder`，`STOP_MARKET` / `BUY` / `closePosition=true` / `triggerPrice=33.0` / `positionSide=BOTH` → `algoId 3000002537201422`
2. 确认该单 `algoStatus=NEW` 后，撤销两条旧腿止损：
   - `3000002536521874`（STOP 0.95 @32.41）→ `code 200 success`
   - `3000002535877735`（STOP 0.77 @33.73）→ `code 200 success`
3. 保留两条 TP 不动：`11245323439`（0.95@24.21）、`11235988886`（0.77@23.71）

结果：1 张 `closePosition` SL（覆盖全量）+ 2 张 TP（合计 1.72）。

**SL 定价依据**：按名义额加权还原原两腿风险 —— `(0.95×32.41 + 0.77×33.73) / 1.72 = 33.00`，合并后最大亏损与原来基本相等。

### 7.3 DB 修改（`data/exbot_state.sqlite`）

```sql
-- 旧意图收口
UPDATE intents SET status='closed', closed_qty='0.77', updated_ts_ms=:now,
  reject_reason='merged_into:auto-...-1796947200000'
WHERE intent_id='auto-...-1796936400000';

-- 新意图接管全量
UPDATE intents SET filled_qty='1.72', suggested_qty='1.72',
  avg_entry_price='30.4538372093',
  stop_order_id='3000002537201422',
  tp_order_ids_json='["11245323439","11235988886"]',
  intent_json=:patched_json     -- entry_price=30.4538372093, stop_loss=33.0,
                                -- take_profits=[{24.21,0.5523},{23.71,0.4477}]
WHERE intent_id='auto-...-1796947200000';

INSERT INTO audit_events(...) VALUES (...,'position_consolidated',
  '{"merged_from":"auto-...-1796936400000","qty":"1.72","avg_entry":"30.4538372093",
    "stop":"3000002537201422","tps":["11245323439","11235988886"]}');
```

**踩到的坑（重要）**：第一次改完 `filled_qty='1.72'` 后，重启 1 分钟内被 runner 覆盖回 `0.95`。原因在 `runner.py:3334-3357`：

```python
entry_ids = rec.get_entry_order_ids()
total_filled = sum(成交数量 of each entry order)
rec.filled_qty = str(total_filled)          # 每轮都按入场单重新计算
```

即 `filled_qty` 是**派生值**，不是可写值。真正的修法是把旧腿的入场单号并入新意图：

```
entry_order_ids_json = ["11245311512", "11235969004"]
```

之后重算 `filled = 0.95 + 0.77 = 1.72`，`avg = 30.45383720930232558139534884`，与交易所完全一致。

### 7.4 账本修改（`state/soxl_v43/virtual_ledger.json`）

```json
"BBSS_C1": {
  "qty": "-1.72", "entry_price": "30.4538372093", "leverage": "1",
  "hard_sl": "33.0", "tp1_price": "24.21", "tp2_price": "23.71",
  "lifecycle": "ACTIVE",
  "intent_id": "auto-...-1796947200000",
  "entry_order_ids": ["11235969004"],
  "stop_order_id": "3000002537201422",
  "tp_order_ids": ["11245323439", "11235988886"]
}
```

---

## 8. 验证证据

| 检查 | 结果 |
|---|---|
| 单测（新增） | `tests/test_ledger_intent_conflict.py` 12 passed |
| 全量 | `963 passed / 5 failed / 1 skipped`；5 个失败在打补丁前用 `git stash` 复现同样失败（`test_exbot_v32_live_execution` 2 例、`test_multi_asset_framework_v40` 3 例） |
| 服务 | `systemctl is-active exbot` → `active` |
| 健康 | `/healthz` → `status ok`，`last_heartbeat_age_sec 10.6`，`sqlite_ok true`，两账号 `circuit_breaker closed` |
| 日志 | 重启后 `ERROR` 计数 0；无 `virtual_ledger_drift` / `runner_paused` |
| 扫盘 | `signal_evaluations` 最近一条 BBSS_C1：`status=already_in_position`，`detail=default_hold_open_position` |
| 账本 | `-1.72 / 30.4538372093 / stop 3000002537201422` |
| 意图 | 仅 1 条非终态：`...1796947200000 active filled 1.72 avg 30.45383720930232558139534884` |
| 交易所 | short 1.72 @30.4538，浮盈约 +1.7；1 张条件单 SL + 2 张 TP |
| 观察窗 | 重启后 12 分钟内无新 intent、无 pause 事件 |

---

## 9. 已知副作用 / 可疑点（复查重点）

### 9.1 早期误判：曾断言「无止损」
我用裸 `ccxt.fetch_open_orders()` 与 `fetch_order(id)` 查询，均看不到 STOP。原因：Binance 的 STOP 是**条件单（algo order）**，只在 `/fapi/v1/openAlgoOrders` 或 `fetch_open_orders(symbol, None, None, {"trigger": True})` 中返回。项目 adapter 已正确处理（`binance.py:1087-1098`）。
→ 复查时请确认**没有任何结论是基于裸 `fetch_open_orders` 得出的**。

### 9.2 追踪止损对本仓已失效
`runner.py:4601`：
```python
rem_qty = floor_to_step(sl_ord.amount, prec.amount_step)
if rem_qty <= ZERO: return rec
```
合并止损是 `closePosition` 单，交易所 `quantity=0.0` → `rem_qty=0` → 追踪永远 no-op。因此当前退出仅靠 SL 33.0 + 两条 TP。
→ 若希望 `trailing_atr_mult=2.0` 生效，需要把止损改为**定量 1.72 的 STOP（reduceOnly）**。

### 9.3 手工改 `filled_qty` / `entry_order_ids` 的连带影响
`entry_order_ids` 现在同时包含两条不同意图的入场单（`11245311512` 0.95 与 `11235969004` 0.77）。
需要复查：
1. 平仓时的 `filled_qty`/剩余量计算是否正确（`runner.py:3444`、`3539-3544`）。
2. 旧意图被手工置 `closed` 且 `closed_qty=0.77`、`realized_pnl` 仍为 0，是否会污染 `review.py` / self-audit 的胜率、盈亏统计。
3. `position_consolidated` 是自定义事件类型，`review.py`、Telegram 菜单、遥测聚合是否会对未知事件类型报错或误计。

### 9.4 `-4067` 的归因
00:30–00:55 的 `prepare_margin 失败 -4067` 出现在部署 `b733b35`（读 v2 positionRisk）之前，当前账户 `marginType=cross` 与配置一致，`binance.py:1521-1526` 已是先读后写。判断为历史噪声。
→ 复查请确认该错误在 HEAD 下是否真的不再出现（可用 `exbot` 单测或 sandbox 复现）。

### 9.5 D2 的修复策略是「冲突即暂停」
补丁选择了保守路径（不合并、暂停、通知），而不是自动合并账本。
→ 需复查：合法场景（例如 TP 分批后新意图接管剩余量、部分平仓后重挂）是否会被误判为冲突导致误暂停。若会，需引入白名单或「自动合并 + 事件」策略。

### 9.6 D3 互斥的边界
互斥键是 `(account_id, symbol, canonical_strategy_id)`，且按 `dry_run` 属性过滤。
→ 需复查 `allow_virtual_subledger_concurrency: true` 下 RBOT 与 BBSS 同时持有 SOXL 仓位的场景是否仍被放行（预期：放行，因为 strategy 不同）；以及 hedge 模式下同策略双向持仓是否被错误禁止。

### 9.7 `_sync_virtual_ledger_open` 改 async 的调用点
该函数改为 `async`，共 4 处调用：`runner.py:2574`、`3370`、`3489`、`4462`（均已 `await`）。`_sync_virtual_ledger_close` **保持同步**。
→ 需复查：是否有第六处遗漏调用未 `await`（会导致协程未执行、静默失效）；以及这些调用点是否已持有 `_exclusive()` 锁而造成嵌套死锁。

### 9.8 手工归并留下的状态不一致
- `entry_order_ids` 含旧单，但 `client_order_ids_json` 未同步。
- 旧意图 `stop_order_id` 仍指向已撤销的 `3000002535877735`（`status=closed`，正常情况下不会再去校验）。
→ 需复查对账器对已 closed 意图是否会尝试补挂止损（`runner.py:5102-5126` 的 `has_open_exposure` 判定应已排除）。

---

## 10. 建议的复查顺序

1. 先读 `strategy_scanner.py:2224-2235` 与 `1886-1937`，确认「检测」与「决策」确实已解耦、且默认 HOLD 分支没有绕过 `max_open_positions`。
2. 读 `runner.py:693-720`（冲突分支）与 `3334-3372`（filled_qty 派生逻辑），确认两者语义不冲突。
3. 读 `submit_intent` 的互斥实现，确认不会误伤 hedge 双策略与虚拟子账本并发。
4. 复跑 `pytest tests/test_ledger_intent_conflict.py -q` 与全量测试，比对 5 个已知失败是否与基线一致。
5. 用只读脚本核对线上：`intents` 非终态条数、`filled_qty` 与交易所是否一致、条件单数量、`/healthz`。
