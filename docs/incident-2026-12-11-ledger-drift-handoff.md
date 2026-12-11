# 事故移交：虚拟子账本漂移 + 同策略重复进场（2026-12-11）

> 写给接手的 agent。本文只做定位与修复建议，**代码未改动一行**。
> 部署基线：服务器 `/opt/trading_auto`，HEAD `43d46b7`（Harden execution: hedge-mode-aware orders, entry TTL, bar-close alignment, oob chase guard）。

---

## 1. 现象

Telegram 告警：

```
⏸️ 系统已暂停｜[LIVE] 虚拟子账本与交易所仓位漂移，已自动暂停执行
📌 [bn_sub_trackc] · SOXL
原因：virtual_ledger_drift:oneway_net_drift: virtual=-0.77 vs exchange=-1.72 (diff=0.95 > 0.01)
hedge_mode=False  amount_step=0.01
```

交易所持有 1.72 空单，账本只记 0.77，差额 0.95。对账按设计自动暂停账号。

---

## 2. 当前实盘状态快照（2026-12-11 03:05 UTC）

| 项 | 值 |
|---|---|
| 持仓 | `SOXL/USDT:USDT` short **1.72** @ **30.4538372093**（cross，lev=1，强平价 85.07） |
| 浮盈 | 约 +2.1 USDT（mark ≈ 29.14） |
| 钱包余额 | 95.40 USDT |
| 条件单（algo） | `3000002536521874` STOP BUY 0.95，trigger 32.41 / limit 32.54，reduceOnly |
| | `3000002535877735` STOP BUY 0.77，trigger 33.73 / limit 33.87，reduceOnly |
| 普通单 | `11245323439` LIMIT BUY 0.95 @24.21 reduceOnly（TP） |
| | `11235988886` LIMIT BUY 0.77 @23.71 reduceOnly（TP） |
| 持仓模式 | `dualSidePosition=false`（单向），`marginType=cross` |
| 程序 | `runner_paused`（`virtual_ledger_drift`），01:09:30 UTC 触发，02:55:07 UTC 复核仍暂停 |

**仓位保护完整**：两腿各自 SL+TP，合计 1.72 全覆盖。风险敞口问题是「多开了一层」，不是「没有止损」。

---

## 3. 时间线（UTC）

| 时间 | 事件 |
|---|---|
| 12-10 21:30:03 | intent `...1796936400000` 生成（0.77 空，plan entry 30.71，SL 33.73，TP 23.71） |
| 12-10 21:30:33 | 成交 0.77 @30.73；SL/TP 挂出；账本写入 `BBSS_C1 = -0.77` |
| 12-11 00:30–00:55 | 多次 `prepare_margin 失败 -4067`（旧版本噪声，见 §6） |
| 12-11 00:57:31 | **intent `...1796947200000` 生成**（plan qty 0.96，entry 29.94，SL 32.41，TP 24.21）——此时账本里已有 0.77 持仓，未被拦截 |
| 12-11 00:57:36 | 账本被 `save()` 一次，内容仍是旧仓 `-0.77`（mtime 证明写入发生在成交之前） |
| 12-11 00:59:24 | 新单成交 **0.95 @30.23**；SL/TP 挂出；**账本未写入**（被静默丢弃） |
| 12-11 01:09:05 | 对账 `oneway_net_drift 0.95` → `auto_paused` |
| 12-11 02:55:07 | 再次复核，仍暂停 |

人工 `systemctl restart` 记录：08:40:49 / 08:46:40 / 08:54:47 / 08:57:00 / 09:08:54（CST）。**均为人工 Stopping/Stopped，不是崩溃循环。**

---

## 4. 根因（4 个缺陷，全部为框架级）

### D1（主因）持仓检测被「持仓评估能力」门控 —— `strategy_scanner.py`

```python
# src/exbot/strategy_scanner.py:327
self._supports_open_pos_eval: bool = hasattr(self._factory, "evaluate_open_position")

# src/exbot/strategy_scanner.py:2224-2229
open_pos: Optional[Any] = None
if self._supports_open_pos_eval:                      # ← 策略没实现该方法，整段跳过
    open_pos, active_intent_id = self._resolve_open_strategy_position(runner, strat_key)
```

**问题**：「查有没有持仓」和「会不会管持仓」被绑成同一个开关。策略没实现 `evaluate_open_position`，连持仓都不查。

被跳过的防线：

| 位置 | 逻辑 | 本次后果 |
|---|---|---|
| `1886-1890` | 账本 `pos.is_open` → 返回 pos | 本该拦下 0.77 持仓，未执行 |
| `1896-1937` | store 里 ACTIVE/ENTERING 意图 → 合成持仓兜底 | 未执行 |
| `2334` | `cur_open >= max_open_positions and open_pos is None` | `cur_open=1 < 3`，放行 |
| `2453 / 2477` | 新开仓前置条件均以 `open_pos is None` 为前提 | 恒成立 |
| `2860 / 2869` | `evaluate_open_position` 处置分支 | 未执行 |

**影响面（实测 `hasattr`）**：

| 策略 | evaluate_open_position |
|---|---|
| Regime_Breakout_OI_Trend（RBOT） | ❌ |
| Dual_Mode_Regime_Router | ❌ |
| Bear_BounceShort_30m | ❌ |
| **BBSS_C1_4hEMA50_Gate（在跑）** | ❌ |
| MTF_SR_Flow_Reversal | ❌ |
| BMOM_B2_Session_ORB_1h | ✅（`soxl_bull_orb.py:464`） |
| BTC 3 个 / ETH 7 个策略 | ✅ 全部实现 |

SOXL 6 个策略中 5 个缺失。BTC/ETH 全部实现，所以该缺陷长期被掩盖；不是 SOXL 特有的问题，是**任何新策略只要不实现该方法就会中招**。

### D2（放大器）账本写入静默丢弃 —— `runner.py`

```python
# src/exbot/runner.py:693-697
pos = self.virtual_ledger.get_position(sid)
if pos.intent_id not in (None, rec.intent_id):
    return          # 无日志、无告警、无事件
```

旧仓属于旧 intent，新 intent 不相等 → 直接 return。而 `record_fill` 本身支持同向加权合并（`virtual_ledger.py:349-359`），永远走不到。

**后果链**：多开 0.95 → 账本不记 → 账本 -0.77 vs 交易所 -1.72 → `virtual_ledger.py:636` `net_drift 0.95 > amount_step 0.01` → `runner.pause("virtual_ledger_drift")`。

这是「一次叠仓」升级为「账号失联」的原因。与策略无关，纯框架缺陷。

### D3 缺策略级单仓互斥 —— `strategy_scanner.py` + policy

`max_open_positions: 3` 是**账号级**配额（`configs/local/accounts.yaml`），策略级没有「同策略只能一条非终态 intent」的硬约束。`open_pos=None` 时同一策略可反复叠加，直到撞账号上限。本次 BBSS 占掉 2/3。

### D4 positionSide 不判持仓模式 —— 两处实现互相打架

```python
# src/exexec/exchanges/binance.py:495-497
if position_side:
    params["positionSide"] = str(position_side).strip().upper()   # 不看 self._hedge_mode

# src/exbot/planner.py:307-317
def _resolve_order_position_side(intent, *, hedge_mode: bool = False):
    raw_ps = getattr(intent, "position_side", None)
    if raw_ps is not None and str(raw_ps).strip():
        return str(raw_ps).strip().upper()        # ← 单向模式下也会返回 SHORT/LONG
    if hedge_mode: ...
    return None
```

对比 `runner.py:1622-1628` 的 `_effective_position_side()`：单向模式返回 `None`，是正确写法。两个实现口径不一致。

单向账户一旦收到带 `positionSide=SHORT/LONG` 的报单，Binance 返回 `-4061 Order's position side does not match user's setting`。09:09 的 `chase_place_order` / `chase_fetch_order` 失败即此路径（不是本次漂移主因，但会阻断补挂与追单）。

---

## 5. 修复建议（未实施）

### D1
- **拆分门控**：`_resolve_open_strategy_position()` 无条件执行；`_supports_open_pos_eval` 只决定「拿到持仓后如何处置」（HOLD / UPDATE_SL / EXIT），不参与发现。
- `open_pos is not None and not _supports_open_pos_eval` → 视为 HOLD + 打一条告警/遥测，禁止继续走 `generate_entry`。
- 给 `SOXLBaseStrategy` 提供默认 `evaluate_open_position() -> HOLD`，避免新增策略漏门（契约默认保守，而不是能力缺失即放行）。

### D2
不允许静默 `return`。失败关闭的两种合法语义，二选一：
- **保守**：记录 `ledger_intent_conflict` 事件 → 立即 `pause()` → 不发新单、不写账本，交人工；
- **合并**：调用 `record_fill(delta)` 按同向加权合并，同时把 `intent_id` 迁到新单，并在事件里记 `merged_from=<旧 intent>`。

无论哪种都必须留下 audit event 与 Telegram 通知。绝不能既不记账也不报错。

### D3
在 `submit_intent` 之前（或 `_resolve_open_strategy_position` 内）加同策略互斥：同一 `(account_id, symbol, canonical_strategy_id)` 仅允许 1 条非终态 intent。`max_open_positions` 继续作为账号级上限保留。

### D4
- `binance.py:_apply_position_mode_params` 增加 `and self._hedge_mode` 条件；
- `planner._resolve_order_position_side` 在 `hedge_mode=False` 时忽略 `intent.position_side`，或直接抛配置错误（比静默发错单好）；
- 两处统一收敛到一个函数，避免再次分叉。

### 验收测试建议（挂靠现有文件）
`tests/test_exbot_strategy_scanner.py` / `tests/test_exbot_v32_live_execution.py` / 新增 `tests/test_ledger_intent_conflict.py`：

1. 用 BBSS_C1（无 `evaluate_open_position`）构造「账本已有开仓」场景，扫盘必须返回 `already_in_position`，且不产生新 intent。
2. 账本持仓属于 intent A，intent B 成交 → 断言不静默丢弃：要么 pause + event，要么合并后账本 qty 正确、event 含 `merged_from`。
3. 同策略两条非终态 intent → 第二条被拒。
4. `hedge_mode=False` 且 `intent.position_side="short"` → 下单参数不含 `positionSide`（或显式抛错）。
5. `tests/test_regressions.py` 全绿。

---

## 6. 已排除项（避免重复踩坑）

1. **「没有止损」是误判**。Binance 的 STOP 是**条件单（algo order）**，只能通过 `/fapi/v1/openAlgoOrders` 或 ccxt `fetch_open_orders(symbol, None, None, {"trigger": True})` 查到。
   项目 adapter 已正确合并（`binance.py:1087-1098`），裸 `fetch_open_orders()` 查不到 → 别再据此判断止损缺失。
2. **`-4067 Position side cannot be changed if there exists open orders`** 出现在 00:30–00:55，来自当时旧版本 `set_margin_mode`（读 v2 positionRisk 的修复在其后一个提交 `b733b35`）。当前账户 `marginType=cross` 与配置一致，HEAD 下该路径不应再走（`binance.py:1521-1526` 先读后写）。
3. **重启不是崩溃循环**。journald 全是人工 `Stopping → Stopped → Started`，对应部署动作。

---

## 7. 运维注意事项（接手前必读）

- **暂停是内存态**：`_paused`（`runner.py:1639-1642`）不持久化，**重启即解除暂停**。D1/D4 未修前不要重启，否则下一个同向信号会再叠一层。
- **不要手工改 `state/soxl_v43/virtual_ledger.json`**：multi-watch 进程内存里有副本，任何一次 `save()` 都会覆盖手改内容。必须停服务→改文件→起服务，但起服务会清暂停态，形成新的暴露窗口。
- 账本：`/opt/trading_auto/state/soxl_v43/virtual_ledger.json`；DB：`/opt/trading_auto/data/exbot_state.sqlite`（表 `intents` / `audit_events`）。
- 当前有两条 `active` intent 共存：`...1796936400000`（0.77）与 `...1796947200000`（0.95）。修账本/平仓时必须两条一起处理。
- 部署流程见 `AGENTS.md`：本地 `git push origin main` → 服务器 `cd /opt/trading_auto && git pull origin main && systemctl restart exbot`。CentOS 7.9 的 git 1.8.3 不支持 `git -C`。
- 运维 CLI：`workbench exec -i <instance> -r cn-hongkong --timeout 120 -c "..."`。

---

## 8. 处置决策（需人工定）

| 选项 | 动作 | 代价 |
|---|---|---|
| 保持仓位、程序继续暂停（当前） | 什么都不做，靠交易所原生 SL/TP 退出 | 无追踪止损、无 TP 分批；账本仍不一致 |
| 保仓 + 修账本后 resume | 停服务 → 备份账本 → 合并为 `-1.72 / 30.4538372093` → 起服务 | 账本是「一策略一仓位」模型，两腿 SL/TP 合并会丢信息；D1 未修仍可能再叠仓 |
| 平仓归零 | 市价平 1.72（浮盈约 +2.1），账本 close，再 resume | 放弃当前浮盈，但状态最干净 |

**建议顺序**：先修 D1/D2/D3/D4 → 再决定账本合并还是平仓 → 最后 resume。
