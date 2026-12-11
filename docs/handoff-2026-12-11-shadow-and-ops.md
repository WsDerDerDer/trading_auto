# 交接说明 · 2026-12-11 · 影子盘补完与实盘运维

本文件写给接手开发的 agent。读完应能：知道哪些能跑、哪些没做完、坑在哪、怎么验收。

---

## 0. 当前一句话状态

- **实盘**：`bn_sub_trackc` 上 SOXL/USDT:USDT 空单 1.72 @30.4538 在跑，止损 `3000002537294756`（STOR 1.72 @33.0 / limit 33.13），两张 TP 在挂。服务 `exbot.service`，健康端口 9108，状态正常。
- **影子盘**：`exbot-shadow.service`，端口 9109，本金 10000，**只产出信号与仓位计算，不产出模拟成交**。这是本次交接的核心待办。

---

## 1. 待开发项（按优先级）

### P0 — 让影子盘真正产生模拟成交

现状链路与断点：

```
scanner(live=True) → intent(dry_run=False)
  → runner.submit_intent()
    → _can_run_live()  [runner.py:1785-1796]
        shadow_mode=True → return False, "shadow_mode=True，绝对拦截实盘下单"
    → if not intent.dry_run and not live_ok:  [runner.py:1910]
        → status=rejected, event=shadow_mode_intercepted
```

结果：意图全部被拒，无成交、无持仓、无 PnL。

**两条可选路线，任选一条，不要两条都做：**

| 方案 | 做法 | 优缺点 |
|---|---|---|
| A. 接 Binance 合约测试网 | 新账号 `environment: sandbox`，`router.get_backend(expect_sandbox=True)` 走 testnet | 真实撮合、真实滑点；需 testnet key；`sandbox=True` 时 `live` 判定本来就走 sandbox 分支，改动最小 |
| B. 写 `PaperBackend` | 实现 `ExecutionBackend` 协议，内部按传入价格 / bar 收盘撮合，行情与精度委托真实 adapter | 无需密钥、可注入滑点模型；**主要工作量在对账**，见下 |

**选 B 必须同时处理对账**，否则 `resume` 后立刻被 drift 拦停：

- `virtual_ledger.py` 的 `net_drift` 校验（约 636 行）会拿账本净持仓与交易所净持仓比对。
- 纸面持仓在真实账户里不存在，必然 drift。
- 需要让 reconciler / ledger 校验识别「纸面模式」，对交易所侧校验降级为 `skipped(paper_mode)`，而不是报 `virtual_ledger_drift`。

参考实现：`runner.py:242` `DryRunBackend` 已有内存撮合骨架（`place_order` / `cancel_order` / 立即成交判定 / `simulated_positions` / `set_price`），可直接扩展成 `PaperBackend`，但**必须补**：市价按盘口 VWAP 成交、限价挂单不立即成交、部分成交、手续费扣除。

### P1 — `exbot reconcile --repair`

现状 `reconcile` 只检测不修复。2026-12-11 那次账本漂移（虚账 -0.77 / 实盘 -1.72）完全靠手工改 SQLite + JSON 收口。需要一个按交易所真值自愈的命令：`--adopt`（以交易所为准重写账本与 intent）与 `--flatten`（平仓归零）。

### P1 — BBSS_C1 / RBOT 的持仓管理

`src/strategies/soxl_common.py` 给了保守默认 `evaluate_open_position() → HOLD`。这两个策略因此只做「不重复开仓」，退出完全靠交易所 SL/TP，**没有时间止损、结构止损、反向翻仓**。要实现，各自覆写该方法。

### P2 — 死代码清理

`strategy_scanner.py:344` `self._supports_open_pos_eval` 在 D1 补丁后已无使用点（gate 已移除），属残留，可删。

---

## 2. 必须知道的代码陷阱

### 2.1 `dry_run=True` 不是「不执行」

```python
# runner.py:1785
def _can_run_live(self, intent):
    if intent.dry_run:
        return False, None      # ← 注意 err 是 None
...
# runner.py:1910
if not intent.dry_run and not live_ok:   # ← dry_run=True 时整段门控被跳过
    ... rejected
# runner.py:1214
async def _place_order_timed(self, order):
    res = await self.backend.place_order(order)   # ← 无条件打真实后端
```

即：意图带 `dry_run=True` 时**跳过所有实盘门控**，直接调 `backend.place_order()`。multi-watch 的 backend 是真 `BinanceAdapter`。**绝不能靠「把影子意图改成 dry_run=1」来实现模拟成交**，那会真下单。

`DryRunBackend` 的装配点只在离线 CLI（`cli.py:340/443/494/733/840`），multi-watch 服务不经过它。

### 2.2 Binance STOP 是条件单

裸 `fetch_open_orders()` **查不到**止损单，必须 `{"trigger": True}` 或走 `/fapi/v1/openAlgoOrders`。2026-12-11 曾因此误判「无止损」。项目 adapter 内部是对的（`binance.py:1087-1098`），自己写脚本时要注意。

### 2.3 追踪止损依赖止损单的可读数量

`runner.py:4601` 附近：`rem_qty = floor_to_step(sl_ord.amount)`，`rem_qty <= 0` 直接 return。所以止损单**不能挂 `closePosition=True`**（交易所返回 quantity=0），否则 ATR 追踪静默失效。必须是定量 reduceOnly STOP_LIMIT。

### 2.4 positionSide 只允许在 hedge 模式发送

`binance.py:495-497` 已修（D4）：单向账户必须剥掉 `positionSide` 并保留 `reduceOnly`，否则 `-4061`。唯一真值来源是 `runner._effective_position_side()`。

### 2.5 配置文件的版本控制边界

`configs/local/` 已**整体排除**（本次改动）。里面有实盘账号结构、`env_file` 路径、风控限额。

历史教训：v4.5 补丁曾把 `configs/local/*` 从仓库删除，服务器 `git pull` 后文件消失，systemd 起不来，靠 `backup-20261211-141759/` 恢复。改这里之前先确认服务器上文件是 tracked 还是 untracked。

### 2.6 `filled_qty` 是派生值

`runner.py:3334-3357` 每轮按 `entry_order_ids_json` 里的入场单重算。直接改 DB 的 `filled_qty` 会在 1 分钟内被覆盖。要改必须同时改入场单号归属。

---

## 3. 环境事实

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/WsDerDerDer/trading_auto`，分支 `main` |
| 服务器 | 阿里云 ECS，`cn-hongkong`，实例 ID 不在仓库（本地运维环境保存） |
| 部署路径 | `/opt/trading_auto`，venv `/opt/trading_auto/.venv`（Python 3.11.10） |
| CLI | `workbench exec -i <instance> -r cn-hongkong --timeout 180 -c "..."` |
| 实盘服务 | `exbot.service`，`--accounts-config configs/local/accounts.yaml`，健康 9108 |
| 影子服务 | `exbot-shadow.service`，`configs/local/btc_eth_joint_v45_shadow.yaml`，健康 9109，`--no-telegram` |
| 密钥 | 实盘 `.secrets/bn_sub_trackc.env` + `.env`；影子复用 `.env`（只读行情） |
| 更新流程 | `git push origin main` → 服务器 `cd /opt/trading_auto && git pull origin main && systemctl restart exbot` |

**注意**：`workbench exec` 默认超时 30s，长命令加 `--timeout 180`；该实例并发会话有上限。

影子服务**必须** `--no-telegram`，否则与实盘 bot 抢 `getUpdates` 报 409。

---

## 4. 验收口径

### 影子盘（当前阶段可验的）

```bash
curl -s localhost:9109/healthz          # status ok / sqlite_ok true / 熔断器 closed
sqlite3 state/telemetry_shadow.db "select strategy_id,status,detail from signal_evaluations order by id desc limit 10"
sqlite3 data/shadow_joint_v45.sqlite "select intent_id,status,dry_run,reject_reason from intents order by created_ts_ms desc limit 10"
```

当前应看到：评估记录有、intent 为 `rejected` 且 `reject_reason` 含 `shadow_mode`。

### 实盘不受影响的证明

```python
# 主账号不应有 BTC/ETH 持仓
ex.fetch_positions() 过滤 contracts != 0
# SOXL 仓位与止损应完好
```

### 测试

```bash
.venv/Scripts/python.exe -m pytest tests/ -q -p no:randomly
.venv/Scripts/python.exe -m pytest tests/test_shadow_equity_paper_capital.py tests/test_ledger_intent_conflict.py -q
```

基线：Windows 下 961+ passed，5 个既有失败（`test_exbot_v32_live_execution` 2 个、`test_multi_asset_framework_v40` 3 个），1 个 Windows 临时目录 teardown 报错（Linux 不复现）。不要试图“修全绿”，先确认是否既有失败。

---

## 5. 禁止事项

1. **不得在未获用户明确授权时下实盘单**。`exbot run --live --confirm-live` 前必须确认目标 YAML `dry_run: false` 且 `policy.allow_live: true`。
2. **不得把 `configs/local/` 加回版本控制**，也不得在提交里带 `.env` / `.secrets/` 任何内容。
3. **不得用 `dry_run=True` 当模拟开关**（见 2.1）。
4. 改 `runner` / `reconciler` / `virtual_ledger` 前先跑 `tests/test_regressions.py`，每条用例对应一次真实事故。

---

## 6. 本次会话已完成

| commit | 内容 |
|---|---|
| `907e0b2` | D1-D4：持仓发现去门控、账本冲突不再静默、策略级互斥、positionSide 单向兼容 |
| `234dffe` | v4.5：BTC 3.0x + ETH 2.5x 联合模板、`eth_router`、旧模板清理 |
| `5beba8b` | `shadow_equity` / `shadow`：影子本金与交易所余额解耦，实盘忽略 |
| 本次 | `.gitignore` 收紧（`configs/local/` 整体排除）、本交接文档 |

事故与复查材料另见：`docs/incident-2026-12-11-ledger-drift-handoff.md`、`docs/incident-2026-12-11-review-pack.md`。
