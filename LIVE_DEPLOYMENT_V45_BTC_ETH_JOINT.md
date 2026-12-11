# 实盘唯一生产部署手册：BTC `TIER_3.0X` + ETH `ETH_2.5X` 联合组合（v4.5）

> **致人工运维与本地 Agent（强制约束）：**
> **`configs/examples/btc_eth_joint_single_account_v45.yaml` 是本仓库唯一获批的生产策略配置模板。**
> 所有其他独立标的、旧版（v3.2/v4.1/v4.2/v4.3）、周度意图及多资产模板均已从 `configs/` 彻底清除，严禁私自重建或回退旧方案。本版本已完成 **P1-1 账号级 `SelfAuditMonitor` 校准接入**（`0 P0 / 0 P1` 缺陷）。

---

## 1. 生产架构总览

- **账号与保证金模式**：单 Binance USD-M 永续合约子账号（`btc_eth_joint_prod`），**全仓（`cross`）+ 双向持仓（`hedge_mode: true`）**，子账号独立保证金隔离，严禁人工手动干预下单。
- **6 策略虚拟子账本并发（无真实资金划转）**：
  - **BTC 组合（`TIER_3.0X`，`btc_causal_3state` 因果路由，3.00x 上限）**：`BTC_TREND_A`、`BTC_CRISIS_C`、`BTC_FLOW_D`
  - **ETH 组合（`ETH_2.5X`，`eth_causal_4state` 因果路由，2.50x 上限）**：`ETH_A1_KELT_ASYM`、`ETH_TRACK_C_CRASH_SHORT`、`TRACK_D_ETH_OFI_FUND`
- **主线组合配置器（`PortfolioRiskAllocator`）**：
  - 周度（周日 `00:00 UTC`）90 日逆波动率权重再平衡：`BTC ∈ [30%, 50%]`、`ETH ∈ [50%, 70%]`（冷启动 `50% / 50%`）。
  - 每日 20 日组合目标波动率 `50%`（乘数裁剪 `[0.65, 1.00]`）+ 60 日相关性 `> 0.55` 时触发 `0.85x` 保护叠加。
- **账号级自审风控（`SelfAuditMonitor`，P1-1 已校准接入）**：
  - `baseline_daily_std: 0.01759`，回撤阶梯 `dd_warn=18.0% / dd_recovery=13.0% / dd_protect=30.0%`，CUSUM 阶梯 `allowance=0.10 / warn=7.44σ / protect=10.63σ / recovery=3.36σ`，水下告警 `350` 天。

---

## 2. 生产代码 5.92 年回测基准（Hedge-Mode 实盘口径）

区间：`2021-01-01 ~ 2026-11-30`（`51,840` 根 1h K 线，盲测 OOS：`2024-07-01 ~ 2026-11-30`），直接调用生产策略与路由类：

| 指标 | 生产代码 Hedge-Mode 实测值 | 说明 |
| :--- | :---: | :--- |
| **全区间累计收益（Full Return）** | **`+2,104.22%`** | 含双向持仓非轧差毛手续费 |
| **年化复合收益（CAGR）** | **`+68.69%`** | 5.92 年复利 |
| **全区间 Sharpe** | **`1.780`** | 稳定高于单一标的 |
| **全区间最大回撤（MaxDD）** | **`23.76%`** | 与研究引擎 `23.70%` 误差仅 `0.06%` |
| **盲测 OOS 收益 / OOS Sharpe** | **`+109.81%` / `1.077`** | 2024-07 ~ 2026-11 样本外 |
| **年度胜率** | **`6 / 6` 正收益年** | 含 2025 年 `+5.79%` |
| **强平次数 / L2 误报次数** | **`0` / `0`** | 校准后 `dd_protect=30.0%` 零误触 |

---

## 3. 分阶段实盘部署步骤（直接可执行命令）

### Step 0：应用补丁与基础校验

```bash
git apply --check trading_auto_v45_final_btc_eth_joint.patch
git apply trading_auto_v45_final_btc_eth_joint.patch

# 确认 configs/ 下仅存唯一生产模板
find configs -type f
```

### Step 1：配置子账号密钥（强制 `0600` 权限）

在 Binance 创建独立永续子账号，开启 **全仓（Cross）+ 双向持仓（Hedge Mode）**，API 仅勾选合约交易权限（禁提币、绑定服务器 IP 白名单）：

```bash
mkdir -p .secrets
cat > .secrets/btc_eth_joint_prod.env << 'EOF'
BN_JOINT_PERP_API_KEY=你的_API_KEY
BN_JOINT_PERP_API_SECRET=你的_API_SECRET
EOF
chmod 600 .secrets/btc_eth_joint_prod.env
```

### Step 2：生成本地运行配置并校验账号连通性

**严禁直接修改 Git 追踪的模板文件**，复制到本地运行路径后再改参数：

```bash
cp configs/examples/btc_eth_joint_single_account_v45.yaml configs/live_btc_eth_joint_v45.yaml

# 校验账号注册表、权限与连通性（默认 sandbox）
python -m exbot accounts --accounts-config configs/live_btc_eth_joint_v45.yaml
```

### Step 3：阶段 1 — Shadow Mode 影子验证（强制 `>= 72 小时` / 至少 18 根 4h K 线）

保持模板默认安全值（`allow_live: false`, `confirm_live: false`, `shadow_mode: true`），先跑满 `>= 72h` 影子观测：

```bash
python -m exbot multi-watch \
  --accounts-config configs/live_btc_eth_joint_v45.yaml \
  --strategies-config configs/live_btc_eth_joint_v45.yaml \
  --state-db state/btc_eth_joint_shadow.sqlite
```

**放行门禁**：零配置/运行时报错；`taker_buy_volume` 与资金费率完整率 `> 99.5%`；`_ohlcv_cache` 命中正常；`PortfolioRiskAllocator` 状态文件正常落盘；账号级 `SelfAuditMonitor` 载入 `dd_protect_pct=30.0`、`baseline_daily_std=0.01759`。

### Step 4：阶段 2 — Canary 金丝雀实盘（`10%–20%` 目标资金，持续 `14 天`）

仅修改 `configs/live_btc_eth_joint_v45.yaml` 中的**以下 6 项**（设实盘子账号初始净值为 `E` USDT）：

1. `accounts.btc_eth_joint_prod.environment`: `sandbox` → `live`
2. `accounts.btc_eth_joint_prod.policy.allow_live`: `false` → `true`
3. `accounts.btc_eth_joint_prod.runner.confirm_live`: `false` → `true`
4. `accounts.btc_eth_joint_prod.runner.shadow_mode`: `true` → `false`
5. `strategies[*].environment`（共 6 处，BTC 3 条 + ETH 3 条）: `sandbox` → `live`
6. **按实盘净值 `E`（USDT）严格缩放绝对风控限额**：
   - `accounts.btc_eth_joint_prod.policy.max_single_risk_quote` = **`0.30 * E`**
   - `accounts.btc_eth_joint_prod.policy.max_daily_loss_quote` = **`0.10 * E`**
   - `portfolio_risk.max_total_daily_loss_quote` = **`0.10 * E`**（字符串，例如 `E=10000` 时为 `"1000.00"`）

启动实盘守护进程（必须显式传 `--live --confirm-live`）：

```bash
python -m exbot multi-watch \
  --accounts-config configs/live_btc_eth_joint_v45.yaml \
  --strategies-config configs/live_btc_eth_joint_v45.yaml \
  --state-db state/btc_eth_joint_live.sqlite \
  --live --confirm-live
```

### Step 5：阶段 3 — 阶梯扩容（`50%` → `100%`）与日常复盘

- Canary 满 `14` 天且实盘滑点、双向持仓毛费率拖累与 `SelfAuditMonitor` 状态均正常后，按 `50% → 100%` 分批入金（**每次入金同步按上述公式更新 3 个 `*_quote` 限额**）。
- 每日/每周执行运行复盘：

```bash
python -m exbot review --state-db state/btc_eth_joint_live.sqlite
```

---

## 4. 四条不可触碰的硬红线（DO NOT MODIFY）

1. **严禁在 `policy` 中设置任何总名义杠杆上限字段**：
   - 绝对不要添加 `max_account_gross_leverage`、`max_symbol_gross_leverage` 或 `correlated_group_max_leverage`。`RiskGuard` 会将全账号名义敞口与单策略 `alloc_equity` 对比，导致合法仓位被大面积误杀；总杠杆已由 `DynamicLeverageController` 与 `PortfolioRiskAllocator` 统一约束。
2. **严禁下调 ETH 单笔止损风险上限**：
   - 必须保留 ETH 的 `max_alloc_stop_risk_pct: 0.30` 与账号 `policy.max_single_risk_pct: "0.30"`（兼容 BTC `0.15` 与 ETH `0.30`），下调会截断 `ETH_A1_KELT_ASYM` 核心盈利单。
3. **严禁关闭并发与防退化安全开关**：
   - 必须保持 `hedge_mode: true`、`allow_virtual_subledger_concurrency: true`、`forbid_spot_ohlcv_fallback: true`、`chase_fallback_to_taker: false`。
4. **严格执行延迟 SLA 与硬熔断阈值（Kill-Switch）**：
   - **4h 收线到下单 ACK 延迟 SLA**：目标 **`< 5 分钟`**，告警 **`> 15 分钟`**，硬截止 **`< 1 小时`**（实测 `+1h` 延迟会直接砍掉 **`33.3%`** OOS Sharpe）。
   - **硬熔断（立即停机/切换 L2 保护）**：账号回撤触及 **`28%–30%`**、单日亏损超过 **`-10%`**、保证金安全垫 **`Eq / MM < 10x`**、或 **`taker_buy_volume` 连续 `> 3` 根 4h K 线处于降级状态**。
