# -*- coding: utf-8 -*-
"""账户级与组合级双层风控预检（RiskGuard / PortfolioRiskGuard，P2-04）。

独立于任何策略与 AI 建议之外的硬约束层：
* **账号层** (:class:`RiskGuard`)：检查 Kill-Switch、实盘开关、日内亏损熔断、
  最大同时持仓数、同账号同标的互斥（非 ``hedge_mode`` 下最多 1 个活跃意图）；
* **组合层** (:class:`PortfolioRiskGuard`)：聚合跨账号总持仓数、跨账号总日内亏损
  与全局 Kill-Switch；
* 按「单笔风险预算 / 止损距离」计算仓位，并受 ``max_notional_quote`` 封顶；
* 复用 :mod:`exexec.exchanges.common` 的步长量化与最小名义额校验，
  确保算出的数量与价格可直接送入 :class:`exexec.exchanges.ExchangeAdapter`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, FrozenSet, List, Mapping, Optional

from exexec.exchanges.common import (
    check_min_amount,
    check_min_notional,
    floor_to_step,
    quantize_to_step,
)
from exexec.models import ZERO, MarketPrecision, to_decimal

from .guards import ExecutionGuard
from .intent import TradeDirection, TradeIntent

__all__ = [
    "AccountRiskPolicy",
    "RiskCheckContext",
    "RiskCheckResult",
    "RiskGuard",
    "PortfolioRiskPolicy",
    "PortfolioRiskCheckResult",
    "PortfolioRiskGuard",
]


@dataclass(frozen=True)
class AccountRiskPolicy:
    """账户级硬风控策略。"""

    max_single_risk_quote: Decimal
    max_daily_loss_quote: Decimal
    max_open_positions: int
    max_leverage: Decimal = Decimal("3")
    allow_live: bool = False
    kill_switch: bool = False
    #: 单笔风险预算占实时权益的百分比（小数口径，0.02 = 2%）。
    #: 设置后与 ``max_single_risk_quote`` 取较小者生效，实现复利风控。
    max_single_risk_pct: Optional[Decimal] = None
    #: 日内最大已实现亏损占实时权益的百分比（小数口径，0.18 = 18%）。
    #: 设置后与 ``max_daily_loss_quote`` 取较小者生效，消除固定绝对值死锁。
    max_daily_loss_pct: Optional[Decimal] = None
    #: v4.0 同账号全仓跨标的总名义杠杆上限（<=0 或 None 表示不启用）。
    max_account_gross_leverage: Optional[Decimal] = None
    #: v4.0 单标的名义杠杆上限。
    max_symbol_gross_leverage: Optional[Decimal] = None
    #: v4.0 相关性分组名义杠杆上限（结合 AssetProfile.correlation_group）。
    correlated_group_max_leverage: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if self.max_single_risk_quote <= ZERO:
            raise ValueError("max_single_risk_quote 必须 > 0")
        if self.max_daily_loss_quote <= ZERO:
            raise ValueError("max_daily_loss_quote 必须 > 0")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions 必须 >= 1")
        if self.max_leverage < Decimal("1"):
            raise ValueError("max_leverage 必须 >= 1")
        if self.max_single_risk_pct is not None:
            pct = to_decimal(self.max_single_risk_pct)
            if pct is None or pct <= ZERO or pct > Decimal("1"):
                raise ValueError("max_single_risk_pct 必须在 (0, 1] 内")
            object.__setattr__(self, "max_single_risk_pct", pct)
        if self.max_daily_loss_pct is not None:
            dpct = to_decimal(self.max_daily_loss_pct)
            if dpct is None or dpct <= ZERO or dpct > Decimal("1"):
                raise ValueError("max_daily_loss_pct 必须在 (0, 1] 内")
            object.__setattr__(self, "max_daily_loss_pct", dpct)
        for cap_field in (
            "max_account_gross_leverage",
            "max_symbol_gross_leverage",
            "correlated_group_max_leverage",
        ):
            raw_cap = getattr(self, cap_field, None)
            if raw_cap is not None:
                cdec = to_decimal(raw_cap)
                if cdec is None or cdec <= ZERO:
                    raise ValueError(f"{cap_field} 必须 > 0")
                object.__setattr__(self, cap_field, cdec)

    def effective_single_risk_quote(
        self,
        equity_quote: Optional[Decimal] = None,
    ) -> Decimal:
        """按实时权益百分比与固定上限取较小者，得到本笔可用风险预算。"""
        cap = self.max_single_risk_quote
        if self.max_single_risk_pct is None or equity_quote is None:
            return cap
        eq = to_decimal(equity_quote)
        if eq is None or eq <= ZERO:
            return cap
        return min(cap, eq * self.max_single_risk_pct)

    def effective_daily_loss_quote(
        self,
        equity_quote: Optional[Decimal] = None,
    ) -> Decimal:
        """按实时权益百分比与固定上限取较小者，得到当日亏损熔断阈值。"""
        cap = self.max_daily_loss_quote
        if self.max_daily_loss_pct is None or equity_quote is None:
            return cap
        eq = to_decimal(equity_quote)
        if eq is None or eq <= ZERO:
            return cap
        return min(cap, eq * self.max_daily_loss_pct)


@dataclass(frozen=True)
class RiskCheckContext:
    """预检时刻的账户与市场上下文。"""

    daily_realized_pnl: Decimal
    open_positions_count: int
    market_precision: MarketPrecision
    reference_price: Decimal
    ts_ms: Optional[int] = None
    available_margin_quote: Optional[Decimal] = None
    #: 账户实时权益（计价币）。保留兼容：当未显式区分全仓/分配权益时回退使用。
    equity_quote: Optional[Decimal] = None
    #: 账户级总实时权益（计价币）。用于全仓杠杆上限、单标的/分组杠杆上限与日内亏损比例熔断。
    account_equity_quote: Optional[Decimal] = None
    #: 策略/单笔分配权益（计价币）。用于单笔风险比例上限与单笔仓位名义额封顶。
    allocated_equity_quote: Optional[Decimal] = None
    #: 同账号当前已有活跃意图的标的集合（P2-04 同账号同标的互斥校验）。
    active_symbols_for_account: FrozenSet[str] = frozenset()
    #: 账号是否启用双向持仓模式（Hedge Mode）；仅开启且提供 ``position_side`` 时放行同标的并发。
    hedge_mode: bool = False
    #: v3.2 单账号虚拟子账本并发放行开关（开启后允许同账号同标的多策略独立子账本并发）。
    allow_virtual_subledger_concurrency: bool = False
    #: v4.0 同账号全仓已有持仓总名义敞口（计价币）。open_positions_count > 0 且缺失时触发 Fail-Closed。
    account_gross_notional_quote: Optional[Decimal] = None
    #: v4.0 当前标的已有持仓名义敞口（计价币）。
    symbol_gross_notional_quote: Optional[Decimal] = None
    #: v4.0 当前相关性分组已有持仓名义敞口（计价币）。
    group_gross_notional_quote: Optional[Decimal] = None
    #: v4.0 当前标的 AssetProfile（透传给 ExecutionGuard 与分组风控）。
    asset_profile: Optional[Any] = None
    #: P0-01 红线 #4: 最新未实现盈亏快照（计价币，Decimal；实盘有持仓时缺失触发 Fail-Closed）。
    daily_unrealized_pnl: Optional[Decimal] = None
    #: P0-01 红线 #4: 显式标记当前是否存在未平仓位（None 时按传统兼容不强制触发缺失浮亏拦截）。
    has_open_positions: Optional[bool] = None

    def __post_init__(self) -> None:
        if not isinstance(self.active_symbols_for_account, frozenset):
            object.__setattr__(
                self,
                "active_symbols_for_account",
                frozenset(str(s) for s in (self.active_symbols_for_account or ()) if s),
            )


@dataclass(frozen=True)
class RiskCheckResult:
    """预检结论与量化后的建议仓位。"""

    approved: bool
    reasons: List[str] = field(default_factory=list)
    quantized_entry: Decimal = ZERO
    quantized_stop_loss: Decimal = ZERO
    suggested_qty: Decimal = ZERO
    estimated_notional: Decimal = ZERO
    estimated_max_loss: Decimal = ZERO
    effective_leverage: Decimal = Decimal("1")
    us_open_capped: bool = False
    macro_blackout_event: Optional[str] = None
    macro_regime_capped: bool = False


class RiskGuard:
    """独立风控闸门：未通过预检的 TradeIntent 不允许进入执行引擎。"""

    def __init__(
        self,
        policy: AccountRiskPolicy,
        execution_guard: Optional[ExecutionGuard] = None,
    ) -> None:
        self.policy = policy
        self.execution_guard = execution_guard

    def validate(
        self,
        intent: TradeIntent,
        ctx: RiskCheckContext,
        *,
        daily_unrealized_pnl: Optional[Decimal] = None,
        has_open_positions: Optional[bool] = None,
    ) -> RiskCheckResult:
        """执行全部风控与精度校验，并返回建议仓位。"""
        reasons: List[str] = []

        if self.policy.kill_switch:
            reasons.append("账户 Kill-Switch 已激活，禁止开仓")

        if not intent.dry_run and not self.policy.allow_live:
            reasons.append("账户策略未开启 allow_live，拒绝实盘意图")

        eff_account_equity = (
            ctx.account_equity_quote
            if ctx.account_equity_quote is not None
            else ctx.equity_quote
        )
        eff_allocated_equity = (
            ctx.allocated_equity_quote
            if ctx.allocated_equity_quote is not None
            else ctx.equity_quote
        )

        raw_unrealized = (
            daily_unrealized_pnl
            if daily_unrealized_pnl is not None
            else ctx.daily_unrealized_pnl
        )
        eff_unrealized: Optional[Decimal] = (
            to_decimal(raw_unrealized) if raw_unrealized is not None else None
        )
        eff_has_open_positions = (
            bool(has_open_positions)
            if has_open_positions is not None
            else bool(ctx.has_open_positions)
        )
        if not intent.dry_run and eff_has_open_positions and eff_unrealized is None:
            reasons.append(
                "Fail-Closed: 实盘存在持仓但缺少最新浮亏快照 (daily_unrealized_pnl=None)，拒绝开新仓"
            )
        daily_total_pnl = (
            ctx.daily_realized_pnl + eff_unrealized
            if eff_unrealized is not None
            else ctx.daily_realized_pnl
        )

        if self.policy.max_daily_loss_pct is not None:
            if eff_account_equity is None or eff_account_equity <= ZERO:
                reasons.append(
                    f"Fail-Closed: 启用了日内亏损比例熔断 (max_daily_loss_pct={self.policy.max_daily_loss_pct}) "
                    f"但缺少有效账户权益 ({eff_account_equity})"
                )
            else:
                eff_daily_loss_cap = self.policy.effective_daily_loss_quote(eff_account_equity)
                if daily_total_pnl <= -eff_daily_loss_cap:
                    reasons.append(
                        f"触发日内亏损熔断(含浮亏): 当前 {daily_total_pnl} "
                        f"(已实现={ctx.daily_realized_pnl}, 未实现={eff_unrealized}) <= -{eff_daily_loss_cap}"
                    )
        else:
            eff_daily_loss_cap = self.policy.max_daily_loss_quote
            if daily_total_pnl <= -eff_daily_loss_cap:
                reasons.append(
                    f"触发日内亏损熔断(含浮亏): 当前 {daily_total_pnl} "
                    f"(已实现={ctx.daily_realized_pnl}, 未实现={eff_unrealized}) <= -{eff_daily_loss_cap}"
                )

        if ctx.open_positions_count >= self.policy.max_open_positions:
            reasons.append(
                f"已达最大同时持仓数上限: {ctx.open_positions_count} >= {self.policy.max_open_positions}"
            )

        # P2-04 / v3.2: 同账号同标的互斥校验（启用虚拟子账本并发时放行多策略共享单账号）
        if intent.symbol in ctx.active_symbols_for_account and not ctx.allow_virtual_subledger_concurrency:
            if not ctx.hedge_mode:
                reasons.append(
                    f"同账号同标的互斥: 账号 {intent.account_id} 在 {intent.symbol} 已有活跃意图"
                )
            elif not intent.position_side:
                reasons.append(
                    f"双向持仓模式 (hedge_mode) 下 {intent.symbol} 并发意图必须显式指定 position_side"
                )

        if intent.risk_budget_quote > self.policy.max_single_risk_quote:
            reasons.append(
                f"单笔风险预算超限: {intent.risk_budget_quote} > {self.policy.max_single_risk_quote}"
            )
        if self.policy.max_single_risk_pct is not None:
            if eff_allocated_equity is None or eff_allocated_equity <= ZERO:
                reasons.append(
                    f"Fail-Closed: 启用了单笔风险比例上限 (max_single_risk_pct={self.policy.max_single_risk_pct}) "
                    f"但缺少有效分配权益 ({eff_allocated_equity})"
                )
            else:
                pct_cap = self.policy.effective_single_risk_quote(eff_allocated_equity)
                if intent.risk_budget_quote > pct_cap:
                    reasons.append(
                        f"单笔风险预算超过权益百分比上限: {intent.risk_budget_quote} > {pct_cap} "
                        f"(权益 {eff_allocated_equity} × {self.policy.max_single_risk_pct})"
                    )

        eff_leverage = intent.leverage if intent.leverage is not None else Decimal("1")
        us_open_capped = False
        macro_regime_capped = False
        macro_event: Optional[str] = None
        if self.execution_guard is not None:
            if ctx.ts_ms is None:
                reasons.append("Fail-Closed: 启用了执行护栏 (execution_guard) 但缺少时间戳 (ts_ms=None)")
            else:
                g_eval = self.execution_guard.evaluate(
                    ctx.ts_ms,
                    requested_leverage=eff_leverage,
                    symbol=intent.symbol,
                    asset_profile=ctx.asset_profile,
                )
                if not g_eval.allow_entry:
                    macro_event = g_eval.macro_event
                    reasons.append(f"执行护栏拦截: {g_eval.block_reason}")
                elif g_eval.leverage_cap is not None and eff_leverage > g_eval.leverage_cap:
                    eff_leverage = g_eval.leverage_cap
                    us_open_capped = True

        # Agent 宏观状态机杠杆约束（与 ex_macro_regime 标签对齐）
        if intent.macro_regime:
            mr = intent.macro_regime.lower().strip()
            regime_cap: Optional[Decimal] = None
            if mr in ("risk_off_systemic", "liquidity_squeeze"):
                regime_cap = Decimal("1.00") if intent.direction == TradeDirection.LONG else Decimal("1.75")
            elif mr in ("rate_shock", "risk_off_broad", "risk_off_mild"):
                if intent.direction == TradeDirection.LONG:
                    regime_cap = Decimal("1.25")
            elif mr == "risk_on":
                if intent.direction == TradeDirection.SHORT:
                    regime_cap = Decimal("1.25")
            if regime_cap is not None and eff_leverage > regime_cap:
                eff_leverage = regime_cap
                macro_regime_capped = True

        if eff_leverage > self.policy.max_leverage:
            reasons.append(
                f"杠杆倍数超限: {eff_leverage} > {self.policy.max_leverage}"
            )

        raw_entry = intent.entry_price if intent.entry_price is not None else ctx.reference_price
        if raw_entry <= ZERO:
            reasons.append(f"参考入场价无效: {raw_entry}")
            return RiskCheckResult(approved=False, reasons=reasons)

        price_tick = ctx.market_precision.price_tick
        amount_step = ctx.market_precision.amount_step
        contract_size = ctx.market_precision.contract_size or Decimal("1")
        q_entry = quantize_to_step(raw_entry, price_tick)
        q_sl = quantize_to_step(intent.stop_loss, price_tick)

        if intent.direction == TradeDirection.LONG and q_sl >= q_entry:
            reasons.append(f"量化后做多止损 ({q_sl}) 不低于入场价 ({q_entry})")
        elif intent.direction == TradeDirection.SHORT and q_sl <= q_entry:
            reasons.append(f"量化后做空止损 ({q_sl}) 不高于入场价 ({q_entry})")

        stop_distance = abs(q_entry - q_sl)
        if stop_distance <= ZERO:
            reasons.append("止损距离量化后为 0")
            return RiskCheckResult(
                approved=False,
                reasons=reasons,
                quantized_entry=q_entry,
                quantized_stop_loss=q_sl,
            )

        effective_risk_budget = intent.risk_budget_quote
        if (
            self.policy.max_single_risk_pct is not None
            and eff_allocated_equity is not None
            and eff_allocated_equity > ZERO
        ):
            effective_risk_budget = min(
                effective_risk_budget,
                self.policy.effective_single_risk_quote(eff_allocated_equity),
            )
        risk_qty = effective_risk_budget / (stop_distance * contract_size)
        effective_max_notional = intent.max_notional_quote
        if eff_allocated_equity is not None:
            pos_alloc_eq = max(ZERO, eff_allocated_equity)
            equity_notional_cap = pos_alloc_eq * eff_leverage
            # AUD-SC-P1-08: Do not let 4-decimal truncation of effective_leverage
            # shave off a sub-0.0001*equity sliver from an explicit max_notional_quote
            # that is already within the hard policy max_leverage cap.
            policy_notional_cap = pos_alloc_eq * self.policy.max_leverage
            rounding_tol = pos_alloc_eq * Decimal("0.0001")
            if (
                effective_max_notional > equity_notional_cap
                and (effective_max_notional - equity_notional_cap) <= rounding_tol
                and effective_max_notional <= policy_notional_cap
            ):
                equity_notional_cap = effective_max_notional
            effective_max_notional = min(effective_max_notional, equity_notional_cap)
        if ctx.available_margin_quote is not None:
            margin_notional_cap = max(ZERO, ctx.available_margin_quote) * eff_leverage
            effective_max_notional = min(effective_max_notional, margin_notional_cap)
        cap_qty = effective_max_notional / (q_entry * contract_size)
        q_qty = floor_to_step(min(risk_qty, cap_qty), amount_step)

        if q_qty <= ZERO:
            reasons.append("按步长向下取整后下单数量为 0")
        else:
            if not check_min_amount(q_qty, ctx.market_precision.min_amount):
                reasons.append(
                    f"数量 {q_qty} 低于交易所最小下单量 {ctx.market_precision.min_amount}"
                )
            if not check_min_notional(
                q_entry * contract_size, q_qty, ctx.market_precision.min_notional
            ):
                reasons.append(
                    f"名义额 {q_entry * contract_size * q_qty} 低于最小名义额 "
                    f"{ctx.market_precision.min_notional}"
                )

            # v4.0 P0-2 / AUD-SC-P0-01 / AUD-SC-P0-04: 全仓/单标的/相关性分组组合总名义敞口上限校验（严格 Fail-Closed）
            new_notional = q_entry * q_qty * contract_size
            if self.policy.max_account_gross_leverage is not None:
                if eff_account_equity is None or eff_account_equity <= ZERO:
                    reasons.append("Fail-Closed: 启用了全仓总杠杆上限但缺少有效账户权益")
                elif ctx.open_positions_count > 0 and ctx.account_gross_notional_quote is None:
                    reasons.append(
                        "Fail-Closed: 存在持仓但缺少全仓总名义敞口数据 (account_gross_notional_quote=None)"
                    )
                else:
                    existing_acct = (
                        ctx.account_gross_notional_quote
                        if ctx.account_gross_notional_quote is not None
                        else ZERO
                    )
                    max_acct_notional = eff_account_equity * self.policy.max_account_gross_leverage
                    if existing_acct + new_notional > max_acct_notional:
                        reasons.append(
                            f"超过全仓总名义杠杆上限: 已有 {existing_acct} + 新增 {new_notional} "
                            f"> {max_acct_notional} ({self.policy.max_account_gross_leverage}x)"
                        )

            if self.policy.max_symbol_gross_leverage is not None:
                if eff_account_equity is None or eff_account_equity <= ZERO:
                    reasons.append("Fail-Closed: 启用了单标的杠杆上限但缺少有效账户权益")
                elif (
                    ctx.open_positions_count > 0
                    and not ctx.active_symbols_for_account
                    and ctx.symbol_gross_notional_quote is None
                ):
                    reasons.append(
                        f"Fail-Closed: 存在持仓 (open_positions_count={ctx.open_positions_count}) "
                        f"但缺少活跃标的集合 (active_symbols_for_account) 与单标的名义敞口数据"
                    )
                elif (
                    ctx.open_positions_count > 0
                    and intent.symbol in ctx.active_symbols_for_account
                    and ctx.symbol_gross_notional_quote is None
                ):
                    reasons.append(
                        f"Fail-Closed: {intent.symbol} 存在活跃仓位但缺少单标的名义敞口数据"
                    )
                else:
                    existing_sym = (
                        ctx.symbol_gross_notional_quote
                        if ctx.symbol_gross_notional_quote is not None
                        else ZERO
                    )
                    max_sym_notional = eff_account_equity * self.policy.max_symbol_gross_leverage
                    if existing_sym + new_notional > max_sym_notional:
                        reasons.append(
                            f"超过单标的 {intent.symbol} 名义杠杆上限: 已有 {existing_sym} + 新增 {new_notional} "
                            f"> {max_sym_notional} ({self.policy.max_symbol_gross_leverage}x)"
                        )

            corr_group = (
                getattr(ctx.asset_profile, "correlation_group", None)
                if ctx.asset_profile is not None
                else None
            )
            if self.policy.correlated_group_max_leverage is not None:
                if ctx.asset_profile is None or not corr_group:
                    reasons.append(
                        "Fail-Closed: 启用了相关性分组杠杆上限 (correlated_group_max_leverage) "
                        "但缺少 asset_profile 或 correlation_group"
                    )
                elif eff_account_equity is None or eff_account_equity <= ZERO:
                    reasons.append(f"Fail-Closed: 启用了分组 {corr_group} 杠杆上限但缺少有效账户权益")
                elif ctx.open_positions_count > 0 and ctx.group_gross_notional_quote is None:
                    reasons.append(
                        f"Fail-Closed: 存在持仓但缺少相关性分组 {corr_group} 名义敞口数据"
                    )
                else:
                    existing_grp = (
                        ctx.group_gross_notional_quote
                        if ctx.group_gross_notional_quote is not None
                        else ZERO
                    )
                    max_grp_notional = eff_account_equity * self.policy.correlated_group_max_leverage
                    if existing_grp + new_notional > max_grp_notional:
                        reasons.append(
                            f"超过相关性分组 {corr_group} 名义杠杆上限: 已有 {existing_grp} + 新增 {new_notional} "
                            f"> {max_grp_notional} ({self.policy.correlated_group_max_leverage}x)"
                        )

        if reasons:
            return RiskCheckResult(
                approved=False,
                reasons=reasons,
                quantized_entry=q_entry,
                quantized_stop_loss=q_sl,
                effective_leverage=eff_leverage,
                us_open_capped=us_open_capped,
                macro_blackout_event=macro_event,
                macro_regime_capped=macro_regime_capped,
            )

        return RiskCheckResult(
            approved=True,
            reasons=[],
            quantized_entry=q_entry,
            quantized_stop_loss=q_sl,
            suggested_qty=q_qty,
            estimated_notional=q_entry * q_qty * contract_size,
            estimated_max_loss=stop_distance * q_qty * contract_size,
            effective_leverage=eff_leverage,
            us_open_capped=us_open_capped,
            macro_blackout_event=macro_event,
            macro_regime_capped=macro_regime_capped,
        )


# --------------------------------------------------------------------------- #
# 组合层风控（P2-04：跨账号总持仓数、跨账号总日内亏损与全局 Kill-Switch）
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PortfolioRiskPolicy:
    """跨账号组合级风控策略。"""

    max_total_open_positions: int = 6
    max_total_daily_loss_quote: Decimal = Decimal("300")
    global_kill_switch_enabled: bool = True
    global_kill_switch: bool = False

    def __post_init__(self) -> None:
        if int(self.max_total_open_positions) < 1:
            raise ValueError("max_total_open_positions 必须 >= 1")
        object.__setattr__(self, "max_total_open_positions", int(self.max_total_open_positions))
        loss_dec = to_decimal(self.max_total_daily_loss_quote)
        if loss_dec is None or loss_dec <= ZERO:
            raise ValueError("max_total_daily_loss_quote 必须 > 0")
        object.__setattr__(self, "max_total_daily_loss_quote", loss_dec)
        object.__setattr__(self, "global_kill_switch_enabled", bool(self.global_kill_switch_enabled))
        object.__setattr__(self, "global_kill_switch", bool(self.global_kill_switch))

    @classmethod
    def from_dict(cls, raw: Optional[Mapping[str, Any]]) -> "PortfolioRiskPolicy":
        if not raw:
            return cls()
        return cls(
            max_total_open_positions=int(raw.get("max_total_open_positions", 6)),
            max_total_daily_loss_quote=Decimal(
                str(raw.get("max_total_daily_loss_quote", "300"))
            ),
            global_kill_switch_enabled=bool(raw.get("global_kill_switch_enabled", True)),
            global_kill_switch=bool(raw.get("global_kill_switch", False)),
        )


@dataclass(frozen=True)
class PortfolioRiskCheckResult:
    """组合层风控检查结果。"""

    approved: bool
    reasons: List[str] = field(default_factory=list)
    kill_switch_triggered: bool = False


class PortfolioRiskGuard:
    """跨账号组合风控闸门：监控总持仓数、总日内亏损与全局 Kill-Switch。"""

    def __init__(self, policy: PortfolioRiskPolicy) -> None:
        self.policy = policy
        self._kill_switch_active: bool = bool(policy.global_kill_switch)
        self._kill_switch_reason: Optional[str] = (
            "policy_initial_kill_switch" if self._kill_switch_active else None
        )

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    @property
    def kill_switch_reason(self) -> Optional[str]:
        return self._kill_switch_reason

    def trigger_kill_switch(self, reason: str = "manual") -> None:
        self._kill_switch_active = True
        self._kill_switch_reason = str(reason or "manual")

    def reset_kill_switch(self) -> None:
        self._kill_switch_active = False
        self._kill_switch_reason = None

    def validate(
        self,
        *,
        total_open_positions: int,
        total_daily_realized_pnl: Decimal,
    ) -> PortfolioRiskCheckResult:
        """评估当前跨账号组合状态是否允许继续开新仓。"""
        reasons: List[str] = []
        triggered = False

        if self._kill_switch_active:
            reasons.append(
                f"组合全局 Kill-Switch 已激活 ({self._kill_switch_reason or 'active'})，禁止开仓"
            )

        if total_daily_realized_pnl <= -self.policy.max_total_daily_loss_quote:
            msg = (
                f"触发组合总日内亏损熔断: {total_daily_realized_pnl} <= "
                f"-{self.policy.max_total_daily_loss_quote}"
            )
            reasons.append(msg)
            if self.policy.global_kill_switch_enabled and not self._kill_switch_active:
                self.trigger_kill_switch(msg)
                triggered = True

        if total_open_positions >= self.policy.max_total_open_positions:
            reasons.append(
                f"已达组合总持仓上限: {total_open_positions} >= {self.policy.max_total_open_positions}"
            )

        return PortfolioRiskCheckResult(
            approved=not reasons,
            reasons=reasons,
            kill_switch_triggered=triggered,
        )
