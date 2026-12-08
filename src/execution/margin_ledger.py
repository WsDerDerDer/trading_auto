# -*- coding: utf-8 -*-
"""Single-Margin-Pool Virtual Sub-Ledger Accounting (UnifiedMarginLedger).

Strict Design Compliance (v3.1):
- All 3 strategies (RBOT, DMRR, BBSS) share ONE account cash/margin pool E_t
  while maintaining independent virtual positions and native software TP/SL.
- E_drain = sum_{j in DRAINING} (|q_j| * P / L_j + max(0, -U_j))
  where U_j = q_j * (P - entry_price_j).
- Available equity for active strategies: E_avail = max(0, E_t - E_drain).
- Account-level maintenance margin check on every 30m clock tick:
  MMR = 0.025, liq_fee_rate = 0.005.
- 8h UTC funding settlement (00:00 / 08:00 / 16:00 UTC):
    * STANDARD: non-bear +0.01%/8h (+0.0001), bear -0.01%/8h (-0.0001).
    * EXTREME_NEG_BEAR: non-bear +0.01%/8h (+0.0001), bear -0.05%/8h (-0.0005).
  Sign convention: payment = -q * P * funding_rate (longs pay when rate > 0;
  shorts pay when rate < 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from routing.types import ALL_STRATEGY_IDS, FundingProfile, StrategyLifecycle


@dataclass
class VirtualPosition:
    """Independent virtual position held by one strategy inside the shared margin pool."""

    strategy_id: str
    qty: float = 0.0  # signed: >0 long, <0 short, 0 flat
    entry_price: float = 0.0
    leverage: float = 5.0
    lifecycle: StrategyLifecycle = StrategyLifecycle.ACTIVE
    entry_ts: Optional[int] = None
    realized_pnl_accum: float = 0.0
    fees_accum: float = 0.0
    funding_accum: float = 0.0

    @property
    def is_open(self) -> bool:
        return abs(self.qty) > 1e-12

    @property
    def side(self) -> Optional[str]:
        if self.qty > 1e-12:
            return "long"
        if self.qty < -1e-12:
            return "short"
        return None


@dataclass(frozen=True)
class VirtualFill:
    strategy_id: str
    ts: int
    signed_qty: float
    price: float
    fee: float
    realized_pnl: float
    is_maker: bool = False


@dataclass(frozen=True)
class RoundTripRecord:
    strategy_id: str
    entry_ts: int
    exit_ts: int
    side: str
    net_pnl: float


@dataclass(frozen=True)
class LiquidationRecord:
    ts: int
    mark_price: float
    equity_before: float
    maintenance_margin: float
    liquidation_fee: float
    closed_positions: Dict[str, float] = field(default_factory=dict)


class UnifiedMarginLedger:
    """Single-margin-pool accounting engine with virtual per-strategy sub-ledgers."""

    def __init__(
        self,
        *,
        initial_cash: float = 10_000.0,
        account_leverage: float = 5.0,
        mmr: float = 0.025,
        liq_fee_rate: float = 0.005,
        taker_fee_rate: float = 0.0005,
        maker_fee_rate: float = 0.0002,
        funding_profile: FundingProfile = FundingProfile.STANDARD,
        strategy_ids: Iterable[str] = ALL_STRATEGY_IDS,
    ) -> None:
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.account_leverage = float(account_leverage)
        self.mmr = float(mmr)
        self.liq_fee_rate = float(liq_fee_rate)
        self.taker_fee_rate = float(taker_fee_rate)
        self.maker_fee_rate = float(maker_fee_rate)
        self.funding_profile = funding_profile

        self.positions: Dict[str, VirtualPosition] = {
            sid: VirtualPosition(strategy_id=sid, leverage=self.account_leverage)
            for sid in strategy_ids
        }

        self.total_fees: float = 0.0
        self.total_funding_pnl: float = 0.0  # >0 received, <0 paid
        self.realized_pnl_total: float = 0.0
        self.turnover_quote: float = 0.0
        self.liquidation_count: int = 0
        self.bankruptcy_deficit: float = 0.0

        self.fills: List[VirtualFill] = []
        self.round_trips: List[RoundTripRecord] = []
        self.liquidations: List[LiquidationRecord] = []

    def get_position(self, strategy_id: str) -> VirtualPosition:
        if strategy_id not in self.positions:
            self.positions[strategy_id] = VirtualPosition(
                strategy_id=strategy_id, leverage=self.account_leverage
            )
        return self.positions[strategy_id]

    def set_lifecycle(self, strategy_id: str, lifecycle: StrategyLifecycle) -> None:
        self.get_position(strategy_id).lifecycle = lifecycle

    def unrealized_pnl(self, strategy_id: str, mark_price: float) -> float:
        pos = self.get_position(strategy_id)
        if not pos.is_open:
            return 0.0
        return pos.qty * (float(mark_price) - pos.entry_price)

    def total_unrealized_pnl(self, mark_price: float) -> float:
        p = float(mark_price)
        return sum(
            pos.qty * (p - pos.entry_price)
            for pos in self.positions.values()
            if pos.is_open
        )

    def total_equity(self, mark_price: float) -> float:
        return self.cash + self.total_unrealized_pnl(mark_price)

    def compute_e_drain(
        self,
        mark_price: float,
        draining_ids: Optional[Iterable[str]] = None,
    ) -> float:
        """Compute E_drain = sum_{j in DRAINING} (|q_j| * P / L_j + max(0, -U_j))."""
        p = float(mark_price)
        if draining_ids is not None:
            target_set = set(draining_ids)
        else:
            target_set = {
                sid
                for sid, pos in self.positions.items()
                if pos.lifecycle == StrategyLifecycle.DRAINING
            }

        e_drain = 0.0
        for sid in target_set:
            pos = self.positions.get(sid)
            if pos is None or not pos.is_open:
                continue
            u = pos.qty * (p - pos.entry_price)
            im = abs(pos.qty) * p / max(pos.leverage, 1e-9)
            loss_buf = max(0.0, -u)
            e_drain += im + loss_buf
        return e_drain

    def available_equity_for_active(
        self,
        mark_price: float,
        draining_ids: Optional[Iterable[str]] = None,
    ) -> float:
        """Free equity available to allocate across ACTIVE strategies: max(0, E_t - E_drain)."""
        eq = self.total_equity(mark_price)
        e_drain = self.compute_e_drain(mark_price, draining_ids=draining_ids)
        return max(0.0, eq - e_drain)

    def total_initial_margin(self, mark_price: float) -> float:
        p = float(mark_price)
        return sum(
            abs(pos.qty) * p / max(pos.leverage, 1e-9)
            for pos in self.positions.values()
            if pos.is_open
        )

    def available_margin(self, mark_price: float) -> float:
        return max(0.0, self.total_equity(mark_price) - self.total_initial_margin(mark_price))

    def maintenance_margin(self, mark_price: float) -> float:
        p = float(mark_price)
        return sum(
            abs(pos.qty) * p * self.mmr
            for pos in self.positions.values()
            if pos.is_open
        )

    def execute_trade(
        self,
        strategy_id: str,
        signed_qty: float,
        fill_price: float,
        *,
        ts: int = 0,
        is_maker: bool = False,
        leverage: Optional[float] = None,
    ) -> VirtualFill:
        """Apply a virtual fill for ``strategy_id`` to the shared cash pool."""
        dq = float(signed_qty)
        px = float(fill_price)
        pos = self.get_position(strategy_id)

        fee_rate = self.maker_fee_rate if is_maker else self.taker_fee_rate
        notional = abs(dq) * px
        fee = notional * fee_rate
        self.cash -= fee
        self.total_fees += fee
        self.turnover_quote += notional

        realized = 0.0
        old_qty = pos.qty

        if abs(old_qty) <= 1e-12:
            # Opening fresh position
            pos.qty = dq
            pos.entry_price = px
            pos.leverage = float(leverage) if leverage is not None else self.account_leverage
            pos.entry_ts = int(ts)
            pos.realized_pnl_accum = 0.0
            pos.fees_accum = fee
            pos.funding_accum = 0.0
        elif (old_qty > 0 and dq > 0) or (old_qty < 0 and dq < 0):
            # Adding to existing position
            new_qty = old_qty + dq
            pos.entry_price = (abs(old_qty) * pos.entry_price + abs(dq) * px) / abs(new_qty)
            pos.qty = new_qty
            if leverage is not None:
                pos.leverage = float(leverage)
            pos.fees_accum += fee
        else:
            # Reducing, closing, or flipping position
            close_mag = min(abs(old_qty), abs(dq))
            close_fee_ratio = close_mag / max(abs(dq), 1e-12)
            close_fee = fee * close_fee_ratio
            open_fee = fee - close_fee
            sign_old = 1.0 if old_qty > 0 else -1.0
            realized = sign_old * close_mag * (px - pos.entry_price)
            self.cash += realized
            self.realized_pnl_total += realized
            pos.realized_pnl_accum += realized
            pos.fees_accum += close_fee

            new_qty = old_qty + dq
            if abs(new_qty) <= 1e-12:
                # Fully closed -> record round trip
                net_rt_pnl = pos.realized_pnl_accum - pos.fees_accum + pos.funding_accum
                self.round_trips.append(
                    RoundTripRecord(
                        strategy_id=strategy_id,
                        entry_ts=pos.entry_ts or int(ts),
                        exit_ts=int(ts),
                        side="long" if old_qty > 0 else "short",
                        net_pnl=net_rt_pnl,
                    )
                )
                pos.qty = 0.0
                pos.entry_price = 0.0
                pos.entry_ts = None
                pos.realized_pnl_accum = 0.0
                pos.fees_accum = 0.0
                pos.funding_accum = 0.0
            elif (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
                # Flipped: charge close_fee to closed leg and carry open_fee to new leg
                net_rt_pnl = pos.realized_pnl_accum - pos.fees_accum + pos.funding_accum
                self.round_trips.append(
                    RoundTripRecord(
                        strategy_id=strategy_id,
                        entry_ts=pos.entry_ts or int(ts),
                        exit_ts=int(ts),
                        side="long" if old_qty > 0 else "short",
                        net_pnl=net_rt_pnl,
                    )
                )
                pos.qty = new_qty
                pos.entry_price = px
                pos.leverage = float(leverage) if leverage is not None else self.account_leverage
                pos.entry_ts = int(ts)
                pos.realized_pnl_accum = 0.0
                pos.fees_accum = open_fee
                pos.funding_accum = 0.0
            else:
                # Partial close
                pos.qty = new_qty

        vf = VirtualFill(
            strategy_id=strategy_id,
            ts=int(ts),
            signed_qty=dq,
            price=px,
            fee=fee,
            realized_pnl=realized,
            is_maker=is_maker,
        )
        self.fills.append(vf)
        return vf

    def funding_rate_for_regime(self, *, is_bear: bool) -> float:
        """Return 8h funding rate for current regime and FundingProfile."""
        if is_bear:
            if self.funding_profile == FundingProfile.EXTREME_NEG_BEAR:
                return -0.0005  # -0.05% / 8h
            return -0.0001  # -0.01% / 8h
        return 0.0001  # +0.01% / 8h

    def settle_funding(self, ts_ms: int, mark_price: float, *, is_bear: bool) -> float:
        """Settle 8h UTC funding across all open virtual positions.

        payment = -q * P * rate:
          - rate > 0: longs pay (-), shorts receive (+)
          - rate < 0: longs receive (+), shorts pay (-)
        """
        rate = self.funding_rate_for_regime(is_bear=is_bear)
        p = float(mark_price)
        net_payment = 0.0
        for pos in self.positions.values():
            if not pos.is_open:
                continue
            payment = -pos.qty * p * rate
            self.cash += payment
            self.total_funding_pnl += payment
            pos.funding_accum += payment
            net_payment += payment
        return net_payment

    def check_and_liquidate(self, ts_ms: int, mark_price: float) -> bool:
        """Check account-level maintenance margin; liquidate all positions if E_t <= MM_t."""
        p = float(mark_price)
        mm = self.maintenance_margin(p)
        if mm <= 0.0:
            return False
        eq = self.total_equity(p)
        if eq > mm:
            return False

        # Trigger account-level liquidation
        closed_map: Dict[str, float] = {}
        total_notional = 0.0
        for sid, pos in self.positions.items():
            if not pos.is_open:
                continue
            closed_map[sid] = pos.qty
            notional = abs(pos.qty) * p
            total_notional += notional
            realized = pos.qty * (p - pos.entry_price)
            self.cash += realized
            self.realized_pnl_total += realized

            net_rt_pnl = pos.realized_pnl_accum + realized - pos.fees_accum + pos.funding_accum
            self.round_trips.append(
                RoundTripRecord(
                    strategy_id=sid,
                    entry_ts=pos.entry_ts or int(ts_ms),
                    exit_ts=int(ts_ms),
                    side="long" if pos.qty > 0 else "short",
                    net_pnl=net_rt_pnl,
                )
            )
            pos.qty = 0.0
            pos.entry_price = 0.0
            pos.entry_ts = None
            pos.realized_pnl_accum = 0.0
            pos.fees_accum = 0.0
            pos.funding_accum = 0.0

        liq_fee = total_notional * self.liq_fee_rate
        self.cash -= liq_fee
        self.total_fees += liq_fee
        if self.cash < 0.0:
            self.bankruptcy_deficit += -self.cash
            self.cash = 0.0

        self.liquidation_count += 1
        self.liquidations.append(
            LiquidationRecord(
                ts=int(ts_ms),
                mark_price=p,
                equity_before=eq,
                maintenance_margin=mm,
                liquidation_fee=liq_fee,
                closed_positions=closed_map,
            )
        )
        return True


__all__ = [
    "VirtualPosition",
    "VirtualFill",
    "RoundTripRecord",
    "LiquidationRecord",
    "UnifiedMarginLedger",
]
