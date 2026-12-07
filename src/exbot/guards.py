# -*- coding: utf-8 -*-
"""宏观事件与美股开盘时段执行护栏（ExecutionGuard）。

基于回测与归因审计的实测结论：
1. **高影响宏观事件 ±2h 禁开新仓**（FOMC/NFP/CPI/PPI/PCE/ISM/NVDA 财报）：
   在保留既有持仓与止损保护的前提下，仅屏蔽新开仓与反手，显著降低跳空回撤；
2. **美股开盘 09:00–10:00 ET 杠杆封顶 1.0x（不整段禁开）**：
   完全禁开 09:00–10:00 ET 会腰斩策略收益，而将开盘时段杠杆封顶至 ``1.0x``
   可在保留趋势/突破捕获能力的同时消除 2.84x 高杠杆 V 型反转重仓爆亏；
3. **交易所原生 Stop-Market 止损保护**：
   要求执行层挂出交易所原生止损单，避免依赖收盘 bar 检查而撞上 09:30 ET 跳空。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Iterable, Optional, Sequence, Tuple

__all__ = [
    "MacroEvent",
    "ExecutionGuardConfig",
    "GuardEvaluation",
    "ExecutionGuard",
    "DEFAULT_MACRO_EVENTS_2026",
    "et_to_utc_ms",
    "is_us_dst_utc",
    "to_et_datetime",
    "is_us_open_window",
]

UTC = timezone.utc
_EDT = timezone(timedelta(hours=-4))
_EST = timezone(timedelta(hours=-5))


def _nth_sunday_day(year: int, month: int, n: int) -> int:
    """返回指定年月第 n 个星期日的日期（1-based）。"""
    first_wd = datetime(year, month, 1, tzinfo=UTC).weekday()  # Mon=0 .. Sun=6
    days_to_first_sun = (6 - first_wd) % 7
    return 1 + days_to_first_sun + (n - 1) * 7


def is_us_dst_utc(dt_utc: datetime) -> bool:
    """判断 UTC 时间是否处于美国夏令时（EDT, UTC-4）。

    规则（2007 年起）：3 月第二个星期日 02:00 EST（07:00 UTC）开始，
    11 月第一个星期日 02:00 EDT（06:00 UTC）结束。不依赖系统 ``tzdata``。
    """
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=UTC)
    else:
        dt_utc = dt_utc.astimezone(UTC)
    year = dt_utc.year
    dst_start_utc = datetime(year, 3, _nth_sunday_day(year, 3, 2), 7, 0, tzinfo=UTC)
    dst_end_utc = datetime(year, 11, _nth_sunday_day(year, 11, 1), 6, 0, tzinfo=UTC)
    return dst_start_utc <= dt_utc < dst_end_utc


def to_et_datetime(ts_ms: int) -> datetime:
    """将毫秒 UTC 时间戳转换为美东时间（自动处理夏令时 EDT/EST）。"""
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
    tz = _EDT if is_us_dst_utc(dt_utc) else _EST
    return dt_utc.astimezone(tz)


def et_to_utc_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    """将美东墙钟时间转换为毫秒 UTC 时间戳（自动处理 DST）。"""
    dst_start = datetime(year, 3, _nth_sunday_day(year, 3, 2), 2, 0)
    dst_end = datetime(year, 11, _nth_sunday_day(year, 11, 1), 2, 0)
    naive = datetime(year, month, day, hour, minute)
    tz = _EDT if dst_start <= naive < dst_end else _EST
    return int(datetime(year, month, day, hour, minute, tzinfo=tz).astimezone(UTC).timestamp() * 1000)


def is_us_open_window(
    ts_ms: int,
    start_hhmm: Tuple[int, int] = (9, 0),
    end_hhmm: Tuple[int, int] = (10, 0),
) -> bool:
    """判断时间戳是否落在美股工作日开盘高波动窗口（默认 09:00–10:00 ET）。"""
    dt_et = to_et_datetime(ts_ms)
    if dt_et.weekday() >= 5:
        return False
    hm = dt_et.hour * 60 + dt_et.minute
    start_m = start_hhmm[0] * 60 + start_hhmm[1]
    end_m = end_hhmm[0] * 60 + end_hhmm[1]
    return start_m <= hm <= end_m


@dataclass(frozen=True)
class MacroEvent:
    """高影响宏观事件或关键财报时间点。"""

    name: str
    ts_ms: int


# 2026 年已排期高影响美国宏观事件与 NVDA 财报（UTC 毫秒时间戳）
DEFAULT_MACRO_EVENTS_2026: Tuple[MacroEvent, ...] = (
    # FOMC (14:00 ET)
    MacroEvent("FOMC", et_to_utc_ms(2026, 6, 17, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2026, 7, 29, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2026, 9, 16, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2026, 10, 28, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2026, 12, 9, 14, 0)),
    # NFP (08:30 ET)
    MacroEvent("NFP", et_to_utc_ms(2026, 6, 5, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 7, 2, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 8, 7, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 9, 4, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 10, 2, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 11, 6, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2026, 12, 4, 8, 30)),
    # CPI (08:30 ET)
    MacroEvent("CPI", et_to_utc_ms(2026, 6, 10, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 7, 14, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 8, 12, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 9, 11, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 10, 14, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 11, 10, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2026, 12, 10, 8, 30)),
    # PPI (08:30 ET)
    MacroEvent("PPI", et_to_utc_ms(2026, 7, 15, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2026, 8, 13, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2026, 9, 10, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2026, 10, 15, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2026, 11, 13, 8, 30)),
    # PCE (08:30 ET)
    MacroEvent("PCE", et_to_utc_ms(2026, 7, 31, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 8, 27, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 9, 30, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 10, 29, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 11, 25, 8, 30)),
    # ISM Mfg PMI (10:00 ET)
    MacroEvent("ISM", et_to_utc_ms(2026, 7, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 8, 3, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 9, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 10, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 11, 2, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 12, 1, 10, 0)),
    # NVDA Earnings (16:20 ET after-close)
    MacroEvent("NVDA", et_to_utc_ms(2026, 8, 26, 16, 20)),
    MacroEvent("NVDA", et_to_utc_ms(2026, 11, 17, 16, 20)),
)


@dataclass(frozen=True)
class ExecutionGuardConfig:
    """执行护栏配置。"""

    macro_blackout_enabled: bool = True
    macro_before_hours: float = 2.0
    macro_after_hours: float = 2.0
    us_open_cap_enabled: bool = True
    us_open_max_leverage: Decimal = Decimal("1.00")
    us_open_start_hhmm: Tuple[int, int] = (9, 0)
    us_open_end_hhmm: Tuple[int, int] = (10, 0)
    require_exchange_stop_loss: bool = True
    use_default_events: bool = True
    extra_events: Tuple[MacroEvent, ...] = ()


@dataclass(frozen=True)
class GuardEvaluation:
    """单次执行护栏评估结果。"""

    allow_entry: bool
    block_reason: Optional[str] = None
    macro_event: Optional[str] = None
    us_open_active: bool = False
    leverage_cap: Optional[Decimal] = None
    require_exchange_stop_loss: bool = True


class ExecutionGuard:
    """宏观 ±2h 禁开 + 美股开盘 1.0x 杠杆封顶 + 原生止损护栏。"""

    def __init__(
        self,
        config: Optional[ExecutionGuardConfig] = None,
        events: Optional[Sequence[MacroEvent]] = None,
    ) -> None:
        self.config = config or ExecutionGuardConfig()
        merged: list[MacroEvent] = []
        if events is not None:
            merged.extend(events)
        elif self.config.use_default_events:
            merged.extend(DEFAULT_MACRO_EVENTS_2026)
        if self.config.extra_events:
            merged.extend(self.config.extra_events)
        self.events: Tuple[MacroEvent, ...] = tuple(merged)

    def find_active_macro_event(self, ts_ms: int) -> Optional[MacroEvent]:
        """若 ``ts_ms`` 落在任一宏观事件 ``[-before, +after]`` 窗口内，返回该事件。"""
        if not self.config.macro_blackout_enabled:
            return None
        b_ms = int(self.config.macro_before_hours * 3_600_000)
        a_ms = int(self.config.macro_after_hours * 3_600_000)
        for ev in self.events:
            if (ev.ts_ms - b_ms) <= ts_ms <= (ev.ts_ms + a_ms):
                return ev
        return None

    def evaluate(
        self,
        ts_ms: int,
        requested_leverage: Optional[Decimal] = None,
    ) -> GuardEvaluation:
        """评估当前时间点是否允许新开仓，以及是否需要美股开盘降杠杆。"""
        ev = self.find_active_macro_event(ts_ms)
        if ev is not None:
            return GuardEvaluation(
                allow_entry=False,
                block_reason=f"macro_blackout:{ev.name}",
                macro_event=ev.name,
                us_open_active=False,
                leverage_cap=None,
                require_exchange_stop_loss=self.config.require_exchange_stop_loss,
            )

        us_open = False
        lev_cap: Optional[Decimal] = None
        if self.config.us_open_cap_enabled and is_us_open_window(
            ts_ms,
            self.config.us_open_start_hhmm,
            self.config.us_open_end_hhmm,
        ):
            us_open = True
            lev_cap = self.config.us_open_max_leverage
            if requested_leverage is not None and requested_leverage < lev_cap:
                lev_cap = requested_leverage

        return GuardEvaluation(
            allow_entry=True,
            block_reason=None,
            macro_event=None,
            us_open_active=us_open,
            leverage_cap=lev_cap,
            require_exchange_stop_loss=self.config.require_exchange_stop_loss,
        )

    def effective_leverage(self, ts_ms: int, requested_leverage: Decimal) -> Decimal:
        """返回经美股开盘护栏封顶后的有效杠杆。"""
        res = self.evaluate(ts_ms, requested_leverage=requested_leverage)
        if res.leverage_cap is not None:
            return min(requested_leverage, res.leverage_cap)
        return requested_leverage
