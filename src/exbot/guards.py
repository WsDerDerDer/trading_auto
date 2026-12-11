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

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "MacroEvent",
    "ExecutionGuardConfig",
    "GuardEvaluation",
    "ExecutionGuard",
    "DEFAULT_MACRO_EVENTS_2026",
    "DEFAULT_MACRO_EVENTS_2027",
    "DEFAULT_MACRO_EVENTS",
    "fetch_macro_events_from_calendar",
    "et_to_utc_ms",
    "is_us_dst_utc",
    "to_et_datetime",
    "is_us_open_window",
]

logger = logging.getLogger(__name__)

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
    scope: str = "us_macro"  # "us_macro" | "symbol"
    symbols: Tuple[str, ...] = ()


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
    # AUD-SC-P2-04: 补齐 2026-12 美国 PPI（BLS 官方排期：Nov 2026 PPI，2026-12-15 08:30 ET）
    MacroEvent("PPI", et_to_utc_ms(2026, 12, 15, 8, 30)),
    # PCE (08:30 ET)
    MacroEvent("PCE", et_to_utc_ms(2026, 7, 31, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 8, 27, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 9, 30, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 10, 29, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2026, 11, 25, 8, 30)),
    # AUD-SC-P2-04: 补齐 2026-12 美国 PCE（BEA 官方排期：Nov 2026 Personal Income and Outlays，2026-12-23 08:30 ET）
    MacroEvent("PCE", et_to_utc_ms(2026, 12, 23, 8, 30)),
    # ISM Mfg PMI (10:00 ET)
    MacroEvent("ISM", et_to_utc_ms(2026, 7, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 8, 3, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 9, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 10, 1, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 11, 2, 10, 0)),
    MacroEvent("ISM", et_to_utc_ms(2026, 12, 1, 10, 0)),
    # NVDA Earnings (16:20 ET after-close)
    MacroEvent("NVDA", et_to_utc_ms(2026, 8, 26, 16, 20), scope="symbol", symbols=("SOXL/USDT:USDT", "NVDA/USDT:USDT")),
    MacroEvent("NVDA", et_to_utc_ms(2026, 11, 17, 16, 20), scope="symbol", symbols=("SOXL/USDT:USDT", "NVDA/USDT:USDT")),
)


# 2027 年已排期高影响美国宏观事件（UTC 毫秒时间戳）。
#
# 逐条核对官方源（2026-12-08 复核，全部一致）：
# * FOMC：美联储官网 2026-11-12 修订版暂定日程
#   （federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm）：
#   1/26-27、3/16-17、4/27-28、6/8-9、7/27-28、9/14-15、10/26-27（**不投票**）、
#   11/16-17。决议在会议第二天 14:00 ET 公布，因此只收录有表决的 7 次；
#   10 月战略讨论会不发布政策声明，不列入黑窗。
# * NFP：bls.gov/schedule/news_release/empSit.htm（Employment Situation，08:30 ET）。
# * CPI：bls.gov/schedule/news_release/cpi.htm（08:30 ET）。
# * PPI：bls.gov/schedule/news_release/ppi.htm（08:30 ET）。
# * PCE：bea.gov/news/schedule/next-year（Personal Income and Outlays，08:30 ET）。
#   注意 BEA 的发布日并不固定落在周五，不要按"月末周五"规则自行推导。
# * ISM / NVDA 财报 2027 官方排期未公布，**不编造**；由动态刷新钩子补齐。
# 排期可能修订：上线前仍建议用动态刷新结果覆盖，并关注 events_exhausted 告警。
DEFAULT_MACRO_EVENTS_2027: Tuple[MacroEvent, ...] = (
    # FOMC (14:00 ET，决议日)
    MacroEvent("FOMC", et_to_utc_ms(2027, 1, 27, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 3, 17, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 4, 28, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 6, 9, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 7, 28, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 9, 15, 14, 0)),
    MacroEvent("FOMC", et_to_utc_ms(2027, 11, 17, 14, 0)),
    # NFP / Employment Situation (08:30 ET)
    MacroEvent("NFP", et_to_utc_ms(2027, 1, 8, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 2, 5, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 3, 5, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 4, 2, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 5, 7, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 6, 4, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 7, 2, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 8, 6, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 9, 3, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 10, 8, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 11, 5, 8, 30)),
    MacroEvent("NFP", et_to_utc_ms(2027, 12, 3, 8, 30)),
    # CPI (08:30 ET)
    MacroEvent("CPI", et_to_utc_ms(2027, 1, 13, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 2, 11, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 3, 10, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 4, 13, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 5, 12, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 6, 10, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 7, 14, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 8, 11, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 9, 14, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 10, 14, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 11, 10, 8, 30)),
    MacroEvent("CPI", et_to_utc_ms(2027, 12, 10, 8, 30)),
    # PPI (08:30 ET)
    MacroEvent("PPI", et_to_utc_ms(2027, 1, 14, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 2, 12, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 3, 12, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 4, 14, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 5, 13, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 6, 11, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 7, 15, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 8, 10, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 9, 10, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 10, 15, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 11, 12, 8, 30)),
    MacroEvent("PPI", et_to_utc_ms(2027, 12, 15, 8, 30)),
    # PCE / Personal Income and Outlays (08:30 ET)
    MacroEvent("PCE", et_to_utc_ms(2027, 1, 28, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 2, 25, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 3, 31, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 4, 29, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 5, 27, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 6, 25, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 7, 29, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 8, 25, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 9, 30, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 10, 28, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 11, 24, 8, 30)),
    MacroEvent("PCE", et_to_utc_ms(2027, 12, 22, 8, 30)),
)

#: 内置兜底事件表（静态）。动态刷新失败时仍以此为准。
DEFAULT_MACRO_EVENTS: Tuple[MacroEvent, ...] = (
    DEFAULT_MACRO_EVENTS_2026 + DEFAULT_MACRO_EVENTS_2027
)

#: 动态刷新时关注的事件标题关键词 -> 归一化事件名。
_CALENDAR_TITLE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("FOMC", ("fomc", "federal funds rate", "fed interest rate", "fed rate")),
    ("CPI", ("cpi", "consumer price index")),
    ("NFP", ("non-farm", "nonfarm", "employment situation", "unemployment rate")),
    ("PPI", ("ppi", "producer price index")),
    ("PCE", ("pce", "personal income and outlays", "core pce")),
    ("ISM", ("ism manufacturing", "ism services", "ism non-manufacturing", "ism pmi")),
    ("GDP", ("gdp",)),
    ("RETAIL", ("retail sales",)),
)


def _parse_ff_datetime_utc(
    date_text: str,
    time_text: str,
    *,
    assume_utc: bool = True,
) -> Optional[int]:
    """把 ForexFactory 周历的 ``MM-DD-YYYY`` + ``1:30pm`` 解析为毫秒时间戳。

    实测（2026-12-08）该源的时间字段就是 **UTC**：FOMC Statement 显示
    ``7:00pm``（= 14:00 ET），RBA Cash Rate 显示 ``3:30am``（= 14:30 AEDT）。

    ``assume_utc=False`` 时按美东墙钟解析（``et_to_utc_ms``，自动处理 DST）。
    上游口径若变更，调用方必须显式切换，不要靠猜。

    ``All Day`` / ``Tentative`` / ``TBA`` / 空时间一律返回 ``None``：
    这些事件没有确定时刻，映射成当日 00:00 UTC 会生成一个**错误的黑窗**
    （既漏拦真实时刻，又误拦无关时段）。
    """
    d = (date_text or "").strip()
    t = (time_text or "").strip().lower()
    if not d:
        return None
    try:
        day = datetime.strptime(d, "%m-%d-%Y")
    except ValueError:
        return None
    if not t or t in ("all day", "tentative", "tba", "-"):
        return None
    t = t.replace(" ", "")
    ampm = None
    for suffix in ("am", "pm"):
        if t.endswith(suffix):
            ampm = suffix
            t = t[: -len(suffix)]
            break
    parts = t.split(":")
    try:
        hour = int(parts[0])
        minute = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if not assume_utc:
        return et_to_utc_ms(day.year, day.month, day.day, hour, minute)
    return int(day.replace(hour=hour, minute=minute, tzinfo=UTC).timestamp() * 1000)


def fetch_macro_events_from_calendar(
    *,
    country: str = "USD",
    impact: str = "High",
    limit: int = 200,
    assume_utc: bool = True,
) -> List[MacroEvent]:
    """从 ``exdata.news.econ_calendar`` 拉取高影响事件并归一化为 :class:`MacroEvent`。

    该源只覆盖**本周**，且存在限频（实测 429）。调用方必须容忍失败：
    抛异常时保留内置兜底表（见 :meth:`ExecutionGuard.refresh_dynamic_events`）。
    """
    from exdata import news as _news

    result = _news.econ_calendar(country=country, impact=impact, limit=limit)
    rows = result.get("events") or []
    out: List[MacroEvent] = []
    for row in rows:
        title = str(row.get("title") or "").strip()
        if not title:
            continue
        ts_ms = _parse_ff_datetime_utc(
            str(row.get("date") or ""),
            str(row.get("time") or ""),
            assume_utc=assume_utc,
        )
        if ts_ms is None:
            continue
        lowered = title.lower()
        matched = False
        for name, patterns in _CALENDAR_TITLE_PATTERNS:
            if any(p in lowered for p in patterns):
                out.append(MacroEvent(name=name, ts_ms=ts_ms, scope="us_macro"))
                matched = True
                break
        if not matched and ("nvda" in lowered or "nvidia" in lowered):
            out.append(
                MacroEvent(
                    name="NVDA",
                    ts_ms=ts_ms,
                    scope="symbol",
                    symbols=("SOXL/USDT:USDT", "NVDA/USDT:USDT"),
                )
            )
    return out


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
    #: 是否启用动态事件刷新（对接 ``ex_econ_calendar``）。
    dynamic_refresh_enabled: bool = False
    #: 动态刷新最小间隔（毫秒）。默认 6 小时。
    dynamic_refresh_interval_ms: int = 6 * 3_600_000
    #: 拉取失败后的重试基数（毫秒），按连续失败次数指数退避。
    #: 不能直接吃满整个 interval——启动瞬间一次 429 会造成 6 小时盲区。
    dynamic_refresh_retry_ms: int = 300_000
    #: 日历源时间字段是否为 UTC（实测为真）。上游口径变更时显式置假，
    #: 切勿靠猜——猜错会让黑窗整体偏移数小时并静默失效。
    calendar_time_is_utc: bool = True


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
        dynamic_events: Optional[Sequence[MacroEvent]] = None,
    ) -> None:
        self.config = config or ExecutionGuardConfig()
        merged: list[MacroEvent] = []
        if events is not None:
            merged.extend(events)
        elif self.config.use_default_events:
            merged.extend(DEFAULT_MACRO_EVENTS)
        if self.config.extra_events:
            merged.extend(self.config.extra_events)
        self._static_events: Tuple[MacroEvent, ...] = tuple(merged)
        self._dynamic_events: Tuple[MacroEvent, ...] = tuple(dynamic_events or ())
        self._last_dynamic_refresh_ms: Optional[int] = None
        self._last_dynamic_error: Optional[str] = None
        self._dynamic_failures: int = 0
        # AUD-SC-P2-04: 宏观事件表耗尽一次性告警状态标记（防刷屏）
        self._exhausted_warned: bool = False

    @property
    def events(self) -> Tuple[MacroEvent, ...]:
        """静态兜底事件 + 动态拉取事件（动态优先，重复项按 ``(name, ts_ms)`` 去重）。"""
        seen = {(ev.name, ev.ts_ms) for ev in self._dynamic_events}
        merged = list(self._dynamic_events)
        merged.extend(ev for ev in self._static_events if (ev.name, ev.ts_ms) not in seen)
        return tuple(merged)

    @property
    def dynamic_events(self) -> Tuple[MacroEvent, ...]:
        return self._dynamic_events

    @property
    def last_dynamic_refresh_ms(self) -> Optional[int]:
        return self._last_dynamic_refresh_ms

    @property
    def last_dynamic_error(self) -> Optional[str]:
        return self._last_dynamic_error

    def set_dynamic_events(
        self,
        events: Sequence[MacroEvent],
        *,
        fetched_ts_ms: Optional[int] = None,
    ) -> None:
        """整体替换动态事件集合（供外部刷新钩子调用）。"""
        self._dynamic_events = tuple(events)
        self._last_dynamic_refresh_ms = (
            fetched_ts_ms if fetched_ts_ms is not None else int(datetime.now(tz=UTC).timestamp() * 1000)
        )
        self._last_dynamic_error = None
        self._exhausted_warned = False

    def needs_dynamic_refresh(self, now_ms: int) -> bool:
        """是否到了下一次动态刷新时间点（失败后按指数退避重试）。"""
        if not self.config.dynamic_refresh_enabled:
            return False
        if self._last_dynamic_refresh_ms is None:
            return True
        wait = self.config.dynamic_refresh_interval_ms
        if self._last_dynamic_error is not None:
            backoff = self.config.dynamic_refresh_retry_ms * (
                2 ** max(0, self._dynamic_failures - 1)
            )
            wait = min(wait, backoff)
        return (now_ms - self._last_dynamic_refresh_ms) >= wait

    def refresh_dynamic_events(
        self,
        now_ms: int,
        *,
        fetcher: Optional[Callable[[], Sequence[MacroEvent]]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """从日历源刷新动态事件。

        失败时**保留内置兜底表**并返回 ``(False, error)``——黑窗静默失效比
        报错更危险，因此即使拉取失败也必须让静态表继续生效（P0-2）。

        拉取成功但结果为空同样按失败处理：清空动态表会让护栏静默退化为
        纯静态表（例如标题匹配规则失效时），必须告警。
        """
        if not self.config.dynamic_refresh_enabled:
            return False, "dynamic_refresh_disabled"
        if fetcher is not None:
            fn = fetcher
        else:
            assume_utc = bool(self.config.calendar_time_is_utc)

            def fn() -> Sequence[MacroEvent]:  # noqa: ANN202 - 局部闭包
                return fetch_macro_events_from_calendar(assume_utc=assume_utc)

        try:
            fetched = tuple(fn())
        except Exception as exc:  # noqa: BLE001 - 拉取失败必须降级而非中断
            self._last_dynamic_error = f"{type(exc).__name__}: {exc}"
            self._last_dynamic_refresh_ms = now_ms
            self._dynamic_failures += 1
            return False, self._last_dynamic_error
        if not fetched:
            self._last_dynamic_error = "empty_result"
            self._last_dynamic_refresh_ms = now_ms
            self._dynamic_failures += 1
            return False, self._last_dynamic_error
        self._dynamic_failures = 0
        self.set_dynamic_events(fetched, fetched_ts_ms=now_ms)
        return True, None

    @staticmethod
    def _event_applies_to_symbol(
        ev: MacroEvent,
        *,
        symbol: Optional[str] = None,
        asset_profile: Optional[Any] = None,
    ) -> bool:
        scope = str(getattr(ev, "scope", "us_macro") or "us_macro").strip().lower()
        if asset_profile is not None:
            if scope == "us_macro":
                return bool(getattr(asset_profile, "macro_blackout_enabled", True))
            if scope == "symbol":
                sym = symbol or getattr(asset_profile, "symbol", None)
                ev_syms = tuple(getattr(ev, "symbols", ()) or ())
                blackouts = {
                    str(x).strip().upper()
                    for x in (getattr(asset_profile, "event_blackouts", ()) or ())
                }
                ev_name_u = str(ev.name or "").strip().upper()
                if ev_name_u in blackouts or f"{ev_name_u}_EARNINGS" in blackouts:
                    return True
                if sym and ev_syms and sym in ev_syms:
                    return True
                return False
            return True

        if scope == "symbol" and symbol is not None:
            ev_syms = tuple(getattr(ev, "symbols", ()) or ())
            if ev_syms:
                return symbol in ev_syms
        return True

    def _warn_if_events_exhausted(self, ts_ms: int) -> None:
        """AUD-SC-P2-04: 宏观日历耗尽时记录一次性 WARNING，避免静默失效且不刷屏。"""
        if self.events_exhausted(ts_ms):
            if not self._exhausted_warned:
                self._exhausted_warned = True
                logger.warning(
                    "ExecutionGuard 宏观事件日历已耗尽（ts_ms=%d 之后无未来事件，总事件数=%d），"
                    "宏观黑窗护栏将静默失效，请尽快更新静态事件表或启用动态刷新。",
                    ts_ms,
                    len(self.events),
                )
        else:
            self._exhausted_warned = False

    def find_active_macro_event(
        self,
        ts_ms: int,
        *,
        symbol: Optional[str] = None,
        asset_profile: Optional[Any] = None,
    ) -> Optional[MacroEvent]:
        """若 ``ts_ms`` 落在任一适用宏观/标的事件 ``[-before, +after]`` 窗口内，返回该事件。"""
        if not self.config.macro_blackout_enabled:
            return None
        self._warn_if_events_exhausted(ts_ms)
        b_ms = int(self.config.macro_before_hours * 3_600_000)
        a_ms = int(self.config.macro_after_hours * 3_600_000)
        for ev in self.events:
            if not self._event_applies_to_symbol(ev, symbol=symbol, asset_profile=asset_profile):
                continue
            if (ev.ts_ms - b_ms) <= ts_ms <= (ev.ts_ms + a_ms):
                return ev
        return None

    def next_macro_event(self, ts_ms: int) -> Optional[MacroEvent]:
        """返回 ``ts_ms`` 之后最近的一个事件（用于判断事件表是否已过期）。"""
        upcoming = [ev for ev in self.events if ev.ts_ms >= ts_ms]
        return min(upcoming, key=lambda ev: ev.ts_ms) if upcoming else None

    def events_exhausted(self, ts_ms: int) -> bool:
        """事件表是否已无未来事件（内置表过期）。"""
        return self.next_macro_event(ts_ms) is None

    def evaluate(
        self,
        ts_ms: int,
        requested_leverage: Optional[Decimal] = None,
        *,
        symbol: Optional[str] = None,
        asset_profile: Optional[Any] = None,
    ) -> GuardEvaluation:
        """评估当前时间点是否允许新开仓，以及是否需要美股开盘降杠杆（标的感知）。"""
        ev = self.find_active_macro_event(ts_ms, symbol=symbol, asset_profile=asset_profile)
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
        us_open_enabled = (
            bool(getattr(asset_profile, "us_open_cap_enabled", self.config.us_open_cap_enabled))
            if asset_profile is not None
            else bool(self.config.us_open_cap_enabled)
        )
        us_open_max_lev = (
            getattr(asset_profile, "us_open_max_leverage", self.config.us_open_max_leverage)
            if asset_profile is not None
            else self.config.us_open_max_leverage
        )
        if us_open_enabled and is_us_open_window(
            ts_ms,
            self.config.us_open_start_hhmm,
            self.config.us_open_end_hhmm,
        ):
            us_open = True
            lev_cap = us_open_max_lev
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

    def effective_leverage(
        self,
        ts_ms: int,
        requested_leverage: Decimal,
        *,
        symbol: Optional[str] = None,
        asset_profile: Optional[Any] = None,
    ) -> Decimal:
        """返回经美股开盘护栏封顶后的有效杠杆。"""
        res = self.evaluate(
            ts_ms,
            requested_leverage=requested_leverage,
            symbol=symbol,
            asset_profile=asset_profile,
        )
        if res.leverage_cap is not None:
            return min(requested_leverage, res.leverage_cap)
        return requested_leverage
