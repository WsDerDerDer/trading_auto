# -*- coding: utf-8 -*-
"""Shadow Paper Trading 核心引擎（M1 + M3）。

提供与 :class:`exbot.runner.AdapterBackend` 完全同构、零实盘写泄露风险的本地纸面交易后端：
- :class:`PaperConfig`: 纸面账户与撮合参数配置（全 Decimal 校验）。
- :class:`ReadOnlyMarketDataProxy`: 白名单只读行情代理，物理阻断一切私有写方法与 ``_adapter`` 穿透。
- :class:`PaperBackend`: 完整实现下单、撤单、查单、市价/限价/GTX/Stop-Limit/Stop-Market 撮合、
  1m K 线插针补检、Hedge/One-Way 持仓、``reduce_only``、Cross Margin 保证金与动态净值、
  8h 资金费率幂等结算、JSONL 审计日志与原子状态持久化。
- :func:`load_paper_state_summary` / :func:`reset_paper_state_file`: 离线状态查询与安全重置工具。
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from exexec.exchanges.common import floor_to_step, quantize_to_step
from exexec.models import (
    ONE,
    ZERO,
    Balance,
    FundingRate,
    MarginInfo,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
    calc_notional_quote,
    to_decimal,
)

from .planner import (
    PlannedOrder,
    default_precision_for_symbol,
    parse_strategy_from_client_id,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PAPER_STATE_VERSION",
    "PaperConfig",
    "ReadOnlyMarketDataProxy",
    "PaperBackend",
    "load_paper_state_summary",
    "reset_paper_state_file",
]

PAPER_STATE_VERSION = 1
_BPS_DIVISOR = Decimal("10000")
_HUNDRED = Decimal("100")
_TWO = Decimal("2")
_NO_POSITION_MARGIN_RATIO = Decimal("999999")
_FUNDING_WINDOW_MS = 8 * 3600 * 1000
_FUNDING_CHECK_COOLDOWN_MS = 60_000
_INTRABAR_CHECK_COOLDOWN_MS = 30_000

_READONLY_MARKET_DATA_WHITELIST: frozenset[str] = frozenset(
    {
        "load_markets",
        "market_precision",
        "fetch_ticker",
        "fetch_ohlcv",
        "fetch_ohlcv_extended",
        "fetch_funding_rate_history",
        "fetch_funding_rate",
        "watch_ticker",
        "supports_ws",
        "close",
    }
)


def _dec_or(value: Any, default: Decimal) -> Decimal:
    """安全解析 Decimal，仅在为 None 时回退 default（避免 Decimal('0') 被当作 falsy）。"""
    dec = to_decimal(value)
    return dec if dec is not None else default


def _require_decimal(value: Any, name: str) -> Decimal:
    try:
        dec = to_decimal(value)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{name} 必须为合法数值: {value!r}") from exc
    if dec is None or dec.is_nan() or dec.is_infinite():
        raise ValueError(f"{name} 必须为有限数值: {value!r}")
    return dec


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, Decimal)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _normalize_position_side(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    return text or None


def _extract_mark_price_from_ticker(ticker: Optional[Ticker]) -> Optional[Decimal]:
    if ticker is None:
        return None
    raw = ticker.raw if isinstance(ticker.raw, Mapping) else {}
    info = raw.get("info") if isinstance(raw.get("info"), Mapping) else {}
    for src in (raw, info):
        for key in ("markPrice", "mark_price"):
            val = src.get(key)
            if val is not None:
                try:
                    dec = to_decimal(val)
                    if dec is not None and dec > ZERO:
                        return dec
                except (InvalidOperation, ValueError, TypeError):
                    pass
    if ticker.last is not None and ticker.last > ZERO:
        return ticker.last
    if ticker.bid is not None and ticker.ask is not None and ticker.bid > ZERO and ticker.ask > ZERO:
        return (ticker.bid + ticker.ask) / _TWO
    if ticker.bid is not None and ticker.bid > ZERO:
        return ticker.bid
    if ticker.ask is not None and ticker.ask > ZERO:
        return ticker.ask
    return None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)


# --------------------------------------------------------------------------- #
# 1. PaperConfig
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PaperConfig:
    """纸面交易引擎配置（全 Decimal、不可变）。"""

    initial_equity: Decimal = Decimal("10000")
    quote_currency: str = "USDT"
    maker_fee_rate: Decimal = Decimal("0.0002")
    taker_fee_rate: Decimal = Decimal("0.0005")
    taker_slippage_bps: Decimal = Decimal("3")
    stop_slippage_bps: Decimal = Decimal("5")
    default_mmr: Decimal = Decimal("0.005")
    default_leverage: int = 1
    enable_intrabar_fill: bool = True
    enable_funding: bool = True
    state_path: Optional[str] = None
    audit_path: Optional[str] = None

    def __post_init__(self) -> None:
        init_eq = _require_decimal(self.initial_equity, "initial_equity")
        if init_eq <= ZERO:
            raise ValueError(f"initial_equity 必须 > 0: {init_eq}")
        object.__setattr__(self, "initial_equity", init_eq)

        quote = str(self.quote_currency or "").strip().upper()
        if not quote:
            raise ValueError("quote_currency 不能为空")
        object.__setattr__(self, "quote_currency", quote)

        for field_name in (
            "maker_fee_rate",
            "taker_fee_rate",
            "taker_slippage_bps",
            "stop_slippage_bps",
            "default_mmr",
        ):
            val = _require_decimal(getattr(self, field_name), field_name)
            if val < ZERO:
                raise ValueError(f"{field_name} 必须 >= 0: {val}")
            object.__setattr__(self, field_name, val)

        if isinstance(self.default_leverage, bool) or not isinstance(self.default_leverage, int):
            try:
                lev = int(self.default_leverage)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"default_leverage 必须为整数: {self.default_leverage!r}") from exc
        else:
            lev = self.default_leverage
        if lev < 1:
            raise ValueError(f"default_leverage 必须 >= 1: {lev}")
        object.__setattr__(self, "default_leverage", lev)

        object.__setattr__(self, "enable_intrabar_fill", bool(self.enable_intrabar_fill))
        object.__setattr__(self, "enable_funding", bool(self.enable_funding))

        st_path = str(self.state_path).strip() if self.state_path is not None else None
        object.__setattr__(self, "state_path", st_path or None)

        au_path = str(self.audit_path).strip() if self.audit_path is not None else None
        object.__setattr__(self, "audit_path", au_path or None)

    @classmethod
    def from_mapping(
        cls,
        raw: Optional[Mapping[str, Any]],
        *,
        fallback_equity: Optional[Decimal] = None,
        default_state_path: Optional[str] = None,
        default_audit_path: Optional[str] = None,
        default_leverage: int = 1,
    ) -> "PaperConfig":
        cfg = raw if isinstance(raw, Mapping) else {}
        raw_eq = cfg.get("initial_equity")
        if raw_eq is not None and str(raw_eq).strip() != "":
            init_eq = _require_decimal(raw_eq, "initial_equity")
        elif fallback_equity is not None:
            init_eq = _require_decimal(fallback_equity, "fallback_equity")
        else:
            init_eq = Decimal("10000")

        raw_lev = cfg.get("default_leverage")
        if raw_lev is not None and str(raw_lev).strip() != "":
            lev = int(raw_lev)
        else:
            lev = int(default_leverage)

        raw_state = cfg.get("state_path")
        state_path = str(raw_state).strip() if raw_state is not None and str(raw_state).strip() else default_state_path

        raw_audit = cfg.get("audit_path")
        audit_path = str(raw_audit).strip() if raw_audit is not None and str(raw_audit).strip() else default_audit_path

        return cls(
            initial_equity=init_eq,
            quote_currency=str(cfg.get("quote_currency") or "USDT"),
            maker_fee_rate=_require_decimal(cfg.get("maker_fee_rate", Decimal("0.0002")), "maker_fee_rate"),
            taker_fee_rate=_require_decimal(cfg.get("taker_fee_rate", Decimal("0.0005")), "taker_fee_rate"),
            taker_slippage_bps=_require_decimal(cfg.get("taker_slippage_bps", Decimal("3")), "taker_slippage_bps"),
            stop_slippage_bps=_require_decimal(cfg.get("stop_slippage_bps", Decimal("5")), "stop_slippage_bps"),
            default_mmr=_require_decimal(cfg.get("default_mmr", Decimal("0.005")), "default_mmr"),
            default_leverage=lev,
            enable_intrabar_fill=_parse_bool(cfg.get("enable_intrabar_fill"), True),
            enable_funding=_parse_bool(cfg.get("enable_funding"), True),
            state_path=state_path,
            audit_path=audit_path,
        )


# --------------------------------------------------------------------------- #
# 2. ReadOnlyMarketDataProxy
# --------------------------------------------------------------------------- #


class ReadOnlyMarketDataProxy:
    """严格白名单只读行情代理。

    - 底层行情源仅存于私有 ``self._source``（严禁暴露 ``_adapter`` 或 ``adapter``）。
    - 仅转发公共只读行情方法；任何未列入白名单的属性/方法访问均抛 ``AttributeError``。
    """

    __slots__ = ("_source",)

    def __init__(self, source: Any) -> None:
        if source is None:
            raise ValueError("ReadOnlyMarketDataProxy 需要非空的行情源")
        object.__setattr__(self, "_source", source)

    def __getattr__(self, name: str) -> Any:
        if name not in _READONLY_MARKET_DATA_WHITELIST:
            raise AttributeError(
                f"ReadOnlyMarketDataProxy blocks non-whitelisted attribute {name!r}"
            )
        source = object.__getattribute__(self, "_source")
        return getattr(source, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"ReadOnlyMarketDataProxy is read-only; cannot set attribute {name!r}"
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            f"ReadOnlyMarketDataProxy is read-only; cannot delete attribute {name!r}"
        )

    def __dir__(self) -> List[str]:
        return sorted(_READONLY_MARKET_DATA_WHITELIST)


# --------------------------------------------------------------------------- #
# 内部状态数据结构
# --------------------------------------------------------------------------- #


@dataclass
class _PaperPosition:
    symbol: str
    leg: str  # "LONG" | "SHORT" | "BOTH"
    qty: Decimal  # signed: >0 long, <0 short
    entry_price: Decimal
    contract_size: Decimal = ONE
    leverage: int = 1
    margin_mode: MarginMode = MarginMode.CROSS
    opened_ts_ms: int = 0
    updated_ts_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "leg": self.leg,
            "qty": str(self.qty),
            "entry_price": str(self.entry_price),
            "contract_size": str(self.contract_size),
            "leverage": int(self.leverage),
            "margin_mode": str(self.margin_mode),
            "opened_ts_ms": int(self.opened_ts_ms),
            "updated_ts_ms": int(self.updated_ts_ms),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "_PaperPosition":
        return cls(
            symbol=str(raw["symbol"]),
            leg=str(raw.get("leg") or "BOTH").upper(),
            qty=_dec_or(raw.get("qty"), ZERO),
            entry_price=_dec_or(raw.get("entry_price"), ZERO),
            contract_size=_dec_or(raw.get("contract_size"), ONE),
            leverage=max(1, int(raw.get("leverage", 1))),
            margin_mode=MarginMode.from_value(raw.get("margin_mode", "cross")),
            opened_ts_ms=int(raw.get("opened_ts_ms", 0)),
            updated_ts_ms=int(raw.get("updated_ts_ms", 0)),
        )


@dataclass
class _PaperOrder:
    order_id: str
    client_id: Optional[str]
    symbol: str
    side: Side
    order_type: str  # "market" | "limit" | "stop_limit" | "stop_market"
    status: OrderStatus
    amount: Decimal
    filled: Decimal
    remaining: Decimal
    price: Optional[Decimal]
    avg_price: Optional[Decimal]
    stop_price: Optional[Decimal]
    post_only: bool
    reduce_only: bool
    time_in_force: Optional[str]
    position_side: Optional[str]
    role: str
    fee_cost: Optional[Decimal]
    fee_currency: Optional[str]
    created_ts_ms: int
    updated_ts_ms: int
    is_conditional: bool = False
    triggered: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_order_result(self) -> OrderResult:
        raw_copy = dict(self.raw)
        if self.position_side is not None:
            raw_copy.setdefault("positionSide", self.position_side)
        if self.is_conditional:
            raw_copy["is_conditional"] = True
            raw_copy["triggered"] = self.triggered
        return OrderResult(
            id=self.order_id,
            client_id=self.client_id,
            status=self.status,
            side=self.side,
            price=self.price,
            amount=self.amount,
            filled=self.filled,
            remaining=self.remaining,
            avg_price=self.avg_price,
            stop_price=self.stop_price,
            fee_cost=self.fee_cost,
            fee_currency=self.fee_currency,
            timestamp=self.updated_ts_ms,
            symbol=self.symbol,
            order_type=self.order_type,
            time_in_force=self.time_in_force,
            reduce_only=self.reduce_only,
            raw=raw_copy,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_id": self.client_id,
            "symbol": self.symbol,
            "side": str(self.side),
            "order_type": self.order_type,
            "status": str(self.status),
            "amount": str(self.amount),
            "filled": str(self.filled),
            "remaining": str(self.remaining),
            "price": str(self.price) if self.price is not None else None,
            "avg_price": str(self.avg_price) if self.avg_price is not None else None,
            "stop_price": str(self.stop_price) if self.stop_price is not None else None,
            "post_only": self.post_only,
            "reduce_only": self.reduce_only,
            "time_in_force": self.time_in_force,
            "position_side": self.position_side,
            "role": self.role,
            "fee_cost": str(self.fee_cost) if self.fee_cost is not None else None,
            "fee_currency": self.fee_currency,
            "created_ts_ms": int(self.created_ts_ms),
            "updated_ts_ms": int(self.updated_ts_ms),
            "is_conditional": self.is_conditional,
            "triggered": self.triggered,
            "raw": dict(self.raw),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "_PaperOrder":
        return cls(
            order_id=str(raw["order_id"]),
            client_id=raw.get("client_id"),
            symbol=str(raw["symbol"]),
            side=Side.from_value(raw["side"]),
            order_type=str(raw["order_type"]),
            status=OrderStatus.from_ccxt(raw["status"]),
            amount=_dec_or(raw.get("amount"), ZERO),
            filled=_dec_or(raw.get("filled"), ZERO),
            remaining=_dec_or(raw.get("remaining"), ZERO),
            price=to_decimal(raw.get("price")),
            avg_price=to_decimal(raw.get("avg_price")),
            stop_price=to_decimal(raw.get("stop_price")),
            post_only=bool(raw.get("post_only", False)),
            reduce_only=bool(raw.get("reduce_only", False)),
            time_in_force=raw.get("time_in_force"),
            position_side=_normalize_position_side(raw.get("position_side")),
            role=str(raw.get("role") or ""),
            fee_cost=to_decimal(raw.get("fee_cost")),
            fee_currency=raw.get("fee_currency"),
            created_ts_ms=int(raw.get("created_ts_ms", 0)),
            updated_ts_ms=int(raw.get("updated_ts_ms", 0)),
            is_conditional=bool(raw.get("is_conditional", False)),
            triggered=bool(raw.get("triggered", False)),
            raw=dict(raw.get("raw") or {}),
        )


def _compute_strategy_breakdown(trades: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for tr in trades:
        cid = tr.get("clientOrderId") or tr.get("client_id")
        strat = parse_strategy_from_client_id(cid) or "UNKNOWN"
        bucket = stats.get(strat)
        if bucket is None:
            bucket = {
                "trades": 0,
                "realized_pnl": ZERO,
                "fees": ZERO,
                "notional": ZERO,
            }
            stats[strat] = bucket
        bucket["trades"] += 1
        rpnl = to_decimal(tr.get("realizedPnl"), ZERO) or ZERO
        bucket["realized_pnl"] += rpnl
        fee_obj = tr.get("fee")
        if isinstance(fee_obj, Mapping):
            fee_cost = to_decimal(fee_obj.get("cost"), ZERO) or ZERO
            bucket["fees"] += fee_cost
        notional = to_decimal(tr.get("cost"), ZERO) or ZERO
        bucket["notional"] += notional

    out: Dict[str, Dict[str, Any]] = {}
    for strat, bucket in sorted(stats.items()):
        net_pnl = bucket["realized_pnl"] - bucket["fees"]
        out[strat] = {
            "trades": bucket["trades"],
            "realized_pnl": str(bucket["realized_pnl"]),
            "fees": str(bucket["fees"]),
            "net_pnl": str(net_pnl),
            "notional": str(bucket["notional"]),
        }
    return out


# --------------------------------------------------------------------------- #
# 3. PaperBackend
# --------------------------------------------------------------------------- #


class PaperBackend:
    """生产同构的本地纸面交易后端（零实盘写泄露）。"""

    is_paper_backend: bool = True

    def __init__(
        self,
        market_data: Any,
        *,
        account_id: str,
        exchange: str = "binance",
        hedge_mode: bool = False,
        config: Optional[PaperConfig] = None,
        clock_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        if isinstance(market_data, ReadOnlyMarketDataProxy):
            self._market_data = market_data
        else:
            self._market_data = ReadOnlyMarketDataProxy(market_data)

        self.account_id: str = str(account_id).strip() or "paper_default"
        self.exchange: str = str(exchange or "binance").strip().lower()
        self.environment: str = "paper"
        self.hedge_mode: bool = bool(hedge_mode)
        self.config: PaperConfig = config if config is not None else PaperConfig()
        self._clock_ms_fn: Callable[[], int] = clock_ms_fn or (lambda: int(time.time() * 1000))

        # 账本状态
        self._wallet_balance: Decimal = self.config.initial_equity
        self._realized_pnl: Decimal = ZERO
        self._total_fees: Decimal = ZERO
        self._total_funding: Decimal = ZERO
        self._peak_equity: Decimal = self.config.initial_equity
        self._max_drawdown_pct: Decimal = ZERO
        self._order_seq: int = 0
        self._trade_seq: int = 0
        self._updated_ts_ms: int = self._now_ms()

        self._positions: Dict[Tuple[str, str], _PaperPosition] = {}
        self._orders: Dict[str, _PaperOrder] = {}
        self._client_id_index: Dict[Tuple[str, str], str] = {}
        self._trades: List[Dict[str, Any]] = []
        self._funding_payments: List[Dict[str, Any]] = []
        self._settled_funding_keys: Set[str] = set()

        # 本地缓存（不触碰实盘写接口）
        self._precisions: Dict[str, MarketPrecision] = {}
        self._last_tickers: Dict[str, Ticker] = {}
        self._margin_settings: Dict[str, Tuple[MarginMode, int]] = {}
        self._last_funding_check_ms: Dict[str, int] = {}
        self._last_funding_window: Dict[str, int] = {}
        self._last_intrabar_check_ms: Dict[str, int] = {}
        self._op_lock: asyncio.Lock = asyncio.Lock()

        if self.config.state_path:
            if Path(self.config.state_path).is_file():
                self.load_state()
            else:
                self.save_state()

    def _now_ms(self) -> int:
        return int(self._clock_ms_fn())

    def _audit(self, event_type: str, payload: Mapping[str, Any]) -> None:
        if not self.config.audit_path:
            return
        record: Dict[str, Any] = {
            "ts_ms": self._now_ms(),
            "account_id": self.account_id,
            "exchange": self.exchange,
            "environment": self.environment,
            "event_type": event_type,
        }
        record.update(payload)
        try:
            _append_jsonl(Path(self.config.audit_path), record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PaperBackend audit write failed: %s", exc)

    # -- 只读行情与市场元信息 ----------------------------------------------- #

    async def load_markets(self) -> None:
        fn = getattr(self._market_data, "load_markets", None)
        if callable(fn):
            res = fn()
            if inspect.isawaitable(res):
                await res

    async def prepare_margin(self, symbol: str, mode: MarginMode, leverage: int) -> None:
        """仅在本地记录该标的的保证金模式与杠杆，绝不调用交易所。"""
        eff_mode = MarginMode.from_value(mode)
        eff_lev = max(1, int(leverage))
        self._margin_settings[symbol] = (eff_mode, eff_lev)
        for (pos_sym, _), pos in self._positions.items():
            if pos_sym == symbol:
                pos.margin_mode = eff_mode
                pos.leverage = eff_lev
        self._audit(
            "paper_prepare_margin",
            {"symbol": symbol, "margin_mode": str(eff_mode), "leverage": eff_lev},
        )

    async def market_precision(self, symbol: str) -> MarketPrecision:
        cached = self._precisions.get(symbol)
        if cached is not None:
            return cached
        try:
            fn = getattr(self._market_data, "market_precision", None)
            if callable(fn):
                res = fn(symbol)
                prec = await res if inspect.isawaitable(res) else res
                if isinstance(prec, MarketPrecision):
                    self._precisions[symbol] = prec
                    return prec
        except Exception as exc:  # noqa: BLE001
            logger.debug("PaperBackend.market_precision(%s) fallback to default: %s", symbol, exc)
        ticker = self._last_tickers.get(symbol)
        ref_px = _extract_mark_price_from_ticker(ticker)
        fallback = default_precision_for_symbol(symbol, reference_price=ref_px)
        self._precisions[symbol] = fallback
        return fallback

    def _get_precision_sync(self, symbol: str) -> MarketPrecision:
        cached = self._precisions.get(symbol)
        if cached is not None:
            return cached
        ticker = self._last_tickers.get(symbol)
        ref_px = _extract_mark_price_from_ticker(ticker)
        return default_precision_for_symbol(symbol, reference_price=ref_px)

    async def _fetch_raw_ticker(self, symbol: str) -> Ticker:
        fn = getattr(self._market_data, "fetch_ticker")
        res = fn(symbol)
        ticker = await res if inspect.isawaitable(res) else res
        if not isinstance(ticker, Ticker):
            raise TypeError(f"fetch_ticker 返回了非 Ticker 对象: {type(ticker).__name__}")
        self._last_tickers[symbol] = ticker
        return ticker

    async def fetch_ticker(self, symbol: str) -> Ticker:
        ticker = await self._fetch_raw_ticker(symbol)
        try:
            await self.step_symbol(symbol, ticker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PaperBackend.step_symbol(%s) error in fetch_ticker: %s", symbol, exc)
        try:
            await self.settle_funding_if_due(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PaperBackend.settle_funding_if_due(%s) error in fetch_ticker: %s", symbol, exc)
        return ticker

    async def fetch_ohlcv(
        self,
        symbol: str,
        *,
        timeframe: str = "4h",
        limit: int = 60,
    ) -> List[List[Any]]:
        fn = getattr(self._market_data, "fetch_ohlcv")
        try:
            res = fn(symbol, timeframe=timeframe, limit=limit)
        except TypeError:
            res = fn(symbol, timeframe, limit)
        rows = await res if inspect.isawaitable(res) else res
        return list(rows or [])

    async def fetch_ohlcv_extended(
        self,
        symbol: str,
        *,
        timeframe: str = "4h",
        limit: int = 200,
    ) -> List[List[Any]]:
        try:
            fn = getattr(self._market_data, "fetch_ohlcv_extended")
        except AttributeError:
            return await self.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        try:
            res = fn(symbol, timeframe=timeframe, limit=limit)
            rows = await res if inspect.isawaitable(res) else res
            return list(rows or [])
        except TypeError:
            res = fn(symbol, timeframe, limit)
            rows = await res if inspect.isawaitable(res) else res
            return list(rows or [])
        except Exception:  # noqa: BLE001
            return await self.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        *,
        since: Optional[int] = None,
        limit: int = 30,
    ) -> List[Any]:
        try:
            fn = getattr(self._market_data, "fetch_funding_rate_history")
        except AttributeError:
            fn = None
        if callable(fn):
            kwargs: Dict[str, Any] = {"limit": limit}
            try:
                sig = inspect.signature(fn)
                if since is not None and (
                    "since" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                ):
                    kwargs["since"] = since
            except (TypeError, ValueError):
                pass
            res = fn(symbol, **kwargs)
            rows = await res if inspect.isawaitable(res) else res
            return list(rows or [])
        try:
            fr_fn = getattr(self._market_data, "fetch_funding_rate")
        except AttributeError:
            return []
        res = fr_fn(symbol)
        latest = await res if inspect.isawaitable(res) else res
        return [latest] if latest is not None else []

    async def watch_ticker(self, symbol: str) -> Ticker:
        fn = getattr(self._market_data, "watch_ticker")
        res = fn(symbol)
        ticker = await res if inspect.isawaitable(res) else res
        if isinstance(ticker, Ticker):
            self._last_tickers[symbol] = ticker
            await self.step_symbol(symbol, ticker)
        return ticker

    def supports_ws(self) -> bool:
        """始终返回 False，防止 Runner 在模拟盘上启动真实交易所私有 WS。"""
        return False

    async def close(self) -> None:
        async with self._op_lock:
            if self.config.state_path:
                self.save_state()
        try:
            fn = getattr(self._market_data, "close")
        except AttributeError:
            return
        if callable(fn):
            res = fn()
            if inspect.isawaitable(res):
                await res

    # -- 仓位模式与校验 ----------------------------------------------------- #

    def _resolve_leg(self, position_side: Optional[str]) -> str:
        ps = _normalize_position_side(position_side)
        if self.hedge_mode:
            if ps not in ("LONG", "SHORT"):
                raise ValueError(
                    f"Order's position side does not match user's setting (-4061): "
                    f"hedge_mode=True requires position_side in ('LONG', 'SHORT'), got {position_side!r}"
                )
            return ps
        if ps not in (None, "BOTH"):
            raise ValueError(
                f"Order's position side does not match user's setting (-4061): "
                f"hedge_mode=False requires position_side in (None, 'BOTH'), got {position_side!r}"
            )
        return "BOTH"

    def _is_reducing_order(self, leg: str, side: Side, pos: Optional[_PaperPosition]) -> bool:
        if pos is None or pos.qty == ZERO:
            return False
        if self.hedge_mode:
            if leg == "LONG":
                return side is Side.SELL and pos.qty > ZERO
            if leg == "SHORT":
                return side is Side.BUY and pos.qty < ZERO
            return False
        return (pos.qty > ZERO and side is Side.SELL) or (pos.qty < ZERO and side is Side.BUY)

    def _next_order_id(self) -> str:
        self._order_seq += 1
        return f"paper_ord_{self.account_id}_{self._order_seq}"

    def _next_trade_id(self) -> str:
        self._trade_seq += 1
        return f"paper_trd_{self.account_id}_{self._trade_seq}"

    def _symbol_margin_settings(self, symbol: str) -> Tuple[MarginMode, int]:
        if symbol in self._margin_settings:
            return self._margin_settings[symbol]
        return (MarginMode.CROSS, self.config.default_leverage)

    # -- 核心下单 / 撤单 / 查单 --------------------------------------------- #

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        symbol = order.symbol
        side = Side.from_value(order.side)
        order_type = str(order.order_type or "limit").strip().lower()
        leg = self._resolve_leg(order.position_side)

        # Fast-path: already indexed client_id needs no external REST prefetch
        if order.client_id:
            async with self._op_lock:
                existing_oid = self._client_id_index.get((symbol, order.client_id))
                if existing_oid and existing_oid in self._orders:
                    return self._orders[existing_oid].to_order_result()

        # Prefetch precision outside _op_lock (cached after first call)
        prec = await self.market_precision(symbol)

        # Prefetch ticker outside _op_lock ONLY when needed (market/limit with empty cache
        # and not obviously rejected upfront by qty_below_step or reduce_only_no_position)
        if order_type in ("market", "limit") and self._last_tickers.get(symbol) is None:
            q_qty_pre = floor_to_step(_require_decimal(order.qty, "qty"), prec.amount_step)
            pos_pre = self._positions.get((symbol, leg))
            is_hedge_close_pre = self.hedge_mode and (
                (leg == "LONG" and side is Side.SELL) or (leg == "SHORT" and side is Side.BUY)
            )
            eff_ro_pre = bool(order.reduce_only) or is_hedge_close_pre
            will_reject_pre = q_qty_pre <= ZERO or (
                eff_ro_pre and not self._is_reducing_order(leg, side, pos_pre)
            )
            if not will_reject_pre:
                try:
                    await self._fetch_raw_ticker(symbol)
                except Exception:  # noqa: BLE001
                    pass

        async with self._op_lock:
            return self._place_order_locked(order, prec)

    def _place_order_locked(self, order: PlannedOrder, prec: MarketPrecision) -> OrderResult:
        symbol = order.symbol
        side = Side.from_value(order.side)
        order_type = str(order.order_type or "limit").strip().lower()
        leg = self._resolve_leg(order.position_side)

        # 1. client_id 幂等检查（锁内复检）
        if order.client_id:
            existing_oid = self._client_id_index.get((symbol, order.client_id))
            if existing_oid and existing_oid in self._orders:
                return self._orders[existing_oid].to_order_result()

        # 2. 参数与精度量化
        q_qty = floor_to_step(_require_decimal(order.qty, "qty"), prec.amount_step)
        q_price = (
            quantize_to_step(_require_decimal(order.price, "price"), prec.price_tick)
            if order.price is not None
            else None
        )
        q_stop = (
            quantize_to_step(_require_decimal(order.stop_price, "stop_price"), prec.price_tick)
            if order.stop_price is not None
            else None
        )

        if order_type in ("stop_limit", "stop_market"):
            if q_stop is None or q_stop <= ZERO:
                raise ValueError(f"{order_type} 订单必须提供有效的 stop_price: {order}")
            if order_type == "stop_limit" and (q_price is None or q_price <= ZERO):
                raise ValueError(f"stop_limit 订单必须提供有效的 price: {order}")
        elif order_type == "limit":
            if q_price is None or q_price <= ZERO:
                raise ValueError(f"limit 订单必须提供有效的 price: {order}")
        elif order_type != "market":
            raise ValueError(f"PaperBackend 不支持的 order_type: {order_type!r}")

        now_ms = self._now_ms()
        oid = self._next_order_id()
        tif = str(order.time_in_force).strip().upper() if order.time_in_force else None
        is_post_only = bool(order.post_only) or tif == "GTX"

        def _make_rejected(reason: str) -> OrderResult:
            rec = _PaperOrder(
                order_id=oid,
                client_id=order.client_id,
                symbol=symbol,
                side=side,
                order_type=order_type,
                status=OrderStatus.REJECTED,
                amount=q_qty if q_qty > ZERO else ZERO,
                filled=ZERO,
                remaining=ZERO,
                price=q_price,
                avg_price=None,
                stop_price=q_stop,
                post_only=is_post_only,
                reduce_only=bool(order.reduce_only),
                time_in_force=tif,
                position_side=_normalize_position_side(order.position_side),
                role=order.role,
                fee_cost=None,
                fee_currency=self.config.quote_currency,
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
                is_conditional=order_type in ("stop_limit", "stop_market"),
                triggered=False,
                raw={"reason": reason},
            )
            self._orders[oid] = rec
            if order.client_id:
                self._client_id_index[(symbol, order.client_id)] = oid
            self._audit("paper_order_rejected", {"order_id": oid, "symbol": symbol, "reason": reason})
            if self.config.state_path:
                self.save_state()
            return rec.to_order_result()

        if q_qty <= ZERO:
            return _make_rejected("qty_below_step")

        # 3. reduce_only 与双向平仓强校验
        pos = self._positions.get((symbol, leg))
        is_hedge_close = self.hedge_mode and (
            (leg == "LONG" and side is Side.SELL) or (leg == "SHORT" and side is Side.BUY)
        )
        effective_reduce_only = bool(order.reduce_only) or is_hedge_close
        if effective_reduce_only:
            if not self._is_reducing_order(leg, side, pos):
                return _make_rejected("reduce_only_no_position")
            assert pos is not None
            pos_abs = abs(pos.qty)
            if q_qty > pos_abs:
                q_qty = floor_to_step(pos_abs, prec.amount_step)
                if q_qty <= ZERO:
                    q_qty = pos_abs

        # 4. 构造订单记录
        is_cond = order_type in ("stop_limit", "stop_market")
        rec = _PaperOrder(
            order_id=oid,
            client_id=order.client_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            status=OrderStatus.OPEN,
            amount=q_qty,
            filled=ZERO,
            remaining=q_qty,
            price=q_price,
            avg_price=None,
            stop_price=q_stop,
            post_only=is_post_only,
            reduce_only=bool(order.reduce_only),
            time_in_force=tif,
            position_side=_normalize_position_side(order.position_side),
            role=order.role,
            fee_cost=None,
            fee_currency=self.config.quote_currency,
            created_ts_ms=now_ms,
            updated_ts_ms=now_ms,
            is_conditional=is_cond,
            triggered=False,
        )
        self._orders[oid] = rec
        if order.client_id:
            self._client_id_index[(symbol, order.client_id)] = oid

        # 5. 条件单：直接挂入 OPEN 队列
        if is_cond:
            self._audit(
                "paper_order_placed",
                {
                    "order_id": oid,
                    "client_id": rec.client_id,
                    "symbol": symbol,
                    "side": str(side),
                    "order_type": order_type,
                    "qty": str(q_qty),
                    "price": str(q_price) if q_price is not None else None,
                    "stop_price": str(q_stop),
                    "position_side": rec.position_side,
                    "reduce_only": rec.reduce_only,
                },
            )
            if self.config.state_path:
                self.save_state()
            return rec.to_order_result()

        # 6. 市价单：立即按盘口 + taker_slippage_bps 成交
        if order_type == "market":
            ticker = self._last_tickers.get(symbol)
            base_px: Optional[Decimal] = None
            if ticker is not None:
                if side is Side.BUY:
                    base_px = ticker.ask or ticker.last or ticker.bid
                else:
                    base_px = ticker.bid or ticker.last or ticker.ask
            if base_px is None or base_px <= ZERO:
                base_px = q_price
            if base_px is None or base_px <= ZERO:
                rec.status = OrderStatus.REJECTED
                rec.remaining = ZERO
                rec.raw["reason"] = "no_market_price"
                if self.config.state_path:
                    self.save_state()
                return rec.to_order_result()

            slip = self.config.taker_slippage_bps / _BPS_DIVISOR
            fill_px = base_px * (ONE + slip) if side is Side.BUY else base_px * (ONE - slip)
            self._execute_fill(rec, fill_px, q_qty, is_maker=False, fill_ts_ms=now_ms, prec=prec)
            return rec.to_order_result()

        # 7. 限价单：检查 GTX / 立即穿价 / IOC / FOK / 挂单
        assert q_price is not None
        ticker = self._last_tickers.get(symbol)
        crosses = False
        counterparty_px: Optional[Decimal] = None
        if ticker is not None:
            if side is Side.BUY:
                ask = ticker.ask if ticker.ask is not None else ticker.last
                if ask is not None and ask > ZERO and q_price >= ask:
                    crosses = True
                    counterparty_px = ask
            else:
                bid = ticker.bid if ticker.bid is not None else ticker.last
                if bid is not None and bid > ZERO and q_price <= bid:
                    crosses = True
                    counterparty_px = bid

        if crosses:
            if is_post_only:
                rec.status = OrderStatus.CANCELED
                rec.remaining = q_qty
                rec.updated_ts_ms = now_ms
                rec.raw["reason"] = "post_only"
                rec.raw["code"] = -5022
                self._audit(
                    "paper_order_post_only_canceled",
                    {
                        "order_id": oid,
                        "client_id": rec.client_id,
                        "symbol": symbol,
                        "side": str(side),
                        "price": str(q_price),
                        "counterparty": str(counterparty_px),
                    },
                )
                if self.config.state_path:
                    self.save_state()
                return rec.to_order_result()
            assert counterparty_px is not None
            self._execute_fill(rec, counterparty_px, q_qty, is_maker=False, fill_ts_ms=now_ms, prec=prec)
            return rec.to_order_result()

        # 未立即穿价
        if tif in ("IOC", "FOK"):
            rec.status = OrderStatus.EXPIRED
            rec.remaining = q_qty
            rec.updated_ts_ms = now_ms
            rec.raw["reason"] = f"{tif}_unfilled"
            self._audit(
                "paper_order_expired",
                {"order_id": oid, "symbol": symbol, "time_in_force": tif},
            )
            if self.config.state_path:
                self.save_state()
            return rec.to_order_result()

        self._audit(
            "paper_order_placed",
            {
                "order_id": oid,
                "client_id": rec.client_id,
                "symbol": symbol,
                "side": str(side),
                "order_type": order_type,
                "qty": str(q_qty),
                "price": str(q_price),
                "post_only": is_post_only,
                "position_side": rec.position_side,
                "reduce_only": rec.reduce_only,
            },
        )
        if self.config.state_path:
            self.save_state()
        return rec.to_order_result()

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        order = PlannedOrder(
            role="emergency_close",
            symbol=symbol,
            side=Side.from_value(side),
            order_type="market",
            qty=_require_decimal(qty, "qty"),
            price=None,
            post_only=False,
            reduce_only=True,
            margin=True,
            client_id=client_id,
            position_side=position_side,
        )
        return await self.place_order(order)

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        ohlcv_1m = (
            await self._prefetch_intrabar_1m_if_needed(symbol)
            if self._last_tickers.get(symbol) is not None
            else None
        )
        async with self._op_lock:
            # 撤单前先按缓存 ticker 检查是否已触价成交
            cached_ticker = self._last_tickers.get(symbol)
            if cached_ticker is not None:
                self._step_symbol_locked(symbol, cached_ticker, ohlcv_1m=ohlcv_1m)

            rec = self._orders.get(order_id)
            if rec is None or rec.symbol != symbol:
                raise KeyError(f"PaperBackend order not found: order_id={order_id!r}, symbol={symbol!r}")

            if rec.status == OrderStatus.OPEN:
                rec.status = OrderStatus.CANCELED
                rec.updated_ts_ms = self._now_ms()
                if self.config.state_path:
                    self.save_state()
                self._audit(
                    "paper_order_canceled",
                    {"order_id": order_id, "client_id": rec.client_id, "symbol": symbol},
                )
            return rec.to_order_result()

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        ohlcv_1m = (
            await self._prefetch_intrabar_1m_if_needed(symbol)
            if self._last_tickers.get(symbol) is not None
            else None
        )
        async with self._op_lock:
            cached_ticker = self._last_tickers.get(symbol)
            if cached_ticker is not None:
                self._step_symbol_locked(symbol, cached_ticker, ohlcv_1m=ohlcv_1m)

            rec = self._orders.get(order_id)
            if rec is None or rec.symbol != symbol:
                raise KeyError(f"PaperBackend order not found: order_id={order_id!r}, symbol={symbol!r}")
            return rec.to_order_result()

    async def fetch_order_by_client_id(
        self, client_id: str, symbol: str
    ) -> Optional[OrderResult]:
        ohlcv_1m = (
            await self._prefetch_intrabar_1m_if_needed(symbol)
            if self._last_tickers.get(symbol) is not None
            else None
        )
        async with self._op_lock:
            cached_ticker = self._last_tickers.get(symbol)
            if cached_ticker is not None:
                self._step_symbol_locked(symbol, cached_ticker, ohlcv_1m=ohlcv_1m)

            oid = self._client_id_index.get((symbol, client_id))
            if not oid:
                return None
            rec = self._orders.get(oid)
            return rec.to_order_result() if rec is not None else None

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        ohlcv_1m = (
            await self._prefetch_intrabar_1m_if_needed(symbol)
            if self._last_tickers.get(symbol) is not None
            else None
        )
        async with self._op_lock:
            cached_ticker = self._last_tickers.get(symbol)
            if cached_ticker is not None:
                self._step_symbol_locked(symbol, cached_ticker, ohlcv_1m=ohlcv_1m)

            return [
                rec.to_order_result()
                for rec in self._orders.values()
                if rec.symbol == symbol and rec.status == OrderStatus.OPEN
            ]

    # -- 撮合推进（Tick + 1m 插针 + 条件单） -------------------------------- #

    async def _prefetch_intrabar_1m_if_needed(
        self, symbol: str
    ) -> Optional[List[List[Any]]]:
        """Fetch recent 1m OHLCV outside ``_op_lock`` when intrabar fill is enabled."""
        if not self.config.enable_intrabar_fill:
            return None
        has_open = any(
            rec.symbol == symbol and rec.status == OrderStatus.OPEN
            for rec in self._orders.values()
        )
        if not has_open:
            return None
        wall_now = self._now_ms()
        last_ib_chk = self._last_intrabar_check_ms.get(symbol)
        if (
            last_ib_chk is not None
            and wall_now >= last_ib_chk
            and (wall_now - last_ib_chk) < _INTRABAR_CHECK_COOLDOWN_MS
        ):
            return None
        self._last_intrabar_check_ms[symbol] = wall_now
        try:
            return await self.fetch_ohlcv(symbol, timeframe="1m", limit=3)
        except Exception as exc:  # noqa: BLE001
            logger.debug("PaperBackend intrabar 1m fetch(%s) ignored: %s", symbol, exc)
            return None

    async def step_symbol(
        self,
        symbol: str,
        ticker: Optional[Ticker] = None,
        *,
        ohlcv_1m: Optional[Sequence[Sequence[Any]]] = None,
    ) -> List[OrderResult]:
        eff_ohlcv_1m = ohlcv_1m
        if eff_ohlcv_1m is None:
            eff_ohlcv_1m = await self._prefetch_intrabar_1m_if_needed(symbol)
        async with self._op_lock:
            return self._step_symbol_locked(symbol, ticker, ohlcv_1m=eff_ohlcv_1m)

    def _step_symbol_locked(
        self,
        symbol: str,
        ticker: Optional[Ticker] = None,
        *,
        ohlcv_1m: Optional[Sequence[Sequence[Any]]] = None,
    ) -> List[OrderResult]:
        if ticker is not None:
            self._last_tickers[symbol] = ticker
        eff_ticker = ticker if ticker is not None else self._last_tickers.get(symbol)

        open_orders = [
            rec
            for rec in self._orders.values()
            if rec.symbol == symbol and rec.status == OrderStatus.OPEN
        ]
        if not open_orders:
            if eff_ticker is not None:
                self._refresh_equity_metrics()
            return []

        prec = self._get_precision_sync(symbol)
        now_ms = (
            int(eff_ticker.timestamp)
            if eff_ticker is not None and eff_ticker.timestamp is not None
            else self._now_ms()
        )
        mark_px = _extract_mark_price_from_ticker(eff_ticker)
        ask_px = (
            eff_ticker.ask
            if eff_ticker is not None and eff_ticker.ask is not None
            else (eff_ticker.last if eff_ticker is not None else None)
        )
        bid_px = (
            eff_ticker.bid
            if eff_ticker is not None and eff_ticker.bid is not None
            else (eff_ticker.last if eff_ticker is not None else None)
        )

        parsed_bars: List[Tuple[int, Decimal, Decimal, Decimal]] = []
        if self.config.enable_intrabar_fill and ohlcv_1m:
            for bar in ohlcv_1m:
                if not isinstance(bar, Sequence) or len(bar) < 5:
                    continue
                try:
                    bar_ts = int(bar[0])
                    bar_high = to_decimal(bar[2])
                    bar_low = to_decimal(bar[3])
                    bar_close = to_decimal(bar[4])
                except (InvalidOperation, ValueError, TypeError):
                    continue
                if bar_high is None or bar_low is None or bar_close is None:
                    continue
                parsed_bars.append((bar_ts, bar_high, bar_low, bar_close))
            parsed_bars.sort(key=lambda b: b[0])

        changed: List[OrderResult] = []
        state_dirty = False

        try:
            for rec in open_orders:
                if rec.status != OrderStatus.OPEN:
                    continue

                post_bars = [b for b in parsed_bars if b[0] >= rec.created_ts_ms]
                bar_max_high = max((b[1] for b in post_bars), default=None)
                bar_min_low = min((b[2] for b in post_bars), default=None)
                bar_last_close = post_bars[-1][3] if post_bars else None

                # A. 未触发的条件单（stop_market / stop_limit）
                if rec.is_conditional and not rec.triggered:
                    assert rec.stop_price is not None
                    ticker_triggered = False
                    bar_triggered = False
                    if rec.side is Side.SELL:
                        if mark_px is not None and mark_px <= rec.stop_price:
                            ticker_triggered = True
                        if bar_min_low is not None and bar_min_low <= rec.stop_price:
                            bar_triggered = True
                    else:
                        if mark_px is not None and mark_px >= rec.stop_price:
                            ticker_triggered = True
                        if bar_max_high is not None and bar_max_high >= rec.stop_price:
                            bar_triggered = True

                    if not (ticker_triggered or bar_triggered):
                        continue

                    rec.triggered = True
                    rec.updated_ts_ms = now_ms
                    state_dirty = True
                    self._audit(
                        "paper_stop_triggered",
                        {
                            "order_id": rec.order_id,
                            "client_id": rec.client_id,
                            "symbol": symbol,
                            "order_type": rec.order_type,
                            "side": str(rec.side),
                            "stop_price": str(rec.stop_price),
                            "mark_price": str(mark_px) if mark_px is not None else None,
                        },
                    )

                    if rec.order_type == "stop_market":
                        if ticker_triggered:
                            base_px = (
                                (bid_px or mark_px or rec.stop_price)
                                if rec.side is Side.SELL
                                else (ask_px or mark_px or rec.stop_price)
                            )
                        else:
                            base_px = rec.stop_price
                        slip = self.config.stop_slippage_bps / _BPS_DIVISOR
                        fill_px = base_px * (ONE + slip) if rec.side is Side.BUY else base_px * (ONE - slip)
                        self._execute_fill(rec, fill_px, rec.remaining, is_maker=False, fill_ts_ms=now_ms, prec=prec)
                        changed.append(rec.to_order_result())
                        state_dirty = False
                        continue

                    # stop_limit 触发后转为限价单：检查当前行情是否在限价保护范围内
                    assert rec.price is not None
                    wick_only = bar_triggered and not ticker_triggered
                    if rec.side is Side.SELL:
                        mkt_px = bid_px if bid_px is not None else mark_px
                        if mkt_px is not None:
                            eff_px = min(mkt_px, rec.stop_price) if wick_only else mkt_px
                            if eff_px >= rec.price:
                                self._execute_fill(rec, eff_px, rec.remaining, is_maker=False, fill_ts_ms=now_ms, prec=prec)
                                changed.append(rec.to_order_result())
                                state_dirty = False
                            # 否则行情跳空跌穿 rec.price，保持 OPEN 以触发 Runner stop_limit_failsafe_pct
                        elif bar_last_close is not None and bar_last_close >= rec.price:
                            self._execute_fill(rec, rec.price, rec.remaining, is_maker=False, fill_ts_ms=now_ms, prec=prec)
                            changed.append(rec.to_order_result())
                            state_dirty = False
                    else:
                        mkt_px = ask_px if ask_px is not None else mark_px
                        if mkt_px is not None:
                            eff_px = max(mkt_px, rec.stop_price) if wick_only else mkt_px
                            if eff_px <= rec.price:
                                self._execute_fill(rec, eff_px, rec.remaining, is_maker=False, fill_ts_ms=now_ms, prec=prec)
                                changed.append(rec.to_order_result())
                                state_dirty = False
                            # 否则行情跳空突破 rec.price，保持 OPEN 以触发 Runner stop_limit_failsafe_pct
                        elif bar_last_close is not None and bar_last_close <= rec.price:
                            self._execute_fill(rec, rec.price, rec.remaining, is_maker=False, fill_ts_ms=now_ms, prec=prec)
                            changed.append(rec.to_order_result())
                            state_dirty = False
                    continue

                # B. 挂单限价单（含已触发的 stop_limit）
                if rec.price is None:
                    continue
                touched = False
                if rec.side is Side.BUY:
                    if ask_px is not None and ask_px <= rec.price:
                        touched = True
                    elif bar_min_low is not None and bar_min_low <= rec.price:
                        touched = True
                else:
                    if bid_px is not None and bid_px >= rec.price:
                        touched = True
                    elif bar_max_high is not None and bar_max_high >= rec.price:
                        touched = True

                if touched:
                    self._execute_fill(rec, rec.price, rec.remaining, is_maker=True, fill_ts_ms=now_ms, prec=prec)
                    changed.append(rec.to_order_result())
                    state_dirty = False

        finally:
            self._refresh_equity_metrics()
            if state_dirty and self.config.state_path:
                self.save_state()
        return changed

    def _execute_fill(
        self,
        rec: _PaperOrder,
        fill_price: Decimal,
        qty: Decimal,
        *,
        is_maker: bool,
        fill_ts_ms: int,
        prec: MarketPrecision,
    ) -> None:
        leg = self._resolve_leg(rec.position_side)
        pos_key = (rec.symbol, leg)
        pos = self._positions.get(pos_key)

        is_hedge_close = self.hedge_mode and (
            (leg == "LONG" and rec.side is Side.SELL) or (leg == "SHORT" and rec.side is Side.BUY)
        )
        effective_reduce_only = rec.reduce_only or is_hedge_close

        fill_qty = qty
        if effective_reduce_only:
            if not self._is_reducing_order(leg, rec.side, pos):
                rec.status = OrderStatus.CANCELED
                rec.updated_ts_ms = fill_ts_ms
                rec.raw["reason"] = "reduce_only_position_gone"
                if self.config.state_path:
                    self.save_state()
                self._audit(
                    "paper_order_canceled",
                    {"order_id": rec.order_id, "symbol": rec.symbol, "reason": "reduce_only_position_gone"},
                )
                return
            assert pos is not None
            if fill_qty > abs(pos.qty):
                fill_qty = abs(pos.qty)

        if fill_qty <= ZERO:
            rec.status = OrderStatus.CANCELED
            rec.updated_ts_ms = fill_ts_ms
            if self.config.state_path:
                self.save_state()
            return

        contract_size = prec.contract_size if prec.contract_size > ZERO else ONE
        notional = calc_notional_quote(fill_price, fill_qty, contract_size=contract_size)
        fee_rate = self.config.maker_fee_rate if is_maker else self.config.taker_fee_rate
        fee_cost = notional * fee_rate

        signed_delta = fill_qty if rec.side is Side.BUY else -fill_qty
        realized_pnl = ZERO
        margin_mode, leverage = self._symbol_margin_settings(rec.symbol)

        if pos is None or pos.qty == ZERO:
            self._positions[pos_key] = _PaperPosition(
                symbol=rec.symbol,
                leg=leg,
                qty=signed_delta,
                entry_price=fill_price,
                contract_size=contract_size,
                leverage=leverage,
                margin_mode=margin_mode,
                opened_ts_ms=fill_ts_ms,
                updated_ts_ms=fill_ts_ms,
            )
        else:
            old_qty = pos.qty
            old_entry = pos.entry_price
            same_dir = (old_qty > ZERO and signed_delta > ZERO) or (old_qty < ZERO and signed_delta < ZERO)
            if same_dir:
                old_abs = abs(old_qty)
                new_abs = old_abs + fill_qty
                pos.entry_price = (old_entry * old_abs + fill_price * fill_qty) / new_abs
                pos.qty = old_qty + signed_delta
                pos.updated_ts_ms = fill_ts_ms
            else:
                old_abs = abs(old_qty)
                close_qty = min(old_abs, fill_qty)
                sign = ONE if old_qty > ZERO else -ONE
                realized_pnl = sign * (fill_price - old_entry) * close_qty * pos.contract_size
                rem_qty = fill_qty - close_qty
                if rem_qty == ZERO:
                    new_qty = old_qty + signed_delta
                    if new_qty == ZERO:
                        self._positions.pop(pos_key, None)
                    else:
                        pos.qty = new_qty
                        pos.updated_ts_ms = fill_ts_ms
                else:
                    # One-way 反向穿仓
                    pos.qty = rem_qty if signed_delta > ZERO else -rem_qty
                    pos.entry_price = fill_price
                    pos.opened_ts_ms = fill_ts_ms
                    pos.updated_ts_ms = fill_ts_ms

        self._wallet_balance += realized_pnl - fee_cost
        self._realized_pnl += realized_pnl
        self._total_fees += fee_cost

        rec.filled = fill_qty
        rec.remaining = max(ZERO, rec.amount - fill_qty)
        rec.avg_price = fill_price
        rec.fee_cost = fee_cost
        rec.fee_currency = self.config.quote_currency
        rec.status = OrderStatus.CLOSED
        rec.updated_ts_ms = fill_ts_ms
        rec.raw["maker"] = is_maker
        rec.raw["realized_pnl"] = str(realized_pnl)

        trade_id = self._next_trade_id()
        trade_record: Dict[str, Any] = {
            "id": trade_id,
            "order": rec.order_id,
            "clientOrderId": rec.client_id,
            "symbol": rec.symbol,
            "side": str(rec.side),
            "amount": str(fill_qty),
            "price": str(fill_price),
            "cost": str(notional),
            "fee": {
                "cost": str(fee_cost),
                "currency": self.config.quote_currency,
            },
            "timestamp": fill_ts_ms,
            "realizedPnl": str(realized_pnl),
            "maker": is_maker,
            "takerOrMaker": "maker" if is_maker else "taker",
            "positionSide": rec.position_side,
        }
        self._trades.append(trade_record)
        self._updated_ts_ms = fill_ts_ms
        self._refresh_equity_metrics()
        if self.config.state_path:
            self.save_state()

        self._audit(
            "paper_order_filled",
            {
                "trade_id": trade_id,
                "order_id": rec.order_id,
                "client_id": rec.client_id,
                "symbol": rec.symbol,
                "side": str(rec.side),
                "order_type": rec.order_type,
                "qty": str(fill_qty),
                "price": str(fill_price),
                "notional": str(notional),
                "fee_cost": str(fee_cost),
                "realized_pnl": str(realized_pnl),
                "maker": is_maker,
                "wallet_balance": str(self._wallet_balance),
            },
        )

    # -- 持仓、账户、保证金、成交流水 -------------------------------------- #

    def _resolve_mark_price(self, symbol: str, fallback: Decimal) -> Decimal:
        px = _extract_mark_price_from_ticker(self._last_tickers.get(symbol))
        return px if px is not None and px > ZERO else fallback

    def _compute_account_metrics(self) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
        """返回 (equity, total_unrealized_pnl, total_used_margin, total_maint_margin)。"""
        total_upnl = ZERO
        total_used = ZERO
        total_mm = ZERO
        for pos in self._positions.values():
            if pos.qty == ZERO:
                continue
            mark_px = self._resolve_mark_price(pos.symbol, pos.entry_price)
            sign = ONE if pos.qty > ZERO else -ONE
            abs_qty = abs(pos.qty)
            total_upnl += sign * (mark_px - pos.entry_price) * abs_qty * pos.contract_size
            notional = calc_notional_quote(mark_px, abs_qty, contract_size=pos.contract_size)
            total_used += notional / Decimal(max(1, pos.leverage))
            total_mm += notional * self.config.default_mmr
        equity = self._wallet_balance + total_upnl
        return equity, total_upnl, total_used, total_mm

    def _refresh_equity_metrics(self) -> None:
        equity, _, _, _ = self._compute_account_metrics()
        if equity > self._peak_equity:
            self._peak_equity = equity
        if self._peak_equity > ZERO:
            dd_pct = ((self._peak_equity - equity) / self._peak_equity) * _HUNDRED
            if dd_pct > self._max_drawdown_pct:
                self._max_drawdown_pct = dd_pct

    def _estimate_liquidation_price(
        self,
        pos: _PaperPosition,
        mark_px: Decimal,
        equity: Decimal,
        total_mm: Decimal,
    ) -> Optional[Decimal]:
        abs_qty = abs(pos.qty)
        denom = abs_qty * pos.contract_size
        if denom <= ZERO:
            return None
        buffer = equity - total_mm
        if buffer <= ZERO:
            return mark_px
        if pos.qty > ZERO:
            liq = mark_px - (buffer / denom)
            return liq if liq > ZERO else None
        return mark_px + (buffer / denom)

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        equity, _, _, total_mm = self._compute_account_metrics()
        margin_ratio = (
            (equity / total_mm) * _HUNDRED
            if total_mm > ZERO
            else (_NO_POSITION_MARGIN_RATIO if equity > ZERO else ZERO)
        )
        out: List[Position] = []
        for pos in self._positions.values():
            if pos.qty == ZERO:
                continue
            if symbol is not None and pos.symbol != symbol:
                continue
            mark_px = self._resolve_mark_price(pos.symbol, pos.entry_price)
            abs_qty = abs(pos.qty)
            sign = ONE if pos.qty > ZERO else -ONE
            upnl = sign * (mark_px - pos.entry_price) * abs_qty * pos.contract_size
            notional = calc_notional_quote(mark_px, abs_qty, contract_size=pos.contract_size)
            liq_px = self._estimate_liquidation_price(pos, mark_px, equity, total_mm)
            side_str = "long" if pos.qty > ZERO else "short"
            out.append(
                Position(
                    symbol=pos.symbol,
                    side=side_str,
                    contracts=abs_qty,
                    contract_size=pos.contract_size,
                    notional=notional,
                    entry_price=pos.entry_price,
                    mark_price=mark_px,
                    liquidation_price=liq_px,
                    unrealized_pnl=upnl,
                    leverage=Decimal(pos.leverage),
                    margin_mode=pos.margin_mode,
                    margin_ratio=margin_ratio,
                    raw={
                        "positionSide": pos.leg,
                        "opened_ts_ms": pos.opened_ts_ms,
                        "paper": True,
                    },
                )
            )
        return out

    async def fetch_my_trades(
        self,
        symbol: str,
        *,
        since_ms: Optional[int] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        matched = [
            dict(tr)
            for tr in self._trades
            if tr.get("symbol") == symbol
            and (since_ms is None or int(tr.get("timestamp", 0)) >= int(since_ms))
        ]
        if limit > 0 and len(matched) > limit:
            matched = matched[-limit:]
        return matched

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        equity, _, used_margin, _ = self._compute_account_metrics()
        free_margin = max(ZERO, equity - used_margin)
        quote = self.config.quote_currency
        bal = Balance(
            currency=quote,
            free=free_margin,
            used=used_margin,
            total=equity,
            debt=ZERO,
        )
        if currency is not None:
            req_ccy = str(currency).strip().upper()
            if req_ccy != quote:
                return {req_ccy: Balance(currency=req_ccy)}
            return {quote: bal}
        return {quote: bal}

    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        equity, total_upnl, total_used, total_mm = self._compute_account_metrics()
        mode, _ = self._symbol_margin_settings(symbol)
        if total_mm > ZERO:
            margin_ratio = (equity / total_mm) * _HUNDRED
        elif equity > ZERO:
            margin_ratio = _NO_POSITION_MARGIN_RATIO
        else:
            margin_ratio = ZERO

        liq_px: Optional[Decimal] = None
        for pos in self._positions.values():
            if pos.symbol == symbol and pos.qty != ZERO:
                mark_px = self._resolve_mark_price(pos.symbol, pos.entry_price)
                cand = self._estimate_liquidation_price(pos, mark_px, equity, total_mm)
                if cand is not None:
                    liq_px = cand
                    break

        return MarginInfo(
            symbol=symbol,
            margin_mode=mode,
            margin_ratio=margin_ratio,
            liquidation_price=liq_px,
            equity=equity,
            debt_base=ZERO,
            debt_quote=ZERO,
            raw={
                "paper": True,
                "wallet_balance": str(self._wallet_balance),
                "unrealized_pnl": str(total_upnl),
                "used_margin": str(total_used),
                "maintenance_margin": str(total_mm),
            },
            degraded=False,
        )

    # -- 8h 资金费率幂等结算 ------------------------------------------------ #

    async def settle_funding_if_due(
        self, symbol: str, now_ms: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self.config.enable_funding:
            return []
        async with self._op_lock:
            active_legs = [
                pos
                for pos in self._positions.values()
                if pos.symbol == symbol and pos.qty != ZERO
            ]
            if not active_legs:
                return []

            ts_now = int(now_ms) if now_ms is not None else self._now_ms()
            win_idx = ts_now // _FUNDING_WINDOW_MS
            last_win = self._last_funding_window.get(symbol)
            last_chk = self._last_funding_check_ms.get(symbol)

            if last_chk is not None:
                if ts_now < last_chk:
                    return []
                if last_win == win_idx and (ts_now - last_chk) < _FUNDING_CHECK_COOLDOWN_MS:
                    return []

            self._last_funding_check_ms[symbol] = ts_now
            self._last_funding_window[symbol] = win_idx
            earliest_open = min(pos.opened_ts_ms for pos in active_legs)

        # Fetch funding history outside _op_lock so REST I/O never blocks other symbols
        history = await self.fetch_funding_rate_history(symbol, since=earliest_open, limit=30)
        if not history:
            return []

        async with self._op_lock:
            return self._apply_funding_history_locked(symbol, history, ts_now)

    def _apply_funding_history_locked(
        self, symbol: str, history: Sequence[Any], ts_now: int
    ) -> List[Dict[str, Any]]:
        active_legs = [
            pos
            for pos in self._positions.values()
            if pos.symbol == symbol and pos.qty != ZERO
        ]
        if not active_legs:
            return []

        # 按时间戳升序结算
        parsed_events: List[Tuple[int, Decimal, Optional[Decimal]]] = []
        for item in history:
            f_ts: Optional[int] = None
            f_rate: Optional[Decimal] = None
            f_mark: Optional[Decimal] = None
            if isinstance(item, FundingRate):
                f_ts = item.funding_timestamp
                f_rate = item.funding_rate
                f_mark = item.mark_price
            elif isinstance(item, Mapping):
                raw_ts = item.get("funding_timestamp")
                if raw_ts is None:
                    raw_ts = item.get("timestamp")
                if raw_ts is None:
                    raw_ts = item.get("fundingTime")
                if raw_ts is not None:
                    try:
                        f_ts = int(raw_ts)
                    except (TypeError, ValueError):
                        f_ts = None
                raw_rate = item.get("funding_rate")
                if raw_rate is None:
                    raw_rate = item.get("fundingRate")
                if raw_rate is not None:
                    try:
                        f_rate = to_decimal(raw_rate)
                    except (InvalidOperation, ValueError, TypeError):
                        f_rate = None
                raw_mark = item.get("mark_price")
                if raw_mark is None:
                    raw_mark = item.get("markPrice")
                if raw_mark is not None:
                    try:
                        f_mark = to_decimal(raw_mark)
                    except (InvalidOperation, ValueError, TypeError):
                        f_mark = None
            if f_ts is None or f_rate is None:
                continue
            if f_ts > ts_now:
                continue
            parsed_events.append((f_ts, f_rate, f_mark))

        parsed_events.sort(key=lambda x: x[0])

        settled: List[Dict[str, Any]] = []
        for f_ts, f_rate, f_mark in parsed_events:
            dedup_key = f"{symbol}|{f_ts}"
            if dedup_key in self._settled_funding_keys:
                continue
            eligible = [pos for pos in active_legs if pos.opened_ts_ms <= f_ts]
            if not eligible:
                continue

            for pos in eligible:
                mark_px = (
                    f_mark
                    if f_mark is not None and f_mark > ZERO
                    else self._resolve_mark_price(symbol, pos.entry_price)
                )
                abs_qty = abs(pos.qty)
                sign = ONE if pos.qty > ZERO else -ONE
                notional = calc_notional_quote(mark_px, abs_qty, contract_size=pos.contract_size)
                cashflow = -sign * notional * f_rate

                self._wallet_balance += cashflow
                self._total_funding += cashflow

                bill_id = f"paper_fund_{self.account_id}_{symbol}_{pos.leg}_{f_ts}"
                rec: Dict[str, Any] = {
                    "id": bill_id,
                    "exchange_bill_id": bill_id,
                    "ts_ms": f_ts,
                    "symbol": symbol,
                    "leg": pos.leg,
                    "funding_rate": str(f_rate),
                    "mark_price": str(mark_px),
                    "position_qty": str(pos.qty),
                    "position_notional": str(notional),
                    "payment_quote": str(cashflow),
                    "currency": self.config.quote_currency,
                    "source": "paper_funding",
                }
                self._funding_payments.append(rec)
                settled.append(rec)

            self._settled_funding_keys.add(dedup_key)

        if settled:
            self._updated_ts_ms = ts_now
            self._refresh_equity_metrics()
            self._audit(
                "paper_funding_settled",
                {"symbol": symbol, "count": len(settled), "payments": settled},
            )
            if self.config.state_path:
                self.save_state()
        return settled

    async def fetch_funding_payments(
        self,
        symbol: Optional[str] = None,
        *,
        since_ms: Optional[int] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        rows = [
            dict(row)
            for row in self._funding_payments
            if (symbol is None or row.get("symbol") == symbol)
            and (since_ms is None or int(row.get("ts_ms", 0)) >= int(since_ms))
        ]
        if limit > 0 and len(rows) > limit:
            rows = rows[-limit:]
        return rows

    # -- 持久化、重置与状态报表 --------------------------------------------- #

    def _serialize_state(self) -> Dict[str, Any]:
        return {
            "version": PAPER_STATE_VERSION,
            "account_id": self.account_id,
            "exchange": self.exchange,
            "hedge_mode": self.hedge_mode,
            "quote_currency": self.config.quote_currency,
            "initial_equity": str(self.config.initial_equity),
            "wallet_balance": str(self._wallet_balance),
            "realized_pnl": str(self._realized_pnl),
            "total_fees": str(self._total_fees),
            "total_funding": str(self._total_funding),
            "peak_equity": str(self._peak_equity),
            "max_drawdown_pct": str(self._max_drawdown_pct),
            "order_seq": self._order_seq,
            "trade_seq": self._trade_seq,
            "margin_settings": {
                sym: {"margin_mode": str(mode), "leverage": int(lev)}
                for sym, (mode, lev) in self._margin_settings.items()
            },
            "positions": [pos.to_dict() for pos in self._positions.values() if pos.qty != ZERO],
            "orders": [ord_rec.to_dict() for ord_rec in self._orders.values()],
            "trades": list(self._trades),
            "funding_payments": list(self._funding_payments),
            "settled_funding_keys": sorted(self._settled_funding_keys),
            "updated_ts_ms": self._updated_ts_ms,
        }

    def save_state(self) -> None:
        if not self.config.state_path:
            return
        self._updated_ts_ms = self._now_ms()
        _atomic_write_json(Path(self.config.state_path), self._serialize_state())

    def load_state(self) -> bool:
        if not self.config.state_path:
            return False
        path = Path(self.config.state_path)
        if not path.is_file():
            return False
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, Mapping):
            raise ValueError(f"Paper state file is not a JSON object: {path}")

        init_eq = to_decimal(data.get("initial_equity"))
        if init_eq is not None and init_eq > ZERO:
            self.config = dataclasses.replace(self.config, initial_equity=init_eq)

        wb = to_decimal(data.get("wallet_balance"))
        self._wallet_balance = wb if wb is not None else self.config.initial_equity
        self._realized_pnl = _dec_or(data.get("realized_pnl"), ZERO)
        self._total_fees = _dec_or(data.get("total_fees"), ZERO)
        self._total_funding = _dec_or(data.get("total_funding"), ZERO)
        pk = to_decimal(data.get("peak_equity"))
        self._peak_equity = pk if pk is not None else self._wallet_balance
        self._max_drawdown_pct = _dec_or(data.get("max_drawdown_pct"), ZERO)
        self._order_seq = int(data.get("order_seq", 0))
        self._trade_seq = int(data.get("trade_seq", 0))
        self._updated_ts_ms = int(data.get("updated_ts_ms", self._now_ms()))

        self._margin_settings.clear()
        raw_ms = data.get("margin_settings")
        if isinstance(raw_ms, Mapping):
            for sym, entry in raw_ms.items():
                if isinstance(entry, Mapping):
                    self._margin_settings[str(sym)] = (
                        MarginMode.from_value(entry.get("margin_mode", "cross")),
                        max(1, int(entry.get("leverage", self.config.default_leverage))),
                    )

        self._positions.clear()
        for raw_pos in data.get("positions") or ():
            if isinstance(raw_pos, Mapping):
                pos = _PaperPosition.from_dict(raw_pos)
                if pos.qty != ZERO:
                    self._positions[(pos.symbol, pos.leg)] = pos

        self._orders.clear()
        self._client_id_index.clear()
        for raw_ord in data.get("orders") or ():
            if isinstance(raw_ord, Mapping):
                ord_rec = _PaperOrder.from_dict(raw_ord)
                self._orders[ord_rec.order_id] = ord_rec
                if ord_rec.client_id:
                    self._client_id_index[(ord_rec.symbol, ord_rec.client_id)] = ord_rec.order_id

        self._trades = [dict(tr) for tr in (data.get("trades") or ()) if isinstance(tr, Mapping)]
        self._funding_payments = [
            dict(fp) for fp in (data.get("funding_payments") or ()) if isinstance(fp, Mapping)
        ]
        self._settled_funding_keys = {str(k) for k in (data.get("settled_funding_keys") or ())}
        return True

    def reset_state(self, initial_equity: Decimal, *, backup: bool = True) -> Optional[str]:
        eq = _require_decimal(initial_equity, "initial_equity")
        if eq <= ZERO:
            raise ValueError(f"initial_equity 必须 > 0: {eq}")

        backup_path: Optional[str] = None
        if backup and self.config.state_path:
            st_path = Path(self.config.state_path)
            if st_path.is_file():
                ts_tag = self._now_ms()
                bak = st_path.with_name(f"{st_path.stem}.bak.{ts_tag}{st_path.suffix}")
                shutil.copy2(str(st_path), str(bak))
                backup_path = str(bak)

        self.config = dataclasses.replace(self.config, initial_equity=eq)
        self._wallet_balance = eq
        self._realized_pnl = ZERO
        self._total_fees = ZERO
        self._total_funding = ZERO
        self._peak_equity = eq
        self._max_drawdown_pct = ZERO
        self._order_seq = 0
        self._trade_seq = 0
        self._updated_ts_ms = self._now_ms()
        self._positions.clear()
        self._orders.clear()
        self._client_id_index.clear()
        self._trades.clear()
        self._funding_payments.clear()
        self._settled_funding_keys.clear()
        self._last_funding_check_ms.clear()
        self._last_funding_window.clear()
        self._last_intrabar_check_ms.clear()

        if self.config.state_path:
            self.save_state()
        self._audit(
            "paper_state_reset",
            {"initial_equity": str(eq), "backup_path": backup_path},
        )
        return backup_path

    def status_summary(self) -> Dict[str, Any]:
        equity, total_upnl, total_used, total_mm = self._compute_account_metrics()
        init_eq = self.config.initial_equity
        return_pct = ((equity - init_eq) / init_eq) * _HUNDRED if init_eq > ZERO else ZERO
        open_orders = [
            rec.to_dict() for rec in self._orders.values() if rec.status == OrderStatus.OPEN
        ]
        positions = []
        for pos in self._positions.values():
            if pos.qty == ZERO:
                continue
            mark_px = self._resolve_mark_price(pos.symbol, pos.entry_price)
            sign = ONE if pos.qty > ZERO else -ONE
            upnl = sign * (mark_px - pos.entry_price) * abs(pos.qty) * pos.contract_size
            d = pos.to_dict()
            d["side"] = "long" if pos.qty > ZERO else "short"
            d["mark_price"] = str(mark_px)
            d["unrealized_pnl"] = str(upnl)
            positions.append(d)

        return {
            "exists": True,
            "account_id": self.account_id,
            "exchange": self.exchange,
            "environment": self.environment,
            "hedge_mode": self.hedge_mode,
            "quote_currency": self.config.quote_currency,
            "initial_equity": str(init_eq),
            "wallet_balance": str(self._wallet_balance),
            "unrealized_pnl": str(total_upnl),
            "equity": str(equity),
            "used_margin": str(total_used),
            "maintenance_margin": str(total_mm),
            "free_margin": str(max(ZERO, equity - total_used)),
            "return_pct": str(return_pct),
            "realized_pnl": str(self._realized_pnl),
            "total_fees": str(self._total_fees),
            "total_funding": str(self._total_funding),
            "peak_equity": str(self._peak_equity),
            "max_drawdown_pct": str(self._max_drawdown_pct),
            "open_positions_count": len(positions),
            "open_orders_count": len(open_orders),
            "total_trades": len(self._trades),
            "total_funding_payments": len(self._funding_payments),
            "positions": positions,
            "open_orders": open_orders,
            "strategy_breakdown": _compute_strategy_breakdown(self._trades),
            "updated_ts_ms": self._updated_ts_ms,
        }


# --------------------------------------------------------------------------- #
# 4. 模块级离线状态查询与重置辅助函数
# --------------------------------------------------------------------------- #


def load_paper_state_summary(state_path: Union[str, Path]) -> Dict[str, Any]:
    """从持久化 JSON 状态文件加载模拟盘汇总指标（供 CLI ``paper-status`` 等离线调用）。"""
    path = Path(state_path)
    if not path.is_file():
        return {
            "exists": False,
            "state_path": str(path),
            "account_id": None,
            "hedge_mode": False,
            "quote_currency": "USDT",
            "initial_equity": "0",
            "wallet_balance": "0",
            "unrealized_pnl": "0",
            "equity": "0",
            "return_pct": "0",
            "realized_pnl": "0",
            "total_fees": "0",
            "total_funding": "0",
            "peak_equity": "0",
            "max_drawdown_pct": "0",
            "open_positions_count": 0,
            "open_orders_count": 0,
            "total_trades": 0,
            "total_funding_payments": 0,
            "positions": [],
            "open_orders": [],
            "strategy_breakdown": {},
            "updated_ts_ms": None,
        }

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, Mapping):
        raise ValueError(f"Paper state file is not a JSON object: {path}")

    init_eq = _dec_or(data.get("initial_equity"), ZERO)
    wallet = _dec_or(data.get("wallet_balance"), init_eq)
    realized = _dec_or(data.get("realized_pnl"), ZERO)
    fees = _dec_or(data.get("total_fees"), ZERO)
    funding = _dec_or(data.get("total_funding"), ZERO)
    peak = _dec_or(data.get("peak_equity"), wallet)
    max_dd = _dec_or(data.get("max_drawdown_pct"), ZERO)

    positions = [
        dict(p)
        for p in (data.get("positions") or ())
        if isinstance(p, Mapping) and (to_decimal(p.get("qty"), ZERO) or ZERO) != ZERO
    ]
    open_orders = [
        dict(o)
        for o in (data.get("orders") or ())
        if isinstance(o, Mapping) and OrderStatus.from_ccxt(o.get("status")) == OrderStatus.OPEN
    ]
    trades = [dict(t) for t in (data.get("trades") or ()) if isinstance(t, Mapping)]
    funding_payments = [
        dict(f) for f in (data.get("funding_payments") or ()) if isinstance(f, Mapping)
    ]

    # 离线文件不含实时盘口，以 wallet_balance 作为基准净值
    equity = wallet
    return_pct = ((equity - init_eq) / init_eq) * _HUNDRED if init_eq > ZERO else ZERO

    return {
        "exists": True,
        "state_path": str(path),
        "account_id": data.get("account_id"),
        "exchange": data.get("exchange", "binance"),
        "hedge_mode": bool(data.get("hedge_mode", False)),
        "quote_currency": str(data.get("quote_currency") or "USDT"),
        "initial_equity": str(init_eq),
        "wallet_balance": str(wallet),
        "unrealized_pnl": "0",
        "equity": str(equity),
        "return_pct": str(return_pct),
        "realized_pnl": str(realized),
        "total_fees": str(fees),
        "total_funding": str(funding),
        "peak_equity": str(peak),
        "max_drawdown_pct": str(max_dd),
        "open_positions_count": len(positions),
        "open_orders_count": len(open_orders),
        "total_trades": len(trades),
        "total_funding_payments": len(funding_payments),
        "positions": positions,
        "open_orders": open_orders,
        "strategy_breakdown": _compute_strategy_breakdown(trades),
        "updated_ts_ms": data.get("updated_ts_ms"),
    }


def reset_paper_state_file(
    state_path: Union[str, Path],
    *,
    initial_equity: Decimal,
    account_id: str,
    hedge_mode: bool = False,
    exchange: str = "binance",
    quote_currency: str = "USDT",
    backup: bool = True,
) -> Optional[str]:
    """安全重置离线纸面状态文件（默认先备份旧文件，再原子写入初始状态）。"""
    eq = _require_decimal(initial_equity, "initial_equity")
    if eq <= ZERO:
        raise ValueError(f"initial_equity 必须 > 0: {eq}")
    eff_exchange = str(exchange or "binance").strip().lower() or "binance"
    eff_quote = str(quote_currency or "USDT").strip().upper() or "USDT"

    path = Path(state_path)
    backup_path: Optional[str] = None
    now_ms = int(time.time() * 1000)

    if backup and path.is_file():
        bak = path.with_name(f"{path.stem}.bak.{now_ms}{path.suffix}")
        shutil.copy2(str(path), str(bak))
        backup_path = str(bak)

    fresh_state: Dict[str, Any] = {
        "version": PAPER_STATE_VERSION,
        "account_id": str(account_id),
        "exchange": eff_exchange,
        "hedge_mode": bool(hedge_mode),
        "quote_currency": eff_quote,
        "initial_equity": str(eq),
        "wallet_balance": str(eq),
        "realized_pnl": "0",
        "total_fees": "0",
        "total_funding": "0",
        "peak_equity": str(eq),
        "max_drawdown_pct": "0",
        "order_seq": 0,
        "trade_seq": 0,
        "margin_settings": {},
        "positions": [],
        "orders": [],
        "trades": [],
        "funding_payments": [],
        "settled_funding_keys": [],
        "updated_ts_ms": now_ms,
    }
    _atomic_write_json(path, fresh_state)
    return backup_path
