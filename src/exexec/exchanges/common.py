# -*- coding: utf-8 -*-
"""与交易所无关的纯函数工具：Decimal 量化、最小名义金额、client order id、日志脱敏与异常翻译。

本模块**无 IO、无状态**（除有界缓存容器与日志过滤器），必须可以离线单测。
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP, ROUND_UP
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..models import (
    ZERO,
    Fill,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Side,
    calc_notional_quote,
    to_decimal,
)

if TYPE_CHECKING:  # 仅类型注解：避免 common -> base 的运行期循环导入
    from .base import GridExchangeError, Secrets

__all__ = [
    # 契约要求的纯函数
    "quantize_to_step",
    "floor_to_step",
    "ceil_to_step",
    "calc_notional_quote",
    "check_min_notional",
    "check_min_amount",
    "make_client_id",
    "derive_fallback_client_id",
    "validate_client_id",
    "CLIENT_ID_MAX_LEN",
    "BINANCE_CLIENT_ID_MAX_LEN",
    "OKX_CLIENT_ID_MAX_LEN",
    # 缓存与脱敏
    "BoundedOrderCache",
    "CcxtSecretLogScrubber",
    "_CcxtSecretLogScrubber",
    "attach_secret_log_guard",
    "_attach_secret_log_guard",
    # 适配器共用的纯函数 / 解析器
    "format_decimal",
    "decimal_str",
    "quantize_order",
    "coerce_int_ts",
    "split_symbol",
    "is_contract_symbol",
    "is_inverse_contract_symbol",
    "resolve_margin_mode",
    "resolve_default_symbol",
    "resolve_leverage",
    "resolve_exchange_name",
    "scrub_secrets",
    "translate_error",
    "is_post_only_rejection",
    "parse_order_result",
    "parse_fill",
    "ensure_okx_response_ok",
    "first_present",
]

#: client order id 的最大长度。取两家交易所的交集：OKX 32、Binance 36 -> 32。
CLIENT_ID_MAX_LEN = 32

#: 两家都接受的字符集 = 纯字母数字。
_ALLOWED_CHARS = re.compile(r"[^A-Za-z0-9]")

#: P0-05: 交易所级 client_id 长度与字符集规则
BINANCE_CLIENT_ID_MAX_LEN = 36
OKX_CLIENT_ID_MAX_LEN = 32
_BINANCE_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")
_OKX_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


# --------------------------------------------------------------------------- #
# 有界 LRU 订单缓存（P1-01）
# --------------------------------------------------------------------------- #

class BoundedOrderCache:
    """有界 LRU 订单缓存（默认上限 2000 条），防止 7x24 运行内存泄漏。"""

    def __init__(self, maxsize: int = 2000) -> None:
        if maxsize <= 0:
            raise ValueError(f"maxsize 必须 > 0，当前 {maxsize}")
        self._maxsize = int(maxsize)
        self._data: "OrderedDict[str, OrderResult]" = OrderedDict()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def get(self, key: str, default: Optional[OrderResult] = None) -> Optional[OrderResult]:
        k = str(key)
        if k not in self._data:
            return default
        self._data.move_to_end(k)
        return self._data[k]

    def put(self, key: str, value: OrderResult) -> OrderResult:
        k = str(key)
        if k in self._data:
            self._data.move_to_end(k)
            self._data[k] = value
        else:
            self._data[k] = value
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)
        return value

    def __setitem__(self, key: str, value: OrderResult) -> None:
        self.put(key, value)

    def __getitem__(self, key: str) -> OrderResult:
        k = str(key)
        val = self._data[k]
        self._data.move_to_end(k)
        return val

    def __contains__(self, key: object) -> bool:
        return str(key) in self._data

    def __len__(self) -> int:
        return len(self._data)

    def pop(self, key: str, default: Any = None) -> Any:
        return self._data.pop(str(key), default)

    def clear(self) -> None:
        self._data.clear()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()


# --------------------------------------------------------------------------- #
# Decimal 量化与最小下单校验
# --------------------------------------------------------------------------- #

def _as_decimal(value: Any, name: str) -> Decimal:
    """严格转 Decimal；``float`` 输入被视为调用方 bug，直接抛 ``TypeError``。"""
    if isinstance(value, float):
        raise TypeError(
            f"{name} 不允许 float（二进制浮点会破坏 tick 对齐），"
            f"请传 Decimal 或字符串"
        )
    result = to_decimal(value)
    if result is None:
        raise ValueError(f"{name} 不能为空")
    return result


def _as_step(step: Any) -> Decimal:
    """校验步长：必须 > 0。"""
    result = _as_decimal(step, "step")
    if result <= 0:
        raise ValueError(f"step 必须 > 0，当前 {result}")
    return result


def quantize_to_step(value: Any, step: Any,
                     rounding: str = ROUND_HALF_UP) -> Decimal:
    """把 ``value`` 对齐到 ``step`` 的整数倍。"""
    dec_value = _as_decimal(value, "value")
    dec_step = _as_step(step)
    try:
        units = (dec_value / dec_step).to_integral_value(rounding=rounding)
    except InvalidOperation as exc:  # pragma: no cover - 防御性
        raise ValueError(f"无法量化 {dec_value} / {dec_step}: {exc}") from exc
    return (units * dec_step).quantize(dec_step)


def floor_to_step(value: Any, step: Any) -> Decimal:
    """向下取整到 ``step`` 的整数倍。"""
    return quantize_to_step(value, step, rounding=ROUND_DOWN)


def ceil_to_step(value: Any, step: Any) -> Decimal:
    """向上取整到 ``step`` 的整数倍。"""
    return quantize_to_step(value, step, rounding=ROUND_UP)


def check_min_notional(
    price: Any,
    qty: Any,
    min_notional: Optional[Any],
    *,
    contract_size: Any = Decimal("1"),
    is_inverse: bool = False,
) -> bool:
    """校验名义金额 ``calc_notional_quote(price, qty, contract_size, is_inverse) >= min_notional``。"""
    dec_price = _as_decimal(price, "price")
    dec_qty = _as_decimal(qty, "qty")
    dec_csize = _as_decimal(contract_size, "contract_size")
    if dec_price <= 0 or dec_qty <= 0 or dec_csize <= 0:
        return False
    if min_notional is None:
        return True
    dec_min = _as_decimal(min_notional, "min_notional")
    return calc_notional_quote(dec_price, dec_qty, dec_csize, is_inverse=is_inverse) >= dec_min


def check_min_amount(qty: Any, min_amount: Optional[Any]) -> bool:
    """校验 ``qty >= min_amount``（交易所最小下单数量）。"""
    dec_qty = _as_decimal(qty, "qty")
    if dec_qty <= 0:
        return False
    if min_amount is None:
        return True
    return dec_qty >= _as_decimal(min_amount, "min_amount")


def make_client_id(prefix: str, symbol: str, level: int,
                   *, extra: Optional[str] = None) -> str:
    """生成确定性的 client order id（幂等键），纯字母数字且总长 <= 32。"""
    safe_prefix = _ALLOWED_CHARS.sub("", str(prefix))[:8] or "gb"
    digest = hashlib.sha1(str(symbol).encode("utf-8")).hexdigest()[:8]
    if not isinstance(level, int) or level < 0:
        raise ValueError(f"level 必须是 >= 0 的 int，当前 {level!r}")
    parts = [safe_prefix, digest, "l", str(level)]
    if extra:
        safe_extra = _ALLOWED_CHARS.sub("", str(extra))[:8]
        if safe_extra:
            parts.extend(("x", safe_extra))
    client_id = "".join(parts)
    if len(client_id) <= CLIENT_ID_MAX_LEN:
        return client_id
    head = safe_prefix[:2]
    return head + hashlib.sha1(client_id.encode("utf-8")).hexdigest()[
        : CLIENT_ID_MAX_LEN - len(head)
    ]


def derive_fallback_client_id(
    client_id: Optional[str],
    *,
    suffix: str = "xf",
) -> Optional[str]:
    """为 Post-Only 回退普通限价单派生不重复的新 ``client_id``（P0-06，防止撞 OKX 51016）。

    保证：
    * 若原 ``client_id`` 为空则返回 ``None``；
    * 结果严格纯字母数字、长度 <= 32、确定性且绝不等于原 ``client_id``。
    """
    if not client_id:
        return None
    raw = str(client_id).strip()
    if not raw:
        return None
    safe_base = _ALLOWED_CHARS.sub("", raw) or "gb"
    safe_suffix = _ALLOWED_CHARS.sub("", str(suffix)) or "xf"
    candidate = f"{safe_base}{safe_suffix}"
    if len(candidate) <= CLIENT_ID_MAX_LEN and candidate != raw:
        return candidate
    head = safe_base[:2]
    digest = hashlib.sha1(f"{raw}:{safe_suffix}".encode("utf-8")).hexdigest()
    derived = head + digest[: CLIENT_ID_MAX_LEN - len(head)]
    if derived == raw:  # pragma: no cover - sha1 碰撞防御
        derived = head + hashlib.sha1(f"{derived}:2".encode("utf-8")).hexdigest()[
            : CLIENT_ID_MAX_LEN - len(head)
        ]
    return derived


def validate_client_id(
    client_id: Optional[str],
    *,
    exchange: str,
    operation: str,
) -> str:
    """P0-05: 写操作强制校验确定性 ``client_id`` 非空、长度与合法字符集。

    * 为空/空白：抛出 ``GridOrderRejected(exchange, operation, "client_id_required", ...)``；
    * 长度或字符集非法：抛出 ``GridOrderRejected``（Binance <= 36，OKX <= 32）。
    """
    from .base import GridOrderRejected

    if client_id is None or not isinstance(client_id, str) or not client_id.strip():
        raise GridOrderRejected(
            exchange,
            operation,
            "client_id_required",
            payload={"reason": "client_id_required"},
        )
    cid = client_id.strip()
    ex_norm = str(exchange or "").strip().lower()
    if ex_norm == "binance":
        max_len = BINANCE_CLIENT_ID_MAX_LEN
        pattern = _BINANCE_CLIENT_ID_RE
    elif ex_norm == "okx":
        max_len = OKX_CLIENT_ID_MAX_LEN
        pattern = _OKX_CLIENT_ID_RE
    else:
        max_len = CLIENT_ID_MAX_LEN
        pattern = _OKX_CLIENT_ID_RE
    if len(cid) > max_len:
        raise GridOrderRejected(
            exchange,
            operation,
            f"client_id_too_long: 长度 {len(cid)} 超过 {ex_norm or exchange} 上限 {max_len}",
            payload={
                "reason": "client_id_invalid",
                "client_id": cid,
                "max_len": max_len,
            },
        )
    if not pattern.match(cid):
        raise GridOrderRejected(
            exchange,
            operation,
            f"client_id_invalid_chars: {cid!r} 包含 {ex_norm or exchange} 不允许的字符",
            payload={
                "reason": "client_id_invalid",
                "client_id": cid,
            },
        )
    return cid


# --------------------------------------------------------------------------- #
# 适配器共用的 Decimal / 解析工具
# --------------------------------------------------------------------------- #

_DECIMAL_MAX_SIGNIFICANT = 28


def format_decimal(d: Decimal) -> str:
    """将 :class:`Decimal` 格式化为定点十进制字符串（AUD-EX-P2-01）。

    避免 ``Decimal('1E-7')`` 通过 ``str()`` 序列化为科学计数法导致 Binance ``-1100``
    或 OKX 参数校验失败；同时妥善归一化 ``-0`` / ``0.00`` -> ``"0"`` 并去掉整数与小数尾随零。
    """
    dec = d if isinstance(d, Decimal) else _as_decimal(d, "d")
    if not dec.is_finite():
        raise ValueError(f"format_decimal 不支持非有限数值: {dec!r}")
    if dec == ZERO:
        return "0"
    rendered = format(dec, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    if rendered in ("", "-0"):
        return "0"
    return rendered


def decimal_str(value: Any, default: Optional[Decimal] = None) -> Optional[Decimal]:
    """把交易所返回的数值转成 :class:`Decimal`，永远走 ``str``。"""
    if value is None:
        return default
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return default
    if isinstance(value, float):
        text = repr(value)
    elif isinstance(value, int):
        return Decimal(value)
    else:
        text = str(value).strip()
    if text == "" or text.lower() in ("none", "null", "nan"):
        return default
    try:
        return Decimal(text)
    except (InvalidOperation, ValueError):
        return default


def coerce_int_ts(value: Any) -> Optional[int]:
    """把毫秒时间戳归一化成 ``int``；缺失/不可解析返回 ``None``。"""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    dec = decimal_str(value)
    if dec is None:
        return None
    try:
        return int(dec)
    except (InvalidOperation, ValueError):  # pragma: no cover - 防御性
        return None


def split_symbol(symbol: str) -> Tuple[str, str]:
    """``"BTC/USDT"`` -> ``("BTC", "USDT")``；``"BTC/USDT:USDT"`` 一并剥掉结算币。"""
    text = str(symbol or "").strip()
    if "/" not in text:
        return text, ""
    base, rest = text.split("/", 1)
    return base.strip(), rest.split(":", 1)[0].strip()


def is_contract_symbol(symbol: str) -> bool:
    """判断 ccxt 统一符号是否为永续 / 交割合约（带 ``:SETTLE`` 后缀，如 ``BTC/USDT:USDT``）。"""
    text = str(symbol or "").strip()
    if "/" not in text:
        return False
    _, rest = text.split("/", 1)
    return ":" in rest and bool(rest.split(":", 1)[1].strip())


def is_inverse_contract_symbol(symbol: str) -> bool:
    """判断 ccxt 统一符号是否为币本位合约（结算币 == 基础币，如 ``BTC/USD:BTC``）。"""
    text = str(symbol or "").strip()
    if not is_contract_symbol(text):
        return False
    base, rest = text.split("/", 1)
    quote, settle = rest.split(":", 1)
    base_ccy = base.strip().upper()
    settle_ccy = settle.strip().split("-", 1)[0].upper()
    quote_ccy = quote.strip().upper()
    return bool(settle_ccy) and settle_ccy == base_ccy and settle_ccy != quote_ccy


def first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    """返回 ``mapping`` 中第一个"有值"的键（``None``/空串视为缺失）。"""
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value is None:
                continue
            if isinstance(value, str) and value.strip() == "":
                continue
            return value
    return None


def quantize_order(
    price: Any,
    qty: Any,
    precision: MarketPrecision,
    *,
    side: Optional[Union[Side, str]] = None,
) -> Tuple[Decimal, Decimal]:
    """下单前的最后一道量化保险（P1-06：按买卖方向保守舍入限价）。

    - 买单（``buy`` / ``Side.BUY``）：限价 ``ROUND_DOWN``（``floor_to_step``），避免被动越过盘口；
    - 卖单（``sell`` / ``Side.SELL``）：限价 ``ROUND_UP``（``ceil_to_step``），避免被动越过盘口；
    - 未指定 ``side``：保持向后兼容默认四舍五入；
    - 数量始终维持 ``ROUND_DOWN``（``floor_to_step``）。
    """
    from .base import GridOrderRejected  # 局部导入，避免模块级循环

    try:
        resolved_side: Optional[Side] = None
        if side is not None:
            resolved_side = side if isinstance(side, Side) else Side.from_value(side)
        if resolved_side is Side.BUY:
            dec_price = floor_to_step(price, precision.price_tick)
        elif resolved_side is Side.SELL:
            dec_price = ceil_to_step(price, precision.price_tick)
        else:
            dec_price = quantize_to_step(price, precision.price_tick)
        dec_qty = floor_to_step(qty, precision.amount_step)
    except (TypeError, ValueError, InvalidOperation) as exc:
        raise GridOrderRejected(
            "order", "quantize",
            f"价格/数量无法量化到交易所精度: {exc}",
            payload={"price": str(price), "qty": str(qty),
                     "price_tick": str(precision.price_tick),
                     "amount_step": str(precision.amount_step)},
        ) from exc
    if dec_price <= ZERO:
        raise GridOrderRejected(
            "order", "quantize",
            f"量化后价格 {dec_price} <= 0（price_tick={precision.price_tick}）",
            payload={"price": str(price), "qty": str(qty),
                     "price_tick": str(precision.price_tick)},
        )
    if dec_qty <= ZERO:
        raise GridOrderRejected(
            "order", "quantize",
            f"量化后数量 {dec_qty} <= 0（amount_step={precision.amount_step}）",
            payload={"price": str(price), "qty": str(qty),
                     "amount_step": str(precision.amount_step)},
        )
    return dec_price, dec_qty


# --------------------------------------------------------------------------- #
# 配置解析
# --------------------------------------------------------------------------- #

def resolve_exchange_name(exchange_cfg: Any, default: str) -> str:
    """从 ``exchange_cfg``（或 ``BotConfig.market`` / ``AccountProfile``）里取交易所名。"""
    for attr in ("name", "exchange_name", "exchange", "id"):
        raw = getattr(exchange_cfg, attr, None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    exchange = getattr(exchange_cfg, "exchange", None)
    if exchange is not None and not isinstance(exchange, str):
        raw = getattr(exchange, "name", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    return default


def resolve_margin_mode(source: Any, default: MarginMode = MarginMode.SPOT) -> MarginMode:
    """从 ``ExchangeConfig`` / ``MarketConfig`` / ``BotConfig`` / ``AccountProfile`` 解析保证金模式。"""
    candidates: List[Any] = []
    raw = getattr(source, "margin_mode", None)
    if raw is not None:
        candidates.append(raw)
    market = getattr(source, "market", None)
    if market is not None:
        candidates.append(getattr(market, "margin_mode", None))
    for candidate in candidates:
        if candidate is None or candidate == "":
            continue
        if isinstance(candidate, MarginMode):
            return candidate
        try:
            return MarginMode.from_value(candidate)
        except ValueError:
            continue
    return default


def resolve_default_symbol(source: Any, default: str = "") -> str:
    """取配置里的标的（``source.symbol`` / ``source.default_symbol`` / ``source.market.symbol``）。"""
    for holder in (source, getattr(source, "market", None)):
        if holder is None:
            continue
        for attr in ("symbol", "default_symbol"):
            raw = getattr(holder, attr, None)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return default


def resolve_leverage(source: Any, default: int = 1) -> int:
    """取配置里的杠杆（``source.leverage`` 或 ``source.market.leverage``）。"""
    for holder in (source, getattr(source, "market", None)):
        if holder is None:
            continue
        raw = getattr(holder, "leverage", None)
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value >= 1:
            return value
    return default


# --------------------------------------------------------------------------- #
# 密钥掩码、统一日志脱敏过滤器（P0-11）与异常翻译（P0-06）
# --------------------------------------------------------------------------- #

_SECRET_KEY_PATTERN = re.compile(
    r"api[_-]?key|secret|password|passphrase|private[_-]?key", re.IGNORECASE
)
_MASK = "***"

#: 敏感请求头/参数/Token 脱敏正则集合（P0-11）：
#: - OKX: ``OK-ACCESS-KEY`` / ``OK-ACCESS-SIGN`` / ``OK-ACCESS-PASSPHRASE``
#: - Binance: ``X-MBX-APIKEY``、查询串/表单 ``signature=...``
#: - Telegram: ``bot<digits>:<token>``
_SECRET_TEXT_PATTERNS: Tuple[Tuple[re.Pattern[str], Any], ...] = (
    (
        re.compile(
            r"(OK-ACCESS-(?:KEY|SIGN|PASSPHRASE))(\s*['\"]?\s*[:=]\s*['\"]?)([^'\"\}\]\s,]+)",
            re.IGNORECASE,
        ),
        lambda m: m.group(1) + m.group(2) + _MASK,
    ),
    (
        re.compile(
            r"(X-MBX-APIKEY)(\s*['\"]?\s*[:=]\s*['\"]?)([^'\"\}\]\s,]+)",
            re.IGNORECASE,
        ),
        lambda m: m.group(1) + m.group(2) + _MASK,
    ),
    (
        re.compile(
            r"(\bsignature)(\s*['\"]?\s*[:=]\s*['\"]?)([^'\"\}\]\s,&]+)",
            re.IGNORECASE,
        ),
        lambda m: m.group(1) + m.group(2) + _MASK,
    ),
    (
        re.compile(
            r"(https?://api\.telegram\.org/bot|\bbot)(\d{5,}:[A-Za-z0-9_-]{10,})",
            re.IGNORECASE,
        ),
        lambda m: m.group(1) + _MASK,
    ),
)


class _CcxtSecretLogScrubber(logging.Filter):
    """统一日志密钥脱敏过滤器（P0-11）。

    同时脱敏：
    1. 注册的密钥字面量（``api_key`` / ``secret`` / ``password``，长串优先）；
    2. ``OK-ACCESS-(KEY|SIGN|PASSPHRASE)``；
    3. ``X-MBX-APIKEY``；
    4. ``signature=...``；
    5. Telegram ``bot<token>``。
    """

    def __init__(self) -> None:
        super().__init__()
        self._literals: List[str] = []

    def add_literals(self, literals: Iterable[Optional[str]]) -> None:
        for value in literals:
            if isinstance(value, str) and len(value) >= 4 and value not in self._literals:
                self._literals.append(value)

    def _scrub(self, text: str) -> str:
        # 先跑结构化正则（避免短字面量破坏 header/signature 关键字），再做字面量替换
        for pattern, repl in _SECRET_TEXT_PATTERNS:
            text = pattern.sub(repl, text)
        for literal in sorted(self._literals, key=len, reverse=True):
            if literal in text:
                text = text.replace(literal, _MASK)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - 掩码失败绝不能阻断日志与业务
            return True
        scrubbed = self._scrub(text)
        if scrubbed != text:
            record.msg = scrubbed
            record.args = None
        return True


#: 公开别名
CcxtSecretLogScrubber = _CcxtSecretLogScrubber


def _ensure_scrubber_on_logger(logger: Any, secrets: Optional["Secrets"]) -> None:
    if logger is None or not hasattr(logger, "addFilter"):
        return
    scrubber = getattr(logger, "_gridbot_secret_scrubber", None)
    if scrubber is None:
        scrubber = _CcxtSecretLogScrubber()
        logger.addFilter(scrubber)
        logger._gridbot_secret_scrubber = scrubber  # type: ignore[attr-defined]
    if secrets is not None:
        scrubber.add_literals(
            [
                getattr(secrets, "api_key", None),
                getattr(secrets, "secret", None),
                getattr(secrets, "password", None),
            ]
        )


def _attach_secret_log_guard(client: Any, secrets: Optional["Secrets"] = None) -> None:
    """在 ccxt client.logger 及公共 ``ccxt.base.exchange`` logger 上幂等挂载脱敏过滤器。"""
    _ensure_scrubber_on_logger(logging.getLogger("ccxt.base.exchange"), secrets)
    client_logger = getattr(client, "logger", None) if client is not None else None
    if client_logger is not None:
        _ensure_scrubber_on_logger(client_logger, secrets)


#: 公开别名
attach_secret_log_guard = _attach_secret_log_guard


def scrub_secrets(value: Any, secrets: Optional["Secrets"] = None) -> Any:
    """递归地把密钥值与敏感模式替换成 ``***``。"""
    literals: List[str] = []
    if secrets is not None:
        for attr in ("api_key", "secret", "password"):
            raw = getattr(secrets, attr, None)
            if isinstance(raw, str) and raw:
                literals.append(raw)
    literals.sort(key=len, reverse=True)
    return _scrub(value, literals, secret_key=(secrets is not None))


def _scrub(value: Any, literals: Sequence[str], *, secret_key: bool) -> Any:
    if isinstance(value, Mapping):
        result: Dict[str, Any] = {}
        for key, item in value.items():
            text_key = str(key)
            if _SECRET_KEY_PATTERN.search(text_key):
                result[key] = _MASK if item not in (None, "", False) else item
            else:
                result[key] = _scrub(item, literals, secret_key=secret_key)
        return result
    if isinstance(value, (list, tuple)):
        return [_scrub(item, literals, secret_key=secret_key) for item in value]
    if isinstance(value, str):
        text = value
        for pattern, repl in _SECRET_TEXT_PATTERNS:
            text = pattern.sub(repl, text)
        for literal in literals:
            if literal and literal in text:
                text = text.replace(literal, _MASK)
        return text
    return value


class _ErrorTranslator:
    """把 ccxt 异常翻译成 :mod:`exexec.exchanges.base` 的异常族。"""

    __slots__ = ("exchange", "operation", "secrets")

    def __init__(self, exchange: str, operation: str,
                 secrets: Optional["Secrets"] = None) -> None:
        self.exchange = exchange
        self.operation = operation
        self.secrets = secrets

    def __call__(self, exc: BaseException, *, post_only: bool = False) -> "GridExchangeError":
        return translate_error(exc, self.exchange, self.operation,
                               secrets=self.secrets, post_only=post_only)


def _is_ccxt_instance(exc: BaseException, ccxt_mod: Any, *names: str) -> bool:
    if ccxt_mod is not None:
        for name in names:
            cls = getattr(ccxt_mod, name, None)
            if isinstance(cls, type) and isinstance(exc, cls):
                return True
    # 兼容无 ccxt 环境下的轻量 mock 异常（按类名/MRO 匹配）
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    return any(name in mro_names for name in names)


_ORDER_WRITE_OPERATIONS: FrozenSet[str] = frozenset({
    "create_order",
    "create_limit_order",
    "create_market_order",
    "create_stop_order",
    "create_stop_market_order",
    "create_stop_limit_order",
    "create_stop_loss_order",
    "create_take_profit_order",
    "close_position_market",
    "place_order",
})

_PRE_SEND_CONNECT_MARKERS: Tuple[str, ...] = (
    "cannot connect to host",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname provided",
    "connection refused",
    "network is unreachable",
    "getaddrinfo failed",
)


def _is_order_write_operation(operation: str) -> bool:
    op = str(operation or "").strip().lower()
    return op in _ORDER_WRITE_OPERATIONS or op.startswith(("create_", "close_position"))


_AMBIGUOUS_TIMEOUT_CODE_RE = re.compile(
    r"(?:(?<!\d)-1001\b|(?<!\d)-1007\b|\b50001\b|\b50004\b|\b50013\b)"
)
_HTTP_GATEWAY_TIMEOUT_RE = re.compile(
    r"(?:\bhttp\s*(?:status\s*)?(?:502|503|504)\b|\b(?:502|503|504)\s+(?:bad gateway|service unavailable|gateway time-?out)\b|\bstatus\s*[:=]?\s*(?:502|503|504)\b)",
    re.IGNORECASE,
)
_DUPLICATE_ORDER_CODE_RE = re.compile(r"(?:\b51016\b|(?<!\d)-4116\b)")
_BINANCE_DUP_2010_RE = re.compile(r"(?<!\d)-2010\b")
_OKX_RATE_LIMIT_50011_RE = re.compile(r"\b50011\b")
_OKX_NOT_FOUND_51603_RE = re.compile(r"\b51603\b")

def translate_error(exc: BaseException, exchange: str, operation: str,
                    *, secrets: Optional["Secrets"] = None,
                    post_only: bool = False) -> "GridExchangeError":
    """ccxt / 网络异常 -> :class:`GridExchangeError` 精确子类（消息已掩码，P0-05/P0-06）。"""
    from .base import (
        GridAuthError,
        GridDuplicateOrderError,
        GridExchangeError,
        GridNetworkTimeoutError,
        GridNotSupported,
        GridOrderNotFoundError,
        GridOrderRejected,
        GridRateLimitError,
        GridTemporaryNetworkError,
    )

    try:
        import ccxt as ccxt_mod  # 局部导入：保持纯函数可离线单测
    except ImportError:
        ccxt_mod = None

    detail = str(exc)
    if exc.args and isinstance(exc.args[0], str):
        detail = exc.args[0]
    message = scrub_secrets(detail, secrets)
    msg_str = str(message)
    text = msg_str.lower()
    payload: Dict[str, Any] = {
        "ccxt_error": type(exc).__name__,
        "detail": message,
    }

    # 1. 认证与不支持
    if _is_ccxt_instance(exc, ccxt_mod, "AuthenticationError", "PermissionDenied"):
        return GridAuthError(exchange, operation, msg_str, payload=payload)
    if _is_ccxt_instance(exc, ccxt_mod, "NotSupported"):
        return GridNotSupported(exchange, operation, msg_str, payload=payload)

    # 2. 限频（必须在 NetworkError 之前判定，因为 ccxt 中 RateLimitExceeded/DDoSProtection 是 NetworkError 子类）
    if _is_ccxt_instance(exc, ccxt_mod, "RateLimitExceeded", "DDoSProtection") or _OKX_RATE_LIMIT_50011_RE.search(msg_str):
        payload["reason"] = "rate_limit"
        return GridRateLimitError(exchange, operation, msg_str, payload=payload)

    # 2.5 P0-05 显式重复单号错误码（必须在 InvalidOrder 之前判定，因 ccxt 常把 -2010/-4116/51016 归为 InvalidOrder）
    if (
        _DUPLICATE_ORDER_CODE_RE.search(msg_str)
        or (_BINANCE_DUP_2010_RE.search(msg_str) and "duplicate order sent" in text)
        or "duplicate order sent" in text
        or "clientorderid is duplicated" in text
        or "client order id already exists" in text
    ):
        payload["reason"] = "duplicate_order"
        return GridDuplicateOrderError(exchange, operation, msg_str, payload=payload)

    # 2.6 P0-05 显式模糊超时错误码（Binance -1001/-1007, OKX 50001/50004/50013）
    if _AMBIGUOUS_TIMEOUT_CODE_RE.search(msg_str):
        payload["reason"] = "ambiguous_timeout"
        payload["outcome_unknown"] = True
        return GridNetworkTimeoutError(exchange, operation, msg_str, payload=payload)

    # 3. 超时（必须在 NetworkError 之前判定；状态未知，需按 client_id 对账）
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or _is_ccxt_instance(
        exc, ccxt_mod, "RequestTimeout"
    ):
        payload["reason"] = "timeout"
        if _is_order_write_operation(operation):
            payload["outcome_unknown"] = True
        return GridNetworkTimeoutError(exchange, operation, msg_str, payload=payload)

    # 4. 临时网络错误 / 交易所短暂不可用（写操作发送后断连结果未知，升级为 GridNetworkTimeoutError）
    if (
        isinstance(exc, ConnectionError)
        or _is_ccxt_instance(
            exc,
            ccxt_mod,
            "NetworkError",
            "ExchangeNotAvailable",
            "OnMaintenance",
            "RemoteDisconnected",
            "ConnectionResetError",
            "ConnectionRefusedError",
            "BrokenPipeError",
        )
    ):
        is_maintenance = _is_ccxt_instance(exc, ccxt_mod, "OnMaintenance")
        is_pre_send_connect = isinstance(exc, ConnectionRefusedError) or any(
            marker in text for marker in _PRE_SEND_CONNECT_MARKERS
        )
        if _is_order_write_operation(operation) and not is_maintenance and not is_pre_send_connect:
            payload["reason"] = "network_outcome_unknown"
            payload["outcome_unknown"] = True
            return GridNetworkTimeoutError(exchange, operation, msg_str, payload=payload)
        payload["reason"] = "network"
        payload["outcome_unknown"] = False
        return GridTemporaryNetworkError(exchange, operation, msg_str, payload=payload)

    # 4.5 P0-05 HTTP 502/503/504 兜底（非 NetworkError 包装的网关异常）
    if _HTTP_GATEWAY_TIMEOUT_RE.search(msg_str):
        if _is_order_write_operation(operation) or "504" in msg_str:
            payload["reason"] = "http_gateway_timeout_unknown"
            payload["outcome_unknown"] = True
            return GridNetworkTimeoutError(exchange, operation, msg_str, payload=payload)
        payload["reason"] = "network"
        payload["outcome_unknown"] = False
        return GridTemporaryNetworkError(exchange, operation, msg_str, payload=payload)

    # 5. 订单不存在（必须在 InvalidOrder 之前判定，因为 ccxt 中 OrderNotFound 是 InvalidOrder 子类；含 OKX 51603）
    if _is_ccxt_instance(exc, ccxt_mod, "OrderNotFound") or _OKX_NOT_FOUND_51603_RE.search(msg_str):
        payload["reason"] = "order_not_found"
        return GridOrderNotFoundError(exchange, operation, msg_str, payload=payload)

    # 6. 业务性拒绝（InsufficientFunds / OperationRejected）
    for name, reason in (
        ("InsufficientFunds", "insufficient_funds"),
        ("OperationRejected", "operation_rejected"),
    ):
        if _is_ccxt_instance(exc, ccxt_mod, name):
            payload.setdefault("reason", reason)
            return GridOrderRejected(exchange, operation, msg_str, payload=payload)

    # 7. Post-Only 被拒
    looks_post_only = (
        "post only" in text
        or "post_only" in text
        or "post-only" in text
        or ("maker" in text and "reject" in text)
        or "immediately match and take" in text
    )
    if post_only and _is_ccxt_instance(exc, ccxt_mod, "OrderImmediatelyFillable", "OrderNotFillable"):
        payload["reason"] = "post_only"
        return GridOrderRejected(exchange, operation, msg_str, payload=payload)
    if post_only and looks_post_only:
        payload["reason"] = "post_only"
        return GridOrderRejected(exchange, operation, msg_str, payload=payload)

    # 8. 其余无效订单
    if _is_ccxt_instance(exc, ccxt_mod, "InvalidOrder"):
        return GridOrderRejected(exchange, operation, msg_str, payload=payload)

    # 9. 文本特征兜底：限频码（429 / 418 / OKX 50011）
    if (
        "50011" in text
        or "too many requests" in text
        or "rate limit" in text
        or " 429" in text
        or "http 418" in text
        or "status 418" in text
    ):
        payload["reason"] = "rate_limit"
        return GridRateLimitError(exchange, operation, msg_str, payload=payload)

    return GridExchangeError(exchange, operation, msg_str, payload=payload)


def is_post_only_rejection(exc: BaseException) -> bool:
    """判断异常是否是"post-only 会被立即成交"（决定是否回退普通限价）。"""
    from .base import GridOrderRejected

    if not isinstance(exc, GridOrderRejected):
        return False
    return str(exc.payload.get("reason", "")) == "post_only"


# --------------------------------------------------------------------------- #
# ccxt 结构 -> 本地模型
# --------------------------------------------------------------------------- #

_CREATE_OPERATIONS = frozenset(
    {
        "create_order",
        "create_stop_market_order",
        "create_stop_limit_order",
        "create_market_order",
    }
)


def parse_order_result(order: Mapping[str, Any], *,
                       exchange: str = "", operation: str = "parse_order",
                       fallback_symbol: Optional[str] = None,
                       fallback_side: Optional[Side] = None,
                       fallback_price: Optional[Decimal] = None,
                       fallback_amount: Optional[Decimal] = None) -> OrderResult:
    """把 ccxt 的 ``order`` 结构归一化成 :class:`OrderResult`。"""
    info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
    order_id = first_present(order, "id")
    if order_id is None and info:
        order_id = first_present(info, "ordId", "algoId", "orderId")
    client_id = first_present(order, "clientOrderId", "clientAlgoId", "newClientOrderId")
    if (client_id is None or (isinstance(client_id, str) and not client_id.strip())) and info:
        client_id = next((v for k in ("algoClOrdId", "clientAlgoId", "clOrdId", "clientOrderId", "newClientOrderId", "origClientOrderId") for v in (info.get(k),) if isinstance(v, str) and v.strip()), None)
    if isinstance(client_id, str) and not client_id.strip():
        client_id = None

    side_raw = first_present(order, "side")
    if side_raw is None and info:
        side_raw = first_present(info, "side")
    if side_raw is None:
        if fallback_side is None:
            raise ValueError(f"{exchange}.{operation}: 订单既无 side 也无 fallback_side")
        side = Side(fallback_side)
    else:
        side = Side.from_value(side_raw)

    price = decimal_str(first_present(order, "price"))
    if price is None:
        price = fallback_price
    stop_price = decimal_str(first_present(order, "stopPrice", "triggerPrice"))
    if stop_price is None and info:
        stop_price = decimal_str(first_present(info, "slTriggerPx", "tpTriggerPx", "triggerPx", "stopPrice", "triggerPrice"))
    if stop_price is not None and stop_price <= ZERO:
        stop_price = None
    amount = decimal_str(first_present(order, "amount"))
    if amount is None:
        amount = fallback_amount if fallback_amount is not None else ZERO
    filled = decimal_str(first_present(order, "filled"))
    if filled is None:
        filled = ZERO
    remaining = decimal_str(first_present(order, "remaining"))
    if remaining is None:
        remaining = amount - filled if amount > filled else ZERO

    fee = order.get("fee") if isinstance(order.get("fee"), Mapping) else {}
    fee_cost = decimal_str(fee.get("cost")) if fee else None
    fee_currency = fee.get("currency") if fee else None

    status = OrderStatus.from_ccxt(first_present(order, "status"))
    if status is OrderStatus.UNKNOWN and info:
        # 先检查原始 state/status 字段（如 OKX live/canceled/filled）
        raw_state = first_present(info, "state", "status")
        if raw_state is not None:
            status = OrderStatus.from_ccxt(raw_state)
        elif operation in _CREATE_OPERATIONS:
            # 仅在下单受理响应（且无 state 字段）时，OKX sCode=="0" 视为受理 OPEN；
            # 查单/撤单/通用解析绝不把未知状态 + sCode=="0" 误判为 OPEN（P1-04）。
            scode = first_present(info, "sCode")
            if scode is not None and str(scode).strip() == "0":
                status = OrderStatus.OPEN

    symbol_raw = first_present(order, "symbol") or fallback_symbol
    order_type_raw = first_present(order, "type")
    if order_type_raw is None and info:
        order_type_raw = first_present(info, "ordType", "type", "origType")
    tif_raw = first_present(order, "timeInForce")
    if tif_raw is None and info:
        tif_raw = first_present(info, "timeInForce")
    reduce_only_raw = order.get("reduceOnly")
    if reduce_only_raw is None and info:
        reduce_only_raw = info.get("reduceOnly")
    reduce_only: Optional[bool]
    if reduce_only_raw is None:
        reduce_only = None
    elif isinstance(reduce_only_raw, bool):
        reduce_only = reduce_only_raw
    else:
        reduce_only = str(reduce_only_raw).strip().lower() in ("true", "1", "yes")

    # AUD-EX-P0-06: 显式保留 closePosition=True 语义，避免调用方把 amount==0 误判为零数量
    close_pos_raw = order.get("closePosition")
    if close_pos_raw is None and info:
        close_pos_raw = info.get("closePosition")
    close_position: Optional[bool]
    if close_pos_raw is None:
        close_position = None
    elif isinstance(close_pos_raw, bool):
        close_position = close_pos_raw
    else:
        close_position = str(close_pos_raw).strip().lower() in ("true", "1", "yes")

    raw_payload = dict(order)
    if close_position is True:
        raw_payload["closePosition"] = True
        raw_payload["close_position"] = True

    return OrderResult(
        id=str(order_id) if order_id is not None else None,
        client_id=str(client_id) if client_id is not None else None,
        status=status,
        side=side,
        price=price,
        amount=amount,
        filled=filled,
        remaining=remaining,
        avg_price=decimal_str(first_present(order, "average")),
        stop_price=stop_price,
        fee_cost=fee_cost,
        fee_currency=str(fee_currency) if fee_currency else None,
        timestamp=coerce_int_ts(first_present(order, "timestamp")),
        symbol=str(symbol_raw) if symbol_raw is not None else None,
        order_type=str(order_type_raw).strip().lower() if order_type_raw is not None else None,
        time_in_force=str(tif_raw).strip().upper() if tif_raw is not None else None,
        reduce_only=reduce_only,
        raw=raw_payload,
    )


def parse_fill(trade: Mapping[str, Any], *, exchange: str = "",
               operation: str = "parse_fill",
               fallback_symbol: Optional[str] = None) -> Fill:
    """把 ccxt 的 ``trade`` 结构归一化成 :class:`Fill`。"""
    info = trade.get("info") if isinstance(trade.get("info"), Mapping) else {}
    raw_id = first_present(trade, "id")
    if raw_id is None and info:
        raw_id = first_present(info, "tradeId", "id", "tranId")
    if raw_id is None:
        raise ValueError(
            f"{exchange}.{operation}: 成交记录缺少唯一 id，"
            f"无法作为幂等键（symbol={trade.get('symbol')!r}）"
        )
    symbol = first_present(trade, "symbol") or fallback_symbol
    if symbol is None:
        raise ValueError(f"{exchange}.{operation}: 成交记录缺少 symbol")
    side_raw = first_present(trade, "side")
    if side_raw is None:
        raise ValueError(f"{exchange}.{operation}: 成交记录缺少 side（trade id={raw_id}）")
    price = decimal_str(first_present(trade, "price"))
    amount = decimal_str(first_present(trade, "amount"))
    if price is None or amount is None:
        raise ValueError(
            f"{exchange}.{operation}: 成交记录缺少 price/amount（trade id={raw_id}）"
        )
    fee_cost: Optional[Decimal] = None
    fee_currency: Optional[str] = None
    fee_from_raw_info = False

    # P1-06: 1) 优先聚合 ccxt `fees` 列表（多笔/多段手续费）
    fees_list = trade.get("fees")
    if isinstance(fees_list, (list, tuple)) and fees_list:
        agg_cost = Decimal("0")
        agg_ccy: Optional[str] = None
        matched_any = False
        for item in fees_list:
            if not isinstance(item, Mapping):
                continue
            c = decimal_str(item.get("cost"))
            if c is None:
                continue
            ccy_raw = item.get("currency")
            ccy_str = str(ccy_raw).strip().upper() if ccy_raw else None
            if agg_ccy is None and ccy_str:
                agg_ccy = ccy_str
            if agg_ccy is None or ccy_str is None or ccy_str == agg_ccy:
                agg_cost += c
                matched_any = True
        if matched_any:
            fee_cost = agg_cost
            fee_currency = agg_ccy

    # 2) 回退到单对象 `fee`
    if fee_cost is None:
        fee = trade.get("fee") if isinstance(trade.get("fee"), Mapping) else {}
        if fee:
            fee_cost = decimal_str(fee.get("cost"))
            raw_ccy = fee.get("currency")
            fee_currency = str(raw_ccy).strip().upper() if raw_ccy else None

    # 3) 回退到原始 `info`（Binance: commission/commissionAsset; OKX: fee/feeCcy）
    ex_lower = str(exchange or "").strip().lower()
    raw_okx_fee = decimal_str(first_present(info, "fee")) if info and ex_lower == "okx" else None
    if fee_cost is None and info:
        if ex_lower == "okx":
            if raw_okx_fee is not None:
                fee_cost = -raw_okx_fee
                fee_from_raw_info = True
            raw_ccy = first_present(info, "feeCcy", "ccy")
            if raw_ccy is not None:
                fee_currency = str(raw_ccy).strip().upper()
        else:
            raw_comm = decimal_str(first_present(info, "commission", "fee"))
            if raw_comm is not None:
                fee_cost = raw_comm
                fee_from_raw_info = True
            raw_ccy = first_present(info, "commissionAsset", "feeCcy")
            if raw_ccy is not None:
                fee_currency = str(raw_ccy).strip().upper()

    # 4) 统一标准化手续费符号：「正数=支出，负数=返佣」
    # OKX 原生 info.fee 约定：负数=扣费支出，正数=Maker 返佣
    if fee_cost is not None and not fee_from_raw_info and ex_lower == "okx" and raw_okx_fee is not None:
        if raw_okx_fee < ZERO and fee_cost < ZERO:
            fee_cost = -fee_cost
        elif raw_okx_fee > ZERO and fee_cost > ZERO:
            fee_cost = -fee_cost
    raw_order_id = first_present(trade, "order")
    if raw_order_id is None and info:
        raw_order_id = first_present(info, "orderId", "ordId")
    return Fill(
        trade_id=str(raw_id),
        order_id=str(raw_order_id) if raw_order_id is not None else None,
        symbol=str(symbol),
        side=Side.from_value(side_raw),
        price=price,
        amount=amount,
        fee_cost=fee_cost,
        fee_currency=str(fee_currency) if fee_currency else None,
        timestamp=coerce_int_ts(first_present(trade, "timestamp")),
    )


def ensure_okx_response_ok(response: Any, *, operation: str,
                           symbol: str = "") -> Mapping[str, Any]:
    """校验 OKX 原生调用的 ``code`` / ``sCode`` 字段；非 ``0`` 抛精确 :class:`GridExchangeError` 子类（P0-05）。"""
    from .base import (
        GridDuplicateOrderError,
        GridExchangeError,
        GridNetworkTimeoutError,
        GridOrderNotFoundError,
        GridRateLimitError,
    )

    if not isinstance(response, Mapping):
        raise GridExchangeError(
            "okx", operation,
            f"OKX 响应不是 JSON 对象（symbol={symbol}）",
            payload={"response_type": type(response).__name__},
        )
    code = response.get("code")
    code_text = "" if code is None else str(code).strip()
    data = response.get("data")
    first = data[0] if isinstance(data, list) and data and isinstance(data[0], Mapping) else {}
    s_code = str(first.get("sCode") or "").strip()
    if code_text in ("", "0") and s_code in ("", "0"):
        return response
    detail: Dict[str, Any] = {
        "code": code_text,
        "msg": str(response.get("msg") or ""),
        "sCode": s_code,
        "sMsg": str(first.get("sMsg") or ""),
        "symbol": symbol,
    }
    message = detail["sMsg"] or detail["msg"] or f"OKX code={code_text or s_code}"
    codes = {c for c in (code_text, s_code) if c and c != "0"}
    if codes & {"50001", "50004", "50013"}:
        detail["reason"] = "ambiguous_timeout"
        detail["outcome_unknown"] = True
        raise GridNetworkTimeoutError("okx", operation, message, payload=detail)
    if "51016" in codes:
        detail["reason"] = "duplicate_order"
        raise GridDuplicateOrderError("okx", operation, message, payload=detail)
    if "50011" in codes:
        detail["reason"] = "rate_limit"
        raise GridRateLimitError("okx", operation, message, payload=detail)
    if "51603" in codes:
        detail["reason"] = "order_not_found"
        raise GridOrderNotFoundError("okx", operation, message, payload=detail)
    raise GridExchangeError("okx", operation, message, payload=detail)


# --------------------------------------------------------------------------- #
# P2-07A: 盘中分层 MMR 治理器（全 Decimal 精度）
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LeverageBracketTier:
    """交易所合约维持保证金分层（纯 Decimal 精度）。"""

    tier: int
    notional_floor: Decimal
    notional_cap: Decimal
    maint_margin_ratio: Decimal
    cum_maint_amount: Decimal = ZERO
    max_leverage: Optional[Decimal] = None


#: 无密钥/权限降级时的保守默认 Binance USDT-M 分层维持保证金表（全 Decimal）。
DEFAULT_BINANCE_LEVERAGE_TIERS: Dict[str, Tuple[LeverageBracketTier, ...]] = {
    "BTC/USDT:USDT": (
        LeverageBracketTier(1, Decimal("0"), Decimal("50000"), Decimal("0.004"), Decimal("0"), Decimal("125")),
        LeverageBracketTier(2, Decimal("50000"), Decimal("250000"), Decimal("0.005"), Decimal("50"), Decimal("100")),
        LeverageBracketTier(3, Decimal("250000"), Decimal("1000000"), Decimal("0.01"), Decimal("1300"), Decimal("50")),
        LeverageBracketTier(4, Decimal("1000000"), Decimal("10000000"), Decimal("0.025"), Decimal("16300"), Decimal("20")),
        LeverageBracketTier(5, Decimal("10000000"), Decimal("50000000"), Decimal("0.05"), Decimal("266300"), Decimal("10")),
    ),
    "ETH/USDT:USDT": (
        LeverageBracketTier(1, Decimal("0"), Decimal("10000"), Decimal("0.005"), Decimal("0"), Decimal("100")),
        LeverageBracketTier(2, Decimal("10000"), Decimal("100000"), Decimal("0.0065"), Decimal("15"), Decimal("75")),
        LeverageBracketTier(3, Decimal("100000"), Decimal("500000"), Decimal("0.01"), Decimal("365"), Decimal("50")),
        LeverageBracketTier(4, Decimal("500000"), Decimal("2000000"), Decimal("0.02"), Decimal("5365"), Decimal("25")),
        LeverageBracketTier(5, Decimal("2000000"), Decimal("10000000"), Decimal("0.05"), Decimal("65365"), Decimal("10")),
    ),
    "DEFAULT": (
        LeverageBracketTier(1, Decimal("0"), Decimal("10000"), Decimal("0.01"), Decimal("0"), Decimal("50")),
        LeverageBracketTier(2, Decimal("10000"), Decimal("50000"), Decimal("0.025"), Decimal("150"), Decimal("20")),
        LeverageBracketTier(3, Decimal("50000"), Decimal("250000"), Decimal("0.05"), Decimal("1400"), Decimal("10")),
        LeverageBracketTier(4, Decimal("250000"), Decimal("1000000"), Decimal("0.10"), Decimal("13900"), Decimal("5")),
    ),
}


def normalize_leverage_tiers(
    raw_tiers: Sequence[Any],
) -> Tuple[LeverageBracketTier, ...]:
    """将 Binance ``/fapi/v1/leverageBracket``、CCXT ``leverage_tiers`` 或字典列表归一化为 ``LeverageBracketTier`` 元组。"""
    parsed: List[LeverageBracketTier] = []
    for idx, item in enumerate(raw_tiers or (), start=1):
        if isinstance(item, LeverageBracketTier):
            parsed.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        tier_num = int(first_present(item, "tier", "bracket") or idx)
        floor_d = decimal_str(first_present(item, "notional_floor", "notionalFloor", "minNotional")) or ZERO
        cap_d = decimal_str(first_present(item, "notional_cap", "notionalCap", "maxNotional"))
        if cap_d is None or cap_d <= ZERO:
            cap_d = Decimal("1000000000000")
        mmr_d = decimal_str(
            first_present(item, "maint_margin_ratio", "maintMarginRatio", "maintenanceMarginRate")
        )
        if mmr_d is None or mmr_d < ZERO:
            continue
        cum_d = decimal_str(first_present(item, "cum_maint_amount", "cum", "cumMaintAmount")) or ZERO
        max_lev_d = decimal_str(first_present(item, "max_leverage", "initialLeverage", "maxLeverage"))
        parsed.append(
            LeverageBracketTier(
                tier=tier_num,
                notional_floor=floor_d,
                notional_cap=cap_d,
                maint_margin_ratio=mmr_d,
                cum_maint_amount=cum_d,
                max_leverage=max_lev_d,
            )
        )
    parsed.sort(key=lambda t: (t.notional_floor, t.notional_cap, t.tier))
    return tuple(parsed)


def select_leverage_tier(
    notional: Any,
    tiers: Sequence[Any],
) -> Optional[LeverageBracketTier]:
    """根据绝对名义价值（纯 Decimal）匹配对应的维持保证金分层。"""
    abs_n = abs(decimal_str(notional) or ZERO)
    norm = normalize_leverage_tiers(tiers)
    if not norm:
        return None
    for t in norm:
        if abs_n <= t.notional_cap:
            return t
    return norm[-1]


def compute_tiered_maint_margin(
    notional: Any,
    tiers: Sequence[Any],
    *,
    fallback_mmr: Decimal = Decimal("0.01"),
) -> Decimal:
    """纯 Decimal 分层维持保证金计算：``max(0, |notional| * maint_margin_ratio - cum_maint_amount)``。"""
    abs_n = abs(decimal_str(notional) or ZERO)
    if abs_n <= ZERO:
        return ZERO
    tier = select_leverage_tier(abs_n, tiers)
    if tier is None:
        mm = abs_n * Decimal(str(fallback_mmr))
        return mm if mm > ZERO else ZERO
    mm = abs_n * tier.maint_margin_ratio - tier.cum_maint_amount
    return mm if mm > ZERO else ZERO


@dataclass(frozen=True)
class AccountMarginGovernanceSnapshot:
    """全账户盘中分层 MMR 与精确强平距离治理快照（全 Decimal 精度）。"""

    equity: Decimal
    total_notional: Decimal
    total_tiered_mm: Decimal
    eq_to_mm_ratio: Optional[Decimal]
    margin_ratio_pct: Optional[Decimal]
    net_crypto_beta_notional: Decimal
    net_crypto_beta_to_equity: Optional[Decimal]
    liquidation_prices: Dict[str, Decimal] = field(default_factory=dict)
    liq_distances_pct: Dict[str, Decimal] = field(default_factory=dict)
    min_liq_distance_pct: Optional[Decimal] = None
    tier_mm_by_symbol: Dict[str, Decimal] = field(default_factory=dict)


def _lookup_tiers_for_symbol(
    symbol: str,
    tiers_by_symbol: Optional[Mapping[str, Sequence[Any]]],
) -> Tuple[LeverageBracketTier, ...]:
    if tiers_by_symbol:
        if symbol in tiers_by_symbol and tiers_by_symbol[symbol]:
            return normalize_leverage_tiers(tiers_by_symbol[symbol])
        # 兼容无斜杠格式（如 BTCUSDT <-> BTC/USDT:USDT）
        compact = symbol.replace("/", "").split(":", 1)[0].upper()
        for k, v in tiers_by_symbol.items():
            if not v:
                continue
            k_compact = str(k).replace("/", "").split(":", 1)[0].upper()
            if k_compact == compact:
                return normalize_leverage_tiers(v)
    if symbol in DEFAULT_BINANCE_LEVERAGE_TIERS:
        return DEFAULT_BINANCE_LEVERAGE_TIERS[symbol]
    compact = symbol.replace("/", "").split(":", 1)[0].upper()
    if compact.startswith("BTC"):
        return DEFAULT_BINANCE_LEVERAGE_TIERS["BTC/USDT:USDT"]
    if compact.startswith("ETH"):
        return DEFAULT_BINANCE_LEVERAGE_TIERS["ETH/USDT:USDT"]
    return DEFAULT_BINANCE_LEVERAGE_TIERS["DEFAULT"]


def compute_account_margin_governance(
    equity: Any,
    positions: Sequence[Any],
    tiers_by_symbol: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    fallback_mmr: Decimal = Decimal("0.01"),
) -> AccountMarginGovernanceSnapshot:
    """纯 Decimal 计算全账户分层维持保证金、``Eq/MM``、``net_crypto_beta_notional / equity`` 与精确强平价。"""
    eq_dec = decimal_str(equity) or ZERO
    parsed_legs: List[Tuple[str, str, Decimal, Decimal, Decimal, Decimal, Decimal]] = []
    # Each leg: (leg_key, symbol, signed_qty, mark_price, abs_notional, mmr, leg_mm)
    total_notional = ZERO
    total_tiered_mm = ZERO
    net_beta_notional = ZERO
    tier_mm_by_symbol: Dict[str, Decimal] = {}

    for pos in positions or ():
        if isinstance(pos, Mapping):
            sym = str(pos.get("symbol") or "").strip()
            raw_contracts = decimal_str(pos.get("contracts")) or ZERO
            raw_cs = decimal_str(pos.get("contract_size")) or Decimal("1")
            raw_mark = decimal_str(pos.get("mark_price") or pos.get("entry_price")) or ZERO
            raw_side = str(pos.get("side") or "").strip().lower()
        else:
            sym = str(getattr(pos, "symbol", "") or "").strip()
            raw_contracts = decimal_str(getattr(pos, "contracts", None)) or ZERO
            raw_cs = decimal_str(getattr(pos, "contract_size", None)) or Decimal("1")
            raw_mark = (
                decimal_str(getattr(pos, "mark_price", None))
                or decimal_str(getattr(pos, "entry_price", None))
                or ZERO
            )
            raw_side = str(getattr(pos, "side", "") or "").strip().lower()

        if not sym or raw_contracts == ZERO or raw_mark <= ZERO:
            continue
        if raw_cs <= ZERO:
            raw_cs = Decimal("1")
        abs_qty = abs(raw_contracts) * raw_cs
        if raw_side == "short":
            signed_qty = -abs_qty
            side_label = "short"
        elif raw_side == "long":
            signed_qty = abs_qty
            side_label = "long"
        else:
            signed_qty = raw_contracts * raw_cs
            side_label = "long" if signed_qty >= ZERO else "short"

        abs_notional = abs_qty * raw_mark
        tiers = _lookup_tiers_for_symbol(sym, tiers_by_symbol)
        tier = select_leverage_tier(abs_notional, tiers)
        mmr = tier.maint_margin_ratio if tier is not None else Decimal(str(fallback_mmr))
        leg_mm = compute_tiered_maint_margin(abs_notional, tiers, fallback_mmr=fallback_mmr)

        total_notional += abs_notional
        total_tiered_mm += leg_mm
        net_beta_notional += signed_qty * raw_mark
        tier_mm_by_symbol[sym] = tier_mm_by_symbol.get(sym, ZERO) + leg_mm
        leg_key = f"{sym}:{side_label}"
        parsed_legs.append((leg_key, sym, signed_qty, raw_mark, abs_notional, mmr, leg_mm))

    eq_to_mm: Optional[Decimal] = None
    margin_ratio_pct: Optional[Decimal] = None
    if total_tiered_mm > ZERO:
        eq_to_mm = eq_dec / total_tiered_mm
        margin_ratio_pct = eq_to_mm * Decimal("100")

    net_beta_to_eq: Optional[Decimal] = None
    if eq_dec > ZERO:
        net_beta_to_eq = net_beta_notional / eq_dec

    liq_prices: Dict[str, Decimal] = {}
    liq_dists: Dict[str, Decimal] = {}
    buffer = eq_dec - total_tiered_mm

    for leg_key, _sym, signed_qty, mark_px, _abs_n, mmr, _leg_mm in parsed_legs:
        abs_qty = abs(signed_qty)
        if abs_qty <= ZERO or mark_px <= ZERO:
            continue
        if signed_qty > ZERO:
            denom = abs_qty * (Decimal("1") - mmr)
            if denom <= ZERO:
                continue
            liq_px = mark_px - (buffer / denom)
            if liq_px <= ZERO:
                liq_px = ZERO
                dist_pct = Decimal("100")
            else:
                dist_pct = (abs(mark_px - liq_px) / mark_px) * Decimal("100")
        else:
            denom = abs_qty * (Decimal("1") + mmr)
            if denom <= ZERO:
                continue
            liq_px = mark_px + (buffer / denom)
            if liq_px <= ZERO:
                liq_px = ZERO
                dist_pct = ZERO
            else:
                dist_pct = (abs(liq_px - mark_px) / mark_px) * Decimal("100")
        liq_prices[leg_key] = liq_px
        liq_dists[leg_key] = dist_pct

    min_liq_dist = min(liq_dists.values()) if liq_dists else None

    return AccountMarginGovernanceSnapshot(
        equity=eq_dec,
        total_notional=total_notional,
        total_tiered_mm=total_tiered_mm,
        eq_to_mm_ratio=eq_to_mm,
        margin_ratio_pct=margin_ratio_pct,
        net_crypto_beta_notional=net_beta_notional,
        net_crypto_beta_to_equity=net_beta_to_eq,
        liquidation_prices=liq_prices,
        liq_distances_pct=liq_dists,
        min_liq_distance_pct=min_liq_dist,
        tier_mm_by_symbol=tier_mm_by_symbol,
    )
