# -*- coding: utf-8 -*-
"""与交易所无关的纯函数工具：Decimal 量化、最小名义金额、client order id。

本模块**无 IO、无状态**，必须可以离线单测。适配器与策略都调用它，
任何"价格/数量进交易所前必须量化"的不变量都在这里落地。

为什么不用 ``float``
--------------------
``Decimal(0.1)`` 会得到 ``0.1000000000000000055511151231257827...``，
``float`` 在 tick 对齐判断上会随机失败。本模块所有入口都要求
:class:`decimal.Decimal` 或字符串，内部用 :func:`exexec.models.to_decimal`
转换，并在需要时显式拒绝 ``float``。
"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP, ROUND_UP
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..models import (
    ZERO,
    Fill,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Side,
    to_decimal,
)

if TYPE_CHECKING:  # 仅类型注解：避免 common -> base 的运行期循环导入
    from .base import Secrets

__all__ = [
    # 契约要求的纯函数
    "quantize_to_step",
    "floor_to_step",
    "ceil_to_step",
    "check_min_notional",
    "check_min_amount",
    "make_client_id",
    "CLIENT_ID_MAX_LEN",
    # 适配器共用的纯函数 / 解析器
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

#: client order id 的最大长度。取两家交易所的**交集**：OKX ``clOrdId`` 上限 32、
#: Binance ``newClientOrderId`` 上限 36，因此统一按 32。
CLIENT_ID_MAX_LEN = 32

#: 两家都接受的字符集 = **纯字母数字**。
#:
#: Binance ``newClientOrderId`` 允许 ``^[\.A-Z\:/a-z0-9_-]{1,36}$``，但 OKX
#: ``clOrdId`` 只接受 "A combination of case-sensitive alphanumerics, all
#: numbers, or all letters of up to 32 characters"（OKX docs-v5，POST / Place
#: order 与 Get order details 的字段说明）——**连字符不被接受**。因此交集里
#: 不能有 ``-``/``_``：只生成字母数字，两家都能用。
_ALLOWED_CHARS = re.compile(r"[^A-Za-z0-9]")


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
    """把 ``value`` 对齐到 ``step`` 的整数倍。

    :param value: 待量化的值（``Decimal`` 或字符串；**拒绝 float**）。
    :param step: 步长/tick（``Decimal`` 或字符串），必须 > 0。
    :param rounding: :mod:`decimal` 的舍入常量，默认 ``ROUND_HALF_UP``。
        下单价格通常用 ``ROUND_HALF_UP``，数量用 :func:`floor_to_step`。
    :returns: 量化后的 ``Decimal``，精度与 ``step`` 一致。

    实现用 ``(value / step).to_integral_value(rounding) * step``，
    **不是** ``value.quantize(step)``——后者把 step 当指数，对 ``0.1`` 这类
    非 10 的幂会抛 ``InvalidOperation``。

    示例::

        >>> quantize_to_step("123.456789", "0.001")
        Decimal('123.457')
        >>> quantize_to_step("123.456789", "0.001", ROUND_DOWN)
        Decimal('123.456')
    """
    dec_value = _as_decimal(value, "value")
    dec_step = _as_step(step)
    try:
        units = (dec_value / dec_step).to_integral_value(rounding=rounding)
    except InvalidOperation as exc:  # pragma: no cover - 防御性
        raise ValueError(f"无法量化 {dec_value} / {dec_step}: {exc}") from exc
    return (units * dec_step).quantize(dec_step)


def floor_to_step(value: Any, step: Any) -> Decimal:
    """**向下**取整到 ``step`` 的整数倍。

    数量必须向下取整：宁可少买一点，也不能超过可用余额或让名义金额越界。
    """
    return quantize_to_step(value, step, rounding=ROUND_DOWN)


def ceil_to_step(value: Any, step: Any) -> Decimal:
    """**向上**取整到 ``step`` 的整数倍（补单时保证数量不低于成交数量）。"""
    return quantize_to_step(value, step, rounding=ROUND_UP)


def check_min_notional(price: Any, qty: Any,
                       min_notional: Optional[Any]) -> bool:
    """校验 ``price * qty >= min_notional``。

    :param min_notional: ``None`` 表示交易所未提供该限制——此时**放行**并返回
        ``True``。实测 OKX ``BTC/USDT`` 的 ``limits.cost.min`` 为 ``None``，
        不能因此判定所有订单非法。
    :returns: 是否满足；调用方（strategy/grid.py::build_plan）在返回 ``False``
        时必须**报错而不是静默丢弃该格**。

    示例::

        >>> check_min_notional("50000", "0.0001", "5")
        True
        >>> check_min_notional("50000", "0.00001", "5")
        False
        >>> check_min_notional("50000", "0.00001", None)
        True
    """
    dec_price = _as_decimal(price, "price")
    dec_qty = _as_decimal(qty, "qty")
    if dec_price <= 0 or dec_qty <= 0:
        return False
    if min_notional is None:
        return True
    dec_min = _as_decimal(min_notional, "min_notional")
    return dec_price * dec_qty >= dec_min


def check_min_amount(qty: Any, min_amount: Optional[Any]) -> bool:
    """校验 ``qty >= min_amount``（交易所最小下单数量，OKX 的 ``minSz``）。

    :param min_amount: ``None`` 表示交易所未提供该限制——此时**放行**并返回
        ``True``（不得编造数值）。
    :returns: 是否满足；调用方（strategy/grid.py::build_plan）在返回 ``False``
        时必须**报错而不是静默丢弃该格**。

    与 :func:`check_min_notional` 的关系：两个限制互相独立，交易所可能只给
    其中一个（实测 OKX BTC/USDT 的 ``limits.cost.min`` 为 ``None``、
    ``limits.amount.min`` 为 ``0.00002``），必须分别校验。

    示例::

        >>> check_min_amount("0.00002", "0.00002")
        True
        >>> check_min_amount("0.00001", "0.00002")
        False
        >>> check_min_amount("0.00001", None)
        True
    """
    dec_qty = _as_decimal(qty, "qty")
    if dec_qty <= 0:
        return False
    if min_amount is None:
        return True
    return dec_qty >= _as_decimal(min_amount, "min_amount")


def make_client_id(prefix: str, symbol: str, level: int,
                   *, extra: Optional[str] = None) -> str:
    """生成确定性的 client order id（幂等键）。

    形状：``<prefix><symbol 摘要>l<level>[x<extra>]``，总长 <= 32，**只含
    字母数字**。

    为什么不再是 ``prefix-digest-level``：OKX ``clOrdId`` 只接受
    "case-sensitive alphanumerics, all numbers, or all letters"（OKX
    docs-v5，POST / Place order），连字符会让**每一笔 OKX 订单**被拒；
    Binance 的 ``newClientOrderId`` 才允许 ``-``。交集只能是纯字母数字。

    去掉 ``-`` 后，用**字段内标记**保证可区分（而不是靠分隔符）：

    * ``l`` 后面紧跟十进制 ``level``，``x`` 后面紧跟 ``extra``；
    * ``l``/``x`` 都不是十六进制字符，因此不会与 sha1 摘要混淆；
    * ``(level=1, extra="2")`` -> ``...l1x2``，``(level=12)`` -> ``...l12``，
      两者不同——朴素拼接 ``1|2`` 与 ``12`` 才会撞号。

    性质（必须保持，对账与重试都依赖）：

    * **确定性**：同样入参永远得到同样结果——重启后能把交易所回报认回本格；
    * **合法性**：只含 ``[A-Za-z0-9]``，长度 <= 32（两家交易所交集）；
    * **可区分**：不同 ``symbol`` 用 sha1 前 8 位摘要区分，不同 ``level`` /
      ``extra`` 用带标记的十进制/后缀区分。

    :param prefix: 通常 ``"gb"``；非法字符会被剔除。
    :param symbol: 统一符号，如 ``"BTC/USDT"``。
    :param level: 价位索引（0-based）。
    :param extra: 可选后缀（如同一格的重试序号）。

    示例::

        >>> make_client_id("gb", "BTC/USDT", 3)  # doctest: +SKIP
        'gb7ba5aa66l3'
        >>> make_client_id("gb", "BTC/USDT", 3, extra="r2")  # doctest: +SKIP
        'gb7ba5aa66l3xr2'
    """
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
    # 超长：整体摘要成固定长度，**绝不截断**——截断可能把两个不同入参压成
    # 同一个 id，撞号会让交易所判重（OKX 51016）或对账错配。
    head = safe_prefix[:2]
    return head + hashlib.sha1(client_id.encode("utf-8")).hexdigest()[
        : CLIENT_ID_MAX_LEN - len(head)
    ]


# --------------------------------------------------------------------------- #
# 适配器共用的 Decimal / 解析工具
# --------------------------------------------------------------------------- #

#: 浮点转字符串时最多保留的有效位数。ccxt 的 ``precision``/``limits`` 是 float，
#: ``Decimal(str(1e-05))`` 已足够精确；这里再加一道规整，避免出现
#: ``0.000010000000000000001`` 这类尾巴（见 CONTRACT.md 的 Decimal(float) 实测）。
_DECIMAL_MAX_SIGNIFICANT = 28


def decimal_str(value: Any, default: Optional[Decimal] = None) -> Optional[Decimal]:
    """把交易所返回的数值转成 :class:`Decimal`，**永远走 ``str``**。

    与 :func:`exexec.models.to_decimal` 的差别只有两点，都是为适配器服务的：

    * ``float`` 先 ``str()`` 再 ``Decimal()``（G2，禁止 ``Decimal(float)``）；
    * 其它不可解析输入返回 ``default``（交易所字段缺失/为 ``""`` 时很常见），
      而不是抛 :class:`decimal.InvalidOperation`——适配器的解析必须容错。

    解析失败**不返回 0**：返回 ``default``（默认 ``None``），让调用方明确
    区分"交易所给了 0"与"交易所没给"。
    """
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
    """把毫秒时间戳归一化成 ``int``；缺失/不可解析返回 ``None``（G3）。"""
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


def quantize_order(price: Any, qty: Any, precision: MarketPrecision) -> Tuple[Decimal, Decimal]:
    """下单前的最后一道量化保险（不变量 2）。

    * 价格：对齐 ``precision.price_tick``，用 ``ROUND_HALF_UP``；
    * 数量：对齐 ``precision.amount_step``，用 ``ROUND_DOWN``（宁可少买）。

    两步都返回 ``Decimal``；任一结果 ``<= 0`` 抛 ``ValueError``——把这交给
    交易所只会换来一条更难懂的报错。
    """
    from .base import GridOrderRejected  # 局部导入，避免模块级循环

    try:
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
# 配置解析：适配器构造时不得联网，也不得假设调用方传的是完整 cfg
# --------------------------------------------------------------------------- #

def resolve_exchange_name(exchange_cfg: Any, default: str) -> str:
    """从 ``exchange_cfg``（或 ``BotConfig.market``）里取交易所名，取不到用 ``default``。"""
    for attr in ("name", "exchange_name", "id"):
        raw = getattr(exchange_cfg, attr, None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    exchange = getattr(exchange_cfg, "exchange", None)
    if exchange is not None:
        raw = getattr(exchange, "name", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    return default


def resolve_margin_mode(source: Any, default: MarginMode = MarginMode.SPOT) -> MarginMode:
    """从 ``ExchangeConfig`` / ``MarketConfig`` / ``BotConfig`` 里解析保证金模式。

    CONTRACT §4.3 只说"实例属性 ``margin_mode`` 在构造时按 ``exchange_cfg``
    设定"，但 ``ExchangeConfig`` 本身没有该字段——真正持有它的是
    ``BotConfig.market``。因此这里按 ``source`` 自身的 ``margin_mode`` →
    ``source.market.margin_mode`` 的顺序解析；完全没有时退回 ``default``
    （纯现货），而不是猜一个杠杆模式。
    """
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
    """取配置里的标的（``source.symbol`` 或 ``source.market.symbol``）。"""
    for holder in (source, getattr(source, "market", None)):
        if holder is None:
            continue
        raw = getattr(holder, "symbol", None)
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
# 密钥掩码与异常翻译
# --------------------------------------------------------------------------- #

#: 与 ``engine/events.py`` 的 ``SECRET_KEY_PATTERN`` 保持一致的字段名模式。
_SECRET_KEY_PATTERN = re.compile(
    r"api[_-]?key|secret|password|passphrase|private[_-]?key", re.IGNORECASE
)
_MASK = "***"


def scrub_secrets(value: Any, secrets: Optional["Secrets"] = None) -> Any:
    """递归地把密钥**值**替换成 ``***``（G5 / 不变量 6）。

    做两件事，缺一不可：

    1. 字段名命中 ``api_key|secret|password|passphrase|private_key`` 的，值一律掩码；
    2. 无论字段名是什么，只要值里**逐字包含**已知密钥（``secrets`` 提供的
       api_key / secret / password），就把该子串替换掉——交易所报错常常把
       请求参数原样回显（例如签名/头校验失败），只按字段名掩码会漏。

    返回新结构；``dict``/``list``/``tuple`` 递归处理，其余原样返回。
    """
    literals: List[str] = []
    if secrets is not None:
        for attr in ("api_key", "secret", "password"):
            raw = getattr(secrets, attr, None)
            if isinstance(raw, str) and raw:
                literals.append(raw)
    # 长的先替换，避免短密钥是长密钥前缀时残留尾巴。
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
        for literal in literals:
            if literal and literal in text:
                text = text.replace(literal, _MASK)
        return text
    return value


class _ErrorTranslator:
    """把 ccxt 异常翻译成 :mod:`exexec.exchanges.base` 的异常族。

    单独抽成一个类只是为了把"哪些 ccxt 异常映射到哪个本地方异常"集中在一处，
    两家适配器共用，避免各写一份而分叉。
    """

    __slots__ = ("exchange", "operation", "secrets")

    def __init__(self, exchange: str, operation: str,
                 secrets: Optional["Secrets"] = None) -> None:
        self.exchange = exchange
        self.operation = operation
        self.secrets = secrets

    def __call__(self, exc: BaseException, *, post_only: bool = False) -> "GridExchangeError":
        return translate_error(exc, self.exchange, self.operation,
                               secrets=self.secrets, post_only=post_only)


def translate_error(exc: BaseException, exchange: str, operation: str,
                    *, secrets: Optional["Secrets"] = None,
                    post_only: bool = False) -> "GridExchangeError":
    """ccxt 异常 -> :class:`GridExchangeError` 子类（消息已掩码）。

    :param post_only: 本次调用是否带 post-only 语义。为真且底层是
        "会被立即吃掉"类错误时，返回 :class:`GridOrderRejected` 并置
        ``payload["reason"] == "post_only"``，供调用方按 ``order.fallback`` 回退。

    分类原则（决定引擎是否累计熔断，见 ``runner.py`` 的
    ``_reject_level`` / ``_fail_level``）：

    * **业务性拒绝** -> :class:`GridOrderRejected`：这笔业务因为"当前账户
      状态/额度不允许"被拒（余额不足、超持仓上限、无可用借币额度、达到最大
      挂单数、参数被交易所校验拒绝）。这是"这一格现在下不了"，
      ``runner.py:1184-1191`` 明确要求**不得**计入熔断器连续错误；
    * **基础设施故障** -> :class:`GridExchangeError`：网络、限频、交易所内部
      错误、未知响应。这些才应该累计熔断。

    ccxt 把 ``InsufficientFunds`` / ``OperationRejected`` 都挂在
    ``ExchangeError`` 下、且**不是** ``InvalidOrder`` 的子类（实测 ccxt
    4.5.93 的 MRO：``InsufficientFunds -> ExchangeError``、
    ``OperationRejected -> ExchangeError``），所以必须显式映射，否则"余额
    不足"会走熔断路径、5 次就把整机停摆。
    ``BadRequest``/``BadSymbol`` 刻意**不**并入：它们通常意味着我们发出的
    请求形态有 bug（代码缺陷），继续按故障累计才能被及时发现。
    """
    # 局部导入：base 在模块级导入 models，common 在模块级导入 models，
    # 但 base 不导入 common，因此这里只在函数内部依赖，彻底避开循环导入。
    from .base import (
        GridAuthError,
        GridExchangeError,
        GridNotSupported,
        GridOrderRejected,
    )
    import ccxt  # 局部导入：保持 common 的纯函数可离线单测

    detail = str(exc)
    if exc.args and isinstance(exc.args[0], str):
        detail = exc.args[0]
    message = scrub_secrets(detail, secrets)
    payload: Dict[str, Any] = {
        "ccxt_error": type(exc).__name__,
        "detail": message,
    }

    # ---- 克隆 CCXT 异常族到本地异常族 ---------------------------------- #
    if isinstance(exc, (ccxt.AuthenticationError, ccxt.PermissionDenied)):
        return GridAuthError(exchange, operation, str(message), payload=payload)
    if isinstance(exc, ccxt.NotSupported):
        return GridNotSupported(exchange, operation, str(message), payload=payload)

    post_only_types = tuple(
        cls for cls in (
            getattr(ccxt, "OrderImmediatelyFillable", None),
            getattr(ccxt, "OrderNotFillable", None),
        ) if isinstance(cls, type)
    )
    # ---- 业务性拒绝（不是基础设施故障，不得累计熔断） ------------------- #
    # 注意这些类**不是** InvalidOrder 的子类，必须单独列出来：
    #   InsufficientFunds  -> ExchangeError   （余额/保证金不足；OKX 51008/
    #                                            51119/51127/51131/51736、
    #                                            Binance -2018/-2019/-2024 等）
    #   OperationRejected  -> ExchangeError   （超持仓上限 / 无可用额度 /
    #                                            达到最大挂单数；OKX 59410/
    #                                            59412、Binance -2025/-2027 等）
    # 两者都表示"这笔业务在当前账户状态下不被允许"，重试时机（价格、余额、
    # 额度变化）到了就可能成功，与 runner._reject_level 的语义一致。
    # 类型判定优先于下面的字符串启发式：这些类名是交易所语义的确定信号，
    # 不该被消息里的 "post only" 之类字样改判成 maker 拒绝。
    for name, reason in (
        ("InsufficientFunds", "insufficient_funds"),
        ("OperationRejected", "operation_rejected"),
    ):
        cls = getattr(ccxt, name, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            payload.setdefault("reason", reason)
            return GridOrderRejected(exchange, operation, str(message), payload=payload)

    text = str(message).lower()
    looks_post_only = (
        "post only" in text
        or "post_only" in text
        or "post-only" in text
        or ("maker" in text and "reject" in text)
        or "immediately match and take" in text
    )
    if post_only and post_only_types and isinstance(exc, post_only_types):
        payload["reason"] = "post_only"
        return GridOrderRejected(exchange, operation, str(message), payload=payload)
    if post_only and looks_post_only:
        payload["reason"] = "post_only"
        return GridOrderRejected(exchange, operation, str(message), payload=payload)

    invalid_order = getattr(ccxt, "InvalidOrder", None)
    if isinstance(invalid_order, type) and isinstance(exc, invalid_order):
        return GridOrderRejected(exchange, operation, str(message), payload=payload)

    return GridExchangeError(exchange, operation, str(message), payload=payload)


def is_post_only_rejection(exc: BaseException) -> bool:
    """判断异常是否是"post-only 会被立即成交"（决定是否回退普通限价）。

    只看 ``payload["reason"]``——由 :func:`translate_error` 统一判定，避免
    每家适配器各写一套字符串匹配。
    """
    from .base import GridOrderRejected

    if not isinstance(exc, GridOrderRejected):
        return False
    return str(exc.payload.get("reason", "")) == "post_only"


# --------------------------------------------------------------------------- #
# ccxt 结构 -> 本地模型
# --------------------------------------------------------------------------- #

def parse_order_result(order: Mapping[str, Any], *,
                       exchange: str = "", operation: str = "parse_order",
                       fallback_symbol: Optional[str] = None,
                       fallback_side: Optional[Side] = None,
                       fallback_price: Optional[Decimal] = None,
                       fallback_amount: Optional[Decimal] = None) -> OrderResult:
    """把 ccxt 的 ``order`` 结构归一化成 :class:`OrderResult`。

    容错要点（都来自实测的交易所响应差异）：

    * OKX 下单响应只有 ``ordId``/``clOrdId``/``sCode``，没有 ``px``/``sz``/
      ``status``——此时用 ``fallback_*`` 补上请求里我们本就知道的值，
      ``status`` 落 ``UNKNOWN``（由调用方按"已受理"处理）；
    * ``remaining`` 在 ccxt 里常为 ``None``：用 ``amount - filled`` 兜底，
      保证 ``filled + remaining == amount``（``OrderResult`` 的契约）；
    * 空字符串的 ``clientOrderId`` 视为缺失（ccxt 对 OKX 已做，这里再保险）。
    """
    info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
    order_id = first_present(order, "id")
    client_id = first_present(order, "clientOrderId")
    if isinstance(client_id, str) and not client_id.strip():
        client_id = None

    side_raw = first_present(order, "side")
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
        stop_price = decimal_str(first_present(info, "stopPrice", "triggerPrice"))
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
        # OKX 在 data[0].sCode 里给单笔订单结果，'0' 表示受理成功。
        scode = first_present(info, "sCode")
        if scode is not None and str(scode).strip() == "0":
            status = OrderStatus.OPEN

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
    )


def parse_fill(trade: Mapping[str, Any], *, exchange: str = "",
               operation: str = "parse_fill",
               fallback_symbol: Optional[str] = None) -> Fill:
    """把 ccxt 的 ``trade`` 结构归一化成 :class:`Fill`。

    ``trade_id`` 是幂等键（状态库以它做唯一约束），必须稳定：
    优先 ``trade['id']``（ccxt 统一字段），其次原始结构里的
    ``tradeId``/``id``/``tranId``；全都取不到时抛 ``ValueError``——
    编一个 id 会让重复回放被当成新成交，比直接失败更危险。
    """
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
    fee = trade.get("fee") if isinstance(trade.get("fee"), Mapping) else {}
    fee_cost = decimal_str(fee.get("cost")) if fee else None
    fee_currency = fee.get("currency") if fee else None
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
    """校验 OKX 原生调用的 ``code`` 字段；非 ``0`` 抛 :class:`GridExchangeError`。

    OKX 的**私有 REST** 响应形如 ``{"code": "0", "data": [...], "msg": ""}``，
    ``code != "0"`` 是失败。"2" 表示批量操作部分成功——``private_post_trade_batch_orders``
    在 ccxt 里正是走批量端点，因此 ``2`` 也要检查 ``data[*].sCode``。
    ``code == "1"`` 表示全部失败（ccxt 会先抛，但裸调用不会）。

    这里只做**结构校验**，不推测业务含义：``data`` 为空时视为成功，
    由调用方决定是否容错。
    """
    from .base import GridExchangeError

    if not isinstance(response, Mapping):
        raise GridExchangeError(
            "okx", operation,
            f"OKX 响应不是 JSON 对象（symbol={symbol}）",
            payload={"response_type": type(response).__name__},
        )
    code = response.get("code")
    code_text = "" if code is None else str(code).strip()
    if code_text in ("", "0"):
        return response
    data = response.get("data")
    first = data[0] if isinstance(data, list) and data and isinstance(data[0], Mapping) else {}
    detail = {
        "code": code_text,
        "msg": str(response.get("msg") or ""),
        "sCode": str(first.get("sCode") or ""),
        "sMsg": str(first.get("sMsg") or ""),
        "symbol": symbol,
    }
    message = detail["sMsg"] or detail["msg"] or f"OKX code={code_text}"
    raise GridExchangeError("okx", operation, message, payload=detail)
