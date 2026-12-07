# -*- coding: utf-8 -*-
"""OKX 适配器（现货 / 真借币现货杠杆）。

ccxt 能力实测结论（ccxt 4.5.93，见 CONTRACT.md 的"已验证的 ccxt 事实"）：

* ``ccxt.okx.borrow_isolated_margin`` / ``repay_isolated_margin`` 解析到
  ``BaseExchange``，即 ``raise NotSupported`` 的桩函数。**本模块绝不调用它。**
* ``private_post_account_quick_margin_borrow_repay`` 在 **async** 实例上存在
  （实测 ``hasattr(...) is True``），对应 ``POST /api/v5/account/quick-margin-borrow-repay``；
  实测（mock ``fetch``）发出的请求体是
  ``{"instId": "BTC-USDT", "ccy": "USDT", "side": "borrow", "amt": "10"}``。
* ``private_get_account_quick_margin_borrow_repay_history`` 同样存在，实测
  生成 ``GET /api/v5/account/quick-margin-borrow-repay-history?instId=..&ccy=..``。
* ``okx.set_margin_mode`` 的源码实际调用 ``/account/set-leverage``，因此
  ``prepare_margin`` 只需一次 ``set_leverage``。但 ccxt 4.5.93 的
  ``set_leverage`` 在 ``mgnMode='isolated'`` 时**无条件**塞
  ``posSide='net'``（实测请求体
  ``{'lever': 3, 'mgnMode': 'isolated', 'instId': 'BTC-USDT', 'posSide': 'net'}``）。
  OKX 文档规定该字段仅适用于 FUTURES / SWAP 的逐仓多空模式（取值只有
  ``long``/``short``），MARGIN 请求不得发送——因此适配器在传输层把
  ``posSide`` 从 set-leverage 请求体里剥掉（见
  ``_strip_pos_side_from_set_leverage``）：本适配器只做现货杠杆，不存在
  需要 ``posSide`` 的场景。
* ``set_sandbox_mode(True)`` 对 OKX 不换 URL，而是设置请求头
  ``x-simulated-trading: 1``（实测）。
* ``fetch_balance`` 的 ccxt 解析结果**没有 debt 字段**（``parse_trading_balance``
  只填 total/free/used），负债必须从原始 ``info`` 的
  ``liab``/``crossLiab``/``isoLiab`` 自行累加。
"""

from __future__ import annotations

import asyncio
import logging
import re
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, List, Iterable, Mapping, Optional, Tuple

from ..models import (
    ZERO,
    Balance,
    Fill,
    FundingRate,
    InterestRecord,
    MarginInfo,
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
    to_decimal,
)
from .base import (
    ExchangeAdapter,
    GridExchangeError,
    GridNotSupported,
    GridOrderRejected,
    Secrets,
)
from .common import (
    coerce_int_ts,
    decimal_str,
    ensure_okx_response_ok,
    first_present,
    floor_to_step,
    is_contract_symbol,
    is_post_only_rejection,
    parse_fill,
    parse_order_result,
    quantize_order,
    resolve_default_symbol,
    resolve_leverage,
    resolve_margin_mode,
    scrub_secrets,
    split_symbol,
    translate_error,
)

if TYPE_CHECKING:
    from ..config import ExchangeConfig

__all__ = ["OkxAdapter"]

_LOG = logging.getLogger(__name__)

#: OKX ``precisionMode``（实测 4 == ``ccxt.TICK_SIZE``）：``precision['amount']``
#: 与 ``precision['price']`` 直接就是 step / tick，不是小数位数。
_OKX_PRECISION_MODE = 4  # ccxt.TICK_SIZE

#: OKX 未提供 ``limits.cost.min`` 时的最小名义金额兜底。**不用它编造数值**：
#: 这里只是"最小下单量 × 价格"的下限判断走的是 ``limits.amount.min``，
#: 名义金额校验留 None（见 :meth:`OkxAdapter.market_precision` 的说明）。
_DEFAULT_AMOUNT_STEP = Decimal("0.00000001")
_DEFAULT_PRICE_TICK = Decimal("0.00000001")

#: 模拟盘 post-only "受理后异步撤销"的复查节奏：**先等再查**，最多 3 次
#: （≈0.12s / 0.24s / 0.36s）。实测撤销在受理后 ≤0.2s 落地
#: （``docs/OKX_SANDBOX_NOTES.md``），受理瞬间必然还是 ``open``，所以第一次
#: 查询留到等待之后；第 3 次是给行情繁忙时的抖动留余量。正常挂单只多 3 次
#: 单笔查询、约 0.36s 延迟，且只在模拟盘路径上。
_POST_ONLY_RECHECK_ATTEMPTS = 3
_POST_ONLY_RECHECK_DELAY = 0.12

#: ``prepare_margin`` 判定"已经处于目标状态"的消息片段（大小写不敏感）。
_ALREADY_SET_HINTS = (
    "no need",
    "no need to change",
    "already",
    "not modified",
    "same",
    "重复",
    "已设置",
    "无需",
)

#: OKX 订单不存在错误码（ccxt 映射到 ``OrderNotFound``，这里再用文本兜底）。
_ORDER_NOT_FOUND_CODES = ("51400", "51401", "51603")


def _allow_position_mode_switch() -> bool:
    """是否允许自动把账户持仓模式切换为 net_mode（默认否）。

    ccxt 的 ``set_position_mode`` 是**账户级**开关，会影响同账户其它策略，
    因此必须显式授权才允许调用。
    """
    import os

    return str(os.environ.get("OKX_ALLOW_POSITION_MODE_SWITCH", "")).strip() in (
        "1",
        "true",
        "TRUE",
        "yes",
    )


def _is_endpoint_gone_text(text: str) -> bool:
    """判定错误文本是否表示"端点在服务端不存在"（HTTP 404 / Not Found）。

    OKX 会下线未文档化的端点：``/account/quick-margin-borrow-repay(-history)``
    实测（2026-11-22，demo）返回 HTTP 404，响应体
    ``{"code":404,...,"msg":"Not Found"}``。ccxt 把它抛成 ``ExchangeError``。
    这类错误重试没有意义，也不该当成"业务失败"——调用方应降级到文档化的
    等价端点。

    只认"端点级"特征；429（限频）、超时、5xx 的文本不含 404，自然返回 False。
    """
    lowered = str(text or "").lower()
    return "404" in lowered and "not found" in lowered


def _is_endpoint_gone(exc: BaseException) -> bool:
    """``_is_endpoint_gone_text`` 的异常版本（``fetch_borrow_interest`` 用）。"""
    if exc.__class__.__name__ in ("RateLimitExceeded", "Timeout", "NetworkError",
                                  "ExchangeNotAvailable", "RequestTimeout"):
        return False
    return _is_endpoint_gone_text(f"{getattr(exc, 'message', '')} {exc}")

#: ccxt 的 ``fetch()`` 用 ``self.logger.debug("%s %s, Request: %s %s", ...)`` 把
#: **请求头**原样打进日志（见 ccxt/base/exchange.py），其中含
#: ``OK-ACCESS-KEY`` / ``OK-ACCESS-SIGN`` / ``OK-ACCESS-PASSPHRASE`` 明文。
#: 需求 9 要求"日志不许出现密钥明文"：``scrub_secrets`` 只覆盖异常文本，
#: 覆盖不到 ccxt 自己的 logger，因此在 client.logger 上挂掩码过滤器，
#: 把这些头的**值**统一替换成 ``***``（``OK-ACCESS-TIMESTAMP`` 等非敏感头保留，
#: URL 等其余内容也保留——掩码不是静音）。
_OKX_SECRET_HEADER_PATTERN = re.compile(
    r"(OK-ACCESS-(?:KEY|SIGN|PASSPHRASE))(\s*['\"]?\s*[:=]\s*['\"]?)"
    r"([^'\"\}\]\s,]+)",
    re.IGNORECASE,
)


class _CcxtSecretLogScrubber(logging.Filter):
    """掩码 ccxt DEBUG 日志中的密钥（需求 9）。

    ccxt 实例的 ``self.logger`` 是 ``logging.getLogger('ccxt.base.exchange')``
    ——**全部 ccxt 实例共享的模块级 logger**，因此过滤器按进程只挂一次，
    各适配器（含 Binance 适配器）的密钥字面量合并进同一份掩码表；
    重复挂载幂等（以 logger 属性 ``_gridbot_secret_scrubber`` 标记）。
    """

    def __init__(self) -> None:
        super().__init__()
        self._literals: List[str] = []

    def add_literals(self, literals: Iterable[Optional[str]]) -> None:
        for value in literals:
            if isinstance(value, str) and value and value not in self._literals:
                self._literals.append(value)

    def _scrub(self, text: str) -> str:
        # 先按字面量（长的优先，避免短密钥是长密钥前缀时留尾巴），
        # 再按敏感头字段名掩码——OK-ACCESS-SIGN 的值不是配置字面量，只能按名。
        for literal in sorted(self._literals, key=len, reverse=True):
            if literal in text:
                text = text.replace(literal, "***")
        return _OKX_SECRET_HEADER_PATTERN.sub(
            lambda match: match.group(1) + match.group(2) + "***", text
        )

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


def _attach_secret_log_guard(client: Any, secrets: "Secrets") -> None:
    """在 ccxt client 的 logger 上挂密钥掩码过滤器（见
    :class:`_CcxtSecretLogScrubber` 的模块注释）。"""
    logger = getattr(client, "logger", None)
    if logger is None:  # pragma: no cover - ccxt 总是有 logger
        return
    scrubber = getattr(logger, "_gridbot_secret_scrubber", None)
    if scrubber is None:
        scrubber = _CcxtSecretLogScrubber()
        logger.addFilter(scrubber)
        logger._gridbot_secret_scrubber = scrubber  # type: ignore[attr-defined]
    scrubber.add_literals(
        [getattr(secrets, "api_key", None),
         getattr(secrets, "secret", None),
         getattr(secrets, "password", None)]
    )


def _strip_pos_side_from_set_leverage(client: Any) -> None:
    """在传输层把 set-leverage 请求体里的 ``posSide`` 剥掉（P11-2）。

    ccxt 4.5.93 的 ``set_leverage`` 在 ``mgnMode='isolated'`` 时**无条件**
    注入 ``posSide='net'``（源码 ``okx.py``：``request['posSide'] = posSide``，
    默认 'net'；传非法值只会 ``BadRequest``，参数无法抑制）。OKX 文档
    （POST /api/v5/account/set-leverage）：

    * ``posSide`` 为 Conditional："Only required when margin mode is isolated
      in long/short mode for **FUTURES / SWAP**"，取值表里只有 ``long``/
      ``short``——``net`` 甚至不在合法值里；
    * MARGIN 的官方示例体 ``{"instId": "BTC-USDT", "lever": "5",
      "mgnMode": "isolated"}`` 不带该字段。

    MARGIN 请求多塞该字段可能被判 51000 参数错误，让启动阶段
    ``prepare_margin`` 直接失败。本适配器只交易现货与现货杠杆
    （SPOT/MARGIN），永远不会出现需要 ``posSide`` 的 FUTURES/SWAP 多空
    场景，因此在本 client 的 ``privatePostAccountSetLeverage`` 上包一层，
    把该字段从所有 set-leverage 请求体里剥掉——无论走 ccxt 的哪个入口，
    实际发出的请求体都是文档形态。**若未来扩展到合约，必须移除此包装。**
    """
    original = getattr(client, "privatePostAccountSetLeverage", None)
    if original is None:  # pragma: no cover - ccxt 总是有该端点
        return

    async def without_pos_side(request):
        # 剥掉非 long/short 的 posSide（ccxt 会为 isolated 注入 posSide='net'，
        # OKX 文档规定 MARGIN 禁止带 posSide，而 SWAP/FUTURES 仅双向持仓逐仓需传 long/short）。
        cleaned = {
            key: value
            for key, value in request.items()
            if not (str(key) == "posSide" and str(value).lower() not in ("long", "short"))
        }
        return await original(cleaned)

    client.privatePostAccountSetLeverage = without_pos_side


class OkxAdapter(ExchangeAdapter):
    """OKX 现货 / 杠杆现货适配器。

    构造时要做的事（**不得联网**）：

    1. 按 ``margin_mode`` 选 ``defaultType``：``SPOT`` -> ``"spot"``，
       ``ISOLATED``/``CROSS`` -> ``"margin"``；
    2. 若 ``ccxt.pro`` 可用则实例化 ``ccxt.pro.okx``（它是
       ``ccxt.async_support.okx`` 的超集，WS 与 REST 共用同一实例），
       否则退回 ``ccxt.async_support.okx`` 并把 ``supports_ws_flag`` 置假；
    3. 传入 ``apiKey``/``secret``/``password``（来自 :class:`Secrets`）；
    4. ``sandbox=True`` 时 ``set_sandbox_mode(True)``（只改 header，不换 URL）。

    OKX 杠杆的几个硬约束：

    * 现货杠杆下单必须带 ``tdMode``（``cash``/``isolated``/``cross``），否则
      OKX 报 ``Parameter tdMode error``（ccxt 错误码表里 51000）。
    * quick-margin 的借贷是**逐币种**记账：``instId`` 只用于定位交易对，
      借 ``USDT`` 与借 ``BTC`` 是两笔独立负债。
    * quick-margin 借还端点**仅适用于逐仓**（"Quick Margin type ... Only
      applicable to Quick Margin Mode of isolated margin"）；cross 全仓的
      手动借还是 ``POST /api/v5/account/spot-manual-borrow-repay``（请求体
      只有 ``ccy``/``side``/``amt``，没有 ``instId``）。:meth:`margin_borrow`
      / :meth:`margin_repay` 按配置的保证金模式分派，两种模式各走各的端点。

    关于 post-only 回退
    -------------------
    OKX 的 post-only 被拒有**两种形态**，:meth:`create_order` 两条都要回退：

    1. **下单即抛异常**（ccxt ``OrderImmediatelyFillable`` 一类）：
       ``create_order`` 抛 :class:`GridOrderRejected` 并置
       ``payload["reason"] == "post_only"``（这是 base.py 的契约，引擎据此按
       ``order.fallback`` 决定后续）；
    2. **受理后立即撤销，不抛异常**（OKX 的真实行为，文档原文 "If the order
       would have executed on placement, it will be canceled instead"）：
       REST 返回 ``sCode=0``（受理成功）但订单 ``state`` 已是 ``canceled``。
       这条路径只能靠**返回值**识别——``post_only`` 请求返回零成交的
       ``CANCELED`` 即为 maker 被拒。

    两种形态下，只要配置里 ``order.fallback`` 不是 ``"none"``（默认
    ``"limit"``），适配器都会**自己再试一次**普通限价单：网格的价值就在于
    该价位成交，maker 被拒恰恰说明价格已穿越。两次都失败才上抛/返回失败。
    ``exchange_cfg`` 若只是一个 ``ExchangeConfig``（没有 ``order`` 段），
    回退默认启用——这与 ``OrderConfig.fallback`` 的默认值一致。

    第二形态在**模拟盘是异步落地**的（受理瞬间 ``open``、≤0.2s 才变
    ``canceled``），所以模拟盘路径在受理后加一次短复查
    （:meth:`_confirm_post_only_canceled`）才判形态；实盘按文档同步撤销，
    不做复查。
    """

    id = "okx"

    def __init__(self, exchange_cfg: "ExchangeConfig", secrets: Secrets,
                 sandbox: bool = False) -> None:
        super().__init__(exchange_cfg, secrets, sandbox)
        self._margin_mode: MarginMode = resolve_margin_mode(exchange_cfg)
        self._symbol: str = resolve_default_symbol(exchange_cfg)
        self._leverage: int = resolve_leverage(exchange_cfg, 1)
        self._fallback: str = self._resolve_fallback(exchange_cfg)
        self._is_contract: bool = is_contract_symbol(self._symbol)

        if self._is_contract:
            default_type = "swap"
        elif self._margin_mode is MarginMode.SPOT:
            default_type = "spot"
        else:
            default_type = "margin"

        options: Dict[str, Any] = {
            "defaultType": default_type,
            # 与 ccxt 的默认值一致，显式写出便于排障。
            "fetchBalance": default_type,
        }
        config: Dict[str, Any] = {
            "apiKey": secrets.api_key,
            "secret": secrets.secret,
            "enableRateLimit": True,
            "options": options,
        }
        if secrets.password:
            config["password"] = secrets.password

        self._ex = self._new_client(config)
        # 需求 9：ccxt 的 DEBUG 请求日志会原样打印密钥头（OK-ACCESS-KEY/
        # SIGN/PASSPHRASE），在任何请求发生前先挂好掩码过滤器。
        _attach_secret_log_guard(self._ex, self._secrets)
        # P11-2：ccxt set_leverage 会给 MARGIN 请求塞 posSide='net'，OKX 文档
        # 规定不得发送——在传输层剥掉（本适配器只做现货杠杆，无需该字段）。
        _strip_pos_side_from_set_leverage(self._ex)
        #: 本进程发出的订单快照（order_id -> OrderResult）。
        #: 只用于"撤单响应缺字段"时补全返回值，不是权威状态——权威永远在交易所。
        self._order_cache: Dict[str, OrderResult] = {}
        if self.sandbox:
            self._ex.set_sandbox_mode(True)

    # -- 构造辅助 ---------------------------------------------------------- #

    @staticmethod
    def _new_client(config: Dict[str, Any]) -> Any:
        """优先 ``ccxt.pro.okx``（REST + WS 同一实例），不可用时退回 async。"""
        try:  # pragma: no cover - import 分支在正常环境走 pro
            import ccxt.pro as ccxtpro

            client = ccxtpro.okx(config)
            OkxAdapter.supports_ws_flag = True
            return client
        except Exception:  # noqa: BLE001 - pro 缺失/初始化失败都退回 REST
            import ccxt.async_support as ccxtasync

            OkxAdapter.supports_ws_flag = False
            return ccxtasync.okx(config)

    @staticmethod
    def _resolve_fallback(exchange_cfg: Any) -> str:
        """读取 ``order.fallback``；读不到就用 ``OrderConfig`` 的默认值 ``"limit"``。"""
        order = getattr(exchange_cfg, "order", None)
        raw = getattr(order, "fallback", None) if order is not None else None
        text = str(raw).strip().lower() if isinstance(raw, str) else "limit"
        return text if text in ("limit", "none") else "limit"

    @property
    def margin_mode(self) -> MarginMode:
        """当前账户交易模式（构造时由 ``exchange_cfg`` 解析）。"""
        return self._margin_mode

    # -- 内部工具 ---------------------------------------------------------- #

    def _fail(self, operation: str, exc: BaseException, *,
              post_only: bool = False) -> GridExchangeError:
        return translate_error(exc, self.id, operation,
                               secrets=self._secrets, post_only=post_only)

    def _is_contract_market(self, symbol: Optional[str] = None) -> bool:
        target = symbol or self._symbol
        if target and is_contract_symbol(target):
            return True
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping):
                    return bool(market.get("contract") or market.get("swap") or market.get("future"))
            except Exception:  # noqa: BLE001
                pass
        return self._is_contract

    def _contract_balance_type(self, symbol: Optional[str] = None) -> str:
        target = symbol or self._symbol
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping) and market.get("future") and not market.get("swap"):
                    return "future"
            except Exception:  # noqa: BLE001
                pass
        return "swap"

    def _require_markets(self, operation: str) -> None:
        if not self._markets_loaded:
            raise GridExchangeError(
                self.id, operation,
                "尚未 load_markets()：为满足离线 check，适配器不会偷偷联网加载市场；"
                "请先 await adapter.load_markets()",
            )

    def _market(self, symbol: str, operation: str) -> Mapping[str, Any]:
        self._require_markets(operation)
        try:
            market = self._ex.market(symbol)
        except Exception as exc:  # noqa: BLE001 - BadSymbol -> GridExchangeError
            raise self._fail(operation, exc) from exc
        if not isinstance(market, Mapping):  # pragma: no cover - 防御性
            raise GridExchangeError(self.id, operation, f"未知交易对 {symbol!r}")
        return market

    def _market_id(self, symbol: Optional[str], operation: str) -> Tuple[str, str]:
        """返回 ``(unified_symbol, instId)``。

        OKX 的 quick-margin 端点必须要 ``instId``；``symbol`` 缺省时退回配置里
        的 ``market.symbol``，两者都没有就报错——绝不猜一个交易对。
        """
        unified = symbol or self._symbol
        if not unified:
            raise GridExchangeError(
                self.id, operation,
                "缺少 symbol：quick-margin 端点需要 instId，且配置里没有默认标的",
            )
        market = self._market(unified, operation)
        market_id = market.get("id")
        if not market_id:
            raise GridExchangeError(
                self.id, operation, f"交易对 {unified!r} 缺少交易所 id（instId）"
            )
        return str(unified), str(market_id)

    def _currency_precision(self, code: str, amount: Decimal) -> str:
        """按币种精度格式化借贷金额；拿不到精度时用原始 ``str(amount)``。"""
        try:
            return str(self._ex.currency_to_precision(code, amount))
        except Exception:  # noqa: BLE001 - 精度未知时退回原值（Decimal 字符串）
            return str(amount)

    def _cache_order(self, order: OrderResult) -> OrderResult:
        if order.id:
            self._order_cache[str(order.id)] = order
        return order

    def _order_from_payload(self, payload: Mapping[str, Any], *,
                            operation: str, fallback_symbol: Optional[str] = None,
                            fallback_side: Optional[Side] = None,
                            fallback_price: Optional[Decimal] = None,
                            fallback_amount: Optional[Decimal] = None) -> OrderResult:
        try:
            return parse_order_result(
                payload,
                exchange=self.id,
                operation=operation,
                fallback_symbol=fallback_symbol,
                fallback_side=fallback_side,
                fallback_price=fallback_price,
                fallback_amount=fallback_amount,
            )
        except (ValueError, TypeError) as exc:
            raise GridExchangeError(
                self.id, operation, f"无法解析交易所订单结构: {exc}",
                payload={"payload_keys": sorted(str(k) for k in payload.keys())},
            ) from exc

    # -- 生命周期 ---------------------------------------------------------- #

    async def load_markets(self) -> None:
        """加载市场元数据（唯一允许联网的初始化步骤），幂等。"""
        if self._markets_loaded:
            return
        try:
            await self._ex.load_markets()
        except Exception as exc:  # noqa: BLE001
            raise self._fail("load_markets", exc) from exc
        self._markets_loaded = True
        self._precision_cache.clear()

    async def close(self) -> None:
        """关闭底层连接；幂等，且异常不阻止其它清理。"""
        client = self._ex
        if client is None:
            return
        try:
            await client.close()
        except Exception as exc:  # noqa: BLE001 - 关闭失败不应掩盖主流程异常
            raise self._fail("close", exc) from exc
        finally:
            self._markets_loaded = False

    # -- 元数据 ------------------------------------------------------------ #

    async def market_precision(self, symbol: str) -> MarketPrecision:
        """返回归一化精度。

        * ``precision['amount'/'price']`` 在 ``precisionMode == TICK_SIZE`` 下
          就是 step / tick（实测 OKX BTC/USDT 为 ``1e-08`` / ``0.1``）；
        * ``limits.cost.min`` 实测为 ``None``：**保持 ``None``**，不编造数值；
        * ``limits.amount.min``（OKX 的 ``minSz``，实测 BTC/USDT 为 ``0.00002``）
          填进 ``min_amount``，让策略层建格时就能拦住"数量低于最小下单量"的格，
          而不是等下单被交易所拒绝。:meth:`min_order_amount` 仍保留，读同一个字段。
        """
        if not self._markets_loaded:
            self._require_markets("market_precision")
        cached = self._precision_cache.get(symbol)
        if cached is not None:
            return cached
        market = self._market(symbol, "market_precision")
        if int(getattr(self._ex, "precisionMode", _OKX_PRECISION_MODE)) != _OKX_PRECISION_MODE:
            raise GridNotSupported(
                self.id, "market_precision",
                "OKX 的 precisionMode 不是 TICK_SIZE，无法把 precision 直接当作 "
                "step/tick；拒绝用猜测的精度下单",
                payload={"precisionMode": getattr(self._ex, "precisionMode", None)},
            )
        precision = market.get("precision") or {}
        amount_step = decimal_str(precision.get("amount")) or _DEFAULT_AMOUNT_STEP
        price_tick = decimal_str(precision.get("price")) or _DEFAULT_PRICE_TICK
        limits = market.get("limits") or {}
        cost_limit = (limits.get("cost") or {}).get("min")
        min_notional = decimal_str(cost_limit)
        min_amount = decimal_str((limits.get("amount") or {}).get("min"))
        contract_size = decimal_str(market.get("contractSize")) or Decimal("1")
        result = MarketPrecision(
            amount_step=amount_step,
            price_tick=price_tick,
            min_notional=min_notional,
            contract_size=contract_size,
            min_amount=min_amount,
        )
        self._precision_cache[symbol] = result
        return result

    def min_order_amount(self, symbol: str) -> Optional[Decimal]:
        """``limits.amount.min``（OKX 的 ``minSz``）；拿不到返回 ``None``。"""
        market = self._market(symbol, "min_order_amount")
        limits = market.get("limits") or {}
        return decimal_str((limits.get("amount") or {}).get("min"))

    # -- 行情与账户 -------------------------------------------------------- #

    @staticmethod
    def _ticker_from_ccxt(data: Mapping[str, Any], symbol: str) -> Ticker:
        return Ticker(
            symbol=str(data.get("symbol") or symbol),
            last=decimal_str(data.get("last")),
            bid=decimal_str(data.get("bid")),
            ask=decimal_str(data.get("ask")),
            timestamp=coerce_int_ts(data.get("timestamp")),
            raw=dict(data) if isinstance(data, Mapping) else {},
        )

    async def fetch_ticker(self, symbol: str) -> Ticker:
        self._require_markets("fetch_ticker")
        try:
            data = await self._ex.fetch_ticker(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_ticker", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "fetch_ticker", f"{symbol} 行情响应不是对象")
        return self._ticker_from_ccxt(data, symbol)

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        """返回 ``{currency: Balance}``，``debt`` 从原始 ``info`` 的
        ``liab``/``crossLiab``/``isoLiab`` 累加（ccxt 解析结果不含 debt）。

        * 杠杆模式用 ``params={'type': 'margin'}``；
        * 现货模式用 ``params={'type': 'trading'}``。
        """
        self._require_markets("fetch_balance")
        if self._is_contract_market(self._symbol):
            params = {"type": self._contract_balance_type(self._symbol)}
        elif self._margin_mode.is_margin:
            params = {"type": "margin"}
        else:
            params = {"type": "trading"}
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_balance", exc) from exc
        return self._balances_from_ccxt(raw, currency)

    @staticmethod
    def _balances_from_ccxt(raw: Any, currency: Optional[str]) -> Dict[str, Balance]:
        info = raw.get("info") if isinstance(raw, Mapping) else None
        details: List[Mapping[str, Any]] = []
        if isinstance(info, Mapping):
            data = info.get("data")
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                entries = data[0].get("details")
                if isinstance(entries, list):
                    details = [e for e in entries if isinstance(e, Mapping)]
        debt_by_ccy: Dict[str, Decimal] = {}
        for entry in details:
            ccy = str(entry.get("ccy") or "").strip().upper()
            if not ccy:
                continue
            # liab（全仓）与 isoLiab（逐仓）都以币种计量，可以相加；
            # crossLiab 是 USD 计价，混入会重复计债且单位不同（见 _debt_of）。
            cross = decimal_str(entry.get("liab"))
            isolated = decimal_str(entry.get("isoLiab"))
            if cross is not None or isolated is not None:
                debt_by_ccy[ccy] = (cross or ZERO) + (isolated or ZERO)
            else:
                fallback = decimal_str(entry.get("crossLiab"))
                if fallback is not None:
                    debt_by_ccy[ccy] = fallback

        balances: Dict[str, Balance] = {}
        if isinstance(raw, Mapping):
            for code, account in raw.items():
                if code in ("info", "timestamp", "datetime", "free", "used", "total"):
                    continue
                if not isinstance(account, Mapping):
                    continue
                code_text = str(code)
                balances[code_text] = Balance(
                    currency=code_text,
                    free=to_decimal(account.get("free")) or ZERO,
                    used=to_decimal(account.get("used")) or ZERO,
                    total=to_decimal(account.get("total")) or ZERO,
                    debt=debt_by_ccy.get(code_text.upper(), ZERO),
                )
        if currency is not None:
            needle = str(currency).upper()
            return {code: bal for code, bal in balances.items() if code.upper() == needle}
        return balances

    # -- 订单 -------------------------------------------------------------- #

    def _order_params(self, req: OrderRequest, *, post_only: bool) -> Dict[str, Any]:
        """把 :class:`OrderRequest` 翻译成 OKX 的订单参数。

        * ``tdMode``：现货 ``cash``；杠杆 ``isolated``/``cross``（**必须带**）；
        * ``ordType='post_only'`` 覆盖 ccxt 的默认分支（实测最终请求体里就是
          ``ordType: post_only``）；回退时**不写** ``ordType``，让 ccxt 用普通
          ``limit``；
        * ``clOrdId`` 由 ccxt 从 ``clientOrderId`` 映射。
        """
        if self._is_contract_market(req.symbol):
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id, "create_order",
                    f"合约标的 {req.symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": req.symbol},
                )
            td_mode = str(self._margin_mode)
        elif req.margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id, "create_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        if post_only:
            params["ordType"] = "post_only"
        if req.client_id:
            params["clientOrderId"] = req.client_id
        if req.reduce_only:
            params["reduceOnly"] = True
        return params

    async def _place(self, req: OrderRequest, *, post_only: bool) -> OrderResult:
        """实际下一单（内部方法；post-only 由调用方决定）。"""
        precision = await self.market_precision(req.symbol)
        price, qty = quantize_order(req.price, req.qty, precision)

        min_amount = self.min_order_amount(req.symbol)
        if min_amount is not None and qty < min_amount:
            raise GridOrderRejected(
                self.id, "create_order",
                f"数量 {qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(qty), "min_amount": str(min_amount),
                         "symbol": req.symbol},
            )
        if precision.min_notional is not None and price * qty < precision.min_notional:
            raise GridOrderRejected(
                self.id, "create_order",
                f"名义金额 {price * qty} 小于最小名义金额 {precision.min_notional}",
                payload={"notional": str(price * qty),
                         "min_notional": str(precision.min_notional),
                         "symbol": req.symbol},
            )

        params = self._order_params(req, post_only=post_only)
        try:
            payload = await self._ex.create_order(
                req.symbol, "limit", str(req.side), str(qty), str(price), params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_order", exc, post_only=post_only) from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id, "create_order", f"下单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_order",
            fallback_symbol=req.symbol,
            fallback_side=req.side,
            fallback_price=price,
            fallback_amount=qty,
        )
        return self._cache_order(result)

    async def create_order(self, req: OrderRequest) -> OrderResult:
        """下 limit 单（网格唯一使用的订单类型）。

        流程：量化 → 最小下单量/最小名义金额校验 → 带 ``tdMode``/``post_only``
        下单 → 解析。post-only 被拒有**两种形态**，都要按 ``order.fallback``
        回退一次普通限价（见类文档）：

        * **下单即抛异常**：抛 :class:`GridOrderRejected`
          （``payload["reason"] == "post_only"``），供引擎按 ``order.fallback``
          决策；适配器先重试一次普通限价，重试成功则返回该结果；
        * **受理后立即撤销（不抛异常）**：OKX 对"挂单即会成交"的 post-only
          订单是 ``sCode=0`` 受理、随即撤销，订单 ``state`` 已是 ``canceled``
          （见 :meth:`_is_post_only_placed_then_canceled`）——同样回退一次
          普通限价。

        第二形态在**模拟盘是异步落地**的（实测 2026-11-22：受理瞬间查回
        ``state=live``，≤0.2s 才变 ``canceled``），所以受理后还要做一次短复查
        （:meth:`_confirm_post_only_canceled`），否则"回退普通限价"这一步会
        被漏掉、该格变成挂着一张注定被撤的 post-only 单。
        """
        if not isinstance(req, OrderRequest):  # pragma: no cover - 防御性
            raise TypeError(f"create_order 需要 OrderRequest，收到 {type(req).__name__}")
        try:
            result = await self._place(req, post_only=bool(req.post_only))
        except GridOrderRejected as exc:
            if not (req.post_only and is_post_only_rejection(exc)):
                raise
            if self._fallback == "none":
                raise
            return await self._place(req, post_only=False)
        result = await self._confirm_post_only_canceled(req, result)
        if self._is_post_only_placed_then_canceled(req, result):
            return await self._place(req, post_only=False)
        return result

    async def create_stop_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        margin: bool = False,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交 OKX 原生 Stop-Market 条件止损单（ccxt unified ``triggerPrice`` -> algoOrder）。"""
        precision = await self.market_precision(symbol)
        q_stop, q_qty = quantize_order(stop_price, qty, precision)
        if q_stop <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"无效止损触发价: {q_stop}",
                payload={"stop_price": str(q_stop), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if self._is_contract_market(symbol):
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_market_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        elif margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_market_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {
            "tdMode": td_mode,
            "triggerPrice": str(q_stop),
        }
        if reduce_only:
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), str(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_market_order", exc) from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_stop_market_order",
                f"条件单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_stop_market_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_price=q_stop,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def create_stop_limit_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        margin: bool = False,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交 OKX 原生 Stop-Limit 条件止损限价单（ccxt unified ``limit`` + ``triggerPrice`` -> algoOrder）。"""
        precision = await self.market_precision(symbol)
        q_price, q_qty = quantize_order(price, qty, precision)
        q_stop, _ = quantize_order(stop_price, qty, precision)
        if q_price <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"无效止损限价: {q_price}",
                payload={"price": str(q_price), "symbol": symbol},
            )
        if q_stop <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"无效止损触发价: {q_stop}",
                payload={"stop_price": str(q_stop), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if self._is_contract_market(symbol):
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_limit_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        elif margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_limit_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {
            "tdMode": td_mode,
            "triggerPrice": str(q_stop),
        }
        if reduce_only:
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        try:
            payload = await self._ex.create_order(
                symbol, "limit", str(side), str(q_qty), str(q_price), params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_limit_order", exc) from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_stop_limit_order",
                f"条件限价单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_stop_limit_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_price=q_price,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def _confirm_post_only_canceled(self, req: OrderRequest,
                                          result: OrderResult) -> OrderResult:
        """受理后**短复查**一次，把"受理成功但异步撤销"的 post-only 认出来。

        OKX 文档语义是"受理即撤"，但**模拟盘**实测撤销要等到受理后 ≤0.2s 才
        落地（时间线 ``open@0s → canceled@0.2s``，见 ``docs/OKX_SANDBOX_NOTES.md``）。
        因此只在 ``sandbox`` 下复查：实盘按文档是同步返回 ``canceled``（本项目的
        实盘链路从不由 agent 验证，见 AGENTS.md 禁令），在实盘路径上给每张正常
        挂单都多加一次查询没有证据支撑，纯粹是延迟与限频开销。

        只在下述条件下复查（避免给每张 post-only 单都加一次查询）：

        * 请求带 ``post_only`` 且 ``order.fallback != "none"``——否则复查也没有
          后续动作；
        * 受理结果是"看着还活着"（``OPEN``/``UNKNOWN`` 且零成交）。

        复查失败（网络/限频）**不改变返回值**：宁可把这张单按"已受理"交给
        引擎的对账循环，也不要在下单路径上因为一次查询失败而抛错——那会让
        引擎以为订单没落地，可能重复下单。
        """
        if not self.sandbox or not req.post_only or self._fallback == "none" or not result.id:
            return result
        if result.status not in (OrderStatus.OPEN, OrderStatus.UNKNOWN):
            return result
        if result.filled > ZERO:
            return result
        latest = result
        for _ in range(_POST_ONLY_RECHECK_ATTEMPTS):
            # 模拟盘实测撤销要等 ≤0.2s 才落地，受理瞬间查只会看到 live，
            # 因此先等再查（正常挂单的代价是 2 次查询 + 约 0.24s）。
            await asyncio.sleep(_POST_ONLY_RECHECK_DELAY)
            try:
                latest = await self.fetch_order(str(result.id), req.symbol)
            except Exception as exc:  # noqa: BLE001 —— 复查是增强，任何失败都退回原结果
                # 复查是增强而非必需：对账能覆盖，下单路径不该因它失败。
                # 只记 debug：这是预期内的降级（限频/网络/解析），不是业务错误。
                _LOG.debug("post-only 复查失败（交给对账兜底）: %s", exc)
                return latest
            if latest.filled > ZERO:
                return latest
            if latest.status not in (OrderStatus.OPEN, OrderStatus.UNKNOWN):
                return latest
        return latest

    def _is_post_only_placed_then_canceled(self, req: OrderRequest,
                                           result: OrderResult) -> bool:
        """识别 OKX post-only 被拒的**第二形态**：受理成功但立即被撤销。

        OKX 文档（POST /trade/order，``ordType=post_only``）："Post-only order,
        which the order can only provide liquidity to the market and be a maker.
        If the order would have executed on placement, it will be canceled
        instead."——REST 返回 ``sCode=0``（受理成功）、订单 ``state`` 已是
        ``canceled``，**不抛任何异常**，只能靠返回值识别。

        识别条件（全部满足才回退）：

        * 请求带 post_only（普通限价被撤不是 maker 被拒，不回退）；
        * ``order.fallback`` 不是 ``"none"``；
        * 返回状态是 ``CANCELED`` 且**零成交**——刚挂出的 post-only 不可能有
          成交；万一交易所回带了成交量，重发会造成双倍仓位，宁可原样返回
          交给对账。
        """
        return (
            req.post_only
            and self._fallback != "none"
            and result.status is OrderStatus.CANCELED
            and result.filled <= ZERO
        )

    async def create_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交市价单（执行层紧急平仓契约）。

        ``AdapterBackend.close_position_market`` 直接调用本方法；缺失时紧急平仓会
        抛 :class:`GridNotSupported`，留下裸仓。
        """
        precision = await self.market_precision(symbol)
        q_qty = floor_to_step(qty, precision.amount_step)
        if q_qty <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"无效市价单数量: {q_qty}",
                payload={"qty": str(qty), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if self._is_contract_market(symbol):
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_market_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        if reduce_only and self._is_contract_market(symbol):
            # 现货（tdMode=cash）不接受 reduceOnly，ccxt 会把它原样发给 OKX
            # 并被判定为 51000 参数错误，导致现货紧急平仓必失败。
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), str(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_market_order", exc) from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_market_order",
                f"市价单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_market_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        """撤单；订单已不存在时**幂等成功**。

        OKX 的撤单响应只有 ``ordId``/``clOrdId``/``sCode``/``sMsg``（实测），
        没有 ``side``/``price``/``amount``。因此返回值的补全顺序是：

        1. 本进程的订单缓存（:attr:`_order_cache`）；
        2. 再查一次 ``fetch_order``（撤单后短时间仍可查）；
        3. 都没有时，``side`` 只能填 ``BUY`` 占位、数量填 0——这是唯一
           "交易所与本地都没有信息"的路径，``payload`` 里会标明
           ``synthesized=True``；对账路径（reconcile）不使用返回值字段。
        """
        self._require_markets("cancel_order")
        not_found = False
        try:
            payload = await self._ex.cancel_order(order_id, symbol)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("cancel_order", exc)
            if self._is_order_not_found(exc, translated):
                not_found = True
                payload = {}
            else:
                raise translated from exc
        if not_found:
            # 条件单（algoOrder）不在普通订单簿里，必须带 trigger=True 才撤得到。
            # 现货同样支持条件单，不按市场类型区分。
            try:
                payload = await self._ex.cancel_order(order_id, symbol, {"trigger": True})
                not_found = False
            except Exception as trigger_exc:  # noqa: BLE001
                trigger_translated = self._fail("cancel_order", trigger_exc)
                if not self._is_order_not_found(trigger_exc, trigger_translated):
                    raise trigger_translated from trigger_exc
        cached = self._order_cache.get(str(order_id))
        if not_found:
            if cached is not None:
                return self._cancelled_from(cached, order_id=cached.id or order_id)
            return self._synthesized_cancelled(order_id)

        if isinstance(payload, Mapping):
            # 撤单响应只有 ordId/clOrdId/sCode/sMsg：side/price/amount 全都缺。
            # 有缓存快照时优先用它的字段补全（缓存里的 side 一定是真的）。
            if cached is not None:
                return self._cancelled_from(cached, order_id=cached.id or order_id)
            candidate = self._order_from_payload(
                payload,
                operation="cancel_order",
                fallback_symbol=symbol,
                fallback_side=Side.BUY,
                fallback_amount=ZERO,
            )
            if candidate.amount > ZERO or candidate.price is not None:
                return self._cache_order(candidate)
        if cached is not None:
            return self._cancelled_from(cached, order_id=cached.id or order_id)
        snapshot = await self._fetch_order_quiet(order_id, symbol)
        if snapshot is not None:
            return self._cancelled_from(snapshot, order_id=snapshot.id or order_id)
        return self._synthesized_cancelled(order_id)

    @staticmethod
    def _cancelled_from(order: OrderResult, *, order_id: Optional[str]) -> OrderResult:
        """把订单快照改写为 ``CANCELED``（字段全部沿用快照，不合成）。"""
        return OrderResult(
            id=order_id if order_id is not None else order.id,
            client_id=order.client_id,
            status=OrderStatus.CANCELED,
            side=order.side,
            price=order.price,
            amount=order.amount,
            filled=order.filled,
            remaining=order.remaining,
            avg_price=order.avg_price,
            fee_cost=order.fee_cost,
            fee_currency=order.fee_currency,
            timestamp=order.timestamp,
        )

    @staticmethod
    def _synthesized_cancelled(order_id: str) -> OrderResult:
        """交易所已无此单、本地也无快照时的最小返回（见 :meth:`cancel_order`）。

        ``side``/``price``/``amount`` 交易所与本地都没有，这里填占位值并把
        ``status`` 置 ``CANCELED``（撤单幂等要求），**不声称**订单方向或数量。
        """
        return OrderResult(
            id=str(order_id),
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.BUY,
            price=None,
            amount=ZERO,
            filled=ZERO,
            remaining=ZERO,
            timestamp=None,
        )

    async def _fetch_order_quiet(self, order_id: str, symbol: str) -> Optional[OrderResult]:
        """``fetch_order`` 但把"查不到"吞成 ``None``（供撤单补全用）。"""
        try:
            return await self.fetch_order(order_id, symbol)
        except GridExchangeError:
            return None

    @staticmethod
    def _is_order_not_found(exc: BaseException, translated: GridExchangeError) -> bool:
        """判定"订单不存在"：ccxt 便捷类 + OKX 文本错误码双保险。"""
        try:
            import ccxt

            if isinstance(exc, ccxt.OrderNotFound):
                return True
        except Exception:  # pragma: no cover - ccxt 必然可导入
            pass
        text = f"{translated.payload.get('detail', '')} {translated.message}".lower()
        return any(code in text for code in _ORDER_NOT_FOUND_CODES) or (
            "does not exist" in text or "order not found" in text
        )

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        """单笔查询；订单不存在抛 :class:`GridExchangeError`（区别于撤单）。

        条件单（algoOrder）不在普通订单簿里，查询必须带 ``trigger=True``。
        仅在普通查询判定为「订单不存在」时才回退 algo 查询：

        * 限频/网络错误回退没有意义，反而让请求量翻倍形成正反馈；
        * 回退失败时抛**原始**错误，保留真实判因（见 ``__cause__``）。
        """
        self._require_markets("fetch_order")
        try:
            payload = await self._ex.fetch_order(order_id, symbol)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("fetch_order", exc)
            if not self._is_order_not_found(exc, translated):
                raise translated from exc
            try:
                payload = await self._ex.fetch_order(order_id, symbol, {"trigger": True})
            except Exception as trigger_exc:  # noqa: BLE001
                raise translated from trigger_exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order", "订单查询响应不是对象")
        result = self._order_from_payload(payload, operation="fetch_order",
                                          fallback_symbol=symbol)
        return self._cache_order(result)

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        """当前活动挂单（对账三方之一），必须含 ``client_id``。

        额外合并 ``trigger=True`` 的条件单列表，否则原生止损单在对账里会被
        误判为"交易所上已不存在"。现货同样支持条件单，因此**不按市场类型区分**。
        """
        self._require_markets("fetch_open_orders")
        try:
            payload = await self._ex.fetch_open_orders(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_open_orders", exc) from exc
        if payload is None:
            payload = []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_open_orders", "挂单列表响应不是数组")
        entries: List[Any] = list(payload)
        try:
            algo_payload = await self._ex.fetch_open_orders(symbol, None, None, {"trigger": True})
            if isinstance(algo_payload, (list, tuple)):
                entries.extend(algo_payload)
        except Exception as exc:  # noqa: BLE001 - algo 列表失败不应掩盖普通挂单
            _LOG.warning("okx.fetch_open_orders algo 回退失败: %s", exc)
        results: List[OrderResult] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            order = self._order_from_payload(entry, operation="fetch_open_orders",
                                             fallback_symbol=symbol)
            if order.client_id is None:
                # algo 单的客户端 ID 在 info.algoClOrdId，ccxt parse_order 只读 clOrdId。
                info = entry.get("info") if isinstance(entry.get("info"), Mapping) else None
                algo_cid = (info or {}).get("algoClOrdId")
                if algo_cid:
                    order.client_id = str(algo_cid)
            results.append(self._cache_order(order))
        return results

    async def fetch_my_trades(self, symbol: str,
                              since: Optional[int] = None) -> List[Fill]:
        """成交流水（``since`` 毫秒）。``trade_id`` 必须唯一稳定。

        OKX 的 ``/trade/fills`` 只保留近 3 天，带 ``since`` 时 ccxt 会切到
        ``/trade/fills-history``（实测请求体含 ``instType=SPOT``），这里沿用。
        """
        self._require_markets("fetch_my_trades")
        try:
            payload = await self._ex.fetch_my_trades(symbol, coerce_int_ts(since))
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_my_trades", exc) from exc
        if payload is None:
            return []
        fills: List[Fill] = []
        for trade in payload:
            if not isinstance(trade, Mapping):
                continue
            try:
                fills.append(parse_fill(trade, exchange=self.id,
                                        operation="fetch_my_trades",
                                        fallback_symbol=symbol))
            except ValueError as exc:
                raise GridExchangeError(
                    self.id, "fetch_my_trades",
                    f"交易所返回的成交记录无法解析: {exc}",
                ) from exc
        return fills

    # -- 借贷（isolated 走 quick-margin，cross 走 spot-manual-borrow-repay） -- #

    async def _borrow_or_repay(self, operation: str, currency: str,
                               amount: Decimal, side: str,
                               symbol: Optional[str]) -> None:
        """借/还公共入口：按保证金模式分派端点。

        OKX 的两个原生借还端点**各管一种模式**，不能混用：

        * ``POST /api/v5/account/quick-margin-borrow-repay`` —— 仅逐仓
          （"Quick Margin type ... Only applicable to Quick Margin Mode of
          **isolated** margin"；错误码 51152/51153/51154 均限定
          "in Quick margin mode"）；
        * ``POST /api/v5/account/spot-manual-borrow-repay`` —— 全仓
          （"Manual borrow / repay ... Only applicable to Spot mode
          (enabled borrowing)"；set-leverage 文档中 "Spot mode (enabled
          borrow)" 即 MARGIN ``cross``）。

        cross 配置走 quick-margin 会被交易所拒绝，卖空借币与 auto_repay
        都会失败——必须分派。``amount <= 0`` 为幂等 no-op。

        **端点下线的降级（2026-11-22 实测）**：``quick-margin-borrow-repay``
        在 demo 上已返回 HTTP 404（ccxt 源码里它本来就被标为
        ``# not documented``）。逐仓请求遇到 404 时自动降级到统一的
        ``POST /api/v5/account/borrow-repay``（文档化端点，参数相同），
        再失败才上抛——否则逐仓模式的借贷会 100% 失效。
        """
        if self._is_contract_market(symbol):
            raise GridNotSupported(
                self.id, operation,
                "永续/交割合约不需要借贷（直接以保证金开仓）",
            )
        if amount is None:
            return
        dec_amount = to_decimal(amount)
        if dec_amount is None or dec_amount <= ZERO:
            return  # 幂等 no-op
        ccy = str(currency or "").strip().upper()
        if not ccy:
            raise GridExchangeError(self.id, operation, "借贷币种不能为空")
        if self._margin_mode is MarginMode.CROSS:
            await self._manual_borrow_repay(operation, ccy, dec_amount, side)
        else:
            try:
                await self._quick_margin(operation, ccy, dec_amount, side, symbol)
            except GridExchangeError as exc:
                if not _is_endpoint_gone_text(f"{exc.payload.get('detail', '')} {exc.message}"):
                    raise
                _LOG.debug("quick-margin-borrow-repay 已下线（404），降级到统一借还端点: %s", exc)
                await self._unified_borrow_repay(operation, ccy, dec_amount, side, symbol)

    async def _quick_margin(self, operation: str, ccy: str, amount: Decimal,
                            side: str, symbol: Optional[str]) -> None:
        """逐仓借/还：``POST /api/v5/account/quick-margin-borrow-repay``。

        请求体按交易对记账（要 ``instId``）；借贷金额按币种精度格式化。
        """
        unified, market_id = self._market_id(symbol, operation)
        request = {
            "instId": market_id,
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        try:
            response = await self._ex.private_post_account_quick_margin_borrow_repay(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=unified,
        )

    async def _unified_borrow_repay(self, operation: str, ccy: str,
                                    amount: Decimal, side: str,
                                    symbol: Optional[str]) -> None:
        """统一借还：``POST /api/v5/account/borrow-repay``（文档化端点）。

        ``quick-margin-borrow-repay`` 在 demo 上返回 404 后，这是逐仓模式
        唯一可用的等价端点。请求体与 quick-margin 相同（``instId`` +
        ``ccy`` + ``side`` + ``amt``）——该端点按**交易对 × 币种**记账。

        注意：实测 demo 账户返回 ``59307 you are not eligible for VIP loan``
        （账户未开借贷 / API key 无权限时的真实回报），这类业务拒绝原样
        上抛，由调用方（``runner`` 的 borrow 失败分支）记事件并跳过该格。
        """
        unified, market_id = self._market_id(symbol, operation)
        request = {
            "instId": market_id,
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        method = getattr(self._ex, "private_post_account_borrow_repay", None)
        if method is None:  # pragma: no cover - ccxt 4.5.93 已实测存在
            raise GridNotSupported(
                self.id, operation,
                "当前 ccxt 版本没有 borrow-repay 端点，逐仓借贷不可用",
            )
        try:
            response = await method(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=unified,
        )

    async def _manual_borrow_repay(self, operation: str, ccy: str,
                                   amount: Decimal, side: str) -> None:
        """全仓借/还：``POST /api/v5/account/spot-manual-borrow-repay``。

        OKX 文档的请求体只有 ``ccy``/``side``/``amt`` 三个字段（**没有
        ``instId``**——该端点按币种记账，不按交易对）：

            {"ccy": "USDT", "side": "borrow", "amt": "100"}

        ccxt 4.5.93 的对应方法 ``private_post_account_spot_manual_borrow_repay``
        已实测存在（api spec ``account/spot-manual-borrow-repay``）。
        """
        method = getattr(self._ex, "private_post_account_spot_manual_borrow_repay", None)
        if method is None:  # pragma: no cover - ccxt 4.5.93 已实测存在
            raise GridNotSupported(
                self.id, operation,
                "当前 ccxt 版本没有 spot-manual-borrow-repay 端点，"
                "cross 模式无法手动借/还",
            )
        request = {
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        try:
            response = await method(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=self._symbol,
        )

    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        """借入 ``currency``：isolated 走 quick-margin、cross 走
        spot-manual-borrow-repay（见 :meth:`_borrow_or_repay`）。

        **禁止**调用 ``self._ex.borrow_isolated_margin``——ccxt 4.5.x 里它解析到
        ``BaseExchange`` 的 ``NotSupported`` 桩（CONTRACT §15 已实测）。
        ``amount <= 0`` 为 no-op。
        """
        await self._borrow_or_repay("margin_borrow", currency, amount, "borrow", symbol)

    async def margin_repay(self, currency: str, amount: Decimal,
                           symbol: Optional[str] = None) -> None:
        """归还 ``currency``：同一分派逻辑，``side='repay'``。``amount <= 0`` 为 no-op。"""
        await self._borrow_or_repay("margin_repay", currency, amount, "repay", symbol)

    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        """杠杆账户风险快照。

        * ``margin_ratio`` 取账户级 ``mgnRatio``。OKX 文档原文（GET
          /account/balance）："Account-level margin ratio = adjEq / mmr.
          Values at or below 1.0 indicate the account is at or past the
          liquidation boundary."——它是**比率**（1.0 = 强平线），不是百分比；
          这里 ×100 归一化成契约的"百分比数值"（``1.5`` 的比率 -> ``150``，
          与 Binance 适配器的 ``_ratio_to_pct`` 同一套约定），风控的
          120/150/200 百分比阈值才可比。逐仓持仓的风险在 /account/positions
          的逐仓 ``mgnRatio``（同是比率）；账户级拿不到时留 ``None``，
          风控按 fail-closed HALT（不猜）；
        * ``liquidation_price``：OKX 的账户余额接口不返回逐交易对强平价，
          响应里若出现 ``liqPx``/``liqPrice`` 才采用，否则**留 ``None``**；
        * ``debt_base``/``debt_quote`` 取两币种的 ``liab + isoLiab``（见
          :meth:`_debt_of`，``crossLiab`` 是 USD 计价，不混加）；
        * ``equity``：OKX 的 ``totalEq``/``adjEq`` 以 **USD** 计价，而
          ``MarginInfo.equity`` 的使用者（``engine/risk.py:505``）拿它与计价币
          计的 ``used_quote`` 相除。因此只有当计价币就是 USD（或 USD 计价的稳定币
          USDT/USDC）时才采用，否则留 ``None``——由 ``risk.py`` 用 ``ctx.price``
          从 balances 折算（那条路径单位正确）。**宁缺勿错**。
        """
        self._require_markets("fetch_margin_info")
        base, quote = split_symbol(symbol)
        is_contract = self._is_contract_market(symbol)
        if is_contract:
            params = {"type": self._contract_balance_type(symbol)}
        elif self._margin_mode.is_margin:
            params = {"type": "margin"}
        else:
            params = {"type": "trading"}
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        info = raw.get("info") if isinstance(raw, Mapping) else None
        first: Mapping[str, Any] = {}
        details: List[Mapping[str, Any]] = []
        if isinstance(info, Mapping):
            data = info.get("data")
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                first = data[0]
                entries = first.get("details")
                if isinstance(entries, list):
                    details = [e for e in entries if isinstance(e, Mapping)]

        if is_contract:
            debt_base = ZERO
            debt_quote = ZERO
        else:
            debt_base = self._debt_of(details, base)
            debt_quote = self._debt_of(details, quote)
        equity = self._usd_equity(first, quote)
        margin_ratio = self._ratio_to_pct(first_present(first, "mgnRatio"))
        liquidation = self._liquidation_price(first, details)

        positions: List[Position] = []
        if is_contract and hasattr(self._ex, "fetch_positions"):
            try:
                positions = await self.fetch_positions(symbol)
                for pos in positions:
                    if pos.liquidation_price is not None and liquidation is None:
                        liquidation = pos.liquidation_price
                    if pos.margin_ratio is not None and margin_ratio is None:
                        margin_ratio = pos.margin_ratio
            except GridExchangeError:
                pass
        if (
            is_contract
            and margin_ratio is None
            and equity is not None
            and equity > ZERO
            and not any(p.contracts != ZERO for p in positions)
        ):
            margin_ratio = Decimal("999999")

        return MarginInfo(
            symbol=symbol,
            margin_mode=self._margin_mode,
            margin_ratio=margin_ratio,
            liquidation_price=liquidation,
            equity=equity,
            debt_base=debt_base,
            debt_quote=debt_quote,
            raw=dict(info) if isinstance(info, Mapping) else {},
        )

    #: OKX 的 ``totalEq``/``adjEq`` 以 USD 计价；这些计价币可近似按 1:1 采用。
    _USD_PEGGED_QUOTES = frozenset({"USD", "USDT", "USDC", "BUSD", "DAI"})

    @staticmethod
    def _ratio_to_pct(value: Any) -> Optional[Decimal]:
        """OKX 的 ``mgnRatio`` 是**比率**（``adjEq / mmr``，1.0 = 强平线）；
        统一 ×100 归一化成契约的"百分比数值"（``1.5 -> 150``）。

        与 Binance 适配器 ``_ratio_to_pct``（``marginLevel`` 同是比率）共用
        同一约定：``MarginInfo.margin_ratio`` 的单位是百分比数值，风控
        （``engine/risk.py``）对它比较 120/150/200 一类阈值时不再乘除 100。
        缺失/空串返回 ``None``（风控据此 fail-closed HALT），解析失败不编 0。
        """
        ratio = decimal_str(value)
        if ratio is None:
            return None
        return ratio * Decimal("100")

    @classmethod
    def _usd_equity(cls, first: Mapping[str, Any], quote: str) -> Optional[Decimal]:
        if quote.upper() not in cls._USD_PEGGED_QUOTES:
            return None
        return decimal_str(first_present(first, "totalEq", "adjEq"))

    @staticmethod
    def _debt_of(details: List[Mapping[str, Any]], currency: str) -> Optional[Decimal]:
        """币种负债 = ``liab`` + ``isoLiab``（两者都是**币种计量**）。

        ``crossLiab`` 是同一个全仓负债的 **USD 计价**版本，不能加进去（会重复
        计算且单位不同）；只有当两个币种计量字段都缺失时才单独用它兜底。
        """
        if not currency:
            return None
        needle = currency.upper()
        for entry in details:
            if str(entry.get("ccy") or "").strip().upper() != needle:
                continue
            cross = decimal_str(entry.get("liab"))
            isolated = decimal_str(entry.get("isoLiab"))
            if cross is not None or isolated is not None:
                return (cross or ZERO) + (isolated or ZERO)
            return decimal_str(entry.get("crossLiab"))
        return None

    @staticmethod
    def _liquidation_price(first: Mapping[str, Any],
                           details: List[Mapping[str, Any]]) -> Optional[Decimal]:
        """只有交易所确实给了强平价才返回；否则 ``None``（不编造）。"""
        direct = decimal_str(first_present(first, "liqPx", "liqPrice"))
        if direct is not None:
            return direct
        for entry in details:
            value = decimal_str(first_present(entry, "liqPx", "liqPrice"))
            if value is not None:
                return value
        return None

    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        """历史已计利息。

        主数据源是契约指定的原生端点
        ``private_get_account_quick_margin_borrow_repay_history``（逐币种查
        ``{'instId': ..., 'ccy': ...}``），容错解析：只有响应里真的带
        ``interest``/``intAmt``/``interestAmt`` 一类字段时才产出
        :class:`InterestRecord`，**缺失就跳过，不拿 ``amt`` 冒充利息**。

        该端点在 ccxt 源码里标为 ``# not documented``（``okx.py:617``），实际
        返回的是"借/还动作"历史；如果本次查询没有得到任何带利息字段的记录，
        再回退到 OKX 的**已计利息**接口（``/api/v5/account/interest-accrued``，
        由 ccxt ``fetch_borrow_interest`` 封装），这样累计利息不会永远是 0。
        两条来源都会去重（``(ccy, ts, amount)``）。
        """
        self._require_markets("fetch_borrow_interest")
        if self._is_contract_market(symbol):
            return []
        base, quote = split_symbol(symbol)
        _, market_id = self._market_id(symbol, "fetch_borrow_interest")

        records: List[InterestRecord] = []
        seen = set()
        history_available = True
        for ccy in (base, quote):
            if not ccy or not history_available:
                continue
            request = {"instId": market_id, "ccy": ccy.upper()}
            try:
                response = await self._ex.private_get_account_quick_margin_borrow_repay_history(request)
            except Exception as exc:  # noqa: BLE001
                if _is_endpoint_gone(exc):
                    # OKX 已下线该端点（实测 demo 返回 HTTP 404 "Not Found"，
                    # ccxt 源码里它本来就被标为 ``# not documented``）。这不是
                    # 业务失败：降级到下面文档化的 interest-accrued，且不再
                    # 对第二个币种重试同一个 404。
                    _LOG.debug("quick-margin-borrow-repay-history 不可用，降级到 interest-accrued: %s", exc)
                    history_available = False
                    break
                raise self._fail("fetch_borrow_interest", exc) from exc
            for row in self._rows(response):
                record = self._interest_from_row(row, fallback_ccy=ccy)
                if record is None:
                    continue
                key = (record.currency, record.timestamp, str(record.amount))
                if key in seen:
                    continue
                seen.add(key)
                records.append(record)
        if records:
            return records

        # 回退：OKX 的已计利息接口（ccxt 封装，文档化端点）。
        for ccy in (base, quote):
            if not ccy:
                continue
            try:
                payload = await self._ex.fetch_borrow_interest(
                    ccy, symbol, None, None, {"marginMode": str(self._margin_mode)}
                )
            except GridNotSupported:
                continue
            except Exception as exc:  # noqa: BLE001
                raise self._fail("fetch_borrow_interest", exc) from exc
            for entry in payload or []:
                if not isinstance(entry, Mapping):
                    continue
                amount = decimal_str(first_present(entry, "interest"))
                if amount is None:
                    continue
                currency = str(first_present(entry, "currency") or ccy)
                rate = decimal_str(first_present(entry, "interestRate"))
                ts = coerce_int_ts(first_present(entry, "timestamp"))
                key = (currency.upper(), ts, str(amount))
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    InterestRecord(
                        currency=currency.upper(),
                        amount=amount,
                        rate=rate,
                        timestamp=ts,
                        raw=dict(entry.get("info") or entry),
                    )
                )
        return records

    @staticmethod
    def _rows(response: Any) -> List[Mapping[str, Any]]:
        if not isinstance(response, Mapping):
            return []
        data = response.get("data")
        if isinstance(data, list):
            return [row for row in data if isinstance(row, Mapping)]
        return []

    @staticmethod
    def _interest_from_row(row: Mapping[str, Any], *, fallback_ccy: str) -> Optional[InterestRecord]:
        amount = decimal_str(
            first_present(row, "interest", "intAmt", "interestAmt", "accruedInterest", "charge")
        )
        if amount is None:
            return None
        currency = str(first_present(row, "ccy", "currency") or fallback_ccy).upper()
        return InterestRecord(
            currency=currency,
            amount=amount,
            rate=decimal_str(first_present(row, "interestRate", "intRate", "rate")),
            timestamp=coerce_int_ts(first_present(row, "ts", "timestamp", "uTime", "cTime")),
            raw=dict(row),
        )

    # -- 保证金准备 -------------------------------------------------------- #

    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        """``SPOT`` 直接返回；杠杆模式**一次** ``set_leverage`` 同时设定模式与杠杆。

        ccxt 的 ``okx.set_margin_mode`` 实际调用 ``/account/set-leverage``
        （CONTRACT §15 已实测），因此不需要再单独调 ``set_margin_mode``。

        **posSide 修正（P11-2）**：ccxt 4.5.93 的 ``set_leverage`` 在
        ``mgnMode='isolated'`` 时无条件给请求体塞 ``posSide='net'``（源码
        ``request['posSide'] = posSide``，无法用参数抑制）。OKX 文档规定
        set-leverage 的 ``posSide`` 是 Conditional——"Only required when
        margin mode is isolated in long/short mode for FUTURES / SWAP"，
        取值只有 ``long``/``short``；MARGIN 请求多塞该字段可能被判 51000
        参数错误，让启动阶段直接失败。本适配器只做现货杠杆（不存在需要
        ``posSide`` 的 FUTURES/SWAP 多空场景），因此在构造时于传输层把该
        字段剥掉（见 ``_strip_pos_side_from_set_leverage``）——无论走 ccxt
        的哪个入口，实际发出的请求体都是文档形态。

        幂等：交易所回报"已是目标状态"类消息时视为成功。
        """
        resolved = MarginMode.from_value(mode)
        if self._is_contract_market(symbol):
            if resolved is MarginMode.SPOT:
                raise GridNotSupported(
                    self.id, "prepare_margin",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                )
            await self._ensure_net_position_mode(symbol)
        elif resolved is MarginMode.SPOT:
            return
        self._require_markets("prepare_margin")
        params = {"marginMode": str(resolved), "lever": int(leverage)}
        try:
            await self._ex.set_leverage(int(leverage), symbol, params)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("prepare_margin", exc)
            if self._is_already_set(translated):
                return
            raise translated from exc

    async def _ensure_net_position_mode(self, symbol: str) -> None:
        """确保合约账户处于单向（net）持仓模式。

        执行层（exbot）只做单向持仓：``reduceOnly`` 平仓与 ``posSide`` 语义都
        依赖 net 模式。双向（long/short）模式下 ``reduceOnly`` 单会被 OKX 拒绝，
        紧急平仓会直接失败，因此必须在 ``prepare_margin`` 阶段拦截（审计 P0-4）。

        **默认只校验不切换**：ccxt 4.5.93 的 ``set_position_mode`` 忽略 symbol，
        是**账户级**开关，静默调用会把用户整个账户从 long_short_mode 改成
        net_mode，影响同账户的其它策略。因此：

        * 先读当前模式（``privateGetAccountConfig``），已是 ``net_mode`` 直接返回；
        * 不一致时默认抛错，要求人工切换；
        * 只有显式设置环境变量 ``OKX_ALLOW_POSITION_MODE_SWITCH=1`` 才自动切换。
        """
        self._require_markets("prepare_margin")
        current = await self._fetch_position_mode()
        if current == "net_mode":
            return
        if not _allow_position_mode_switch():
            raise GridExchangeError(
                self.id,
                "prepare_margin",
                f"账户持仓模式为 {current!r}，执行层要求 net_mode；"
                "请在 OKX 手动切换，或设置 OKX_ALLOW_POSITION_MODE_SWITCH=1 允许自动切换",
                payload={"pos_mode": current},
            )
        set_mode = getattr(self._ex, "set_position_mode", None)
        if not callable(set_mode):
            raise GridExchangeError(
                self.id, "prepare_margin", "ccxt 实例不支持 set_position_mode"
            )
        try:
            await set_mode(False, symbol)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("prepare_margin", exc)
            # 只放行"已是目标状态"语义；"有持仓时不能切换"这类报错必须上抛，
            # 否则会静默停留在双向模式，导致后续 reduceOnly 平仓被拒。
            if not self._is_already_set(translated):
                raise translated from exc

    async def _fetch_position_mode(self) -> Optional[str]:
        """读取账户当前持仓模式（``net_mode`` / ``long_short_mode``）。"""
        getter = getattr(self._ex, "privateGetAccountConfig", None)
        if not callable(getter):
            return None
        try:
            resp = await getter({})
        except Exception as exc:  # noqa: BLE001
            raise self._fail("prepare_margin", exc) from exc
        data = resp.get("data") if isinstance(resp, Mapping) else None
        if isinstance(data, (list, tuple)) and data:
            first = data[0]
            if isinstance(first, Mapping):
                mode = first.get("posMode")
                if mode:
                    return str(mode)
        return None

    @staticmethod
    def _is_already_set(exc: GridExchangeError) -> bool:
        text = f"{exc.message} {exc.payload.get('detail', '')}".lower()
        return any(hint in text for hint in _ALREADY_SET_HINTS)

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """查询 OKX 合约持仓。"""
        self._require_markets("fetch_positions")
        if not hasattr(self._ex, "fetch_positions"):
            raise GridNotSupported(self.id, "fetch_positions", "底层 ccxt 实例不支持 fetch_positions")
        symbols = [symbol] if symbol else None
        try:
            payload = await self._ex.fetch_positions(symbols)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_positions", exc) from exc
        if payload is None:
            return []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_positions", "持仓响应不是数组")
        positions: List[Position] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            pos_symbol = str(entry.get("symbol") or symbol or "")
            if symbol and pos_symbol and pos_symbol != symbol:
                continue
            info = entry.get("info") if isinstance(entry.get("info"), Mapping) else {}
            contracts = decimal_str(first_present(entry, "contracts"))
            if contracts is None:
                contracts = decimal_str(first_present(info, "pos")) or ZERO
            contract_size = decimal_str(first_present(entry, "contractSize")) or Decimal("1")
            raw_mode = first_present(entry, "marginMode") or first_present(info, "mgnMode")
            margin_mode: Optional[MarginMode] = None
            if raw_mode:
                try:
                    margin_mode = MarginMode.from_value(raw_mode)
                except ValueError:
                    margin_mode = None
            raw_mgn_ratio = first_present(entry, "marginRatio")
            if raw_mgn_ratio is None and info:
                raw_mgn_ratio = first_present(info, "mgnRatio")
            margin_ratio = self._ratio_to_pct(raw_mgn_ratio)
            liq_px = decimal_str(first_present(entry, "liquidationPrice"))
            if liq_px is None and info:
                liq_px = decimal_str(first_present(info, "liqPx"))
            notional = decimal_str(first_present(entry, "notional"))
            if notional is None:
                notional = decimal_str(first_present(info, "notionalUsd"))
            entry_price = decimal_str(first_present(entry, "entryPrice"))
            if entry_price is None:
                entry_price = decimal_str(first_present(info, "avgPx"))
            mark_price = decimal_str(first_present(entry, "markPrice"))
            if mark_price is None:
                mark_price = decimal_str(first_present(info, "markPx"))
            unrealized_pnl = decimal_str(first_present(entry, "unrealizedPnl"))
            if unrealized_pnl is None:
                unrealized_pnl = decimal_str(first_present(info, "upl"))
            pos_leverage = decimal_str(first_present(entry, "leverage"))
            if pos_leverage is None:
                pos_leverage = decimal_str(first_present(info, "lever"))
            positions.append(
                Position(
                    symbol=pos_symbol,
                    side=str(first_present(entry, "side") or first_present(info, "posSide") or "net"),
                    contracts=contracts,
                    contract_size=contract_size,
                    notional=notional,
                    entry_price=entry_price,
                    mark_price=mark_price,
                    liquidation_price=liq_px,
                    unrealized_pnl=unrealized_pnl,
                    leverage=pos_leverage,
                    margin_mode=margin_mode,
                    margin_ratio=margin_ratio,
                    raw=dict(entry),
                )
            )
        return positions

    async def fetch_funding_rate(self, symbol: str) -> FundingRate:
        """查询 OKX 永续合约资金费率。"""
        self._require_markets("fetch_funding_rate")
        if not hasattr(self._ex, "fetch_funding_rate"):
            raise GridNotSupported(self.id, "fetch_funding_rate", "底层 ccxt 实例不支持 fetch_funding_rate")
        try:
            data = await self._ex.fetch_funding_rate(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_funding_rate", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "fetch_funding_rate", "资金费率响应不是对象")
        info = data.get("info") if isinstance(data.get("info"), Mapping) else {}
        funding_rate = decimal_str(first_present(data, "fundingRate"))
        if funding_rate is None:
            funding_rate = decimal_str(first_present(info, "fundingRate"))
        next_funding_rate = decimal_str(first_present(data, "nextFundingRate"))
        if next_funding_rate is None:
            next_funding_rate = decimal_str(first_present(info, "nextFundingRate"))
        return FundingRate(
            symbol=str(data.get("symbol") or symbol),
            funding_rate=funding_rate,
            next_funding_rate=next_funding_rate,
            funding_timestamp=coerce_int_ts(
                first_present(data, "fundingTimestamp") or first_present(info, "fundingTime")
            ),
            mark_price=decimal_str(first_present(data, "markPrice")),
            index_price=decimal_str(first_present(data, "indexPrice")),
            raw=dict(data),
        )

    # -- WebSocket --------------------------------------------------------- #

    def supports_ws(self) -> bool:
        """是否具备 WS 能力（同步判定，不发网络请求）。"""
        if not bool(self.supports_ws_flag):
            return False
        try:
            import ccxt.pro as ccxtpro

            return isinstance(self._ex, ccxtpro.Exchange)
        except Exception:  # pragma: no cover - pro 不可用
            return False

    async def watch_ticker(self, symbol: str) -> Ticker:
        """``ccxt.pro.okx.watch_ticker``（一次一条）。不支持时抛 ``GridNotSupported``。"""
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_ticker", "当前实例不支持 WebSocket")
        self._require_markets("watch_ticker")
        try:
            data = await self._ex.watch_ticker(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("watch_ticker", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "watch_ticker", "WS 行情响应不是对象")
        return self._ticker_from_ccxt(data, symbol)

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        """``ccxt.pro.okx.watch_orders``（一次一批）。"""
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_orders", "当前实例不支持 WebSocket")
        self._require_markets("watch_orders")
        try:
            payload = await self._ex.watch_orders(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("watch_orders", exc) from exc
        if payload is None:
            return []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "watch_orders", "WS 订单响应不是数组")
        results: List[OrderResult] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            results.append(
                self._cache_order(
                    self._order_from_payload(entry, operation="watch_orders",
                                             fallback_symbol=symbol,
                                             fallback_side=Side.BUY,
                                             fallback_amount=Decimal("0"))
                )
            )
        return results
