# -*- coding: utf-8 -*-
"""交易所适配器抽象基类与密钥容器。

设计原则
--------

1. **适配器是唯一知道交易所差异的地方**。策略、风控、引擎只依赖本文件的
   :class:`ExchangeAdapter` 与 :mod:`exexec.models` 里的统一数据类。
2. 除标注 ``sync`` 的属性外，**所有方法都是 async**。实现内部只能用
   ``ccxt.async_support`` / ``ccxt.pro``，不允许在事件循环里做同步网络 IO。
3. 适配器必须把所有 ccxt 异常转换成 :class:`GridExchangeError`，并在消息里
   带上交易所名与操作名；**任何路径都不得输出密钥明文**。
4. 适配器不自带重试政治、不做风控判断——那是 engine 的职责。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional

from ..models import (
    Balance,
    Fill,
    FundingRate,
    InterestRecord,
    MarginInfo,
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    Position,
    Side,
    Ticker,
)

if TYPE_CHECKING:  # 仅类型检查，运行期不导入 config，避免循环依赖
    from ..config import ExchangeConfig

__all__ = [
    "Secrets",
    "GridExchangeError",
    "GridAuthError",
    "GridNotSupported",
    "GridOrderRejected",
    "GridRateLimitError",
    "GridNetworkTimeoutError",
    "GridTemporaryNetworkError",
    "GridOrderNotFoundError",
    "GridDuplicateOrderError",
    "ExchangeAdapter",
    "MarginModeMixin",
]


# --------------------------------------------------------------------------- #
# 密钥容器
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Secrets:
    """交易所 API 密钥。

    **不可变**（``frozen=True``）且 ``repr``/``str`` 全字段掩码——这是
    "日志里绝不出现密钥明文"这条硬约束的最后一道防线：即使有人
    ``log.info("%s", secrets)`` 或把它塞进异常，也只会看到 ``***``。

    ``password`` 仅 OKX 需要（API passphrase）；Binance 传 ``None``。
    """

    api_key: str
    secret: str
    password: Optional[str] = None
    sandbox: bool = False
    account_id: str = "default"

    MASK: ClassVar[str] = "***"

    def __repr__(self) -> str:
        return (
            f"Secrets(account_id={self.account_id!r}, api_key={self.MASK}, secret={self.MASK}, "
            f"password={self.MASK if self.password else None}, sandbox={self.sandbox})"
        )

    __str__ = __repr__

    def __bool__(self) -> bool:
        """只有 key 与 secret 都非空才为真（空字符串视作"没有密钥"）。"""
        return bool(self.api_key) and bool(self.secret)


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #

class GridExchangeError(Exception):
    """适配器统一异常基类。

    * ``exchange`` —— 交易所 id（``"okx"`` / ``"binance"``）；
    * ``operation`` —— 出错的方法名（``"create_order"`` 等）；
    * ``payload`` —— 交易所返回的结构化错误（已剔除密钥）。

    消息格式固定为 ``"<exchange>.<operation> 失败: <描述>"``，便于 grep。
    """

    def __init__(self, exchange: str, operation: str, message: str,
                 *, payload: Optional[Dict[str, Any]] = None) -> None:
        self.exchange = exchange
        self.operation = operation
        self.message = message
        self.payload = payload or {}
        super().__init__(f"{exchange}.{operation} 失败: {message}")


class GridAuthError(GridExchangeError):
    """认证/权限问题（密钥错误、权限不足、passphrase 缺失）。"""


class GridNotSupported(GridExchangeError):
    """交易所或 ccxt 不支持该能力。"""


class GridOrderRejected(GridExchangeError):
    """下单被交易所拒绝（含 post-only 被拒）。

    ``payload["reason"]`` 取 ``"post_only"`` 表示是"会立即成交而拒绝 maker"，
    引擎应据此按 ``order.fallback`` 回退普通限价单；其余原因直接上抛。
    """


class GridRateLimitError(GridExchangeError):
    """交易所限频/权重超限错误（HTTP 429 / 418 / OKX 50011 等）。"""


class GridNetworkTimeoutError(GridExchangeError):
    """网络请求超时——订单是否已落地处于未知状态，调用方必须按 ``client_id`` 反查对账。"""


class GridTemporaryNetworkError(GridExchangeError):
    """临时网络抖动或交易所服务短暂不可用（可安全退避重试）。"""


class GridOrderNotFoundError(GridExchangeError):
    """交易所明确返回订单不存在。"""


class GridDuplicateOrderError(GridExchangeError):
    """交易所返回客户端单号重复（如 OKX 51016、Binance -2010 Duplicate order sent / -4116）。

    调用方应据此触发 ``fetch_order_by_client_id`` 幂等反查，而非盲目重发。
    """


# --------------------------------------------------------------------------- #
# 抽象基类
# --------------------------------------------------------------------------- #

class ExchangeAdapter(abc.ABC):
    """现货 / 杠杆 / 合约统一交易所适配器。"""

    #: 交易所 id，小写。子类覆盖。
    id: str = "base"

    #: 类级默认值；每个实例在 ``__init__`` 中独立持有 ``self.supports_ws_flag``，
    #: 禁止在子类中覆写类属性造成多实例相互污染（P2-03）。
    supports_ws_flag: bool = False

    def __init__(self, exchange_cfg: "ExchangeConfig", secrets: Secrets,
                 sandbox: bool = False) -> None:
        self.exchange_cfg = exchange_cfg
        self._secrets = secrets
        self.account_id: str = str(getattr(secrets, "account_id", "default") or "default")
        self.sandbox = bool(sandbox or getattr(secrets, "sandbox", False) or
                            getattr(exchange_cfg, "sandbox", False))
        self.supports_ws_flag: bool = False
        self._markets_loaded = False
        self._precision_cache: Dict[str, MarketPrecision] = {}
        self._ex: Any = None
        self._rate_limiter: Any = None
        self.egress_ip: str = str(getattr(exchange_cfg, "egress_ip", "default") or "default")
        # P0-11: 在基类统一挂载 ccxt/全局日志密钥脱敏过滤器，
        # 确保 Binance / OKX 及所有适配器实例在任何请求发出前已受保护。
        from .common import _attach_secret_log_guard

        _attach_secret_log_guard(None, self._secrets)

    # -- 生命周期 ---------------------------------------------------------- #

    @abc.abstractmethod
    async def load_markets(self) -> None:
        """加载并缓存交易对元数据。**唯一允许联网的初始化步骤**。"""

    @abc.abstractmethod
    async def close(self) -> None:
        """关闭底层连接（``await self._ex.close()``）。

        要求幂等；抛异常不应阻止其它资源的清理（实现里用 ``try/finally``）。
        """

    # -- 元数据 ------------------------------------------------------------ #

    @abc.abstractmethod
    async def market_precision(self, symbol: str) -> MarketPrecision:
        """返回已归一化的交易对精度。"""

    # -- 行情与账户 -------------------------------------------------------- #

    @abc.abstractmethod
    async def fetch_ticker(self, symbol: str) -> Ticker:
        """REST 拉取最新行情（降级路径用）。"""

    @abc.abstractmethod
    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        """返回 ``{currency: Balance}``，``debt`` 填该币种负债（现货为 0）。"""

    # -- 订单 -------------------------------------------------------------- #

    @abc.abstractmethod
    async def create_order(self, req: OrderRequest) -> OrderResult:
        """下单。"""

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
        position_side: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Market 条件止损单（触发后按市价成交）。"""
        raise GridNotSupported(
            self.id,
            "create_stop_market_order",
            f"{self.id} 适配器未实现原生 Stop-Market 条件单",
        )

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
        position_side: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Limit 条件止损限价单（触发后按限价委托）。"""
        raise GridNotSupported(
            self.id,
            "create_stop_limit_order",
            f"{self.id} 适配器未实现原生 Stop-Limit 条件单",
        )

    async def create_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        """提交市价单（执行层紧急平仓的标准契约）。"""
        raise GridNotSupported(
            self.id,
            "create_market_order",
            f"{self.id} 适配器未实现市价单",
        )

    @abc.abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        """撤单。订单已不存在时必须核实终态后幂等返回。"""

    @abc.abstractmethod
    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        """单笔查询。订单不存在抛 :class:`GridOrderNotFoundError` / :class:`GridExchangeError`。"""

    async def fetch_order_by_client_id(
        self,
        client_id: str,
        symbol: str,
    ) -> Optional[OrderResult]:
        """按客户端幂等键 ``client_id`` 反查订单（P0-06）。

        订单不存在时返回 ``None``；默认抛出 :class:`GridNotSupported`，由各交易所适配器实现。
        """
        raise GridNotSupported(
            self.id,
            "fetch_order_by_client_id",
            f"{self.id} 适配器未实现按 client_id 查询订单",
        )

    @abc.abstractmethod
    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        """当前活动挂单（对账三方之一）。必须包含 ``client_id``。"""

    @abc.abstractmethod
    async def fetch_my_trades(
        self,
        symbol: str,
        since: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> List[Fill]:
        """成交流水。``since`` 是毫秒时间戳，``limit`` 限制最大返回条数。``trade_id`` 必须唯一稳定。"""

    # -- 借贷 -------------------------------------------------------------- #

    @abc.abstractmethod
    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        """借入 ``currency``。"""

    @abc.abstractmethod
    async def margin_repay(self, currency: str, amount: Decimal,
                           symbol: Optional[str] = None) -> None:
        """归还 ``currency``。"""

    @abc.abstractmethod
    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        """杠杆账户风险快照。"""

    @abc.abstractmethod
    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        """历史已计利息。"""

    @abc.abstractmethod
    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        """确保账户处于目标保证金模式与杠杆。**幂等**。"""

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """查询合约持仓；现货或未实现时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(self.id, "fetch_positions", "当前适配器未实现合约持仓查询")

    async def fetch_funding_rate(self, symbol: str) -> FundingRate:
        """查询永续合约当前资金费率；现货或未实现时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(self.id, "fetch_funding_rate", "当前适配器未实现资金费率查询")

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        *,
        limit: int = 30,
    ) -> List[FundingRate]:
        """查询永续合约历史资金费率序列（默认安全回退为单点 fetch_funding_rate）。"""
        latest = await self.fetch_funding_rate(symbol)
        return [latest]

    async def fetch_funding_payments(
        self,
        symbol: Optional[str] = None,
        *,
        since_ms: Optional[int] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """拉取账户永续合约资金费率实际结算流水（默认返回空列表）。"""
        return []

    # -- WebSocket --------------------------------------------------------- #

    @abc.abstractmethod
    async def watch_ticker(self, symbol: str) -> Ticker:
        """``ccxt.pro`` 行情推送（一次一条）。不支持时抛 :class:`GridNotSupported`。"""

    async def watch_book_ticker(self, symbol: str) -> Ticker:
        """``ccxt.pro`` 真实 L1 最优买卖盘（BBO）推送。不支持时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(
            self.id,
            "watch_book_ticker",
            f"{self.id} 适配器未实现 watch_book_ticker",
        )

    @abc.abstractmethod
    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        """``ccxt.pro`` 订单推送（一次一批）。不支持时抛 :class:`GridNotSupported`。"""

    async def watch_my_trades(self, symbol: str) -> List[Fill]:
        """``ccxt.pro`` 私有成交回报推送（一次一批）。不支持时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(
            self.id,
            "watch_my_trades",
            f"{self.id} 适配器未实现 watch_my_trades",
        )

    def supports_ws(self) -> bool:
        """是否具备 WS 能力（同步判定，不发网络请求）。"""
        return bool(self.supports_ws_flag)


class MarginModeMixin:
    """可选的辅助混入：把 ``margin_mode`` 暴露为只读属性。"""

    _margin_mode: MarginMode = MarginMode.SPOT

    @property
    def margin_mode(self) -> MarginMode:
        return self._margin_mode
