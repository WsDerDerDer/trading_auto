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

调用方（engine/runner.py）在每个下单路径上的强制顺序::

    risk.check_new_level(ctx) -> allow?
      -> plan.next_action(...)
      -> common.check_min_notional / quantize
      -> adapter.create_order(OrderRequest)
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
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
    "ExchangeAdapter",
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

    MASK: ClassVar[str] = "***"

    def __repr__(self) -> str:
        return (
            f"Secrets(api_key={self.MASK}, secret={self.MASK}, "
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
    **实现时必须用** :func:`Secrets` 的掩码语义，绝不把 api key/secret 拼进消息。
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
    """交易所或 ccxt 不支持该能力。

    典型场景：对 OKX 调用 ccxt 的 ``borrow_isolated_margin``（``NotSupported`` 桩），
    或对仅有现货的账户调用 cross margin。下游必须据此走降级路径。
    """


class GridOrderRejected(GridExchangeError):
    """下单被交易所拒绝（含 post-only 被拒）。

    ``payload["reason"]`` 取 ``"post_only"`` 表示是"会立即成交而拒绝 maker"，
    引擎应据此按 ``order.fallback`` 回退普通限价单；其余原因直接上抛。
    """


# --------------------------------------------------------------------------- #
# 抽象基类
# --------------------------------------------------------------------------- #

class ExchangeAdapter(abc.ABC):
    """现货 / 杠杆现货交易所适配器。

    子类必须提供：

    * 类属性 ``id``（``"okx"`` / ``"binance"``）；
    * 实例属性 ``margin_mode``（构造时按 ``exchange_cfg`` 设定，见
      :attr:`margin_mode`）；
    * 实现全部 :func:`abc.abstractmethod`。

    构造签名固定为 ``(exchange_cfg, secrets, sandbox)``：``exchange_cfg`` 是
    :class:`exexec.config.ExchangeConfig`，``secrets`` 是 :class:`Secrets`，
    ``sandbox`` 覆盖配置里的 sandbox（便于测试）。构造函数**不得联网**：
    ``load_markets()`` 必须由调用方显式触发，这样 ``check`` 才能完全离线。
    """

    #: 交易所 id，小写。子类覆盖。
    id: str = "base"

    #: 是否支持 WebSocket（``watch_ticker`` / ``watch_orders``）。
    #: 子类在构造后按 ``isinstance(self._ex, ccxt.pro.Exchange)`` 设定。
    supports_ws_flag: bool = False

    def __init__(self, exchange_cfg: "ExchangeConfig", secrets: Secrets,
                 sandbox: bool = False) -> None:
        self.exchange_cfg = exchange_cfg
        self._secrets = secrets
        self.sandbox = bool(sandbox or getattr(secrets, "sandbox", False) or
                            getattr(exchange_cfg, "sandbox", False))
        self._markets_loaded = False
        self._precision_cache: Dict[str, MarketPrecision] = {}
        # 底层 ccxt 实例。子类构造时赋值；类型是 ccxt.async_support.Exchange
        # 或 ccxt.pro.Exchange。本基类不导入具体类，保持可离线 import。
        self._ex: Any = None

    # -- 生命周期 ---------------------------------------------------------- #

    @abc.abstractmethod
    async def load_markets(self) -> None:
        """加载并缓存交易对元数据。**唯一允许联网的初始化步骤**。

        要求：``self._ex.load_markets()`` 之后填充 ``_precision_cache``（或惰性
        在 :meth:`market_precision` 里填充）。幂等：重复调用不得重复拉取。
        """

    @abc.abstractmethod
    async def close(self) -> None:
        """关闭底层连接（``await self._ex.close()``）。

        要求幂等；抛异常不应阻止其它资源的清理（实现里用 ``try/finally``）。
        """

    # -- 元数据 ------------------------------------------------------------ #

    @abc.abstractmethod
    async def market_precision(self, symbol: str) -> MarketPrecision:
        """返回已归一化的交易对精度。

        实现要求：

        * 从 ``self._ex.market(symbol)`` 取 ``precision['amount']`` 与
          ``precision['price']``（实测 OKX/Binance 均 ``precisionMode == 4``
          即 TICK_SIZE，这两个值**就是 step/tick**，不是小数位数）；
        * 用 ``Decimal(str(x))`` 转换，禁止 ``Decimal(float)``；
        * ``min_notional`` 取 ``limits.cost.min``；**实测 OKX BTC/USDT 该值为
          None**，此时允许用 ``limits.amount.min * 当前价`` 兜底，但必须在
          ``MarketPrecision`` 之外记一条 warn 事件；不得编造具体数值；
        * ``min_amount`` 取 ``limits.amount.min``（OKX ``minSz`` / Binance
          ``LOT_SIZE.minQty``），缺失留 ``None``。策略层 ``build_plan`` 用它
          在建格时拦住"数量低于最小下单量"的格，不要只在下单时校验；
        * 未 ``load_markets`` 时抛 ``GridExchangeError``（不要偷偷联网）。
        """

    # -- 行情与账户 -------------------------------------------------------- #

    @abc.abstractmethod
    async def fetch_ticker(self, symbol: str) -> Ticker:
        """REST 拉取最新行情（降级路径用）。"""

    @abc.abstractmethod
    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        """返回 ``{currency: Balance}``，``debt`` 填该币种负债（现货为 0）。

        OKX 必须用 ``params={'type': 'margin'}``（杠杆账户）或 ``'trading'``；
        Binance 用 ``params={'type': 'margin'}`` / ``{'marginMode': 'isolated'}``。
        ccxt 的 balance 结构里**没有** debt 字段，必须从 ``info`` 的
        ``liab``/``crossLiab``/``isoLiab`` 自行填（见 notes）。
        """

    # -- 订单 -------------------------------------------------------------- #

    @abc.abstractmethod
    async def create_order(self, req: OrderRequest) -> OrderResult:
        """下单。

        实现要求（两边一致）：

        * ``req.qty`` / ``req.price`` 已经是量化后的值；适配器仍需用
          ``amount_to_precision`` / ``price_to_precision`` 再保险一次。
        * ``req.post_only`` -> OKX ``params={'ordType': 'post_only'}``（覆盖
          ccxt 的默认分支），Binance ``params={'timeInForce': 'GTX'}``。
        * ``req.margin`` -> OKX 订单必须带 ``tdMode``（``isolated``/``cross``，
          现货为 ``cash``）；Binance 必须带 ``marginMode``/``isIsolated``。
        * ``req.client_id`` -> ``params={'clientOrderId': ...}``（OKX 的
          ``clOrdId`` 由 ccxt 映射；Binance 是 ``newClientOrderId``）。
        * post-only 被拒必须抛 :class:`GridOrderRejected` 且
          ``payload["reason"] == "post_only"``：OKX 常见 ``sCode`` 51019/51020
          一类，Binance 是 ``-5022`` / ``OrderImmediatelyFillable``
          （实测 ccxt 把 ``-5022`` 映射为 ``OrderNotFillable``）。
          另有一类**不抛异常**的拒单形态（OKX：受理成功后订单被撤销），
          适配器要靠返回值识别——若交易所的撤销是异步落地的，允许在该所
          路径上做一次短复查（见 ``OkxAdapter._confirm_post_only_canceled``）。
        * 返回的 ``OrderResult.status`` 必须经 ``OrderStatus.from_ccxt`` 映射。
        """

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
        """提交交易所原生 Stop-Market 条件止损单（触发后按市价成交）。

        默认抛出 :class:`GridNotSupported`，由支持原生条件单的适配器（OKX / Binance /
        BacktestExchangeAdapter）覆写实现。
        """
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
    ) -> OrderResult:
        """提交交易所原生 Stop-Limit 条件止损限价单（触发后按限价委托）。

        默认抛出 :class:`GridNotSupported`，由支持原生条件限价单的适配器覆写实现。
        """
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
    ) -> OrderResult:
        """提交市价单（执行层紧急平仓的标准契约）。

        **所有适配器都必须实现本方法**：``AdapterBackend.close_position_market``
        直接调用它，回测适配器也必须实现才能端到端验证执行路径。
        默认抛出 :class:`GridNotSupported`，未实现的适配器会在紧急平仓时明确失败
        而不是静默留下裸仓。
        """
        raise GridNotSupported(
            self.id,
            "create_market_order",
            f"{self.id} 适配器未实现市价单",
        )

    @abc.abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        """撤单。订单已不存在时必须**幂等成功**（返回 ``status=canceled`` 或
        ``closed``），不得抛异常——对账流程依赖这一点。"""

    @abc.abstractmethod
    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        """单笔查询。订单不存在抛 :class:`GridExchangeError`（区别于撤单）。"""

    @abc.abstractmethod
    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        """当前活动挂单（对账三方之一）。必须包含 ``client_id``。"""

    @abc.abstractmethod
    async def fetch_my_trades(self, symbol: str,
                              since: Optional[int] = None) -> List[Fill]:
        """成交流水。``since`` 是毫秒时间戳。``trade_id`` 必须唯一稳定。"""

    # -- 借贷 -------------------------------------------------------------- #

    @abc.abstractmethod
    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        """借入 ``currency``。**真借币杠杆的核心动作**。

        实现分派：

        * **OKX**：绝不可调用 ``self._ex.borrow_isolated_margin``——ccxt 4.5.x
          里该方法解析到 ``BaseExchange``，直接 ``raise NotSupported``
          （已实测：``defined in BaseExchange``）。必须直调原生：
          ``await self._ex.private_post_account_quick_margin_borrow_repay({
              'instId': market['id'], 'ccy': currency, 'side': 'borrow',
              'amt': str(amount)})``。
          OKX 的 quick-margin 是**逐币种**记账，``instId`` 只用于标识交易对。
        * **Binance**：isolated -> ``await self._ex.borrow_isolated_margin(
          symbol, currency, float(amount))``；cross ->
          ``await self._ex.borrow_cross_margin(currency, float(amount))``。
          （ccxt 签名要求 ``float``；调用点集中在本方法内转换，外部仍是 Decimal。）

        ``amount <= 0`` 直接返回（幂等 no-op）。
        """

    @abc.abstractmethod
    async def margin_repay(self, currency: str, amount: Decimal,
                           symbol: Optional[str] = None) -> None:
        """归还 ``currency``。

        分派同 :meth:`margin_borrow`，OKX 用同一端点 ``side='repay'``；
        Binance isolated -> ``repay_isolated_margin``，cross ->
        ``repay_cross_margin``。``amount <= 0`` 为 no-op。
        """

    @abc.abstractmethod
    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        """杠杆账户风险快照。

        实现要求：

        * ``margin_ratio`` 必须**归一化为百分比数值**（150 表示 150%）；
        * 拿不到 ``liquidation_price`` 时留 ``None``（现货杠杆通常拿不到，
          **不许编造**）；
        * ``debt_base`` / ``debt_quote`` 取交易对两币种负债；
        * ``raw`` 保留交易所原始响应。
        """

    @abc.abstractmethod
    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        """历史已计利息。

        OKX 用 ``private_get_account_quick_margin_borrow_repay_history``
        （参数 ``{'instId': ..., 'ccy': ...}``）；Binance 用 ccxt 的
        ``fetch_borrow_interest(code, symbol)``。

        累计利息必须**累加 ``InterestRecord.amount``**，不要用 ``rate`` 反推
        （两家交易所的 rate 周期不同：OKX 按小时、Binance 按日）。
        """

    @abc.abstractmethod
    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        """确保账户处于目标保证金模式与杠杆。**幂等**。

        实现要求：

        * ``mode == SPOT`` 直接返回（不调用任何设置接口）；
        * OKX：``set_leverage(leverage, symbol, params={'marginMode': mode,
          'lever': leverage})``。注意 ccxt 的 ``okx.set_margin_mode`` 实际调用的是
          ``/account/set-leverage``（已实测源码），因此**只需一次调用**；
        * Binance：``set_margin_mode(mode, symbol)`` +
          ``set_leverage(leverage, symbol, params={'marginMode': mode})``；
          交易所已在目标模式时的 "no need to change" 类错误必须吞掉
          （转换为成功），其它错误照抛。
        """

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """查询合约持仓；现货或未实现时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(self.id, "fetch_positions", "当前适配器未实现合约持仓查询")

    async def fetch_funding_rate(self, symbol: str) -> FundingRate:
        """查询永续合约当前资金费率；现货或未实现时抛 :class:`GridNotSupported`。"""
        raise GridNotSupported(self.id, "fetch_funding_rate", "当前适配器未实现资金费率查询")

    # -- WebSocket --------------------------------------------------------- #

    @abc.abstractmethod
    async def watch_ticker(self, symbol: str) -> Ticker:
        """``ccxt.pro`` 行情推送（一次一条）。不支持时抛
        :class:`GridNotSupported`，由 runner 降级为 REST 轮询。"""

    @abc.abstractmethod
    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        """``ccxt.pro`` 订单推送（一次一批）。不支持时抛
        :class:`GridNotSupported`。"""

    def supports_ws(self) -> bool:
        """是否具备 WS 能力（同步判定，不发网络请求）。

        默认返回 :attr:`supports_ws_flag`；子类可覆写为
        ``isinstance(self._ex, ccxt.pro.Exchange)`` 的更精确判断。
        """
        return bool(self.supports_ws_flag)


class MarginModeMixin:
    """可选的辅助混入：把 ``margin_mode`` 暴露为只读属性。

    适配器构造时按 ``exchange_cfg.margin_mode`` 设定 ``self._margin_mode``，
    本混入提供只读访问。**不强制**继承——基类的抽象契约只要求实例上存在
    ``margin_mode`` 属性。
    """

    _margin_mode: MarginMode = MarginMode.SPOT

    @property
    def margin_mode(self) -> MarginMode:
        return self._margin_mode
