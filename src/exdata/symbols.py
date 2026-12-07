# -*- coding: utf-8 -*-
"""标的解析：把各种写法归一成 (exchange, market_type, canonical_symbol)。

**核心原则：解析结果必须由真实标的目录验证，不能靠字符串猜。**
早期版本按 _QUOTES 顺序做后缀匹配，结果 `ARBUSD` 被拆成 `AR`+`...`、
`ONTUSD` 被拆成 `ON`+`TUSD`，静默解析到另一个币（实测 ARB 与 AR 价差 20 倍）。
现在改成：**列举所有可能的拆分候选，逐个拿去目录里核对，只有真实存在的才采纳**。

支持的输入形态：
  BTCUSDT              -> binance futures  BTC/USDT:USDT   （默认合约）
  BTC-USDT             -> binance spot     BTC/USDT       （除非显式指定 exchange）
  BTC/USDT:USDT        -> binance swap     BTC/USDT:USDT
  BTC-USDT-SWAP        -> okx swap         BTC-USDT-SWAP  （写法自带场所，覆盖参数）

默认是合约：这个项目的全部任务都是合约，让 agent 少写一个参数比让它猜错市场更安全。
"""
import re

from . import errors

EXCHANGES = ("binance", "okx")
MARKET_TYPES = ("futures", "spot")

# 作为"计价资产后缀"来尝试的候选项。顺序只影响候选的尝试优先级，不影响正确性
# （因为每个候选都会被目录验证）。
_QUOTE_SUFFIXES = ("USDT", "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USD", "BTC", "ETH",
                   "EUR", "TRY", "BRL", "PLN", "AUD", "AED", "JPY", "GBP", "BIDR", "IDRT")


def split_candidates(text):
    """列出 (base, quote) 的所有可能拆分，按 quote 长度降序（长后缀更具体）。

    不做"选一个"的决定——调用方必须用真实目录验证。
    """
    t = text.strip().upper()
    # ccxt 统一写法 BTC/USDT:USDT —— 冒号后是结算资产，base/quote 只看前半
    if ":" in t:
        t = t.split(":", 1)[0]
    for sep in ("/", "_"):
        t = t.replace(sep, "-")
    out = []
    if "-" in t:
        parts = [p for p in t.split("-") if p]
        if len(parts) >= 2 and parts[0] and parts[1]:
            out.append((parts[0], parts[1]))
        return out

    for q in sorted(set(_QUOTE_SUFFIXES), key=len, reverse=True):
        if t.endswith(q) and len(t) > len(q):
            cand = (t[: -len(q)], q)
            if cand not in out:
                out.append(cand)
    return out


def _binance_futures_symbol(base, quote):
    return "%s/%s:%s" % (base, quote, quote)


def _okx_swap_symbol(base, quote):
    return "%s-%s-SWAP" % (base, quote)


def _okx_spot_symbol(base, quote):
    return "%s-%s" % (base, quote)


def normalize_params(symbol, exchange="binance", market_type="futures"):
    """只校验 exchange / market_type 并规范化，**不解析标的**。

    返回 (exchange, market_type, raw_symbol)。真正的标的解析交给 exchanges.find_instrument，
    因为它能查真实目录。
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise errors.bad_argument("symbol 不能为空", hint='示例："BTCUSDT" 或 "BTC-USDT-SWAP"')
    exch = (exchange or "binance").strip().lower()
    if exch not in EXCHANGES:
        raise errors.bad_argument("exchange 只能是 %s" % (" / ".join(EXCHANGES),),
                                  hint="默认 binance。")
    mtype = (market_type or "futures").strip().lower()
    if mtype not in MARKET_TYPES:
        raise errors.bad_argument("market_type 只能是 futures / spot",
                                  hint="默认 futures（永续合约）。")
    raw = symbol.strip()
    upper = raw.upper()

    # 写法自带场所：OKX 合约后缀 / 交割日期后缀
    if re.search(r"-(SWAP|\d{6})$", upper):
        return "okx", "futures", upper
    # ccxt 统一写法带 settle：只有合约才有这种写法
    if ":" in upper:
        return exch, "futures", upper
    # 连字符写法 + 显式指定 okx：可能是 okx 现货或合约
    if exch == "okx":
        return "okx", mtype, upper
    return exch, mtype, upper


def to_native(exchange, symbol):
    """canonical symbol -> 交易所原生代码。"""
    if exchange == "binance":
        return symbol.replace("/", "").split(":")[0].upper()
    return symbol.upper()


def display_symbol(exchange, market_type, base, quote, settle=None, contract_type=None):
    """按各所惯例拼出展示用 symbol（仅供展示，不代表唯一寻址）。"""
    if exchange == "binance":
        if market_type == "spot":
            return "%s/%s" % (base, quote)
        return "%s/%s:%s" % (base, quote, settle or quote)
    return _okx_swap_symbol(base, quote) if market_type == "futures" else _okx_spot_symbol(base, quote)


def legacy_normalize(symbol, exchange="binance", market_type="futures"):
    """旧接口保留（单测用）：返回第一个候选的 canonical 写法，**不做目录验证**。

    新代码请不要用这个——它正是"静默换标的"的来源。用 normalize_params + find_instrument。
    """
    exch, mtype, raw = normalize_params(symbol, exchange, market_type)
    cands = split_candidates(raw)
    if not cands:
        raise errors.bad_argument(
            "无法解析交易对 %r" % (symbol,),
            hint='可写 "BTCUSDT"、"BTC/USDT"、"BTC/USDT:USDT"（合约）或 "BTC-USDT-SWAP"（OKX）。',
        )
    base, quote = cands[0]
    if exch == "okx":
        sym = _okx_swap_symbol(base, quote) if mtype == "futures" else _okx_spot_symbol(base, quote)
    elif mtype == "spot":
        sym = "%s/%s" % (base, quote)
    else:
        sym = _binance_futures_symbol(base, quote)
    return exch, mtype, sym, sym
