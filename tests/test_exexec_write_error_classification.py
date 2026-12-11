# -*- coding: utf-8 -*-
"""Wave 1A Module 1 (§3.1.1) 验收测试：写操作网络异常精确归类。"""

from __future__ import annotations

import asyncio
import http.client

import pytest

from exexec.exchanges.base import (
    GridNetworkTimeoutError,
    GridTemporaryNetworkError,
)
from exexec.exchanges.common import (
    _ORDER_WRITE_OPERATIONS,
    _PRE_SEND_CONNECT_MARKERS,
    _is_order_write_operation,
    translate_error,
)


class _FakeCcxtNetworkError(Exception):
    pass


_FakeCcxtNetworkError.__name__ = "NetworkError"


class _FakeCcxtExchangeNotAvailable(_FakeCcxtNetworkError):
    pass


_FakeCcxtExchangeNotAvailable.__name__ = "ExchangeNotAvailable"


class _FakeCcxtOnMaintenance(_FakeCcxtExchangeNotAvailable):
    pass


_FakeCcxtOnMaintenance.__name__ = "OnMaintenance"


class _FakeCcxtRequestTimeout(_FakeCcxtNetworkError):
    pass


_FakeCcxtRequestTimeout.__name__ = "RequestTimeout"


@pytest.mark.parametrize(
    "operation",
    [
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
        "create_custom_algo_order",
        "close_position_limit",
    ],
)
def test_is_order_write_operation_true_for_writes(operation: str) -> None:
    assert _is_order_write_operation(operation) is True


@pytest.mark.parametrize(
    "operation",
    [
        "fetch_positions",
        "fetch_order",
        "fetch_balance",
        "fetch_ticker",
        "cancel_order",
        "op",
        "",
    ],
)
def test_is_order_write_operation_false_for_reads(operation: str) -> None:
    assert _is_order_write_operation(operation) is False


@pytest.mark.parametrize(
    "operation",
    [
        "create_order",
        "create_stop_market_order",
        "create_stop_limit_order",
        "create_market_order",
        "close_position_market",
        "place_order",
    ],
)
@pytest.mark.parametrize(
    "exc",
    [
        ConnectionResetError("Connection reset by peer"),
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        BrokenPipeError("Broken pipe"),
        _FakeCcxtNetworkError("binance POST /fapi/v1/order ConnectionResetError: Connection reset by peer"),
        _FakeCcxtNetworkError("okx RemoteDisconnected: remote end closed connection"),
        _FakeCcxtExchangeNotAvailable("502 Bad Gateway"),
    ],
)
def test_write_ops_post_send_network_errors_become_timeout_outcome_unknown(
    operation: str, exc: BaseException
) -> None:
    translated = translate_error(exc, "binance", operation)
    assert isinstance(translated, GridNetworkTimeoutError)
    assert translated.payload.get("outcome_unknown") is True
    assert translated.payload.get("reason") == "network_outcome_unknown"


@pytest.mark.parametrize(
    "operation",
    ["create_order", "create_stop_market_order", "close_position_market"],
)
@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("read timed out"),
        asyncio.TimeoutError("request timed out"),
        _FakeCcxtRequestTimeout("Request timed out"),
    ],
)
def test_write_ops_timeout_sets_outcome_unknown_true(
    operation: str, exc: BaseException
) -> None:
    translated = translate_error(exc, "okx", operation)
    assert isinstance(translated, GridNetworkTimeoutError)
    assert translated.payload.get("outcome_unknown") is True
    assert translated.payload.get("reason") == "timeout"


@pytest.mark.parametrize(
    "operation",
    [
        "create_order",
        "create_stop_market_order",
        "create_stop_limit_order",
        "create_market_order",
    ],
)
@pytest.mark.parametrize(
    "exc",
    [
        ConnectionRefusedError("Connection refused"),
        _FakeCcxtNetworkError("Cannot connect to host fapi.binance.com:443"),
        _FakeCcxtNetworkError("Temporary failure in name resolution"),
        _FakeCcxtNetworkError("Name or service not known"),
        _FakeCcxtNetworkError("nodename nor servname provided, or not known"),
        _FakeCcxtNetworkError("Network is unreachable"),
        _FakeCcxtNetworkError("getaddrinfo failed"),
        _FakeCcxtOnMaintenance("Exchange is currently under maintenance"),
    ],
)
def test_write_ops_pre_send_connect_or_maintenance_remain_temporary_network_error(
    operation: str, exc: BaseException
) -> None:
    translated = translate_error(exc, "binance", operation)
    assert isinstance(translated, GridTemporaryNetworkError)
    assert not isinstance(translated, GridNetworkTimeoutError)
    assert translated.payload.get("outcome_unknown") is False


@pytest.mark.parametrize(
    "operation",
    ["fetch_positions", "fetch_order", "fetch_balance", "fetch_ticker"],
)
@pytest.mark.parametrize(
    "exc",
    [
        _FakeCcxtNetworkError("Connection reset by peer"),
        ConnectionResetError("Connection reset by peer"),
        http.client.RemoteDisconnected("Remote end closed connection"),
        _FakeCcxtExchangeNotAvailable("503 Service Unavailable"),
    ],
)
def test_read_ops_network_error_remains_temporary_network_error(
    operation: str, exc: BaseException
) -> None:
    translated = translate_error(exc, "okx", operation)
    assert isinstance(translated, GridTemporaryNetworkError)
    assert not isinstance(translated, GridNetworkTimeoutError)
    assert translated.payload.get("outcome_unknown") is False


def test_write_ops_and_markers_constants_present() -> None:
    assert "create_order" in _ORDER_WRITE_OPERATIONS
    assert "create_stop_market_order" in _ORDER_WRITE_OPERATIONS
    assert "close_position_market" in _ORDER_WRITE_OPERATIONS
    assert "connection refused" in _PRE_SEND_CONNECT_MARKERS
    assert "cannot connect to host" in _PRE_SEND_CONNECT_MARKERS
