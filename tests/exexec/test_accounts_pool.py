# -*- coding: utf-8 -*-
"""Wave 1 多账号底座（P2-03）离线回归测试（无 ccxt 依赖）。"""

from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path
import stat
from typing import Any, Dict, List

import pytest

from exexec.accounts import AccountProfile, AccountRegistry, SecretProvider
from exexec.config import ConfigError
from exexec.exchanges import (
    AdapterPool,
    BinanceAdapter,
    DualLayerRateLimiter,
    OkxAdapter,
    Secrets,
)
from exexec.exchanges.base import ExchangeAdapter, GridExchangeError
from exexec.models import MarginMode


def _run(coro):
    return asyncio.run(coro)


class _DummyAdapter(ExchangeAdapter):
    """离线测试用极简适配器。"""

    id = "dummy"

    def __init__(self, exchange_cfg: Any, secrets: Secrets, sandbox: bool = False) -> None:
        super().__init__(exchange_cfg, secrets, sandbox)
        self.closed = False

    async def load_markets(self) -> None:
        self._markets_loaded = True

    async def close(self) -> None:
        self.closed = True

    async def market_precision(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_ticker(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_balance(self, currency=None):  # pragma: no cover
        raise NotImplementedError

    async def create_order(self, req):  # pragma: no cover
        raise NotImplementedError

    async def cancel_order(self, order_id: str, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_order(self, order_id: str, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_open_orders(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_my_trades(self, symbol: str, since=None, limit=None):  # pragma: no cover
        raise NotImplementedError

    async def margin_borrow(self, currency: str, amount, symbol=None):  # pragma: no cover
        raise NotImplementedError

    async def margin_repay(self, currency: str, amount, symbol=None):  # pragma: no cover
        raise NotImplementedError

    async def fetch_margin_info(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def fetch_borrow_interest(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def prepare_margin(self, symbol: str, mode: MarginMode, leverage: int):  # pragma: no cover
        raise NotImplementedError

    async def watch_ticker(self, symbol: str):  # pragma: no cover
        raise NotImplementedError

    async def watch_orders(self, symbol: str):  # pragma: no cover
        raise NotImplementedError


def test_secret_provider_does_not_pollute_os_environ_and_checks_permissions(tmp_path: Path):
    env_file = tmp_path / "bn_sub.env"
    env_file.write_text(
        "BN_SUB_API_KEY=secret_key_val\nBN_SUB_API_SECRET=secret_sec_val\n",
        encoding="utf-8",
    )
    # 权限过宽（0644）时 strict_permissions=True 必须拒绝
    if os.name == "posix":
        os.chmod(env_file, 0o644)
        provider_strict = SecretProvider(base_dir=tmp_path, strict_permissions=True, environ={})
        profile = AccountProfile(
            account_id="bn_sub",
            exchange="binance",
            environment="sandbox",
            env_file="bn_sub.env",
            api_key_env="BN_SUB_API_KEY",
            secret_env="BN_SUB_API_SECRET",
            client_id_prefix="bns",
        )
        with pytest.raises(ConfigError):
            provider_strict.get_secrets(profile)

        # 修复权限为 0600 后可正常加载，且绝不污染 os.environ
        os.chmod(env_file, 0o600)
        os.environ.pop("BN_SUB_API_KEY", None)
        os.environ.pop("BN_SUB_API_SECRET", None)
        sec = provider_strict.get_secrets(profile)
        assert sec.api_key == "secret_key_val"
        assert sec.secret == "secret_sec_val"
        assert sec.account_id == "bn_sub"
        assert sec.sandbox is True
        assert "BN_SUB_API_KEY" not in os.environ
        assert "BN_SUB_API_SECRET" not in os.environ
        # repr 掩码且带 account_id
        rep = repr(sec)
        assert "secret_key_val" not in rep
        assert "secret_sec_val" not in rep
        assert "bn_sub" in rep


def test_account_registry_loads_yaml_and_enforces_uniqueness(tmp_path: Path):
    yaml_path = tmp_path / "accounts.yaml"
    yaml_path.write_text(
        """
accounts:
  bn_trend:
    exchange: binance
    environment: live
    api_key_env: BN_TREND_KEY
    secret_env: BN_TREND_SEC
    margin_mode: isolated
    allow_position_mode_switch: false
    recv_window_ms: 5000
    timeout_ms: 10000
    client_id_prefix: bnt
    egress_ip: "1.2.3.4"
  okx_mr:
    exchange: okx
    environment: sandbox
    api_key_env: OKX_MR_KEY
    secret_env: OKX_MR_SEC
    password_env: OKX_MR_PASS
    margin_mode: cross
    allow_position_mode_switch: true
    client_id_prefix: oxm
    egress_ip: "1.2.3.4"
""",
        encoding="utf-8",
    )
    registry = AccountRegistry.from_yaml(yaml_path)
    assert len(registry) == 2
    assert "bn_trend" in registry and "okx_mr" in registry
    p1 = registry.get("bn_trend")
    p2 = registry.get("okx_mr")
    assert p1.sandbox is False and p2.sandbox is True
    assert p2.allow_position_mode_switch is True

    # client_id_prefix 冲突必须报错
    with pytest.raises(ConfigError):
        AccountRegistry.from_dict(
            {
                "accounts": {
                    "acc1": {"exchange": "binance", "client_id_prefix": "dup"},
                    "acc2": {"exchange": "okx", "client_id_prefix": "DUP"},
                }
            }
        )


def test_adapter_pool_caching_and_strict_sandbox_guard(tmp_path: Path):
    registry = AccountRegistry.from_dict(
        {
            "accounts": {
                "bn_live": {
                    "exchange": "binance",
                    "environment": "live",
                    "api_key_env": "BN_LIVE_K",
                    "secret_env": "BN_LIVE_S",
                    "client_id_prefix": "bnl",
                },
                "okx_demo": {
                    "exchange": "okx",
                    "environment": "sandbox",
                    "api_key_env": "OKX_DEMO_K",
                    "secret_env": "OKX_DEMO_S",
                    "password_env": "OKX_DEMO_P",
                    "client_id_prefix": "oxd",
                },
            }
        }
    )
    provider = SecretProvider(
        base_dir=tmp_path,
        environ={
            "BN_LIVE_K": "k1",
            "BN_LIVE_S": "s1",
            "OKX_DEMO_K": "k2",
            "OKX_DEMO_S": "s2",
            "OKX_DEMO_P": "p2",
        },
    )
    created: List[tuple] = []

    def factory(profile, secrets, sandbox):
        created.append((profile.account_id, secrets.account_id, sandbox))
        return _DummyAdapter(profile, secrets, sandbox)

    pool = AdapterPool(registry, provider, adapter_factory=factory)

    # 防串台：live 账号传入 expect_sandbox=True 必须拒启
    with pytest.raises(ConfigError):
        pool.get_adapter("bn_live", expect_sandbox=True)

    # 防串台：sandbox 账号传入 expect_sandbox=False 必须拒启
    with pytest.raises(ConfigError):
        pool.get_adapter("okx_demo", expect_sandbox=False)

    # 同一 (account_id, default_type) 复用缓存；不同 default_type 或不同 account_id 隔离
    a1 = pool.get_adapter("bn_live", expect_sandbox=False, default_type="future")
    a1_again = pool.get_adapter("bn_live", expect_sandbox=False, default_type="future")
    a1_spot = pool.get_adapter("bn_live", expect_sandbox=False, default_type="spot")
    a2 = pool.get_adapter("okx_demo", expect_sandbox=True, default_type="swap")

    assert a1 is a1_again
    assert a1 is not a1_spot
    assert a1 is not a2
    assert len(created) == 3

    _run(pool.close_all())
    assert a1.closed and a1_spot.closed and a2.closed
    assert pool.cached_keys() == []


def test_dual_layer_rate_limiter_ip_shared_and_account_isolated():
    now = [100.0]
    limiter = DualLayerRateLimiter(
        ip_capacity=10.0,
        ip_refill_per_sec=2.0,
        account_order_capacity=2.0,
        account_order_refill_per_sec=1.0,
        clock=lambda: now[0],
    )

    # 账号 A 和 B 共享同一 (binance, 1.2.3.4) IP 权重桶
    b_ip_1 = limiter.get_ip_bucket("binance", "1.2.3.4")
    b_ip_2 = limiter.get_ip_bucket("binance", "1.2.3.4")
    assert b_ip_1 is b_ip_2

    # 但账号下单桶相互独立
    b_acc_a = limiter.get_account_bucket("acc_a")
    b_acc_b = limiter.get_account_bucket("acc_b")
    assert b_acc_a is not b_acc_b

    # acc_a 消耗完自身下单桶（capacity=2）后需要等待，但 acc_b 仍可零等待下单
    w1 = _run(limiter.acquire_order("acc_a", "binance", egress_ip="1.2.3.4", weight=1.0, sleep=False))
    w2 = _run(limiter.acquire_order("acc_a", "binance", egress_ip="1.2.3.4", weight=1.0, sleep=False))
    w3 = _run(limiter.acquire_order("acc_a", "binance", egress_ip="1.2.3.4", weight=1.0, sleep=False))
    wb = _run(limiter.acquire_order("acc_b", "binance", egress_ip="1.2.3.4", weight=1.0, sleep=False))
    assert w1 == 0.0 and w2 == 0.0 and w3 > 0.0
    assert wb == 0.0

    # 上报高已用权重触发动态降速
    base_rate = b_ip_1.refill_per_sec
    limiter.report_used_weight("binance", 950, limit=1000, egress_ip="1.2.3.4")
    assert b_ip_1.refill_per_sec < base_rate


def test_supports_ws_flag_instance_isolation_and_no_global_okx_env(monkeypatch):
    # 消除 supports_ws_flag 类属性污染
    class _StubEx:
        def set_sandbox_mode(self, _):
            pass

        def enable_demo_trading(self, _):
            pass

        async def load_markets(self):
            return {}

        async def privateGetAccountConfig(self, _):
            return {"code": "0", "data": [{"posMode": "long_short_mode"}]}

    flags = iter([True, False])
    monkeypatch.setattr(
        BinanceAdapter,
        "_new_client",
        staticmethod(lambda cfg: (_StubEx(), next(flags))),
    )
    p1 = AccountProfile(account_id="a1", exchange="binance", environment="sandbox")
    p2 = AccountProfile(account_id="a2", exchange="binance", environment="sandbox")
    b1 = BinanceAdapter(p1, Secrets("k", "s", account_id="a1"), sandbox=True)
    b2 = BinanceAdapter(p2, Secrets("k", "s", account_id="a2"), sandbox=True)
    assert b1.supports_ws_flag is True
    assert b2.supports_ws_flag is False
    assert BinanceAdapter.supports_ws_flag is False

    # 消除全局 OKX_ALLOW_POSITION_MODE_SWITCH 环境变量：即使设置了也不生效，只认 AccountProfile
    monkeypatch.setattr(
        OkxAdapter,
        "_new_client",
        staticmethod(lambda cfg: (_StubEx(), False)),
    )
    monkeypatch.setenv("OKX_ALLOW_POSITION_MODE_SWITCH", "1")
    okx_prof = AccountProfile(
        account_id="okx1",
        exchange="okx",
        environment="sandbox",
        default_symbol="BTC/USDT:USDT",
        margin_mode=MarginMode.ISOLATED,
        allow_position_mode_switch=False,
    )
    okx_adp = OkxAdapter(okx_prof, Secrets("k", "s", "p", account_id="okx1"), sandbox=True)
    _run(okx_adp.load_markets())
    with pytest.raises(GridExchangeError):
        _run(okx_adp.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 3))


def test_set_account_secrets_script_multi_account_and_permissions(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "set_account_secrets.py"
    spec = importlib.util.spec_from_file_location("test_set_account_secrets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kv, sv, pv = mod.derive_default_var_names("okx", "okx_sub_mr")
    assert (kv, sv, pv) == ("OKX_SUB_MR_API_KEY", "OKX_SUB_MR_API_SECRET", "OKX_SUB_MR_PASSPHRASE")

    env_path = tmp_path / ".secrets" / "okx_sub_mr.env"
    mod.upsert_dotenv(env_path, {kv: "kval", sv: "sval", pv: "pval"})
    assert env_path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
    with pytest.raises(ValueError):
        mod.upsert_dotenv(env_path, {kv: "bad\nval"})


def test_no_utf8_bom_in_exexec_and_tests():
    repo_root = Path(__file__).resolve().parents[2]
    bom_files = []
    for rel in ("src/exexec", "tests/exexec"):
        for path in (repo_root / rel).rglob("*.py"):
            if path.read_bytes().startswith(b"\xef\xbb\xbf"):
                bom_files.append(str(path.relative_to(repo_root)))
    assert bom_files == []


def test_r1_major_3_default_type_propagation_and_public_resolver(monkeypatch, tmp_path: Path):
    # 1. AccountProfile / accounts.yaml 支持 default_type
    yaml_path = tmp_path / "accounts_dt.yaml"
    yaml_path.write_text(
        """
accounts:
  bn_fut:
    exchange: binance
    environment: live
    api_key_env: BN_FUT_K
    secret_env: BN_FUT_S
    margin_mode: isolated
    default_type: future
    client_id_prefix: bnf
    egress_ip: "5.6.7.8"
  okx_swap:
    exchange: okx
    environment: sandbox
    api_key_env: OKX_SW_K
    secret_env: OKX_SW_S
    password_env: OKX_SW_P
    margin_mode: cross
    default_type: swap
    client_id_prefix: oxs
    egress_ip: "5.6.7.8"
""",
        encoding="utf-8",
    )
    registry = AccountRegistry.from_yaml(yaml_path)
    p_bn = registry.get("bn_fut")
    p_okx = registry.get("okx_swap")
    assert p_bn.default_type == "future"
    assert p_okx.default_type == "swap"

    # 2. AdapterPool.resolve_default_type 为公开方法，优先级: 显式传参 > profile.default_type > symbol/margin_mode
    assert AdapterPool.resolve_default_type(p_bn) == "future"
    assert AdapterPool.resolve_default_type(p_bn, "spot") == "spot"
    assert AdapterPool.resolve_default_type(p_okx) == "swap"
    assert AdapterPool.resolve_default_type(p_okx, "margin") == "margin"

    # 3. 通过 AdapterPool 真实构建 BinanceAdapter / OkxAdapter，验证 default_type 透传到 _is_contract 与 ccxt options
    seen_bn_cfgs: List[Dict[str, Any]] = []
    seen_okx_cfgs: List[Dict[str, Any]] = []

    class _StubClient:
        def __init__(self, cfg: Dict[str, Any]):
            self.cfg = cfg
            self.options = dict(cfg.get("options") or {})
            self.last_response_headers: Dict[str, Any] = {}

        def set_sandbox_mode(self, _enabled: bool) -> None:
            pass

        def enable_demo_trading(self, _enabled: bool) -> None:
            pass

        async def load_markets(self) -> Dict[str, Any]:
            return {}

        async def close(self) -> None:
            pass

    def fake_bn_client(cfg: Dict[str, Any]):
        seen_bn_cfgs.append(cfg)
        return _StubClient(cfg), False

    def fake_okx_client(cfg: Dict[str, Any]):
        seen_okx_cfgs.append(cfg)
        return _StubClient(cfg), False

    monkeypatch.setattr(BinanceAdapter, "_new_client", staticmethod(fake_bn_client))
    monkeypatch.setattr(OkxAdapter, "_new_client", staticmethod(fake_okx_client))

    provider = SecretProvider(
        base_dir=tmp_path,
        environ={
            "BN_FUT_K": "k1",
            "BN_FUT_S": "s1",
            "OKX_SW_K": "k2",
            "OKX_SW_S": "s2",
            "OKX_SW_P": "p2",
        },
    )
    pool = AdapterPool(registry, provider)

    # Binance: future / delivery -> _is_contract=True; spot -> _is_contract=False
    bn_fut = pool.get_adapter("bn_fut", expect_sandbox=False)
    bn_spot = pool.get_adapter("bn_fut", expect_sandbox=False, default_type="spot")
    bn_deliv = pool.get_adapter("bn_fut", expect_sandbox=False, default_type="delivery")
    assert isinstance(bn_fut, BinanceAdapter)
    assert bn_fut._is_contract is True
    assert bn_fut._ex.options["defaultType"] == "future"
    assert bn_spot._is_contract is False
    assert bn_spot._ex.options["defaultType"] == "spot"
    assert bn_deliv._is_contract is True
    assert bn_deliv._ex.options["defaultType"] == "delivery"
    assert bn_fut is not bn_spot and bn_fut is not bn_deliv

    # OKX: swap -> _is_contract=True; spot -> _is_contract=False
    okx_sw = pool.get_adapter("okx_swap", expect_sandbox=True)
    okx_sp = pool.get_adapter("okx_swap", expect_sandbox=True, default_type="spot")
    assert isinstance(okx_sw, OkxAdapter)
    assert okx_sw._is_contract is True
    assert okx_sw._ex.options["defaultType"] == "swap"
    assert okx_sw._ex.options["fetchBalance"] == "swap"
    assert okx_sp._is_contract is False
    assert okx_sp._ex.options["defaultType"] == "spot"
    assert okx_sp._ex.options["fetchBalance"] == "spot"

    # 验证挂载到池内适配器的限流器在 load_markets 时实际生效
    ip_bucket = pool.rate_limiter.get_ip_bucket("binance", "5.6.7.8")
    before = ip_bucket.available_tokens
    _run(bn_fut.load_markets())
    assert ip_bucket.available_tokens < before

    _run(pool.close_all())
