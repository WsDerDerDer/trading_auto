# -*- coding: utf-8 -*-
"""config.py 的离线测试：解析、校验、未知键、密钥掩码、config_hash 稳定性。

全部测试不联网、不读真实密钥；``resolve_secrets`` 的用例只操作
``monkeypatch.setenv`` 设置的假值，并断言错误消息里**只出现变量名**。
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path

import pytest

from exexec.config import (
    BotConfig,
    ConfigError,
    GridConfig,
    MarketConfig,
    MarginGuardConfig,
    config_hash,
    load_config,
    resolve_secrets,
    validate_config,
)
from exexec.models import Direction, GridType, MarginMode

# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #

VALID_YAML = """\
exchange:
  name: okx
  sandbox: false
account:
  api_key_env: GRIDBOT_FAKE_KEY
  secret_env: GRIDBOT_FAKE_SECRET
  password_env: GRIDBOT_FAKE_PASSWORD
market:
  symbol: BTC/USDT
  margin_mode: isolated
  leverage: 3
grid:
  type: geometric
  bounds: ["50000", "80000"]
  count: 8
  order_size_quote: "100"
  direction: neutral
startup:
  init_inventory_pct: 20
  warmup_order: market
order:
  prefer_post_only: true
  fallback: limit
  max_spread_ticks: 5
  reduce_only_on_close: true
borrow:
  mode: auto
  auto_repay: true
  max_borrow_quote: "500"
  interest_alert_pct: "5"
risk:
  max_notional_quote: "2000"
  max_margin_usage_pct: "80"
  max_grids_per_symbol: 1
margin_guard:
  warn_ratio: "200"
  reduce_ratio: "150"
  close_ratio: "120"
out_of_range:
  action: halt
  cooldown_sec: 300
circuit_breaker:
  max_daily_loss_quote: "100"
  max_consecutive_errors: 5
  on_trip: halt_and_save
market_data:
  transport: ws_first
  ws_fail_threshold: 3
  ws_timeout_sec: 15
  poll_interval_sec: 2
reconcile:
  policy: adopt
confirm_live: false
state:
  path: state/exexec.db
  event_log_path: logs/events.jsonl
"""


def write_yaml(tmp_path: Path, text: str, name: str = "config.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def valid_config_path(tmp_path: Path) -> Path:
    return write_yaml(tmp_path, VALID_YAML)


@pytest.fixture()
def valid_cfg(valid_config_path: Path) -> BotConfig:
    return load_config(str(valid_config_path))


def errors_for(cfg: BotConfig) -> list[str]:
    errors = validate_config(cfg)
    assert isinstance(errors, list)
    return errors


def assert_has_error(errors: list[str], *needles: str) -> None:
    joined = "\n".join(errors)
    for needle in needles:
        assert needle in joined, f"未在错误里找到 {needle!r}:\n{joined}"


# --------------------------------------------------------------------------- #
# 1. 合法配置
# --------------------------------------------------------------------------- #

def test_valid_config_parses_every_section(valid_cfg: BotConfig) -> None:
    cfg = valid_cfg

    assert cfg.exchange.name == "okx"
    assert cfg.exchange.sandbox is False
    assert cfg.account.api_key_env == "GRIDBOT_FAKE_KEY"
    assert cfg.account.secret_env == "GRIDBOT_FAKE_SECRET"
    assert cfg.account.password_env == "GRIDBOT_FAKE_PASSWORD"

    assert cfg.market.symbol == "BTC/USDT"
    assert cfg.market.margin_mode is MarginMode.ISOLATED
    assert cfg.market.leverage == 3

    assert cfg.grid.type is GridType.GEOMETRIC
    assert cfg.grid.bounds == [Decimal("50000"), Decimal("80000")]
    assert all(isinstance(item, Decimal) for item in cfg.grid.bounds)
    assert cfg.grid.count == 8
    assert cfg.grid.order_size_quote == Decimal("100")
    assert cfg.grid.direction is Direction.NEUTRAL

    assert cfg.startup.init_inventory_pct == Decimal("20")
    assert cfg.startup.warmup_order == "market"

    assert cfg.order.prefer_post_only is True
    assert cfg.order.fallback == "limit"
    assert cfg.order.max_spread_ticks == 5
    assert cfg.order.reduce_only_on_close is True

    assert cfg.borrow.mode == "auto"
    assert cfg.borrow.auto_repay is True
    assert cfg.borrow.max_borrow_quote == Decimal("500")
    assert cfg.borrow.interest_alert_pct == Decimal("5")

    assert cfg.risk.max_notional_quote == Decimal("2000")
    assert cfg.risk.max_margin_usage_pct == Decimal("80")
    assert cfg.risk.max_grids_per_symbol == 1

    assert cfg.margin_guard.warn_ratio == Decimal("200")
    assert cfg.margin_guard.reduce_ratio == Decimal("150")
    assert cfg.margin_guard.close_ratio == Decimal("120")

    assert cfg.out_of_range.action == "halt"
    assert cfg.out_of_range.cooldown_sec == 300

    assert cfg.circuit_breaker.max_daily_loss_quote == Decimal("100")
    assert cfg.circuit_breaker.max_consecutive_errors == 5
    assert cfg.circuit_breaker.on_trip == "halt_and_save"

    assert cfg.market_data.transport == "ws_first"
    assert cfg.market_data.ws_fail_threshold == 3
    assert cfg.market_data.ws_timeout_sec == 15
    assert cfg.market_data.poll_interval_sec == 2

    assert cfg.reconcile.policy == "adopt"
    assert cfg.confirm_live is False
    assert cfg.state.path == "state/exexec.db"
    assert cfg.state.event_log_path == "logs/events.jsonl"

    assert validate_config(cfg) == []


def test_valid_config_grid_spec(valid_cfg: BotConfig) -> None:
    spec = valid_cfg.grid_spec()
    assert spec.symbol == "BTC/USDT"
    assert spec.grid_type is GridType.GEOMETRIC
    assert spec.lower == Decimal("50000")
    assert spec.upper == Decimal("80000")
    assert spec.count == 8
    assert spec.level_count == 9
    assert spec.order_size_quote == Decimal("100")
    assert spec.direction is Direction.NEUTRAL


def test_yaml_numbers_may_be_plain_and_never_end_up_float(tmp_path: Path) -> None:
    text = VALID_YAML.replace('bounds: ["50000", "80000"]', "bounds: [50000, 80000]")
    text = text.replace('order_size_quote: "100"', "order_size_quote: 100")
    text = text.replace('max_borrow_quote: "500"', "max_borrow_quote: 500")
    cfg = load_config(str(write_yaml(tmp_path, text)))
    assert isinstance(cfg.grid.bounds[0], Decimal)
    assert cfg.grid.bounds == [Decimal("50000"), Decimal("80000")]
    assert cfg.grid.order_size_quote == Decimal("100")
    assert cfg.borrow.max_borrow_quote == Decimal("500")


# --------------------------------------------------------------------------- #
# 2. 校验失败：每条至少一例
# --------------------------------------------------------------------------- #

def test_bounds_length_must_be_two(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.bounds = [Decimal("50000")]
    assert_has_error(errors_for(cfg), "grid.bounds", "2 个价格")


def test_bounds_must_be_ordered(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.bounds = [Decimal("80000"), Decimal("50000")]
    assert_has_error(errors_for(cfg), "lower < upper", "80000", "50000")


def test_bounds_lower_must_be_positive(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.bounds = [Decimal("0"), Decimal("80000")]
    assert_has_error(errors_for(cfg), "grid.bounds[0] (lower)", "必须 > 0")


def test_grid_count_minimum(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.count = 1
    assert_has_error(errors_for(cfg), "grid.count", ">= 2")


def test_geometric_ratio_must_be_reasonable(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.bounds = [Decimal("1"), Decimal("5000")]  # ratio 5000 > 1000
    assert_has_error(errors_for(cfg), "grid.bounds", "geometric", "1000")


def test_order_size_quote_below_min_notional(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.order_size_quote = Decimal("1")
    assert_has_error(
        errors_for(cfg), "grid.order_size_quote", "最小名义金额", "1"
    )


def test_order_size_quote_must_be_positive(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.order_size_quote = Decimal("0")
    assert_has_error(errors_for(cfg), "grid.order_size_quote", "必须 > 0")


def test_leverage_upper_bound_for_margin(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.market.leverage = 21
    assert_has_error(errors_for(cfg), "market.leverage", "1..20", "21")


def test_leverage_must_be_at_least_one_for_margin(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.market.leverage = 0
    assert_has_error(errors_for(cfg), "market.leverage", "1..20", "0")


def test_leverage_range_not_enforced_for_spot(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.market.margin_mode = MarginMode.SPOT
    cfg.market.leverage = 50
    assert errors_for(cfg) == []


def test_borrow_auto_requires_max_borrow_quote(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.borrow.mode = "auto"
    cfg.borrow.max_borrow_quote = None
    assert_has_error(
        errors_for(cfg), "borrow.max_borrow_quote", "borrow.mode=auto", "缺失"
    )


def test_borrow_auto_requires_positive_max_borrow_quote(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.borrow.max_borrow_quote = Decimal("0")
    assert_has_error(errors_for(cfg), "borrow.max_borrow_quote", "必须 > 0")


def test_borrow_manual_allows_missing_max_borrow(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.borrow.mode = "manual"
    cfg.borrow.max_borrow_quote = None
    assert errors_for(cfg) == []


def test_margin_guard_order_enforced(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.margin_guard = MarginGuardConfig(
        warn_ratio=Decimal("120"),
        reduce_ratio=Decimal("150"),
        close_ratio=Decimal("200"),
    )
    assert_has_error(
        errors_for(cfg),
        "margin_guard",
        "warn_ratio > reduce_ratio > close_ratio > 1",
    )


def test_margin_guard_must_exceed_one(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.margin_guard = MarginGuardConfig(
        warn_ratio=Decimal("1.2"),
        reduce_ratio=Decimal("1.1"),
        close_ratio=Decimal("1"),
    )
    assert_has_error(errors_for(cfg), "margin_guard", "> 1")


def test_init_inventory_pct_range(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.startup.init_inventory_pct = Decimal("101")
    assert_has_error(
        errors_for(cfg), "startup.init_inventory_pct", "0..100", "101"
    )


def test_state_paths_must_be_non_empty(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.state.path = "   "
    cfg.state.event_log_path = ""
    errors = errors_for(cfg)
    assert_has_error(errors, "state.path", "不能为空")
    assert_has_error(errors, "state.event_log_path", "不能为空")


def test_risk_max_notional_must_be_positive(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.risk.max_notional_quote = Decimal("0")
    assert_has_error(errors_for(cfg), "risk.max_notional_quote", "必须 > 0")


def test_margin_mode_enum_invalid_reports_legal_values(tmp_path: Path) -> None:
    text = VALID_YAML.replace("margin_mode: isolated", "margin_mode: portfolio")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    message = str(excinfo.value)
    assert "market.margin_mode" in message
    assert "spot" in message and "isolated" in message and "cross" in message


@pytest.mark.parametrize(
    ("needle", "replacement", "path"),
    [
        ("warmup_order: market", "warmup_order: instantly", "startup.warmup_order"),
        ("fallback: limit", "fallback: ioc", "order.fallback"),
        ("mode: auto", "mode: spontaneous", "borrow.mode"),
        ("action: halt", "action: explode", "out_of_range.action"),
        ("on_trip: halt_and_save", "on_trip: continue", "circuit_breaker.on_trip"),
        ("transport: ws_first", "transport: carrier_pigeon", "market_data.transport"),
        ("policy: adopt", "policy: ignore", "reconcile.policy"),
        ("direction: neutral", "direction: diagonal", "grid.direction"),
        ("type: geometric", "type: fibonacci", "grid.type"),
    ],
)
def test_invalid_choice_strings_rejected(
    tmp_path: Path, needle: str, replacement: str, path: str
) -> None:
    text = VALID_YAML.replace(needle, replacement)
    assert text != VALID_YAML
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert path in str(excinfo.value)


def test_validate_config_reports_all_errors_at_once(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.count = 0
    cfg.risk.max_notional_quote = Decimal("-1")
    cfg.startup.init_inventory_pct = Decimal("-5")
    errors = errors_for(cfg)
    assert len(errors) >= 3
    assert_has_error(
        errors, "grid.count", "risk.max_notional_quote", "startup.init_inventory_pct"
    )


def test_validate_config_never_raises_on_defaults() -> None:
    # 默认 BotConfig 的网格 bounds 是 0/0，必然不合法，但校验只返回字符串。
    errors = validate_config(BotConfig())
    assert isinstance(errors, list) and errors


# --------------------------------------------------------------------------- #
# 3. 未知键与结构错误
# --------------------------------------------------------------------------- #

def test_unknown_top_level_key_rejected(tmp_path: Path) -> None:
    text = VALID_YAML + "strategy:\n  aggressive: true\n"
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "strategy" in str(excinfo.value)
    assert "未知配置键" in str(excinfo.value)


def test_unknown_nested_key_rejected_with_full_path(tmp_path: Path) -> None:
    text = VALID_YAML.replace(
        "  max_spread_ticks: 5", "  max_spread_ticks: 5\n  magic: true"
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "order.magic" in str(excinfo.value)


def test_unknown_grid_key_rejected(tmp_path: Path) -> None:
    text = VALID_YAML.replace("  count: 8", "  count: 8\n  foo: 1")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "grid.foo" in str(excinfo.value)


def test_section_must_be_mapping(tmp_path: Path) -> None:
    text = VALID_YAML.replace("reconcile:\n  policy: adopt", "reconcile: adopt")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "reconcile" in str(excinfo.value)
    assert "mapping" in str(excinfo.value)


def test_top_level_must_be_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, "- a\n- b\n")))
    assert "顶层必须是映射" in str(excinfo.value)


def test_missing_file_reports_absolute_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope" / "config.yaml"
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(missing))
    assert str(missing.resolve()) in str(excinfo.value)


def test_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, "exchange: [unclosed\n")))
    assert "YAML 解析失败" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# 4. 密钥：只读环境变量、掩码、缺失只报变量名
# --------------------------------------------------------------------------- #

def test_secrets_masked_in_repr_and_str(valid_cfg: BotConfig,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "PLAINTEXT_API_KEY_123")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "PLAINTEXT_SECRET_456")
    monkeypatch.setenv("GRIDBOT_FAKE_PASSWORD", "PLAINTEXT_PASSWORD_789")

    secrets = resolve_secrets(valid_cfg)

    assert secrets.api_key == "PLAINTEXT_API_KEY_123"
    assert secrets.secret == "PLAINTEXT_SECRET_456"
    assert secrets.password == "PLAINTEXT_PASSWORD_789"
    assert secrets.sandbox is False
    assert bool(secrets) is True

    for rendered in (repr(secrets), str(secrets), f"{secrets}"):
        assert "PLAINTEXT_API_KEY_123" not in rendered
        assert "PLAINTEXT_SECRET_456" not in rendered
        assert "PLAINTEXT_PASSWORD_789" not in rendered
        assert "***" in rendered


def test_resolve_secrets_missing_reports_variable_name_only(
    valid_cfg: BotConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)  # 避免工作区 .env 干扰
    for name in (
        "GRIDBOT_FAKE_KEY",
        "GRIDBOT_FAKE_SECRET",
        "GRIDBOT_FAKE_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ConfigError) as excinfo:
        resolve_secrets(valid_cfg)

    message = str(excinfo.value)
    assert "GRIDBOT_FAKE_KEY" in message
    assert "GRIDBOT_FAKE_SECRET" in message
    assert "GRIDBOT_FAKE_PASSWORD" in message
    # 消息里不得出现任何取值（缺失时本来也没有值，这里断言结构上只有变量名）。
    assert "=" not in message


def test_resolve_secrets_okx_requires_password_env(tmp_path: Path) -> None:
    # 省略该键会继承 AccountConfig 的默认变量名（"OKX_PASSWORD"）；显式置空
    # 才是"没有配置 passphrase 变量名"，OKX 下必须报错。
    text = VALID_YAML.replace(
        "  password_env: GRIDBOT_FAKE_PASSWORD\n", "  password_env: null\n"
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "account.password_env" in str(excinfo.value)


def test_okx_password_env_default_applies_when_omitted(tmp_path: Path) -> None:
    text = VALID_YAML.replace("  password_env: GRIDBOT_FAKE_PASSWORD\n", "")
    cfg = load_config(str(write_yaml(tmp_path, text)))
    assert cfg.account.password_env == "OKX_PASSWORD"
    assert validate_config(cfg) == []


def test_resolve_secrets_binance_password_optional(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    text = (
        VALID_YAML.replace("name: okx", "name: binance")
        .replace("  password_env: GRIDBOT_FAKE_PASSWORD\n", "")
        .replace("margin_mode: isolated", "margin_mode: spot")
    )
    cfg = load_config(str(write_yaml(tmp_path, text)))
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "k")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "s")
    secrets = resolve_secrets(cfg)
    assert secrets.password is None
    assert secrets.api_key == "k"


def test_resolve_secrets_loads_dotenv_without_overriding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    valid_config_path: Path,
) -> None:
    dotenv_dir = tmp_path / "workspace"
    dotenv_dir.mkdir()
    (dotenv_dir / ".env").write_text(
        "GRIDBOT_FAKE_KEY=from_dotenv_key\n"
        "GRIDBOT_FAKE_SECRET=from_dotenv_secret\n"
        "GRIDBOT_FAKE_PASSWORD=from_dotenv_password\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(dotenv_dir)
    for name in ("GRIDBOT_FAKE_KEY", "GRIDBOT_FAKE_SECRET", "GRIDBOT_FAKE_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    # 已存在的变量优先，不被 .env 覆盖。
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "from_process_env")

    cfg = load_config(str(valid_config_path))
    secrets = resolve_secrets(cfg)

    assert secrets.api_key == "from_process_env"
    assert secrets.secret == "from_dotenv_secret"
    assert secrets.password == "from_dotenv_password"


def test_to_safe_dict_contains_no_secret_values(
    valid_cfg: BotConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "PLAINTEXT_API_KEY_123")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "PLAINTEXT_SECRET_456")
    monkeypatch.setenv("GRIDBOT_FAKE_PASSWORD", "PLAINTEXT_PASSWORD_789")

    blob = json.dumps(valid_cfg.to_safe_dict(), ensure_ascii=False)
    assert "PLAINTEXT" not in blob
    assert valid_cfg.account.api_key_env in blob  # 只有变量名


# --------------------------------------------------------------------------- #
# 5. config_hash 稳定性
# --------------------------------------------------------------------------- #

def test_config_hash_stable_across_calls_and_loads(valid_config_path: Path) -> None:
    first = config_hash(load_config(str(valid_config_path)))
    second = config_hash(load_config(str(valid_config_path)))
    assert first == second
    assert len(first) == 64
    int(first, 16)  # 十六进制


def test_config_hash_decimal_representation_is_canonical(tmp_path: Path) -> None:
    original = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    variant_text = VALID_YAML.replace('order_size_quote: "100"', "order_size_quote: 100.0")
    variant_text = variant_text.replace(
        '  count: 8', '  count: 8\n  # 仅注释变化'
    )
    variant = load_config(str(write_yaml(tmp_path, variant_text, "variant.yaml")))
    assert config_hash(original) == config_hash(variant)


def test_config_hash_changes_with_real_config_change(tmp_path: Path) -> None:
    base = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    changed_text = VALID_YAML.replace("  count: 8", "  count: 9")
    changed = load_config(str(write_yaml(tmp_path, changed_text, "changed.yaml")))
    assert config_hash(base) != config_hash(changed)


def test_config_hash_does_not_depend_on_secret_values(
    valid_config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(str(valid_config_path))
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "one")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "two")
    monkeypatch.setenv("GRIDBOT_FAKE_PASSWORD", "three")
    first = config_hash(cfg)
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "completely-different")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "completely-different-too")
    assert config_hash(cfg) == first


def test_config_hash_ignores_sandbox_env_presence(valid_cfg: BotConfig) -> None:
    # 环境变量（包括密钥）不得进入指纹；同一份 cfg 对象只需确定性。
    assert config_hash(valid_cfg) == config_hash(valid_cfg)


def test_config_hash_is_stable_across_processes(valid_config_path: Path) -> None:
    import subprocess
    import sys

    code = (
        "import sys;"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'src')!r});"
        "from exexec.config import load_config, config_hash;"
        f"print(config_hash(load_config({str(valid_config_path)!r})))"
    )
    outputs = [
        subprocess.run(
            [sys.executable, "-I", "-c", code],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(valid_config_path.parent),
        ).stdout.strip()
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]
    assert outputs[0] == config_hash(load_config(str(valid_config_path)))


# --------------------------------------------------------------------------- #
# 7. 边界与杂项
# --------------------------------------------------------------------------- #

def test_quoted_integer_fields_are_accepted(tmp_path: Path) -> None:
    text = VALID_YAML.replace("  count: 8", "  count: '8'")
    text = text.replace("  max_spread_ticks: 5", "  max_spread_ticks: '5'")
    cfg = load_config(str(write_yaml(tmp_path, text)))
    assert cfg.grid.count == 8
    assert cfg.order.max_spread_ticks == 5


def test_order_size_quote_at_min_boundary_passes(tmp_path: Path) -> None:
    text = VALID_YAML.replace('order_size_quote: "100"', 'order_size_quote: "5"')
    cfg = load_config(str(write_yaml(tmp_path, text)))
    assert cfg.grid.order_size_quote == Decimal("5")
    assert validate_config(cfg) == []


def test_geometric_ratio_at_boundary_passes(tmp_path: Path) -> None:
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    cfg.grid.bounds = [Decimal("10"), Decimal("10000")]  # ratio == 1000
    assert validate_config(cfg) == []


def test_empty_yaml_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, "")))
    assert "配置文件为空" in str(excinfo.value)


def test_unknown_key_error_lists_all_unknown_keys(tmp_path: Path) -> None:
    text = VALID_YAML + "foo: 1\nbar:\n  baz: 2\n"
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    message = str(excinfo.value)
    assert "foo" in message and "bar" in message


def test_duplicate_yaml_key_rejected(tmp_path: Path) -> None:
    text = VALID_YAML.replace("  count: 8", "  count: 8\n  count: 9")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(write_yaml(tmp_path, text)))
    assert "重复的配置键" in str(excinfo.value) and "count" in str(excinfo.value)


def test_error_messages_never_contain_secret_values(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GRIDBOT_FAKE_KEY", "SUPER_SECRET_VALUE_XYZ")
    monkeypatch.setenv("GRIDBOT_FAKE_SECRET", "ANOTHER_SECRET_VALUE_ABC")
    monkeypatch.delenv("GRIDBOT_FAKE_PASSWORD", raising=False)
    cfg = load_config(str(write_yaml(tmp_path, VALID_YAML)))
    with pytest.raises(ConfigError) as excinfo:
        resolve_secrets(cfg)
    message = str(excinfo.value)
    assert "GRIDBOT_FAKE_PASSWORD" in message
    assert "SUPER_SECRET_VALUE_XYZ" not in message
    assert "ANOTHER_SECRET_VALUE_ABC" not in message


# --------------------------------------------------------------------------- #
# 6. 直接构造 dataclass 时的类型矫正
# --------------------------------------------------------------------------- #

def test_dataclass_post_init_coerces_types() -> None:
    cfg = BotConfig(
        market=MarketConfig(symbol="ETH/USDT", margin_mode="cross", leverage=2),
        grid=GridConfig(
            type="arithmetic",
            bounds=["100", "200"],
            count=4,
            order_size_quote="25",
            direction="long_only",
        ),
        confirm_live=True,
    )
    assert cfg.market.margin_mode is MarginMode.CROSS
    assert cfg.grid.type is GridType.ARITHMETIC
    assert cfg.grid.direction is Direction.LONG_ONLY
    assert cfg.grid.bounds == [Decimal("100"), Decimal("200")]
    assert cfg.confirm_live is True
    assert isinstance(cfg.grid.order_size_quote, Decimal)


def test_dataclass_rejects_float_like_garbage() -> None:
    with pytest.raises(ValueError):
        GridConfig(bounds=["abc", "200"])
