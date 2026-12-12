# -*- coding: utf-8 -*-
"""Wave 2 (P2-07) 控制面与 CLI 多账号回归测试。

覆盖范围：
1. Telegram 多账号聚合控制（supervisor 鸭子类型 & runners_by_account 字典模式）：
   - /status [account_id]、/positions [account_id]、/intents [account_id] 按账号分组与 [LIVE]/[SANDBOX] 标签；
   - /pause [account_id]、/resume [account_id] 精准单账号/全量控制；
   - /panic [account_id|all] 二次确认与回调精准急停；
   - allowed_user_ids (from.id) 鉴权拦截与异常消息密钥/Token 脱敏；
   - 原有单 runner 模式 100% 向后兼容。
2. CLI 多账号参数与子命令：
   - exbot accounts 离线加载 AccountRegistry 与密钥校验（绝不打印密钥明文）；
   - exbot multi-watch 延迟导入 run_multi_account_daemon / MultiAccountSupervisor 并绑定优雅停机；
   - exbot run --accounts-config / --account 环境防串台门控。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import yaml

from exbot.cli import main as cli_main
from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.risk import AccountRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.telegram import TelegramBotController, TelegramConfig, load_telegram_config
from exexec.models import MarginMode


def _make_intent(
    intent_id: str,
    *,
    symbol: str = "SOXL/USDT:USDT",
    exchange: str = "binance",
    dry_run: bool = True,
    account_id: str = "default",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange=exchange,
        symbol=symbol,
        market_type=MarginMode.ISOLATED,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("27.00"),
        take_profits=(TakeProfitTarget(price=Decimal("36.00"), ratio=Decimal("1")),),
        risk_budget_quote=Decimal("300"),
        max_notional_quote=Decimal("3000"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id=account_id,
    )


def _policy(allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=5,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
        kill_switch=False,
    )


@dataclass
class _FakeAccountContext:
    account_id: str
    exchange: str
    environment: str
    runner: Any
    paused: bool = False


class _FakeSupervisor:
    """满足 P2-07 鸭子类型契约的多账号 Supervisor 测试替身。"""

    def __init__(self, contexts: Dict[str, _FakeAccountContext]) -> None:
        self._contexts = contexts
        self.pause_calls: List[Tuple[str, str]] = []
        self.resume_calls: List[Tuple[str, str]] = []
        self.panic_calls: List[Tuple[str, str]] = []

    def list_account_ids(self) -> List[str]:
        return sorted(self._contexts.keys())

    def get_context(self, account_id: str) -> _FakeAccountContext:
        if account_id not in self._contexts:
            raise KeyError(account_id)
        return self._contexts[account_id]

    async def pause_account(self, account_id: str, reason: str = "telegram") -> None:
        ctx = self._contexts[account_id]
        ctx.paused = True
        if hasattr(ctx.runner, "pause"):
            ctx.runner.pause(reason=reason)
        self.pause_calls.append((account_id, reason))

    async def resume_account(self, account_id: str, reason: str = "telegram") -> None:
        ctx = self._contexts[account_id]
        ctx.paused = False
        if hasattr(ctx.runner, "resume"):
            ctx.runner.resume(reason=reason)
        self.resume_calls.append((account_id, reason))

    async def panic_account(self, account_id: str, reason: str = "telegram_panic") -> Dict[str, Any]:
        ctx = self._contexts[account_id]
        ctx.paused = True
        if hasattr(ctx.runner, "pause"):
            ctx.runner.pause(reason=reason)
        self.panic_calls.append((account_id, reason))
        return {"account_id": account_id, "canceled": 1, "exited": 1}

    def get_status_snapshot(self) -> Dict[str, Any]:
        return {
            "accounts": {
                aid: {
                    "account_id": aid,
                    "exchange": ctx.exchange,
                    "environment": ctx.environment,
                    "paused": ctx.paused,
                }
                for aid, ctx in self._contexts.items()
            }
        }


def _seed_shared_store(db_path: Path) -> IntentStore:
    store = IntentStore(db_path)
    store.upsert_intent(
        IntentRecord(
            intent_id="live-intent-1",
            status=IntentStatus.ACTIVE,
            intent=_make_intent("live-intent-1", symbol="SOXL/USDT:USDT", exchange="binance", dry_run=False),
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.00",
            entry_order_id="e-live-1",
            stop_order_id="sl-live-1",
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
            account_id="bn_live",
        )
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="sbx-intent-1",
            status=IntentStatus.ENTERING,
            intent=_make_intent("sbx-intent-1", symbol="BTC/USDT:USDT", exchange="okx", dry_run=True),
            dry_run=True,
            suggested_qty="1.00",
            effective_leverage="2.00",
            entry_order_id="e-sbx-1",
            filled_qty="0",
            created_ts_ms=1001,
            updated_ts_ms=1001,
            account_id="okx_sbx",
        )
    )
    return store


@pytest.mark.asyncio
async def test_telegram_multi_account_status_positions_pause_resume_and_panic(tmp_path: Path) -> None:
    store = _seed_shared_store(tmp_path / "multi_tg.sqlite")
    try:
        r_live = ExecutionRunner(
            policy=_policy(allow_live=True),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=True),
        )
        r_sbx = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=False),
        )
        sup = _FakeSupervisor(
            {
                "bn_live": _FakeAccountContext("bn_live", "binance", "live", r_live),
                "okx_sbx": _FakeAccountContext("okx_sbx", "okx", "sandbox", r_sbx),
            }
        )

        sent: List[Tuple[str, str, Any]] = []
        edited: List[Tuple[str, int, str, Any]] = []
        cfg = TelegramConfig(
            bot_token="secret-tg-token-xyz",
            chat_id="1001",
            allowed_user_ids={9001},
        )
        ctrl = TelegramBotController(
            cfg,
            supervisor=sup,
            send_markup_fn=lambda cid, txt, mk: sent.append((cid, txt, mk)),
            edit_fn=lambda cid, mid, txt, mk: edited.append((cid, mid, txt, mk)),
        )

        # 1. /status 展示所有账号分组 + [LIVE] / [SANDBOX] 标签
        reply_all = await ctrl.handle_command(sup, "1001", "/status", user_id=9001)
        assert reply_all is not None
        assert "bn_live [LIVE]" in reply_all
        assert "okx_sbx [SANDBOX]" in reply_all
        assert "live-intent-1" in reply_all
        assert "sbx-intent-1" in reply_all

        # 2. /status <account_id> 按账号过滤
        reply_one = await ctrl.handle_command(sup, "1001", "/status bn_live", user_id=9001)
        assert reply_one is not None
        assert "bn_live [LIVE]" in reply_one
        assert "live-intent-1" in reply_one
        assert "okx_sbx" not in reply_one

        # 3. /positions 与 /intents 按账号分组展示且支持过滤
        pos_reply = await ctrl.handle_command(sup, "1001", "/positions", user_id=9001)
        assert pos_reply is not None
        assert "bn_live [LIVE]" in pos_reply
        assert "okx_sbx [SANDBOX]" in pos_reply
        intents_one = await ctrl.handle_command(sup, "1001", "/intents okx_sbx", user_id=9001)
        assert intents_one is not None
        assert "sbx-intent-1" in intents_one
        assert "live-intent-1" not in intents_one

        # 4. /pause <acc> 与 /resume <acc> 精准控制单个账号
        pause_reply = await ctrl.handle_command(sup, "1001", "/pause bn_live", user_id=9001)
        assert pause_reply is not None
        assert "bn_live [LIVE]" in pause_reply
        assert sup.get_context("bn_live").paused is True
        assert sup.get_context("okx_sbx").paused is False
        assert sup.pause_calls == [("bn_live", "telegram")]

        resume_confirm = await ctrl.handle_command(sup, "1001", "/resume bn_live", user_id=9001)
        assert resume_confirm is not None
        assert "确认恢复" in resume_confirm
        assert sup.get_context("bn_live").paused is True  # P0-10: 未点确认前不得恢复
        rc_cb = sent[-1][2]["inline_keyboard"][0][0]["callback_data"]
        assert rc_cb.startswith("rc:")
        resume_reply = await ctrl.handle_callback(
            sup, "1001", 41, rc_cb, callback_query_id="cb-resume-1", user_id=9001
        )
        assert resume_reply is not None
        assert "bn_live [LIVE]" in resume_reply
        assert sup.get_context("bn_live").paused is False
        assert sup.resume_calls == [("bn_live", "telegram")]

        # 5. /panic <acc> 二次确认 -> 回调 action:panic_exec:<acc> 精准急停
        sent.clear()
        panic_confirm = await ctrl.handle_command(sup, "1001", "/panic bn_live", user_id=9001)
        assert panic_confirm is not None
        assert "确认" in panic_confirm
        assert "bn_live [LIVE]" in panic_confirm
        assert sup.panic_calls == []  # 尚未确认，不得执行急停
        confirm_markup = sent[-1][2]
        assert confirm_markup["inline_keyboard"][0][0]["callback_data"] == "action:panic_exec:bn_live"

        panic_done = await ctrl.handle_callback(
            sup,
            "1001",
            42,
            "action:panic_exec:bn_live",
            callback_query_id="cb-1",
            user_id=9001,
        )
        assert panic_done is not None
        assert "bn_live [LIVE]" in panic_done
        assert sup.panic_calls == [("bn_live", "telegram_panic")]
        assert sup.get_context("bn_live").paused is True
        assert sup.get_context("okx_sbx").paused is False

        # 6. /panic all -> 回调 action:panic_exec:all 急停全部账号
        sent.clear()
        panic_all_confirm = await ctrl.handle_command(sup, "1001", "/panic all", user_id=9001)
        assert panic_all_confirm is not None
        assert sent[-1][2]["inline_keyboard"][0][0]["callback_data"] == "action:panic_exec:all"
        await ctrl.handle_callback(
            sup,
            "1001",
            43,
            "action:panic_exec:all",
            callback_query_id="cb-2",
            user_id=9001,
        )
        assert [c[0] for c in sup.panic_calls] == ["bn_live", "bn_live", "okx_sbx"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_telegram_multi_account_auth_and_redaction_and_runners_dict_mode(tmp_path: Path) -> None:
    store_a = IntentStore(tmp_path / "a.sqlite")
    store_b = IntentStore(tmp_path / "b.sqlite")
    try:
        r_a = ExecutionRunner(
            policy=_policy(allow_live=True),
            store=store_a,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=True),
        )
        r_b = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store_b,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=False),
        )
        secret_tok = "999888:AAFakeSecretTokenValue123"
        cfg = TelegramConfig(
            bot_token=secret_tok,
            chat_id="1001",
            allowed_user_ids={7777},
        )
        sent: List[Tuple[str, str]] = []
        ctrl = TelegramBotController(
            cfg,
            runners_by_account={"acc_live": r_a, "acc_sbx": r_b},
            send_fn=lambda cid, txt: sent.append((cid, txt)),
        )

        # 未授权 from.id 必须被拦截（包括读指令、敏感指令与回调）
        assert await ctrl.handle_command(None, "1001", "/status", user_id=8888) is None
        assert await ctrl.handle_command(None, "1001", "/pause acc_live", user_id=8888) is None
        assert await ctrl.handle_command(None, "1001", "/pause acc_live", user_id=None) is None
        assert await ctrl.handle_command(None, "1001", "/panic acc_live", user_id=8888) is None
        assert (
            await ctrl.handle_callback(
                None, "1001", 10, "action:panic_exec:acc_live", user_id=8888
            )
            is None
        )
        assert (
            await ctrl.handle_callback(
                None, "1001", 10, "action:pause:acc_live", user_id=None
            )
            is None
        )
        assert r_a.paused is False
        assert r_b.paused is False

        # 授权 from.id 可通过 runners_by_account 字典模式控制
        st = await ctrl.handle_command(None, "1001", "/status", user_id=7777)
        assert st is not None
        assert "acc_live [LIVE]" in st
        assert "acc_sbx [SANDBOX]" in st

        await ctrl.handle_command(None, "1001", "/pause acc_sbx", user_id=7777)
        assert r_a.paused is False
        assert r_b.paused is True

        # 异常消息脱敏：token 绝不外泄
        class _BoomSupervisor(_FakeSupervisor):
            async def pause_account(self, account_id: str, reason: str = "telegram") -> None:
                raise RuntimeError(f"upstream failed with token {secret_tok}")

        boom_sup = _BoomSupervisor(
            {"acc_live": _FakeAccountContext("acc_live", "binance", "live", r_a)}
        )
        boom_reply = await ctrl.handle_command(boom_sup, "1001", "/pause acc_live", user_id=7777)
        assert boom_reply is not None
        assert secret_tok not in boom_reply
        assert "***" in boom_reply
    finally:
        store_a.close()
        store_b.close()


def test_load_telegram_config_reads_allowed_user_ids_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok-abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "2002")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "111, 222")
    cfg = load_telegram_config(env_path=empty_env)
    assert cfg is not None
    assert cfg.allowed_user_ids == frozenset({111, 222})
    assert cfg.is_authorized("2002", user_id=111, require_user=True) is True
    assert cfg.is_authorized("2002", user_id=999, require_user=True) is False


def test_cli_accounts_subcommand_offline_and_no_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_file = tmp_path / "bn_live.env"
    api_key_plain = "BN_LIVE_KEY_SUPER_SECRET_999"
    api_sec_plain = "BN_LIVE_SEC_SUPER_SECRET_888"
    secret_file.write_text(
        f"BN_LIVE_API_KEY={api_key_plain}\nBN_LIVE_API_SECRET={api_sec_plain}\n",
        encoding="utf-8",
    )
    os.chmod(secret_file, 0o600)

    monkeypatch.delenv("OKX_SBX_KEY", raising=False)
    monkeypatch.delenv("OKX_SBX_SECRET", raising=False)
    monkeypatch.delenv("OKX_SBX_PASS", raising=False)

    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "bn_live": {
                        "exchange": "binance",
                        "environment": "live",
                        "env_file": str(secret_file),
                        "api_key_env": "BN_LIVE_API_KEY",
                        "secret_env": "BN_LIVE_API_SECRET",
                        "margin_mode": "isolated",
                        "leverage": 2,
                        "client_id_prefix": "bnl1",
                    },
                    "okx_sbx": {
                        "exchange": "okx",
                        "environment": "sandbox",
                        "api_key_env": "OKX_SBX_KEY",
                        "secret_env": "OKX_SBX_SECRET",
                        "password_env": "OKX_SBX_PASS",
                        "margin_mode": "cross",
                        "leverage": 3,
                        "client_id_prefix": "oxs1",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["accounts", "--accounts-config", str(accounts_yaml), "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert api_key_plain not in captured.out
    assert api_sec_plain not in captured.out
    assert api_key_plain not in captured.err
    assert api_sec_plain not in captured.err

    data = json.loads(captured.out)
    assert data["command"] == "accounts"
    assert data["count"] == 2
    assert data["all_secrets_ok"] is False
    by_id = {row["account_id"]: row for row in data["accounts"]}
    assert by_id["bn_live"]["exchange"] == "binance"
    assert by_id["bn_live"]["env_tag"] == "[LIVE]"
    assert by_id["bn_live"]["secrets_ok"] is True
    assert by_id["okx_sbx"]["exchange"] == "okx"
    assert by_id["okx_sbx"]["env_tag"] == "[SANDBOX]"
    assert by_id["okx_sbx"]["secrets_ok"] is False

    # 按 --account 过滤（纯文本输出也绝不泄漏明文）
    rc_one = cli_main(["accounts", "--accounts-config", str(accounts_yaml), "--account", "bn_live"])
    assert rc_one == 0
    out_one = capsys.readouterr().out
    assert "bn_live [LIVE]" in out_one
    assert "secrets=OK" in out_one
    assert api_key_plain not in out_one
    assert api_sec_plain not in out_one

    # 未知 account_id 返回校验错误码 1
    rc_bad = cli_main(["accounts", "--accounts-config", str(accounts_yaml), "--account", "unknown_acc"])
    assert rc_bad == 1


def test_cli_multi_watch_and_run_account_env_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "sbx_acc": {
                        "exchange": "binance",
                        "environment": "sandbox",
                        "api_key_env": "SBX_KEY",
                        "secret_env": "SBX_SEC",
                        "margin_mode": "isolated",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies.yaml"
    strategies_yaml.write_text(
        yaml.safe_dump({"strategies": [{"id": "s1", "account_id": "sbx_acc"}]}),
        encoding="utf-8",
    )

    called: Dict[str, Any] = {}

    async def _fake_run_daemon(**kwargs: Any) -> Dict[str, Any]:
        called.update(kwargs)
        return {"status": "ok", "iterations": kwargs.get("max_iterations")}

    monkeypatch.setattr(
        "exbot.cli._load_multi_account_entrypoints",
        lambda: (_fake_run_daemon, None),
    )

    rc = cli_main(
        [
            "multi-watch",
            "--accounts-config",
            str(accounts_yaml),
            "--strategies-config",
            str(strategies_yaml),
            "--account",
            "sbx_acc",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "multi-watch"
    assert out["accounts"] == ["sbx_acc"]
    assert called["account_id"] == "sbx_acc"
    assert called["stop_event"] is not None

    # exbot run --live（未传 --sandbox）绑定 environment=sandbox 账号 -> 必须拒绝防串台
    intent_yaml = tmp_path / "intent.yaml"
    intent_yaml.write_text(
        yaml.safe_dump(_make_intent("guard-001", dry_run=False).to_dict()),
        encoding="utf-8",
    )
    policy_yaml = tmp_path / "policy.yaml"
    policy_yaml.write_text(
        yaml.safe_dump(
            {
                "max_single_risk_quote": "500",
                "max_daily_loss_quote": "1500",
                "max_open_positions": 3,
                "max_leverage": "3",
                "allow_live": True,
                "kill_switch": False,
            }
        ),
        encoding="utf-8",
    )
    rc_mismatch = cli_main(
        [
            "run",
            "--intent",
            str(intent_yaml),
            "--policy",
            str(policy_yaml),
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "sbx_acc",
            "--live",
            "--confirm-live",
            "--no-telegram",
        ]
    )
    assert rc_mismatch == 1
    assert "冲突" in capsys.readouterr().err


def test_cli_multi_watch_real_run_multi_account_daemon_e2e_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E2E: exbot multi-watch 真实调用 run_multi_account_daemon（不 mock 签名）并正确 JSON 序列化 ReconcileSummary。"""
    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "sbx_one": {
                        "exchange": "binance",
                        "environment": "sandbox",
                        "api_key_env": "SBX_ONE_KEY",
                        "secret_env": "SBX_ONE_SEC",
                        "margin_mode": "isolated",
                        "leverage": 2,
                        "client_id_prefix": "sb1",
                    },
                    "sbx_two": {
                        "exchange": "okx",
                        "environment": "sandbox",
                        "api_key_env": "SBX_TWO_KEY",
                        "secret_env": "SBX_TWO_SEC",
                        "password_env": "SBX_TWO_PWD",
                        "margin_mode": "cross",
                        "leverage": 2,
                        "client_id_prefix": "sb2",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies.yaml"
    strategies_yaml.write_text(
        yaml.safe_dump(
            {
                "portfolio_risk": {
                    "max_total_open_positions": 4,
                    "max_total_daily_loss_quote": "200",
                },
                "strategies": [
                    {
                        "strategy_id": "strat_sbx_1",
                        "account_id": "sbx_one",
                        "environment": "sandbox",
                        "strategy_name": "Dual_Mode_Regime_Router",
                        "symbol": "BTC/USDT:USDT",
                        "enabled": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("SBX_ONE_KEY", "k1")
    monkeypatch.setenv("SBX_ONE_SEC", "s1")
    monkeypatch.delenv("EXBOT_HEALTH_PORT", raising=False)

    # 仅替换底层网络适配器工厂为 DryRunBackend，绝不 mock run_multi_account_daemon 签名
    from exbot.live import AccountBackendRouter

    dry_backend = DryRunBackend()

    def _fake_get_backend(self: AccountBackendRouter, account_id: str, **kwargs: Any) -> Any:
        return dry_backend

    async def _fake_close_all(self: AccountBackendRouter) -> None:
        return None

    monkeypatch.setattr(AccountBackendRouter, "get_backend", _fake_get_backend)
    monkeypatch.setattr(AccountBackendRouter, "close_all", _fake_close_all)

    db_path = tmp_path / "e2e_multi.sqlite"
    rc = cli_main(
        [
            "multi-watch",
            "--accounts-config",
            str(accounts_yaml),
            "--strategies-config",
            str(strategies_yaml),
            "--account",
            "sbx_one",
            "--state-db",
            str(db_path),
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["command"] == "multi-watch"
    assert data["accounts"] == ["sbx_one"]
    assert "sbx_one" in data["result"]
    assert "sbx_two" not in data["result"]
    assert len(data["result"]["sbx_one"]) == 1
    summary_dict = data["result"]["sbx_one"][0]
    assert summary_dict["checked_intents"] == 0
    assert summary_dict["has_issues"] is False


def test_cli_top_level_exception_masks_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI 顶层未捕获异常必须经 mask_secrets 脱敏后再输出 stderr。"""
    secret_val = "sk_live_verysecret1234567890"

    def _boom(_args: Any) -> int:
        raise RuntimeError(f"upstream crash api_key={secret_val}")

    monkeypatch.setattr("exbot.cli._cmd_status", _boom)
    rc = cli_main(["status"])
    assert rc == 2
    err = capsys.readouterr().err
    assert secret_val not in err
    assert "***" in err


@pytest.mark.asyncio
async def test_telegram_panic_real_supervisor_counts_and_errors(tmp_path: Path) -> None:
    """E2E: Telegram /panic 真实对接 MultiAccountSupervisor.panic_account()，回显撤单/强平数量与异常且脱敏。"""
    from exbot.account_context import AccountContext
    from exbot.supervisor import MultiAccountSupervisor
    from exexec.models import MarketPrecision

    store = IntentStore(tmp_path / "real_sup_panic.sqlite")
    try:
        prec = MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
        )
        # acc_ok: 1 笔已成交 ACTIVE（需强平）+ 1 笔未成交 ENTERING（需撤单）
        backend_ok_fill = DryRunBackend(fill_entries_immediately=True)
        backend_ok_fill.set_price("BTC/USDT:USDT", Decimal("30.00"))
        runner_ok = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store,
            backend=backend_ok_fill,
            account_id="acc_ok",
            client_id_prefix="oka",
        )
        rec_active = await runner_ok.submit_intent(
            _make_intent("ok-active-1", symbol="BTC/USDT:USDT", dry_run=True, account_id="acc_ok"),
            precision=prec,
            reference_price=Decimal("30.00"),
            ts_ms=10_000,
        )
        assert rec_active.status == IntentStatus.ACTIVE

        # 再插入一笔 ENTERING 未成交意图（通过关闭立即成交）
        backend_ok_fill.fill_entries_immediately = False
        rec_entering = await runner_ok.submit_intent(
            _make_intent("ok-enter-1", symbol="ETH/USDT:USDT", dry_run=True, account_id="acc_ok"),
            precision=prec,
            reference_price=Decimal("30.00"),
            ts_ms=10_100,
        )
        assert rec_entering.status == IntentStatus.ENTERING

        # acc_err: 1 笔 ACTIVE，强平时抛异常（含敏感 token）
        secret_tok = "888777:AAFakePanicToken999"
        backend_err = DryRunBackend(fill_entries_immediately=True)
        backend_err.set_price("SOL/USDT:USDT", Decimal("30.00"))
        runner_err = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store,
            backend=backend_err,
            account_id="acc_err",
            client_id_prefix="erb",
        )
        await runner_err.submit_intent(
            _make_intent("err-active-1", symbol="SOL/USDT:USDT", dry_run=True, account_id="acc_err"),
            precision=prec,
            reference_price=Decimal("30.00"),
            ts_ms=10_200,
        )

        async def _fail_exit(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"exchange reject token={secret_tok}")

        runner_err.force_exit_intent = _fail_exit  # type: ignore[method-assign]

        sup = MultiAccountSupervisor(
            contexts={
                "acc_ok": AccountContext(
                    account_id="acc_ok",
                    exchange="binance",
                    environment="sandbox",
                    runner=runner_ok,
                    symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"],
                ),
                "acc_err": AccountContext(
                    account_id="acc_err",
                    exchange="okx",
                    environment="sandbox",
                    runner=runner_err,
                    symbols=["SOL/USDT:USDT"],
                ),
            },
            store=store,
        )

        cfg = TelegramConfig(
            bot_token=secret_tok,
            chat_id="1001",
            allowed_user_ids={9001},
        )
        ctrl = TelegramBotController(
            cfg,
            supervisor=sup,
            send_markup_fn=lambda *_a: None,
            edit_fn=lambda *_a: None,
        )

        # 验证 /status 兼容真实 supervisor.get_status_snapshot() 的 non_terminal_intents 与 active_positions
        st_reply = await ctrl.handle_command(sup, "1001", "/status", user_id=9001)
        assert st_reply is not None
        assert "acc_ok [SANDBOX]" in st_reply
        assert "在途意图: 2" in st_reply
        assert "持仓:" in st_reply

        # 对 acc_ok 执行真实 panic -> 撤单=1 | 强平=1
        ok_reply = await ctrl.handle_callback(
            sup,
            "1001",
            51,
            "action:panic_exec:acc_ok",
            callback_query_id="cb-ok",
            user_id=9001,
        )
        assert ok_reply is not None
        assert "撤单=1 | 强平=1" in ok_reply
        assert sup.get_context("acc_ok").paused is True

        # 对 acc_err 执行真实 panic -> 必须完整回显异常并脱敏，绝不静默吞掉
        err_reply = await ctrl.handle_callback(
            sup,
            "1001",
            52,
            "action:panic_exec:acc_err",
            callback_query_id="cb-err",
            user_id=9001,
        )
        assert err_reply is not None
        assert "异常" in err_reply
        assert "err-active-1" in err_reply
        assert secret_tok not in err_reply
        assert "***" in err_reply
    finally:
        store.close()
