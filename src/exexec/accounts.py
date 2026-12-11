# -*- coding: utf-8 -*-
"""多账号底座（P2-03）：``AccountProfile``、``SecretProvider`` 与 ``AccountRegistry``。

核心设计约束：
1. 密钥读取使用 ``dotenv.dotenv_values`` 与 ``os.environ`` 只读合并，**绝不污染全局 ``os.environ``**；
2. 独立密钥文件强制检查 POSIX 文件权限（非 ``0600``/``0400`` 默认拒绝加载或强告警）；
3. ``AccountRegistry`` 校验 ``account_id`` 与 ``client_id_prefix`` 全局唯一；
4. 所有异常消息仅包含变量名与字段路径，绝不泄漏任何密钥明文。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import re
import stat
from typing import Any, Dict, List, Mapping, Optional, Union

import yaml

from .config import SUPPORTED_EXCHANGES, ConfigError
from .exchanges.base import Secrets
from .models import MarginMode

__all__ = [
    "RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN",
    "AccountProfile",
    "SecretProvider",
    "AccountRegistry",
]

_LOG = logging.getLogger(__name__)

_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CLIENT_PREFIX_RE = re.compile(r"^[A-Za-z0-9]{2,8}$")
RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN = 4
_VALID_ENVIRONMENTS = frozenset({"live", "sandbox"})


@dataclass(frozen=True)
class AccountProfile:
    """单个交易所账号的不可变元数据配置。"""

    account_id: str
    exchange: str
    environment: str = "sandbox"
    env_file: Optional[str] = None
    api_key_env: str = ""
    secret_env: str = ""
    password_env: Optional[str] = None
    margin_mode: MarginMode = MarginMode.ISOLATED
    hedge_mode: bool = False
    allow_position_mode_switch: bool = False
    allow_virtual_subledger_concurrency: bool = False
    allow_oneway_multi_strategy: bool = False
    recv_window_ms: int = 5000
    timeout_ms: int = 10000
    client_id_prefix: str = ""
    egress_ip: str = "default"
    default_symbol: str = ""
    default_type: Optional[str] = None
    leverage: int = 1
    policy: Dict[str, Any] = field(default_factory=dict)
    runner: Dict[str, Any] = field(default_factory=dict)
    audit_profile: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        acc_id = str(self.account_id or "").strip()
        if not acc_id or not _ACCOUNT_ID_RE.match(acc_id):
            raise ConfigError(
                f"account_id 非法: {self.account_id!r}（仅允许字母/数字/下划线/连字符，1-64 字符）",
                key="account_id",
            )
        object.__setattr__(self, "account_id", acc_id)

        ex = str(self.exchange or "").strip().lower()
        if ex not in SUPPORTED_EXCHANGES:
            raise ConfigError(
                f"accounts.{acc_id}.exchange 非法: {self.exchange!r}，可选: {', '.join(SUPPORTED_EXCHANGES)}",
                key=f"accounts.{acc_id}.exchange",
            )
        object.__setattr__(self, "exchange", ex)

        env = str(self.environment or "").strip().lower()
        if env not in _VALID_ENVIRONMENTS:
            raise ConfigError(
                f"accounts.{acc_id}.environment 非法: {self.environment!r}，必须为 live 或 sandbox",
                key=f"accounts.{acc_id}.environment",
            )
        object.__setattr__(self, "environment", env)

        mode = self.margin_mode if isinstance(self.margin_mode, MarginMode) else MarginMode.from_value(self.margin_mode)
        object.__setattr__(self, "margin_mode", mode)

        if int(self.recv_window_ms) <= 0:
            raise ConfigError(
                f"accounts.{acc_id}.recv_window_ms 必须 > 0，当前 {self.recv_window_ms}",
                key=f"accounts.{acc_id}.recv_window_ms",
            )
        if int(self.timeout_ms) <= 0:
            raise ConfigError(
                f"accounts.{acc_id}.timeout_ms 必须 > 0，当前 {self.timeout_ms}",
                key=f"accounts.{acc_id}.timeout_ms",
            )
        if int(self.leverage) < 1:
            raise ConfigError(
                f"accounts.{acc_id}.leverage 必须 >= 1，当前 {self.leverage}",
                key=f"accounts.{acc_id}.leverage",
            )

        prefix = str(self.client_id_prefix or "").strip()
        if prefix and not _CLIENT_PREFIX_RE.match(prefix):
            raise ConfigError(
                f"accounts.{acc_id}.client_id_prefix 非法: {prefix!r}（必须为 2-8 位字母数字）",
                key=f"accounts.{acc_id}.client_id_prefix",
            )
        object.__setattr__(self, "client_id_prefix", prefix)
        object.__setattr__(self, "hedge_mode", bool(self.hedge_mode))
        object.__setattr__(self, "allow_position_mode_switch", bool(self.allow_position_mode_switch))
        object.__setattr__(
            self,
            "allow_virtual_subledger_concurrency",
            bool(self.allow_virtual_subledger_concurrency),
        )
        object.__setattr__(
            self,
            "allow_oneway_multi_strategy",
            bool(self.allow_oneway_multi_strategy),
        )
        object.__setattr__(self, "recv_window_ms", int(self.recv_window_ms))
        object.__setattr__(self, "timeout_ms", int(self.timeout_ms))
        object.__setattr__(self, "leverage", int(self.leverage))
        object.__setattr__(self, "egress_ip", str(self.egress_ip or "default").strip() or "default")
        object.__setattr__(self, "default_symbol", str(self.default_symbol or "").strip())
        raw_default_type = (
            str(self.default_type).strip().lower()
            if self.default_type is not None
            else ""
        )
        object.__setattr__(self, "default_type", raw_default_type or None)

    @property
    def sandbox(self) -> bool:
        """是否为沙盒/模拟盘环境。"""
        return self.environment == "sandbox"

    @property
    def name(self) -> str:
        """与 ``ExchangeConfig.name`` 兼容的别名。"""
        return self.exchange

    @property
    def symbol(self) -> str:
        """与 ``MarketConfig.symbol`` 兼容的别名。"""
        return self.default_symbol


def _read_dotenv_file(env_path: Path) -> Dict[str, str]:
    """仅读取指定 ``.env`` 文件为局部字典，**绝不写入 ``os.environ``**。"""
    try:
        from dotenv import dotenv_values
    except ImportError:  # pragma: no cover
        dotenv_values = None

    if dotenv_values is not None:
        raw = dotenv_values(dotenv_path=str(env_path))
        return {str(k): str(v) for k, v in raw.items() if k and v is not None}

    result: Dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result[key] = value
    return result


class SecretProvider:
    """隔离式多账号密钥读取器（不污染 ``os.environ``，校验文件权限）。"""

    def __init__(
        self,
        *,
        base_dir: Optional[Union[str, Path]] = None,
        strict_permissions: bool = True,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd()
        self._strict_permissions = bool(strict_permissions)
        self._environ = environ  # 默认运行时动态读取 os.environ（只读）

    def _resolve_env_path(self, env_file: str) -> Path:
        p = Path(env_file)
        if not p.is_absolute():
            p = (self._base_dir / p).resolve()
        return p

    def _check_permissions(self, env_path: Path, account_id: str) -> None:
        if os.name != "posix":  # pragma: no cover
            return
        try:
            mode = stat.S_IMODE(env_path.stat().st_mode)
        except OSError as exc:
            raise ConfigError(
                f"accounts.{account_id}.env_file 无法读取文件状态: {env_path} ({exc})",
                key=f"accounts.{account_id}.env_file",
            ) from exc
        # group/other 有任何读/写/执行位即视为权限过宽（必须 <= 0o600）
        if (mode & 0o077) != 0:
            msg = (
                f"accounts.{account_id}.env_file 权限过宽（当前 {oct(mode)}，要求 0o600）: {env_path}"
            )
            if self._strict_permissions:
                raise ConfigError(msg, key=f"accounts.{account_id}.env_file")
            _LOG.warning("%s", msg)

    def get_secrets(self, profile: AccountProfile) -> Secrets:
        """为指定 ``AccountProfile`` 解析 ``Secrets``，绝不修改 ``os.environ``。"""
        merged: Dict[str, str] = {}
        if profile.env_file:
            env_path = self._resolve_env_path(profile.env_file)
            if env_path.is_file():
                self._check_permissions(env_path, profile.account_id)
                merged.update(_read_dotenv_file(env_path))
            else:
                _LOG.debug(
                    "accounts.%s.env_file 不存在（将回退只读进程环境变量）: %s",
                    profile.account_id,
                    env_path,
                )

        # 进程环境变量优先（只读合并，不写回 os.environ）
        proc_env = self._environ if self._environ is not None else os.environ
        for k, v in proc_env.items():
            if v is not None:
                merged[k] = v

        problems: List[str] = []

        def _read(var_name: Optional[str], field_name: str) -> Optional[str]:
            if not isinstance(var_name, str) or not var_name.strip():
                problems.append(f"accounts.{profile.account_id}.{field_name}: 未配置环境变量名")
                return None
            name = var_name.strip()
            val = merged.get(name, "")
            if not str(val).strip():
                problems.append(
                    f"accounts.{profile.account_id}.{field_name}: 环境变量 {name} 未设置或为空"
                )
                return None
            return str(val).strip()

        api_key = _read(profile.api_key_env, "api_key_env")
        secret = _read(profile.secret_env, "secret_env")
        password: Optional[str] = None
        if profile.exchange == "okx":
            password = _read(profile.password_env, "password_env")
        elif profile.password_env:
            raw_pwd = merged.get(profile.password_env.strip(), "")
            password = str(raw_pwd).strip() or None

        if problems:
            raise ConfigError(
                "账号密钥环境变量缺失:\n" + "\n".join(f"  - {item}" for item in problems),
                key=f"accounts.{profile.account_id}",
            )

        return Secrets(
            api_key=api_key or "",
            secret=secret or "",
            password=password,
            sandbox=profile.sandbox,
            account_id=profile.account_id,
        )


class AccountRegistry:
    """多账号注册表：加载并校验 ``configs/accounts.yaml``。"""

    def __init__(self, profiles: Mapping[str, AccountProfile]) -> None:
        self._profiles: Dict[str, AccountProfile] = {}
        seen_prefixes: Dict[str, str] = {}
        for acc_id, prof in profiles.items():
            if not isinstance(prof, AccountProfile):
                raise ConfigError(
                    f"accounts.{acc_id}: 期望 AccountProfile，收到 {type(prof).__name__}",
                    key=f"accounts.{acc_id}",
                )
            if prof.account_id != acc_id:
                raise ConfigError(
                    f"accounts.{acc_id}: 键名与 profile.account_id({prof.account_id!r}) 不一致",
                    key=f"accounts.{acc_id}",
                )
            if acc_id in self._profiles:
                raise ConfigError(f"重复的 account_id: {acc_id!r}", key=f"accounts.{acc_id}")
            if prof.client_id_prefix:
                low_prefix = prof.client_id_prefix.lower()
                if low_prefix in seen_prefixes:
                    raise ConfigError(
                        f"accounts.{acc_id}.client_id_prefix {prof.client_id_prefix!r} "
                        f"与账号 {seen_prefixes[low_prefix]!r} 冲突（必须全局唯一）",
                        key=f"accounts.{acc_id}.client_id_prefix",
                    )
                seen_prefixes[low_prefix] = acc_id
            self._profiles[acc_id] = prof

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AccountRegistry":
        if not isinstance(data, Mapping):
            raise ConfigError("accounts 配置顶层必须是映射（dict）", key="accounts")
        raw_accounts = data.get("accounts")
        if not isinstance(raw_accounts, Mapping) or not raw_accounts:
            raise ConfigError("accounts 配置缺少非空的 'accounts' 段", key="accounts")

        profiles: Dict[str, AccountProfile] = {}
        for acc_id, raw in raw_accounts.items():
            if not isinstance(raw, Mapping):
                raise ConfigError(f"accounts.{acc_id}: 必须是映射", key=f"accounts.{acc_id}")
            acc_id_str = str(acc_id).strip()
            policy_raw = raw.get("policy")
            policy = dict(policy_raw) if isinstance(policy_raw, Mapping) else {}
            runner_raw = raw.get("runner")
            runner_cfg = dict(runner_raw) if isinstance(runner_raw, Mapping) else {}
            audit_profile_raw = raw.get("audit_profile")
            audit_profile_cfg = dict(audit_profile_raw) if isinstance(audit_profile_raw, Mapping) else {}
            profiles[acc_id_str] = AccountProfile(
                account_id=acc_id_str,
                exchange=str(raw.get("exchange") or ""),
                environment=str(raw.get("environment") or "sandbox"),
                env_file=raw.get("env_file"),
                api_key_env=str(raw.get("api_key_env") or ""),
                secret_env=str(raw.get("secret_env") or ""),
                password_env=raw.get("password_env"),
                margin_mode=raw.get("margin_mode", MarginMode.ISOLATED),
                hedge_mode=bool(raw.get("hedge_mode", False)),
                allow_position_mode_switch=bool(raw.get("allow_position_mode_switch", False)),
                allow_virtual_subledger_concurrency=bool(
                    raw.get("allow_virtual_subledger_concurrency", False)
                ),
                allow_oneway_multi_strategy=bool(
                    raw.get("allow_oneway_multi_strategy", False)
                ),
                recv_window_ms=int(raw.get("recv_window_ms", 5000)),
                timeout_ms=int(raw.get("timeout_ms", 10000)),
                client_id_prefix=str(raw.get("client_id_prefix") or ""),
                egress_ip=str(raw.get("egress_ip") or "default"),
                default_symbol=str(raw.get("default_symbol") or raw.get("symbol") or ""),
                default_type=raw.get("default_type"),
                leverage=int(raw.get("leverage", 1)),
                policy=policy,
                runner=runner_cfg,
                audit_profile=audit_profile_cfg,
            )
        return cls(profiles)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "AccountRegistry":
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise ConfigError(f"账号配置文件不存在: {yaml_path}", path=str(yaml_path))
        try:
            loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"无法解析 YAML 文件 {yaml_path}: {exc}", path=str(yaml_path)) from exc
        if loaded is None:
            raise ConfigError(f"账号配置文件为空: {yaml_path}", path=str(yaml_path))
        return cls.from_dict(loaded)

    def get(self, account_id: str) -> AccountProfile:
        key = str(account_id or "").strip()
        if key not in self._profiles:
            raise ConfigError(
                f"未知 account_id: {account_id!r}，已注册账号: {', '.join(sorted(self._profiles))}",
                key="account_id",
            )
        return self._profiles[key]

    def list_ids(self) -> List[str]:
        return sorted(self._profiles.keys())

    @property
    def profiles(self) -> Dict[str, AccountProfile]:
        return dict(self._profiles)

    def __contains__(self, account_id: object) -> bool:
        return str(account_id) in self._profiles

    def __len__(self) -> int:
        return len(self._profiles)
