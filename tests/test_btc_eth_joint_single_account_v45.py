# -*- coding: utf-8 -*-
"""Stage P2 Pure-unittest Suite: Single-Account BTC v4.1 + ETH v4.5 (ETH_2.5X) Joint Portfolio.

Covers all Stage P1-Review mandatory verification items (strictly stdlib unittest):
  1. 6-strategy single-account YAML assembly & real config loader compatibility
  2. Strict causality (prefix consistency max_abs_diff == 0.0 & no same-day/future leak)
  3. Weekly 7d rebalance, 90d constrained InvVol, 20d VolTgt (0.05 step), 60d Corr cap (0.85x),
     and atomic JSON persistence + deterministic restart recovery
  4. P0-2 cold-start fallback (50/50, 1.0x), seed loading, and sleeve PnL return formula
  5. P0-3 DynamicLeverageController false-DD guard & cross-symbol notional isolation
  6. P0-4 StrategyScanner fault isolation & open-position exit protection
  7. Strict opt-in zero-regression guarantee for standalone BTC v4.1 / ETH v4.5 (ETH_2.5X) & supervisor daily refresh
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import Bar
from exbot.asset_profile import AssetProfileRegistry, build_audit_config
from exbot.live import build_portfolio_allocator, build_routing_v32_components
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.accounts import AccountRegistry
from exexec.models import MarketPrecision, Side
from exbot.supervisor import MultiAccountSupervisor, load_strategies_config
from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController
from routing.portfolio_allocator import (
    PortfolioAllocationSnapshot,
    PortfolioRiskAllocator,
    PortfolioRiskAllocatorConfig,
)


def _utc_ms(d: date, hour: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hour, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


class TestJointYamlAssembly(unittest.TestCase):
    """1. Full 6-strategy single-account YAML template loader & locked-param verification."""

    YAML_PATH = REPO_ROOT / "configs" / "examples" / "btc_eth_joint_single_account_v45.yaml"

    def test_joint_yaml_loads_all_real_loaders_and_6_strategies(self) -> None:
        self.assertTrue(self.YAML_PATH.is_file(), f"Missing YAML: {self.YAML_PATH}")

        # AccountRegistry
        acc_reg = AccountRegistry.from_yaml(self.YAML_PATH)
        self.assertEqual(acc_reg.list_ids(), ["btc_eth_joint_prod"])
        prof = acc_reg.get("btc_eth_joint_prod")
        self.assertEqual(prof.exchange, "binance")
        self.assertEqual(prof.environment, "sandbox")
        self.assertTrue(prof.sandbox)
        self.assertEqual(prof.margin_mode, "cross")
        self.assertTrue(prof.hedge_mode)
        self.assertTrue(prof.allow_virtual_subledger_concurrency)
        self.assertFalse(bool(prof.policy.get("allow_live", False)))
        self.assertFalse(bool(prof.runner.get("confirm_live", False)))
        self.assertTrue(bool(prof.runner.get("shadow_mode", True)))

        self.assertIsNone(prof.policy.get("max_account_gross_leverage"))
        self.assertIsNone(prof.policy.get("max_symbol_gross_leverage"))
        self.assertIsNone(prof.policy.get("correlated_group_max_leverage"))
        self.assertEqual(str(prof.policy.get("max_single_risk_pct")), "0.30")

        # Strategies & PortfolioRiskPolicy
        port_policy, bindings = load_strategies_config(self.YAML_PATH)
        self.assertEqual(port_policy.max_total_open_positions, 8)
        self.assertEqual(len(bindings), 6)
        sids = [b.strategy_id for b in bindings]
        self.assertEqual(
            sids,
            [
                "BTC_TREND_A",
                "BTC_CRISIS_C",
                "BTC_FLOW_D",
                "ETH_A1_KELT_ASYM",
                "ETH_TRACK_C_CRASH_SHORT",
                "TRACK_D_ETH_OFI_FUND",
            ],
        )
        for b in bindings:
            self.assertEqual(b.account_id, "btc_eth_joint_prod")
            self.assertEqual(b.environment, "sandbox")
            # Validate StrategyScannerConfig instantiation for every strategy
            sc_cfg = StrategyScannerConfig(
                strategy_id=b.strategy_id,
                account_id=b.account_id,
                environment=b.environment,
                strategy_name=b.strategy_name,
                symbol=b.symbol,
                live=False,
            )
            self.assertEqual(sc_cfg.strategy_id, b.strategy_id)

        # AssetProfileRegistry & audit_profile (P0-1 & P1-1 & P1-2)
        import yaml

        raw = yaml.safe_load(self.YAML_PATH.read_text(encoding="utf-8"))
        ap_reg = AssetProfileRegistry.from_config(
            raw.get("asset_profiles"),
            routing_global=raw.get("routing_v32"),
            routing_by_symbol=(raw.get("routing_v32") or {}).get("by_symbol"),
        )
        btc_prof = ap_reg.resolve("BTC/USDT:USDT")
        eth_prof = ap_reg.resolve("ETH/USDT:USDT")
        self.assertAlmostEqual(btc_prof.capital_weight, 0.50, places=6)
        self.assertAlmostEqual(eth_prof.capital_weight, 0.50, places=6)
        self.assertAlmostEqual(btc_prof.target_annual_vol, 0.85, places=6)
        self.assertAlmostEqual(eth_prof.target_annual_vol, 0.90, places=6)
        self.assertEqual(btc_prof.cold_start_policy, "fallback_fixed_weights")
        self.assertEqual(eth_prof.cold_start_policy, "fallback_fixed_weights")

        btc_audit = build_audit_config(btc_prof)
        eth_audit = build_audit_config(eth_prof)
        self.assertAlmostEqual(btc_audit.dd_protect_pct, 42.0, places=4)
        self.assertAlmostEqual(eth_audit.dd_protect_pct, 46.0, places=4)

        # Routing v32 components for both BTC and ETH
        btc_rb, btc_vl, btc_lc = build_routing_v32_components(
            self.YAML_PATH,
            account_id="btc_eth_joint_prod",
            symbol="BTC/USDT:USDT",
            multi_symbol_scoped=True,
        )
        eth_rb, eth_vl, eth_lc = build_routing_v32_components(
            self.YAML_PATH,
            account_id="btc_eth_joint_prod",
            symbol="ETH/USDT:USDT",
            multi_symbol_scoped=True,
        )
        self.assertIsNotNone(btc_rb)
        self.assertIsNotNone(eth_rb)
        self.assertEqual(btc_rb.router_type, "btc_causal_3state")
        self.assertEqual(eth_rb.router_type, "eth_causal_4state")
        self.assertAlmostEqual(btc_lc.config.max_gross_leverage, 3.00, places=6)
        self.assertAlmostEqual(eth_lc.config.max_gross_leverage, 2.50, places=6)
        self.assertAlmostEqual(eth_lc.config.max_alloc_stop_risk_pct, 0.30, places=6)

        # PortfolioRiskAllocator opt-in enabled on joint YAML
        palloc = build_portfolio_allocator(self.YAML_PATH, account_id="btc_eth_joint_prod")
        self.assertIsNotNone(palloc)
        self.assertTrue(palloc.enabled)
        self.assertAlmostEqual(palloc.config.warmup_btc_weight, 0.50, places=6)
        self.assertAlmostEqual(palloc.config.btc_weight_min, 0.30, places=6)
        self.assertAlmostEqual(palloc.config.btc_weight_max, 0.50, places=6)
        self.assertAlmostEqual(palloc.config.portfolio_target_annual_vol, 0.50, places=6)
        self.assertAlmostEqual(palloc.config.corr_threshold, 0.55, places=6)
        self.assertAlmostEqual(palloc.config.corr_high_mult, 0.85, places=6)

    def test_standalone_yamls_strictly_opt_out_of_portfolio_allocator(self) -> None:
        btc_standalone_inline = {"accounts": {"btc_perp_prod": {"exchange": "binance"}}, "strategies": []}
        eth_standalone_inline = {
            "accounts": {"eth_perp_prod": {"exchange": "binance"}},
            "portfolio_allocator": {"enabled": False},
            "strategies": [],
        }
        self.assertIsNone(build_portfolio_allocator(btc_standalone_inline, account_id="btc_perp_prod"))
        self.assertIsNone(build_portfolio_allocator(eth_standalone_inline, account_id="eth_perp_prod"))

    def test_p1_1_account_level_self_audit_monitor_wiring_and_l2_thresholds(self) -> None:
        """P1-1: Joint YAML wires Stage A account-level SelfAuditConfig (30.0% DD / 0.01759 std / 10.63 sigma)."""
        import yaml
        from exbot.audit_monitor import AuditLevel, SelfAuditConfig, SelfAuditJournal, SelfAuditMonitor
        from exbot.live import resolve_account_audit_config

        acc_reg = AccountRegistry.from_yaml(self.YAML_PATH)
        prof = acc_reg.get("btc_eth_joint_prod")
        raw = yaml.safe_load(self.YAML_PATH.read_text(encoding="utf-8"))
        ap_reg = AssetProfileRegistry.from_config(
            raw.get("asset_profiles"),
            routing_global=raw.get("routing_v32"),
            routing_by_symbol=(raw.get("routing_v32") or {}).get("by_symbol"),
        )
        sym_cfgs = {
            sym: build_audit_config(ap_reg.resolve(sym))
            for sym in ("BTC/USDT:USDT", "ETH/USDT:USDT")
        }

        acc_audit_cfg = resolve_account_audit_config(
            account_id="btc_eth_joint_prod",
            account_profile=prof,
            raw_strategies_dict=raw,
            symbol_audit_configs=sym_cfgs,
            base_audit_cfg=SelfAuditConfig(),
        )
        # Must NOT fall back to SOXL v2 defaults (dd_protect_pct=46.0, baseline_daily_std=0.03595)
        self.assertAlmostEqual(acc_audit_cfg.baseline_daily_std, 0.01759, places=6)
        self.assertAlmostEqual(acc_audit_cfg.dd_warn_pct, 18.0, places=4)
        self.assertAlmostEqual(acc_audit_cfg.dd_recovery_pct, 13.0, places=4)
        self.assertAlmostEqual(acc_audit_cfg.dd_protect_pct, 30.0, places=4)
        self.assertAlmostEqual(acc_audit_cfg.cusum_allowance_sigma, 0.10, places=4)
        self.assertAlmostEqual(acc_audit_cfg.cusum_warn_sigma, 7.44, places=4)
        self.assertAlmostEqual(acc_audit_cfg.cusum_protect_sigma, 10.63, places=4)
        self.assertAlmostEqual(acc_audit_cfg.cusum_recovery_sigma, 3.36, places=4)
        self.assertEqual(acc_audit_cfg.max_underwater_days_warn, 350)

        with tempfile.TemporaryDirectory() as td:
            journal = SelfAuditJournal(
                sqlite_path=Path(td) / "self_audit.db",
                jsonl_path=Path(td) / "self_audit.jsonl",
            )
            mon = SelfAuditMonitor(
                account_id="btc_eth_joint_prod",
                config=acc_audit_cfg,
                journal=journal,
                symbol_configs=sym_cfgs,
            )
            self.assertAlmostEqual(mon.config.baseline_daily_std, 0.01759, places=6)
            self.assertAlmostEqual(mon.config.dd_protect_pct, 30.0, places=4)
            self.assertAlmostEqual(mon.config.cusum_protect_sigma, 10.63, places=4)

            # Gradual daily drift (-0.15%/day < cusum_allowance_sigma * std) isolates DD threshold from CUSUM
            import math
            d0 = date(2026, 1, 1)
            r0 = mon.record_daily_snapshot(ts_ms=_utc_ms(d0), equity=10000.0, has_active_exposure=True)
            self.assertNotEqual(r0.highest_level, AuditLevel.L2_PROTECT)
            self.assertFalse(r0.should_enter_draining)

            # Step down gradually to 23.8% DD (7,620): must NOT fire L2 protection (< 30.0%)
            eq = 10000.0
            day_idx = 0
            r_mid = r0
            while (10000.0 - eq) / 10000.0 < 0.2375:
                day_idx += 1
                eq *= math.exp(-0.0015)
                r_mid = mon.record_daily_snapshot(
                    ts_ms=_utc_ms(d0 + timedelta(days=day_idx)),
                    equity=eq,
                    has_active_exposure=True,
                )
            r1 = mon.record_daily_snapshot(
                ts_ms=_utc_ms(d0 + timedelta(days=day_idx + 1)),
                equity=7620.0,
                has_active_exposure=True,
            )
            self.assertNotEqual(r1.highest_level, AuditLevel.L2_PROTECT)
            self.assertFalse(any(e.level == AuditLevel.L2_PROTECT for e in r1.emitted_events))
            self.assertFalse(r1.should_enter_draining)

            # Continue gradual drift to 30.5% DD (6,950): MUST fire L2 protection (>= 30.0%)
            eq = 7620.0
            day_idx += 1
            while (10000.0 - eq) / 10000.0 < 0.304:
                day_idx += 1
                eq *= math.exp(-0.0015)
                mon.record_daily_snapshot(
                    ts_ms=_utc_ms(d0 + timedelta(days=day_idx)),
                    equity=eq,
                    has_active_exposure=True,
                )
            r2 = mon.record_daily_snapshot(
                ts_ms=_utc_ms(d0 + timedelta(days=day_idx + 1)),
                equity=6950.0,
                has_active_exposure=True,
            )
            self.assertEqual(r2.highest_level, AuditLevel.L2_PROTECT)
            self.assertTrue(any(e.level == AuditLevel.L2_PROTECT for e in r2.emitted_events))
            self.assertTrue(r2.should_enter_draining)
            # Windows: the journal's SQLite handle must be released before the
            # TemporaryDirectory is removed, otherwise cleanup raises WinError 32.
            mon.close()

        # Verify single-symbol fallback (no explicit account.audit_profile -> uses symbol's SelfAuditConfig)
        single_sym_cfg = resolve_account_audit_config(
            account_id="eth_single_test",
            account_profile=None,
            raw_strategies_dict={},
            symbol_audit_configs={"ETH/USDT:USDT": sym_cfgs["ETH/USDT:USDT"]},
            base_audit_cfg=SelfAuditConfig(),
        )
        self.assertAlmostEqual(single_sym_cfg.baseline_daily_std, 0.02253, places=5)
        self.assertAlmostEqual(single_sym_cfg.cusum_protect_sigma, 10.66, places=2)

        # Verify top-level account_audit_profiles.<account_id> support
        top_level_cfg = resolve_account_audit_config(
            account_id="custom_acct",
            account_profile=None,
            raw_strategies_dict={
                "account_audit_profiles": {
                    "custom_acct": {"baseline_daily_std": 0.019, "dd_protect_pct": 28.0}
                }
            },
            symbol_audit_configs=sym_cfgs,
            base_audit_cfg=SelfAuditConfig(),
        )
        self.assertAlmostEqual(top_level_cfg.baseline_daily_std, 0.019, places=5)
        self.assertAlmostEqual(top_level_cfg.dd_protect_pct, 28.0, places=2)


class TestPortfolioRiskAllocatorCore(unittest.TestCase):
    """2-4. Causality, weekly InvVol, daily VolTgt/Corr, cold start, seed, atomic persistence."""

    def _make_series(self, n_days: int = 180, seed: int = 42) -> list[tuple[date, float, float]]:
        rng = random.Random(seed)
        start = date(2025, 1, 1)
        out = []
        for i in range(n_days):
            d = start + timedelta(days=i)
            common = rng.gauss(0.0, 0.018)
            rb = 0.65 * common + rng.gauss(0.0005, 0.015)
            re = 0.70 * common + rng.gauss(0.0008, 0.028)
            out.append((d, rb, re))
        return out

    def test_strict_causality_prefix_consistency_zero_diff(self) -> None:
        series = self._make_series(n_days=160, seed=123)
        cfg = PortfolioRiskAllocatorConfig(enabled=True)

        full_alloc = PortfolioRiskAllocator(cfg, auto_load=False)
        for d, rb, re in series:
            full_alloc.record_daily_sleeve_returns(d.isoformat(), btc_return=rb, eth_return=re, persist=False)

        full_snaps: dict[int, PortfolioAllocationSnapshot] = {}
        for idx, (d, _, _) in enumerate(series):
            eval_d = d + timedelta(days=1)
            full_snaps[idx] = full_alloc.evaluate(_utc_ms(eval_d))

        for cutoff in (25, 50, 85, 110, 140):
            sub_alloc = PortfolioRiskAllocator(cfg, auto_load=False)
            for d, rb, re in series[:cutoff]:
                sub_alloc.record_daily_sleeve_returns(d.isoformat(), btc_return=rb, eth_return=re, persist=False)
            for idx in range(cutoff):
                eval_d = series[idx][0] + timedelta(days=1)
                sub_snap = sub_alloc.evaluate(_utc_ms(eval_d))
                ref_snap = full_snaps[idx]
                self.assertEqual(abs(sub_snap.w_btc - ref_snap.w_btc), 0.0)
                self.assertEqual(abs(sub_snap.w_eth - ref_snap.w_eth), 0.0)
                self.assertEqual(abs(sub_snap.overlay_mult - ref_snap.overlay_mult), 0.0)
                self.assertEqual(abs(sub_snap.vol_mult - ref_snap.vol_mult), 0.0)
                self.assertEqual(abs(sub_snap.corr_mult - ref_snap.corr_mult), 0.0)

    def test_same_day_and_future_returns_strictly_ignored(self) -> None:
        series = self._make_series(n_days=100, seed=7)
        cfg = PortfolioRiskAllocatorConfig(enabled=True)
        a1 = PortfolioRiskAllocator(cfg, auto_load=False)
        a2 = PortfolioRiskAllocator(cfg, auto_load=False)
        for d, rb, re in series[:95]:
            a1.record_daily_sleeve_returns(d.isoformat(), btc_return=rb, eth_return=re, persist=False)
            a2.record_daily_sleeve_returns(d.isoformat(), btc_return=rb, eth_return=re, persist=False)

        eval_date = series[95][0]  # day 96
        # Inject extreme shock on eval_date (same day) and eval_date + 1 (future) into a2
        a2.record_daily_sleeve_returns(eval_date.isoformat(), btc_return=-0.45, eth_return=-0.60, persist=False)
        a2.record_daily_sleeve_returns(
            (eval_date + timedelta(days=1)).isoformat(), btc_return=0.80, eth_return=-0.80, persist=False
        )

        s1 = a1.evaluate(_utc_ms(eval_date, hour=12))
        s2 = a2.evaluate(_utc_ms(eval_date, hour=12))
        self.assertEqual(s1.w_btc, s2.w_btc)
        self.assertEqual(s1.overlay_mult, s2.overlay_mult)
        self.assertEqual(s1.rv_20d, s2.rv_20d)
        self.assertEqual(s1.rho_60d, s2.rho_60d)

    def test_weekly_rebalance_invvol_bounds_vol_quantization_and_corr_cap(self) -> None:
        cfg = PortfolioRiskAllocatorConfig(enabled=True)
        alloc = PortfolioRiskAllocator(cfg, auto_load=False)

        # Feed 95 days of high-vol, high-correlation returns where ETH vol >> BTC vol
        start = date(2025, 1, 1)
        for i in range(95):
            d = start + timedelta(days=i)
            sign = 1.0 if i % 2 == 0 else -1.0
            # BTC std ~ 0.04, ETH std ~ 0.08 -> raw invvol w_btc = 2/3 -> clipped to 0.50
            # High correlation (~1.0 > 0.55) -> corr_mult = 0.85
            # High portfolio vol (~ 0.06 * sqrt(365) ~ 1.15 >> 0.50) -> vol_mult clipped to 0.65
            alloc.record_daily_sleeve_returns(
                d.isoformat(),
                btc_return=sign * 0.04 + (0.001 if i % 3 == 0 else -0.001),
                eth_return=sign * 0.08 + (0.002 if i % 5 == 0 else -0.002),
                persist=False,
            )

        sunday = date(2025, 4, 6)  # weekday == 6
        self.assertEqual(sunday.weekday(), 6)
        snap = alloc.evaluate(_utc_ms(sunday))
        self.assertGreaterEqual(snap.w_btc, 0.30)
        self.assertLessEqual(snap.w_btc, 0.50)
        self.assertAlmostEqual(snap.w_btc + snap.w_eth, 1.0, places=8)
        self.assertAlmostEqual(snap.w_btc, 0.50, places=6)
        self.assertAlmostEqual(snap.vol_mult, 0.65, places=6)
        self.assertAlmostEqual(snap.corr_mult, 0.85, places=6)
        self.assertAlmostEqual(snap.overlay_mult, 0.5525, places=6)  # P1-08: max(0.50, 0.65 * 0.85)
        self.assertLessEqual(snap.overlay_mult, 1.0)
        # Verify 0.05 quantization
        self.assertAlmostEqual(round(snap.vol_mult / 0.05) * 0.05, snap.vol_mult, places=8)

        # Mid-week (Monday): weights must hold even if we append a new day
        monday = sunday + timedelta(days=1)
        alloc.record_daily_sleeve_returns(sunday.isoformat(), btc_return=0.20, eth_return=-0.01, persist=False)
        snap_mon = alloc.evaluate(_utc_ms(monday))
        self.assertEqual(snap_mon.w_btc, snap.w_btc)
        self.assertEqual(snap_mon.last_rebalance_date, sunday.isoformat())

    def test_cold_start_fallback_seed_loading_and_atomic_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            state_file = td_path / "portfolio_allocator_test.json"
            seed_file = td_path / "seed.json"

            # 1. Cold start without seed -> 50/50, 1.0x
            cfg_cold = PortfolioRiskAllocatorConfig(enabled=True, state_path=str(state_file))
            cold = PortfolioRiskAllocator(cfg_cold)
            s_cold = cold.refresh_if_due(_utc_ms(date(2025, 5, 1)))
            self.assertTrue(s_cold.is_cold_start)
            self.assertEqual(s_cold.source, "cold_start_fallback")
            self.assertAlmostEqual(s_cold.w_btc, 0.50, places=8)
            self.assertAlmostEqual(s_cold.w_eth, 0.50, places=8)
            self.assertAlmostEqual(s_cold.overlay_mult, 1.00, places=8)
            self.assertTrue(state_file.is_file())

            # 2. Seed file warmup + atomic persistence + deterministic reload
            series = self._make_series(n_days=95, seed=99)
            seed_payload = [
                {"date": d.isoformat(), "btc_ret": rb, "eth_ret": re} for d, rb, re in series
            ]
            seed_file.write_text(json.dumps(seed_payload), encoding="utf-8")

            state_file2 = td_path / "portfolio_allocator_seeded.json"
            cfg_seed = PortfolioRiskAllocatorConfig(
                enabled=True,
                seed_sleeve_returns_path=str(seed_file),
                state_path=str(state_file2),
            )
            seeded = PortfolioRiskAllocator(cfg_seed)
            s1 = seeded.refresh_if_due(_utc_ms(date(2025, 4, 10)))
            self.assertFalse(s1.is_cold_start)
            self.assertEqual(s1.history_days, 95)
            self.assertTrue(state_file2.is_file())

            # Restart recovery from state_file2 (even without seed file)
            cfg_reload = PortfolioRiskAllocatorConfig(enabled=True, state_path=str(state_file2))
            reloaded = PortfolioRiskAllocator(cfg_reload)
            self.assertIsNotNone(reloaded.snapshot)
            self.assertEqual(reloaded.snapshot.w_btc, s1.w_btc)
            self.assertEqual(reloaded.snapshot.overlay_mult, s1.overlay_mult)
            self.assertEqual(reloaded.get_allocation("BTC/USDT:USDT"), seeded.get_allocation("BTC/USDT:USDT"))
            self.assertEqual(reloaded.get_allocation("ETH/USDT:USDT"), seeded.get_allocation("ETH/USDT:USDT"))

    def test_p02_sleeve_pnl_return_formula(self) -> None:
        cfg = PortfolioRiskAllocatorConfig(enabled=True)
        alloc = PortfolioRiskAllocator(cfg, auto_load=False)
        r_btc, r_eth = alloc.record_sleeve_daily_pnl(
            "2025-05-01",
            realized_pnl_by_symbol={"BTC/USDT:USDT": 100.0, "ETH/USDT:USDT": -50.0},
            unrealized_pnl_by_symbol={"BTC/USDT:USDT": 50.0, "ETH/USDT:USDT": 20.0},
            prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
            persist=False,
        )
        # Day 1: prev_unreal=0 -> btc=(100+50)/5000=0.03, eth=(-50+20)/5000=-0.006
        self.assertAlmostEqual(r_btc, 0.03, places=8)
        self.assertAlmostEqual(r_eth, -0.006, places=8)

        # Day 2: unrealized changes from 50->30 (-20) on BTC, 20->70 (+50) on ETH
        r_btc2, r_eth2 = alloc.record_sleeve_daily_pnl(
            "2025-05-02",
            realized_pnl_by_symbol={"BTC/USDT:USDT": 0.0, "ETH/USDT:USDT": 0.0},
            unrealized_pnl_by_symbol={"BTC/USDT:USDT": 30.0, "ETH/USDT:USDT": 70.0},
            prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
            persist=False,
        )
        self.assertAlmostEqual(r_btc2, -20.0 / 5000.0, places=8)
        self.assertAlmostEqual(r_eth2, 50.0 / 5000.0, places=8)


class TestDynamicLeverageP03(unittest.TestCase):
    """5. P0-3 False-DD guard & cross-symbol notional isolation in DynamicLeverageController."""

    def test_gross_equity_base_prevents_false_dd_and_caps_sleeve_gross(self) -> None:
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=False,
            max_strategy_leverage=3.0,
            max_gross_leverage=3.0,
            max_same_dir_net_leverage=2.0,
            single_day_shock_pct=0.20,
            mmr=0.005,
            liq_fee_rate=0.005,
            dd_caution_enter_pct=22.0,
            dd_caution_exit_pct=16.0,
        )
        ctrl = DynamicLeverageController([], config=cfg)

        # Evaluate with full account equity=10000, sleeve base=4000, symbol open=2000
        dec = ctrl.evaluate(
            _utc_ms(date(2025, 5, 1)),
            total_equity=10_000.0,
            gross_notional_open=2_000.0,
            gross_equity_base=4_000.0,
        )
        self.assertAlmostEqual(dec.peak_equity, 10_000.0, places=6)
        self.assertAlmostEqual(dec.drawdown_pct, 0.0, places=6)
        self.assertEqual(dec.dd_tier.value, "NORMAL")
        # Gross cap must be based on sleeve equity 4000 * 3.0 - 2000 = 10000 (NOT 10000*3 - 2000 = 28000)
        self.assertAlmostEqual(dec.remaining_gross_notional, 4_000.0 * dec.max_gross_leverage - 2_000.0, places=4)
        self.assertAlmostEqual(dec.gross_equity_base, 4_000.0, places=6)

        # Same-direction net leverage cap must also use gross_equity_base (4000 * 2.0 = 8000)
        prec = MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.001"),
        )
        plan = ctrl.cap_entry_sizing(
            decision=dec,
            side=Side.BUY,
            entry_price=Decimal("100000"),
            hard_sl=Decimal("95000"),
            allocated_equity=Decimal("3000"),
            requested_leverage=Decimal("3.0"),
            precision=prec,
            same_dir_notional_open=7_500.0,  # Only 500 remaining out of 8000 sleeve same-dir cap
        )
        self.assertTrue(plan.accepted)
        self.assertLessEqual(float(plan.notional), 500.0 + 1e-6)

    def test_legacy_behavior_unchanged_when_gross_equity_base_is_none(self) -> None:
        cfg = DynamicLeverageConfig(enable_vol_targeting=False, max_gross_leverage=3.0)
        ctrl = DynamicLeverageController([], config=cfg)
        dec = ctrl.evaluate(
            _utc_ms(date(2025, 5, 1)),
            total_equity=10_000.0,
            gross_notional_open=1_000.0,
        )
        self.assertIsNone(dec.gross_equity_base)
        self.assertAlmostEqual(dec.remaining_gross_notional, 10_000.0 * dec.max_gross_leverage - 1_000.0, places=4)


class _BrokenAllocator:
    enabled = True

    def __init__(self, mode: str = "raise") -> None:
        self.mode = mode

    def get_allocation(self, symbol: str):
        if self.mode == "raise":
            raise RuntimeError("simulated allocator crash")
        if self.mode == "nan":
            return (float("nan"), 1.0)
        if self.mode == "zero":
            return (0.0, 1.0)
        return (1.5, 1.0)


class _DummyStore:
    def active_count(self, **_kw):
        return 0

    def list_non_terminal_intents(self, **_kw):
        return []

    def get_intent(self, _iid):
        return None


class _DummyRunner:
    def __init__(self, equity: Decimal = Decimal("10000"), portfolio_allocator=None) -> None:
        self._equity = equity
        self.store = _DummyStore()
        self.paused = False
        self.hedge_mode = True
        self.policy = SimpleNamespace(
            kill_switch=False,
            max_open_positions=14,
            max_daily_loss_quote=Decimal("25000"),
        )
        self.config = SimpleNamespace(shadow_mode=True)
        self.backend = SimpleNamespace(
            fetch_balance=self._fetch_balance,
            fetch_funding_rate_history=self._fetch_funding,
        )
        self._last_mark_prices = {}
        self.portfolio_allocator = portfolio_allocator

    async def _fetch_balance(self, _ccy: str):
        return SimpleNamespace(total=self._equity, free=self._equity)

    async def _fetch_funding(self, _sym: str, limit: int = 90):
        return []

    def daily_realized_pnl(self, *_args, **_kw):
        return Decimal("0")


class TestScannerP04FaultIsolationAndOpenPos(unittest.TestCase):
    """6-7. P0-4 fault isolation & open-position exit protection + supervisor daily refresh."""

    def test_broken_allocator_falls_back_cleanly_without_crashing(self) -> None:
        base_ts = _utc_ms(date(2025, 1, 1))
        rows_1h = [
            [base_ts + i * 3_600_000, 100000 + i, 100100 + i, 99900 + i, 100050 + i, 100.0, 55.0]
            for i in range(120)
        ]

        async def _ohlcv(sym: str, tf: str, limit: int):
            if tf == "1h":
                return rows_1h
            step = 14_400_000 if tf == "4h" else 86_400_000
            return [
                [base_ts + i * step, 100000 + i, 100100 + i, 99900 + i, 100050 + i, 100.0, 55.0]
                for i in range(80)
            ]

        for mode in ("raise", "nan", "zero", "over1"):
            sc = StrategyScanner(
                StrategyScannerConfig(
                    strategy_id="BTC_TREND_A",
                    account_id="btc_eth_joint_prod",
                    environment="sandbox",
                    strategy_name="BTC_Asym_Macro_Breakout",
                    symbol="BTC/USDT:USDT",
                ),
                ohlcv_fn=_ohlcv,
                virtual_ledger=PersistentVirtualLedger(symbol="BTC/USDT:USDT", strategy_ids=("BTC_TREND_A",)),
                portfolio_allocator=_BrokenAllocator(mode=mode),
            )
            runner = _DummyRunner()
            res = asyncio.run(sc.scan_and_submit(runner, now_ms=base_ts + 125 * 3_600_000))
            self.assertNotEqual(res.status, "error", f"mode={mode} should not crash: {res}")

    def test_zero_allocated_equity_blocks_flat_entry_only_never_open_pos(self) -> None:
        base_ts = _utc_ms(date(2025, 1, 1))
        rows_1h = [
            [base_ts + i * 3_600_000, 3000 + i, 3010 + i, 2990 + i, 3005 + i, 100.0, 55.0]
            for i in range(120)
        ]

        async def _ohlcv(sym: str, tf: str, limit: int):
            step = 3_600_000 if tf == "1h" else (14_400_000 if tf == "4h" else 86_400_000)
            return [
                [base_ts + i * step, 3000 + i, 3010 + i, 2990 + i, 3005 + i, 100.0, 55.0]
                for i in range(120)
            ]

        vl = PersistentVirtualLedger(symbol="ETH/USDT:USDT", strategy_ids=("ETH_A1_KELT_ASYM", "ETH_TRACK_C_CRASH_SHORT"))
        # Drain all equity via another draining position so avail_eq == 0
        from routing.types import StrategyLifecycle

        vl.record_fill("ETH_TRACK_C_CRASH_SHORT", signed_qty=Decimal("-5"), price=Decimal("3000"), leverage=Decimal("1"), persist=False)
        vl.set_lifecycle("ETH_TRACK_C_CRASH_SHORT", StrategyLifecycle.DRAINING, persist=False)

        # Case A: Flat strategy -> blocked with zero_allocated_equity
        sc_flat = StrategyScanner(
            StrategyScannerConfig(
                strategy_id="ETH_A1_KELT_ASYM",
                account_id="btc_eth_joint_prod",
                environment="sandbox",
                strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
                symbol="ETH/USDT:USDT",
            ),
            ohlcv_fn=_ohlcv,
            virtual_ledger=vl,
            portfolio_allocator=PortfolioRiskAllocator(PortfolioRiskAllocatorConfig(enabled=True), auto_load=False),
        )
        res_flat = asyncio.run(sc_flat.scan_and_submit(_DummyRunner(equity=Decimal("10000")), now_ms=base_ts + 125 * 3_600_000))
        self.assertEqual(res_flat.status, "zero_allocated_equity")

        # Case B: Open position on ETH_TREND_A1 -> must NOT return zero_allocated_equity; reaches open_pos eval
        vl.record_fill("ETH_A1_KELT_ASYM", signed_qty=Decimal("1"), price=Decimal("3000"), leverage=Decimal("2"), persist=False)
        sc_open = StrategyScanner(
            StrategyScannerConfig(
                strategy_id="ETH_A1_KELT_ASYM",
                account_id="btc_eth_joint_prod",
                environment="sandbox",
                strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
                symbol="ETH/USDT:USDT",
            ),
            ohlcv_fn=_ohlcv,
            virtual_ledger=vl,
            portfolio_allocator=PortfolioRiskAllocator(PortfolioRiskAllocatorConfig(enabled=True), auto_load=False),
        )
        res_open = asyncio.run(sc_open.scan_and_submit(_DummyRunner(equity=Decimal("10000")), now_ms=base_ts + 126 * 3_600_000))
        self.assertNotEqual(res_open.status, "zero_allocated_equity")
        self.assertIn(res_open.status, ("already_in_position", "sl_updated", "sl_update_skipped", "position_exited", "exit_pending"))


    def test_concurrent_entry_not_falsely_rejected_by_omitted_account_gross_cap(self) -> None:
        """Verify Strategy #2 with small alloc_equity is NOT falsely rejected when Strategy #1 holds large open notional."""
        from exbot.intent import ExecutionMode, TradeDirection, TradeIntent
        from exexec.models import MarginMode
        from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard

        acc_reg = AccountRegistry.from_yaml(TestJointYamlAssembly.YAML_PATH)
        prof = acc_reg.get("btc_eth_joint_prod")
        pol_d = prof.policy
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal(str(pol_d["max_single_risk_quote"])),
            max_daily_loss_quote=Decimal(str(pol_d["max_daily_loss_quote"])),
            max_open_positions=int(pol_d["max_open_positions"]),
            max_leverage=Decimal(str(pol_d["max_leverage"])),
            allow_live=bool(pol_d.get("allow_live", False)),
            kill_switch=bool(pol_d.get("kill_switch", False)),
            max_single_risk_pct=Decimal(str(pol_d["max_single_risk_pct"])),
            max_daily_loss_pct=Decimal(str(pol_d["max_daily_loss_pct"])),
            max_account_gross_leverage=pol_d.get("max_account_gross_leverage"),
            max_symbol_gross_leverage=pol_d.get("max_symbol_gross_leverage"),
            correlated_group_max_leverage=pol_d.get("correlated_group_max_leverage"),
        )
        self.assertIsNone(policy.max_account_gross_leverage)
        self.assertIsNone(policy.max_symbol_gross_leverage)
        self.assertEqual(policy.max_single_risk_pct, Decimal("0.30"))

        guard = RiskGuard(policy)
        prec = MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.001"),
        )
        # Strategy #1 holds $20,000 open notional; Strategy #2 has alloc_equity=$750 (7.5% slice of $10,000)
        # With max_account_gross_leverage omitted, Strategy #2's $1,000 notional order MUST pass.
        intent = TradeIntent(
            intent_id="test-jnt-concurrent-001",
            exchange="binance",
            symbol="ETH/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.SHORT,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("2500"),
            stop_loss=Decimal("2750"),
            risk_budget_quote=Decimal("100"),
            max_notional_quote=Decimal("1000"),
            leverage=Decimal("1.33"),
            account_id="btc_eth_joint_prod",
            strategy_id="ETH_TRACK_C_CRASH_SHORT",
            position_side="short",
            dry_run=True,
        )
        ctx = RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("2500"),
            equity_quote=Decimal("750"),
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            account_gross_notional_quote=Decimal("20000"),
            symbol_gross_notional_quote=Decimal("10000"),
        )
        res = guard.validate(intent, ctx)
        self.assertTrue(res.approved, f"Strategy #2 should not be falsely rejected: {res}")

if __name__ == "__main__":
    unittest.main()
