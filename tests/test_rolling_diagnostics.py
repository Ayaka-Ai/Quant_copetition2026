import copy
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from decimal import Decimal as D

from quant_backtest.execution_diagnostics import holding_spells, execution_diagnostics
from quant_signals.rolling import rolling_specs, merge_predictions, assert_learning_cutoffs
from quant_signals.horizon_diagnostics import mature_horizon_rows
from test_qlib_bridge import fixture
from examples.run_qlib_rolling import assert_replayed_account

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc


class RollingTests(unittest.TestCase):
    def test_first_fold_identical_and_following_folds_have_no_overlap(self):
        _, _, _, cfg = fixture()
        start = dt.date(2024, 1, 1)
        days = [start+dt.timedelta(days=i) for i in range(500) if (start+dt.timedelta(days=i)).weekday() < 5]
        sessions = [SimpleNamespace(session_date=d) for d in days]
        cfg['segments']['test'][1] = '2025-04-01'
        specs = rolling_specs(cfg, sessions, 20)
        self.assertEqual(specs[0]['segments']['train'], cfg['segments']['train'])
        self.assertEqual(specs[0]['segments']['valid'], cfg['segments']['valid'])
        for previous, current in zip(specs, specs[1:]):
            self.assertEqual(previous['segments']['test'][1], current['segments']['test'][0])
            self.assertEqual(previous['model'], current['model'])
            self.assertEqual(current['segments']['train'][0], cfg['segments']['train'][0])
            a = days.index(dt.date.fromisoformat(previous['segments']['test'][0]))
            b = days.index(dt.date.fromisoformat(current['segments']['test'][0]))
            self.assertEqual(b-a, 20)
        self.assertEqual(specs[-1]['segments']['test'][1], cfg['segments']['test'][1])

    def test_invalid_step_and_calendar_rejected(self):
        sessions, _, _, cfg = fixture()
        with self.assertRaises(ValueError): rolling_specs(cfg, sessions, 0)
        with self.assertRaises(ValueError): rolling_specs(cfg, sessions[::-1], 20)

    def test_duplicate_predictions_and_late_models_rejected(self):
        day = dt.date(2025, 2, 1)
        fit = dt.datetime(2025, 1, 31, tzinfo=UTC)
        result, cutoffs = {}, {}
        merge_predictions(result, cutoffs, {(day, 'A'): .1}, fit)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            merge_predictions(result, cutoffs, {(day, 'A'): .2}, fit)
        with self.assertRaisesRegex(ValueError, 'not-yet-ready'):
            merge_predictions({}, {}, {(day, 'B'): .2}, fit+dt.timedelta(days=2))

    def test_cutoff_equality_is_leakage(self):
        _, _, _, cfg = fixture()
        audit = [dict(segment='valid', used_for_learning=True, used_for_prediction=False,
            label_known_at=dt.datetime(2025, 1, 29, tzinfo=UTC),
            feature_available_at=dt.datetime(2025, 1, 20, tzinfo=UTC))]
        with self.assertRaises(AssertionError): assert_learning_cutoffs(audit, cfg)

    def test_horizon_diagnostics_exclude_test_and_match_mature_pool(self):
        sessions, obs, rows, cfg = fixture()
        for row in rows: row['single_model_score'] = .1
        records, excluded = mature_horizon_rows(rows, sessions, obs, cfg, (1, 3))
        self.assertTrue(records)
        self.assertTrue(excluded)
        self.assertTrue(all(r['stage'] in ('train', 'valid') and r['signal_session'] < dt.date(2025, 1, 29) for r in records))
        keys = {h: {(r['stage'], r['signal_session'], r['symbol']) for r in records if r['horizon'] == h} for h in (1, 3)}
        self.assertEqual(keys[1], keys[3])
        self.assertTrue(all(r['label_known_at'] < dt.datetime.fromisoformat(cfg['segments'][r['stage']][1]+'T00:00:00+00:00') for r in records))


class ExecutionDiagnosticTests(unittest.TestCase):
    def test_recorded_date_representation_is_normalized_but_nav_changes_fail(self):
        day = dt.date(2026, 5, 11)
        metrics = dict(first_session=day, cumulative_net_return=.1)
        recorded = dict(first_session='2026-05-11', cumulative_net_return=.1)
        daily = [dict(session_date=day, net_value=D('1.1'))]
        saved = [dict(session_date='2026-05-11', net_value='1.1')]
        assert_replayed_account(metrics, daily, recorded, saved)
        with self.assertRaises(AssertionError):
            assert_replayed_account(dict(metrics, cumulative_net_return=.10000001), daily, recorded, saved)
        with self.assertRaises(AssertionError):
            assert_replayed_account(metrics, [dict(session_date=day, net_value=D('1.10000000000001'))], recorded, saved)

    def test_partial_sale_does_not_reset_and_terminal_spell_is_censored(self):
        daily = [dict(session_date=i) for i in range(6)]
        positions = [dict(session_date=i, symbol='A', shares=q) for i, q in enumerate([0, 10, 5, 5, 0, 0])]
        positions += [dict(session_date=4, symbol='B', shares=2), dict(session_date=5, symbol='B', shares=2)]
        spells = holding_spells(daily, positions)
        closed = next(r for r in spells if r['symbol'] == 'A')
        opened = next(r for r in spells if r['symbol'] == 'B')
        self.assertEqual(closed['observed_trading_sessions'], 3)
        self.assertFalse(closed['left_censored'] or closed['right_censored'])
        self.assertTrue(opened['right_censored'])
        self.assertEqual(opened['observed_trading_sessions'], 2)

    def test_initial_holdings_are_left_censored(self):
        spells = holding_spells([dict(session_date=i) for i in range(3)],
            [dict(session_date=0, symbol='A', shares=1)])
        self.assertTrue(spells[0]['left_censored'])

    def test_share_fill_gap_uses_dollars_and_adjusts_for_splits(self):
        result = dict(daily=[dict(session_date=0, equity=1000), dict(session_date=1, equity=1000)],
            positions=[dict(session_date=1, symbol='A', shares=5, estimated_market_value=50)],
            orders=[dict(signal_session=0, signal_close=20, split_ratio_applied=2,
                         requested_shares=10, filled_shares=5, status='partial_remainder_cancelled')],
            trades=[dict(signal_session=0, notional=50)],
            rebalances=[dict(signal_session=0, status='planned', weights={'A': '.1'})])
        audit=[dict(signal_session=0, status='target_ready', maximum_trade_notional=100)]
        diagnostics=execution_diagnostics(result,audit,[])
        row=diagnostics['decisions'][0]
        self.assertEqual(row['unfilled_signal_notional_proxy'], '50')
        self.assertEqual(row['unfilled_notional_fraction'], .5)
        self.assertEqual(row['budget_usage'], .5)
        self.assertAlmostEqual(row['next_close_risky_weight_l1_gap'], .05)
