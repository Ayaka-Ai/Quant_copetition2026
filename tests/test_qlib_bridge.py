import datetime as dt
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from decimal import Decimal as D

from quant_signals.multifactor import FEATURES
from quant_signals.qlib_bridge import (feature_rows, forward_open_label, make_dataset,
    prediction_provider, split_samples, validate_protocol)
from quant_signals.scores import SignalScore

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc


def fixture():
    start = dt.date(2025, 1, 1)
    days = [start+dt.timedelta(days=i) for i in range(43) if (start+dt.timedelta(days=i)).weekday() < 5]
    sessions = [SimpleNamespace(session_date=d) for d in days]
    observations = [SimpleNamespace(symbol='A', session_date=d, adjusted_open=D(100+i),
        action_basis_clear=True, model_available_at=dt.datetime.combine(d, dt.time(21, 30), UTC))
        for i, d in enumerate(days)]
    cfg = json.loads((ROOT/'configs/qlib_lgb14_v1.json').read_text())
    cfg['segments'] = dict(train=['2025-01-01', '2025-01-15'],
        valid=['2025-01-15', '2025-01-29'], test=['2025-01-29', '2025-03-01'])
    cfg['fit_cutoff_utc'] = '2025-01-29T00:00:00+00:00'
    rows = [dict(signal_session=d, symbol='A', available_at=o.model_available_at,
        features={f: float(i) for f in FEATURES}, fixed_score=D('.5'), momentum=D('.1'))
        for i, (d, o) in enumerate(zip(days, observations))]
    return sessions, observations, rows, cfg


class QlibContractTests(unittest.TestCase):
    def test_label_uses_next_open_and_five_trading_intervals(self):
        sessions, obs, _, _ = fixture()
        lookup = {(o.symbol, o.session_date): o for o in obs}
        label = forward_open_label(sessions, lookup, 1, 'A')
        self.assertAlmostEqual(label['value'], float(D(107)/D(102)-1))
        self.assertEqual(label['entry_session'], sessions[2].session_date)
        self.assertEqual(label['exit_session'], sessions[7].session_date)
        self.assertEqual(label['known_at'], obs[7].model_available_at)

    def test_missing_forward_session_is_not_compressed_or_filled(self):
        sessions, obs, _, _ = fixture()
        lookup = {(o.symbol, o.session_date): o for o in obs}
        del lookup['A', sessions[4].session_date]
        self.assertIsNone(forward_open_label(sessions, lookup, 1, 'A')['value'])

    def test_guarded_path_and_right_censoring_have_no_label(self):
        sessions, obs, _, _ = fixture()
        obs[4].action_basis_clear = False
        lookup = {(o.symbol, o.session_date): o for o in obs}
        self.assertIsNone(forward_open_label(sessions, lookup, 1, 'A')['value'])
        self.assertEqual(forward_open_label(sessions, lookup, len(sessions)-2, 'A')['reason'],
                         'future_calendar_unavailable')

    def test_purge_uses_label_known_time_not_just_signal_date(self):
        sessions, obs, rows, cfg = fixture()
        groups, audit, labels = split_samples(rows, sessions, obs, cfg)
        for name, boundary in [('train', dt.datetime(2025, 1, 15, tzinfo=UTC)),
                               ('valid', dt.datetime(2025, 1, 29, tzinfo=UTC))]:
            used = [a for a in audit if a['segment'] == name and a['used_for_learning']]
            self.assertTrue(used)
            self.assertTrue(all(a['label_known_at'] < boundary for a in used))
        self.assertTrue(any(a['exclusion_reason'] == 'label_crosses_next_segment' for a in audit))
        self.assertTrue(any(r['value'] is None for r in labels))
        self.assertTrue(all(r['label'] is None for r in groups['test']))
        self.assertEqual(len(groups['test']), sum(r['signal_session'] >= dt.date(2025, 1, 29) for r in rows))

    def test_future_missing_labels_do_not_change_prediction_candidates(self):
        sessions, obs, rows, cfg = fixture()
        original = split_samples(rows, sessions, obs, cfg)[0]
        obs[-3].action_basis_clear = False
        changed = split_samples(rows, sessions, obs, cfg)[0]
        self.assertEqual(original['train'], changed['train'])
        self.assertEqual(original['valid'], changed['valid'])
        self.assertEqual(original['test'], changed['test'])

    def test_overlapping_segments_and_naive_fit_cutoff_rejected(self):
        _, _, _, cfg = fixture()
        cfg['segments']['train'][1] = '2025-01-16'
        with self.assertRaises(ValueError): validate_protocol(cfg)
        _, _, _, cfg = fixture()
        cfg['fit_cutoff_utc'] = '2025-01-29T00:00:00'
        with self.assertRaises(ValueError): validate_protocol(cfg)

    def test_provider_fails_on_missing_prediction_or_model_not_ready(self):
        day = dt.date(2025, 1, 31)
        cutoff = dt.datetime(2025, 1, 31, 21, 30, tzinfo=UTC)
        base = lambda d, t, cs: {'A': SignalScore('A', d, t, D('.5'))}
        bounds = (dt.date(2025, 1, 29), dt.date(2025, 3, 1))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            prediction_provider(base, {}, cutoff, bounds)(day, cutoff, ())
        with self.assertRaisesRegex(ValueError, 'before model'):
            prediction_provider(base, {(day, 'A'): 1.}, cutoff+dt.timedelta(seconds=1), bounds)(day, cutoff, ())
        score = prediction_provider(base, {(day, 'A'): .125}, cutoff, bounds)(day, cutoff, ())['A']
        self.assertEqual(score.value, D('.125'))
        self.assertEqual(score.available_at, cutoff)

    def test_feature_identity_and_source_availability_enforced(self):
        day = dt.date(2025, 1, 31)
        cutoff = dt.datetime(2025, 1, 31, 21, 30, tzinfo=UTC)
        candidate = dict(symbol='A', eligible=True, score=D('.5'), model_available_at=cutoff,
            score_details=dict(sector_zscores={f: D(1) for f in FEATURES}, raw_features={'mom20': D('.1')}))
        decision = dict(status='target_ready', signal_session=day, signal_time=cutoff, candidates=[candidate])
        self.assertEqual(len(feature_rows([decision])), 1)
        with self.assertRaisesRegex(ValueError, 'Duplicate'): feature_rows([decision, decision])
        candidate['model_available_at'] += dt.timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, 'not yet'): feature_rows([decision])

    @unittest.skipUnless(importlib.util.find_spec('qlib') is not None, 'Optional requirements-qlib.txt required')
    def test_real_qlib_dataset_never_contains_test_labels(self):
        sessions, obs, rows, cfg = fixture()
        groups, _, _ = split_samples(rows, sessions, obs, cfg)
        dataset, frame = make_dataset(groups)
        self.assertEqual(dataset.prepare('train', col_set='feature').shape[1], 14)
        self.assertTrue(dataset.prepare('train', col_set='label').notna().all().all())
        self.assertTrue(dataset.prepare('test', col_set='label').isna().all().all())
        self.assertEqual(len(dataset.prepare('test')), len(groups['test']))


if __name__ == '__main__':
    unittest.main()
