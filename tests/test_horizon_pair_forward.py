import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from decimal import Decimal as D

from quant_signals.horizon_pair import common_samples
from quant_signals.qlib_bridge import make_dataset
from quant_signals.multifactor import FEATURES
from quant_data.forward_snapshot import carry_review,registration,fetch_snapshot
from quant_data.daily import DataContractError
from quant_data.us_calendar import exchange_sessions
from quant_portfolio.momentum import MomentumCalendar
from quant_backtest import TradingSession,SessionBar,TargetWeights
from quant_backtest.forward_paper import (new_journal,append_market,add_target,replay,signal_gate)

ROOT=Path(__file__).resolve().parents[1];UTC=dt.timezone.utc


def pair_fixture():
    first=dt.date(2025,1,2)
    days=[first+dt.timedelta(days=i) for i in range(180) if (first+dt.timedelta(days=i)).weekday()<5][:120]
    sessions=[SimpleNamespace(session_date=d) for d in days]
    observations=[SimpleNamespace(symbol='A',session_date=d,adjusted_open=D(100+i),action_basis_clear=True,
        model_available_at=dt.datetime.combine(d,dt.time(21,30),UTC)) for i,d in enumerate(days)]
    rows=[dict(signal_session=d,symbol='A',available_at=o.model_available_at,
        features={f:float(i) for f in FEATURES},fixed_score=D('.5'),momentum=D('.1')) for i,(d,o) in enumerate(zip(days,observations))]
    cfg=json.loads((ROOT/'configs/qlib_lgb14_v1.json').read_text())
    cfg['segments']=dict(train=[days[0].isoformat(),days[40].isoformat()],valid=[days[40].isoformat(),days[90].isoformat()],
                         test=[days[90].isoformat(),(days[-1]+dt.timedelta(days=1)).isoformat()])
    cfg['fit_cutoff_utc']=dt.datetime.combine(days[90],dt.time(),UTC).isoformat()
    return sessions,observations,rows,cfg


class MatchedPairTests(unittest.TestCase):
    def test_exact_shared_learning_cohort_and_different_targets(self):
        s,o,r,c=pair_fixture();groups,audit=common_samples(r,s,o,c)
        for stage in ('train','valid','test'):
            self.assertEqual([(x['signal_session'],x['symbol'],x['features']) for x in groups[5][stage]],
                             [(x['signal_session'],x['symbol'],x['features']) for x in groups[20][stage]])
        self.assertNotEqual(groups[5]['train'][0]['label'],groups[20]['train'][0]['label'])
        self.assertTrue(all(a['labels']['20']['known_at']<a['boundary'] for a in audit if a['used_for_learning']))
        self.assertTrue(any(a['labels']['5']['value'] is not None and not a['used_for_learning'] for a in audit))

    def test_missing_future_test_prices_do_not_remove_forecasts(self):
        s,o,r,c=pair_fixture();before=common_samples(r,s,o,c)[0]
        for x in o[100:]:x.adjusted_open=None
        after=common_samples(r,s,o,c)[0]
        self.assertEqual(before,after)
        self.assertEqual(len(after[5]['test']),30)
        self.assertTrue(all(x['label'] is None for x in after[20]['test']))

    @unittest.skipUnless(importlib.util.find_spec('qlib'),'Optional Qlib environment required')
    def test_real_qlib_feature_matrices_equal_with_test_labels_absent(self):
        s,o,r,c=pair_fixture();g,_=common_samples(r,s,o,c)
        a,fa=make_dataset(g[5]);b,fb=make_dataset(g[20])
        self.assertTrue(fa['feature'].equals(fb['feature']))
        self.assertTrue(a.prepare('test',col_set='label').isna().all().all())
        self.assertTrue(b.prepare('test',col_set='label').isna().all().all())


def paper_fixture():
    sessions=[TradingSession(dt.date(2026,6,d),dt.datetime(2026,6,d,13,30,tzinfo=UTC),
        dt.datetime(2026,6,d,20,tzinfo=UTC),dt.datetime(2026,6,d,20,30,tzinfo=UTC)) for d in (1,2,3)]
    reg=dict(registered_at_utc='2026-05-31T12:00:00+00:00',strategies=['A'])
    journal=new_journal(reg)
    data=dict(calendar=SimpleNamespace(sessions=sessions),anchor=sessions[0].session_date,
        bars=[SessionBar('X',s.session_date,D(10),D(10)) for s in sessions],actions=[],fingerprints={'manifest':'hash'})
    append_market(journal,data)
    target=TargetWeights(sessions[0].session_date,sessions[0].close_available_time,{'X':D('.04')},
        maximum_trade_notional=D(25000),symbol_trade_notionals={'X':D(25000)})
    return sessions,journal,data,target,dt.datetime.fromisoformat(reg['registered_at_utc'])


class PaperTests(unittest.TestCase):
    def test_frozen_order_quantity_survives_new_prices_and_journal_replay(self):
        s,j,data,t,reg=paper_fixture();add_target(j,'A',t,s[0].close_time+dt.timedelta(minutes=5),reg)
        initial=replay(j,'A');self.assertEqual(initial['orders'][0]['requested_shares'],400)
        data['anchor']=s[1].session_date
        data['bars'][1]=SessionBar('X',s[1].session_date,D(5),D(5))
        append_market(j,data);result=replay(j,'A')
        self.assertEqual(result['trades'][0]['shares'],400)
        self.assertEqual(result['trades'][0]['fill_session'],s[1].session_date)
        self.assertEqual(replay(j,'A')['daily'],result['daily'])

    def test_revised_old_prices_are_logged_and_do_not_resize_orders(self):
        s,j,data,t,reg=paper_fixture();add_target(j,'A',t,s[0].close_time,reg);replay(j,'A')
        data['anchor']=s[1].session_date;data['bars'][0]=SessionBar('X',s[0].session_date,D(99),D(99))
        append_market(j,data);result=replay(j,'A')
        self.assertEqual(result['orders'][0]['requested_shares'],400)
        self.assertEqual(len(j['price_revisions_ignored']),1)

    def test_late_premature_and_revised_targets_rejected(self):
        s,j,data,t,reg=paper_fixture()
        with self.assertRaises(ValueError):add_target(j,'A',t,s[0].close_available_time+dt.timedelta(seconds=1),reg)
        with self.assertRaises(ValueError):add_target(j,'A',t,s[0].close_time-dt.timedelta(seconds=1),reg)
        self.assertTrue(add_target(j,'A',t,s[0].close_time,reg))
        self.assertFalse(add_target(j,'A',t,s[0].close_time,reg))
        changed=TargetWeights(s[0].session_date,s[0].close_available_time,{'X':D('.08')})
        with self.assertRaises(ValueError):add_target(j,'A',changed,s[0].close_time,reg)

    def test_early_close_and_late_cutoff_gate(self):
        start,end=dt.date(2026,11,23),dt.date(2026,12,5)
        ex=exchange_sessions(start,end)
        sessions=tuple(TradingSession(s.session_date,s.open_time,s.close_time,s.close_time+dt.timedelta(minutes=30)) for s in ex)
        cal=MomentumCalendar(sessions,start,end-dt.timedelta(days=1));reg=dt.datetime(2026,11,24,tzinfo=UTC)
        now=dt.datetime(2026,11,27,18,10,tzinfo=UTC)
        ready=signal_gate(now,reg,cal,now.date(),now-dt.timedelta(minutes=1),now-dt.timedelta(days=1))
        self.assertEqual(ready['status'],'ready');self.assertEqual(ready['cutoff'].hour,18)
        late=signal_gate(now+dt.timedelta(minutes=21),reg,cal,now.date(),now,now)
        self.assertEqual(late['status'],'missed_cutoff_no_late_catchup')
        self.assertEqual(signal_gate(now,reg,cal,now.date(),now+dt.timedelta(seconds=1),now)['status'],'not_ready')


class SnapshotTests(unittest.TestCase):
    def test_fetch_requires_registration_before_any_network_call(self):
        with tempfile.TemporaryDirectory() as directory, patch('quant_data.forward_snapshot.fetch_universe') as request:
            with self.assertRaisesRegex(ValueError,'Register'):
                fetch_snapshot(Path(directory),Path(directory)/'universe.json')
            request.assert_not_called()

    def test_registration_is_stable_and_rejects_configuration_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=root/'cfg';universe=root/'universe';cfg.write_text('one');universe.write_text('same')
            a=registration(root/'study',cfg,universe);b=registration(root/'study',cfg,universe)
            self.assertEqual(a,b);self.assertIsInstance(a['registered_at_utc'],str)
            cfg.write_text('changed')
            with self.assertRaises(ValueError):registration(root/'study',cfg,universe)

    def test_only_identical_action_classifications_can_be_carried(self):
        review=dict(symbol='X',provider_event_id='id',provider_session='2026-11-20',provider_numerator='2.0',
                    provider_denominator='1.0',provider_source_sha256='old')
        event=dict(symbol='X',source_event_id='id',provider_event_time='2026-11-20T14:30:00+00:00',
                   provider_fields={'numerator':2,'denominator':1})
        result=carry_review(review,event,'new')
        self.assertEqual(result['carried_from_source_sha256'],'old');self.assertEqual(result['provider_source_sha256'],'new')
        event['provider_fields']['numerator']=3
        with self.assertRaises(DataContractError):carry_review(review,event,'new')
