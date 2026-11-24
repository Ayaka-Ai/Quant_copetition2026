"""Local forward paper journal: immutable first-seen bars and frozen targets.

Daily-open fills are research proxies learned after the session, not broker
fills. Old observations and simulated fills are never silently rewritten.
"""
import datetime as dt
import json
from dataclasses import asdict
from decimal import Decimal as D

from .portfolio import (TradingSession, SessionBar, TargetWeights, PortfolioConfig,
                        AccountSnapshot, simulate_portfolio)
from .corporate_actions import CorporateAction


def frozen(value):
    def encode(v):
        if isinstance(v,(dt.date,dt.datetime,D)):return str(v)
        raise TypeError(type(v).__name__)
    return json.loads(json.dumps(value,default=encode))


def signal_gate(now, registered_at, calendar, anchor, data_ready, model_ready):
    if any(t.utcoffset() is None for t in (now,registered_at)):
        raise ValueError('Aware timestamps required')
    scheduled=calendar.weekly_sessions()
    eligible=[s for s in scheduled if s.close_available_time>registered_at]
    current=next((s for s in eligible if s.session_date==anchor),None)
    if current is not None and current.close_time<=now<=current.close_available_time:
        if data_ready is None or model_ready is None or max(data_ready,model_ready)>now:
            return dict(status='not_ready',signal_session=current.session_date)
        if max(data_ready,model_ready)>current.close_available_time:
            return dict(status='missed_cutoff_no_late_catchup',signal_session=current.session_date)
        return dict(status='ready',signal_session=current.session_date,cutoff=current.close_available_time)
    future=next((s for s in eligible if s.close_time>now),None)
    status=('missed_cutoff_no_late_catchup' if current is not None and now>current.close_available_time
            else 'waiting_for_scheduled_signal' if future else 'no_remaining_reviewed_schedule')
    return dict(status=status,
                next_signal_session=future.session_date if future else None,
                next_close_utc=future.close_time if future else None,
                next_cutoff_utc=future.close_available_time if future else None,
                latest_anchor=anchor)


def new_journal(registration):
    instant=dt.datetime.fromisoformat(registration['registered_at_utc'])
    try:
        from zoneinfo import ZoneInfo
        local_day=instant.astimezone(ZoneInfo('America/New_York')).date()
    except ImportError:  # preserve standard-library Python 3.8 base tests
        from quant_data.us_calendar import DST
        utc=instant.astimezone(dt.timezone.utc)
        begin,end=DST[utc.year]
        begin=dt.datetime.fromisoformat(str(utc.year)+'-'+begin+'T07:00:00+00:00')
        end=dt.datetime.fromisoformat(str(utc.year)+'-'+end+'T06:00:00+00:00')
        local_day=(utc-dt.timedelta(hours=4 if begin<=utc<end else 5)).date()
    return dict(schema_version='forward_paper_journal_1.0',registration=registration,
        start_session=local_day.isoformat(),
        sessions=[],bars=[],actions=[],targets={n:[] for n in registration['strategies']},checkpoints={},
        execution_model='first_seen_daily_open_proxy_no_broker_or_intraday_execution_evidence',
        price_revisions_ignored=[],broker_routing_enabled=False)


def append_market(journal,data):
    start=dt.date.fromisoformat(journal['start_session']);anchor=data['anchor']
    stored={r['session_date'] for r in journal['sessions']}
    new=[s for s in data['calendar'].sessions if start<=s.session_date<=anchor and s.session_date.isoformat() not in stored]
    if stored and anchor<dt.date.fromisoformat(max(stored)):raise ValueError('Snapshot older than journal')
    old_actions={(r['symbol'],r['event_id']):r for r in journal['actions']}
    for action in data['actions']:
        if action.effective_session.isoformat() in stored:
            value=frozen(asdict(action));old=old_actions.get((action.symbol,action.event_id))
            fields=('kind','effective_session','ratio','cash_per_share','verified','ratio_numerator','ratio_denominator')
            if old is None or any(old[k]!=value[k] for k in fields):
                raise ValueError('Late/revised corporate action affects frozen paper history; review required')
    # Changed historical source prices are logged, never substituted into fills.
    old_bars={(r['symbol'],r['session_date']):r for r in journal['bars']}
    revision_count=0
    for bar in data['bars']:
        key=(bar.symbol,bar.session_date.isoformat())
        if key in old_bars:
            old=old_bars[key]
            if frozen(asdict(bar))!=old:revision_count+=1
    if revision_count:journal['price_revisions_ignored'].append(dict(snapshot=data['fingerprints']['manifest'],changed_bars=revision_count))
    days={s.session_date for s in new}
    journal['sessions'].extend(frozen([asdict(s) for s in new]))
    journal['bars'].extend(frozen([asdict(b) for b in data['bars'] if b.session_date in days]))
    journal['actions'].extend(frozen([asdict(a) for a in data['actions'] if a.effective_session in days]))


def target_record(target):
    return frozen(dict(signal_session=target.signal_session,signal_time=target.signal_time,weights=dict(target.weights),
        buy_priority=target.buy_priority,unsafe_holding_symbols=target.unsafe_holding_symbols,
        maximum_trade_notional=target.maximum_trade_notional,symbol_trade_notionals=dict(target.symbol_trade_notionals)))


def add_target(journal,name,target,generated_at,registered_at):
    if generated_at<registered_at or generated_at>target.signal_time:
        raise ValueError('Retroactive or late target forbidden')
    session=next((r for r in journal['sessions'] if r['session_date']==target.signal_session.isoformat()),None)
    if (session is None or generated_at<dt.datetime.fromisoformat(session['close_time'])
            or target.signal_time!=dt.datetime.fromisoformat(session['close_available_time'])):
        raise ValueError('Target requires observed current session and its scheduled cutoff')
    value=target_record(target)
    for previous in journal['targets'][name]:
        if previous['signal_session']==value['signal_session']:
            if {k:previous[k] for k in value}!=value:raise ValueError('Frozen target cannot be revised')
            return False
    journal['targets'][name].append(dict(value,actual_generated_at=generated_at.isoformat()))
    return True


def replay(journal,name):
    if not journal['sessions']:return None
    sessions=[TradingSession(dt.date.fromisoformat(r['session_date']),dt.datetime.fromisoformat(r['open_time']),
        dt.datetime.fromisoformat(r['close_time']),dt.datetime.fromisoformat(r['close_available_time']),r['kind']) for r in journal['sessions']]
    bars=[SessionBar(r['symbol'],dt.date.fromisoformat(r['session_date']),D(r['open']) if r['open'] else None,
        D(r['close']) if r['close'] else None,r['tradable_at_execution']) for r in journal['bars']]
    actions=[]
    for r in journal['actions']:
        value=dict(r,effective_session=dt.date.fromisoformat(r['effective_session']),available_at=dt.datetime.fromisoformat(r['available_at']))
        for key in ('ratio','cash_per_share'):value[key]=D(r[key]) if r[key] else None
        actions.append(CorporateAction(**value))
    targets=[TargetWeights(dt.date.fromisoformat(r['signal_session']),dt.datetime.fromisoformat(r['signal_time']),
        {s:D(w) for s,w in r['weights'].items()},tuple(r['buy_priority']),tuple(r['unsafe_holding_symbols']),
        D(r['maximum_trade_notional']) if r['maximum_trade_notional'] is not None else None,
        {s:D(w) for s,w in r['symbol_trade_notionals'].items()}) for r in journal['targets'][name]]
    result=simulate_portfolio(sessions,bars,targets,PortfolioConfig(),corporate_actions=actions)
    checkpoints=frozen([dict(session_date=r['session_date'],net_value=r['net_value'],cash=r['cash']) for r in result['daily']])
    previous=journal['checkpoints'].get(name,[])
    if checkpoints[:len(previous)]!=previous:raise AssertionError('Previously recorded paper ledger changed')
    journal['checkpoints'][name]=checkpoints
    return result


def account_snapshot(result,session):
    if result is None:return AccountSnapshot(session.session_date,session.close_available_time,D(100000),D(100000),{},{},D(0),True)
    row=result['daily'][-1]
    if row['session_date']!=session.session_date:raise ValueError('Paper account must be marked at signal session')
    positions=[r for r in result['positions'] if r['session_date']==session.session_date and r['shares']>0]
    holdings={r['symbol']:r['shares'] for r in positions}
    weights={r['symbol']:r['estimated_market_value']/row['equity'] for r in positions} if row['equity'] else {}
    return AccountSnapshot(session.session_date,session.close_available_time,row['cash'],row['equity'],holdings,weights,row['drawdown'],row['valuation_valid'])
