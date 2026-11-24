"""Manual forward paper tick: fetch, prepare due models, then gate a new signal.

No scheduler or broker. Data first-seen and actual model-ready timestamps govern
signals. A missed cutoff is never backfilled. Paper fills use frozen daily-open
proxies once subsequent sessions have completed.
"""
import argparse
from bisect import bisect_left
import copy
from dataclasses import replace
import datetime as dt
import json
from pathlib import Path

from examples.run_qlib_horizon_pair import init_recorder, fit_model
from examples.run_qlib_lgb14 import liquidity_limits
from examples.run_portfolio import write_report
from examples.run_public_momentum import verify_account
from quant_backtest import PortfolioConfig
from quant_backtest.forward_paper import (signal_gate,new_journal,append_market,replay,account_snapshot,add_target)
from quant_data.forward_snapshot import registration,fetch_snapshot,load_snapshot
from quant_data.public_universe import digest,save_json,latest_completed_session
from quant_portfolio.dropout import TopKDropStrategy
from quant_portfolio.public_momentum import build_public_targets
from quant_signals.multifactor import FEATURES,TraditionalFactorScorer,load_factor_config
from quant_signals.qlib_bridge import feature_rows
from quant_signals.horizon_pair import common_samples
from quant_signals.scores import SignalScore
from decimal import Decimal as D

ROOT=Path(__file__).resolve().parents[1]
UTC=dt.timezone.utc


def settings():
    path=ROOT/'configs/qlib_horizon_pair_v1.json';cfg=json.loads(path.read_text())
    pp=ROOT/'configs'/cfg['parent_config_file']
    if digest(pp)!=cfg['parent_config_sha256']:raise ValueError('Registered parent changed')
    parent=json.loads(pp.read_text())
    fp=ROOT/'configs'/parent['factor_config_file'];dp=ROOT/'configs'/parent['dropout_config_file']
    if digest(fp)!=parent['factor_config_sha256'] or digest(dp)!=parent['dropout_config_sha256']:raise ValueError('Frozen rule changed')
    return path,cfg,parent,load_factor_config(fp),json.loads(dp.read_text())


def due_models(root,data):
    path=root/'model_registry.json'
    if not path.exists():return True
    models=json.loads(path.read_text())
    for h in (5,20):
        if digest(root/models[str(h)]['model_file'])!=models[str(h)]['model_sha256']:raise ValueError('Forward model changed')
    anchor=dt.date.fromisoformat(models['prepared_for_anchor'])
    elapsed=sum(anchor<s.session_date<=data['anchor'] for s in data['calendar'].sessions)
    return elapsed>=20


def prepare_models(root,data,parent,factors):
    clock=dt.datetime.now(UTC)
    ready=data['actual_snapshot_ready_at']
    if ready is None or ready>clock:raise ValueError('No actually observed training snapshot')
    directory=root/'models'/clock.strftime('%Y%m%dT%H%M%S%fZ');directory.mkdir(parents=True)
    save_json(directory/'preparation_protocol.json',dict(actual_started_at=clock,snapshot_ready_at=ready,
        registration_sha256=digest(root/'registration.json'),configuration_sha256=digest(ROOT/'configs/qlib_horizon_pair_v1.json'),
        implementation_sha256={f:digest(ROOT/f) for f in ('examples/run_forward_pair.py','quant_data/forward_snapshot.py',
            'quant_signals/horizon_pair.py','examples/run_qlib_horizon_pair.py')},input_fingerprints=data['fingerprints']))
    cal=data['calendar'];days=[s.session_date for s in cal.sessions]
    fit_day=clock.date()  # conservative label cutoff: midnight BEFORE actual fitting
    i=bisect_left(days,fit_day)
    width=bisect_left(days,dt.date.fromisoformat(parent['segments']['test'][0]))-bisect_left(days,dt.date.fromisoformat(parent['segments']['valid'][0]))
    validation=days[i-width]
    spec=copy.deepcopy(parent)
    spec['segments']=dict(train=[parent['segments']['train'][0],validation.isoformat()],
        valid=[validation.isoformat(),fit_day.isoformat()],test=[fit_day.isoformat(),(fit_day+dt.timedelta(days=10)).isoformat()])
    spec['fit_cutoff_utc']=dt.datetime.combine(fit_day,dt.time(),UTC).isoformat()
    scorer=TraditionalFactorScorer(cal,data['observations'],factors)
    anchor_session=next(s for s in cal.sessions if s.session_date==data['anchor'])
    built=build_public_targets(cal,data['observations'],data['universe'],as_of=anchor_session.close_available_time,
        minimum_signal_sessions=61,score_provider=scorer.provider(),strategy_id='FIXED14')
    groups,audit=common_samples(feature_rows(built['decisions']),cal.sessions,data['observations'],spec,require_prediction=False)
    init_recorder(directory,'forward_pair')
    save_json(directory/'paired_label_audit.json',audit)
    save_json(directory/'input_fingerprints.json',data['fingerprints'])
    registry=dict(prepared_for_anchor=data['anchor'],source_snapshot_ready_at=ready,
                  actual_preparation_started_at=clock,learning_label_cutoff=spec['fit_cutoff_utc'],feature_order=FEATURES,
                  interpretation='Current snapshot used for fitting past labels; no retrospective forward predictions.')
    for h in (5,20):
        groups[h]['test']=[]  # preparing models never creates a forward forecast
        _,summary=fit_model(groups[h],parent['model'],directory/('h%d'%h),
            dict(horizon=h,learning_label_cutoff=spec['fit_cutoff_utc'],split_spec=spec,source_first_seen=ready),experiment='forward_pair')
        model_file=directory/('h%d'%h)/'lightgbm_model.txt'
        registry[str(h)]=dict(model_file=str(model_file.relative_to(root)),model_sha256=digest(model_file),
            actual_model_ready_at=summary['actual_model_ready_at'],rows=summary['rows'])
    registry['actual_all_models_ready_at']=dt.datetime.now(UTC)
    registry['configuration_sha256']=digest(ROOT/'configs/qlib_horizon_pair_v1.json')
    save_json(root/'model_registry.json',registry)
    return registry


def run(root,do_fetch=False,prepare=False,tick=False):
    path,cfg,parent,factors,drop=settings();universe=ROOT/'configs/universe/sp500_2026-11-03.json'
    registered=registration(root,path,universe)
    if do_fetch:fetch_snapshot(root,universe)
    clock=dt.datetime.now(UTC);anchor=latest_completed_session(clock)
    directory=root/'snapshots'/anchor.isoformat()
    if not (directory/'manifest.json').exists():raise ValueError('No fresh snapshot: run with --fetch first')
    manifest=json.loads((directory/'manifest.json').read_text())
    if any(r['status']=='not_requested' for r in manifest['entries'].values()):raise ValueError('Snapshot acquisition incomplete')
    print('Loading latest immutable snapshot',directory,flush=True)
    data=load_snapshot(directory,universe,ROOT/'configs/corporate_actions_review_20261104.json')
    save_json(directory/'inventory.json',data['inventory']);save_json(directory/'carried_action_reviews.json',data['carried_reviews'])
    if not any(o.symbol=='SPY' and o.session_date==anchor and o.actual_share_close is not None for o in data['observations']):
        raise ValueError('Fresh benchmark/bar basis is unavailable')
    if prepare or tick:
        if due_models(root,data):prepare_models(root,data,parent,factors)
    registry=json.loads((root/'model_registry.json').read_text()) if (root/'model_registry.json').exists() else None
    model_ready=dt.datetime.fromisoformat(registry['actual_all_models_ready_at']) if registry else None
    now=dt.datetime.now(UTC)
    gate=signal_gate(now,dt.datetime.fromisoformat(registered['registered_at_utc']),data['calendar'],anchor,
                     data['actual_snapshot_ready_at'],model_ready)
    runs=root/'runs';runs.mkdir(exist_ok=True)
    output=runs/now.strftime('%Y%m%dT%H%M%S%fZ');output.mkdir()
    save_json(output/'run_protocol.json',dict(actual_run_at=now,registration_sha256=digest(root/'registration.json'),
        configuration_sha256=digest(path),snapshot_manifest_sha256=digest(directory/'manifest.json'),
        source_sha256={f:digest(ROOT/f) for f in ('examples/run_forward_pair.py','quant_backtest/forward_paper.py',
            'quant_data/forward_snapshot.py','quant_signals/horizon_pair.py')},
        gate=gate,model_ready_at=model_ready,broker_routing_enabled=False))
    journal_path=root/'paper_journal.json'
    journal=json.loads(journal_path.read_text()) if journal_path.exists() else new_journal(registered)
    if journal['registration']!=registered:raise ValueError('Paper registration changed')
    append_market(journal,data)
    results={n:replay(journal,n) for n in registered['strategies']}
    if tick and gate['status']=='ready':
        import numpy as np
        import lightgbm as lgb
        live=[replace(o,model_available_at=max(o.model_available_at,o.actual_retrieved_at)) for o in data['observations']]
        cal=data['calendar'];scorer=TraditionalFactorScorer(cal,live,factors)
        current=next(s for s in cal.sessions if s.session_date==gate['signal_session'])
        base_provider=scorer.provider();score_records=[]
        for name in registered['strategies']:
            if name=='FIXED14':provider=base_provider
            else:
                h=5 if name=='QLIB_H5_MATCHED' else 20
                model=lgb.Booster(model_file=str(root/registry[str(h)]['model_file']))
                def provider(day,cutoff,candidates,model=model):
                    base=base_provider(day,cutoff,candidates);keys=[s for s,r in base.items() if r.value is not None]
                    values=model.predict(np.array([[float(base[s].details['sector_zscores'][f]) for f in FEATURES] for s in keys]),num_threads=2) if keys else []
                    scores=dict(zip(keys,map(float,values)))
                    return {s:SignalScore(s,day,cutoff,D(str(scores[s])),details={'model_ready_at':model_ready}) if s in scores else r for s,r in base.items()}
            built=build_public_targets(cal,live,data['universe'],as_of=gate['cutoff'],minimum_signal_sessions=61,score_provider=provider,strategy_id=name)
            decisions=[d for d in built['decisions'] if d['signal_session']==current.session_date]
            if len(decisions)!=1 or decisions[0]['status'] not in ('target_ready','cash_target_ready'):raise ValueError('Current signal data not ready')
            caps=liquidity_limits(dict(data,observations=live),decisions,drop)
            strategy=TopKDropStrategy(decisions,maximum_positions=drop['maximum_positions'],weight=D(drop['security_weight']),
                sector_cap=D(drop['sector_cap']),replacement_fraction=D(drop['replacement_fraction']),score_margin_std=D(drop['score_margin_population_std']),
                trade_fraction=D(drop['risk_revision']['maximum_two_way_trade_fraction_of_signal_NAV']),liquidity_caps=caps)
            target=strategy(account_snapshot(results[name],current))
            if target is None:raise ValueError('Current held-account data unsafe')
            add_target(journal,name,target,dt.datetime.now(UTC),dt.datetime.fromisoformat(registered['registered_at_utc']))
            score_records.append(dict(strategy=name,decision=decisions[0],strategy_audit=strategy.audit))
        save_json(output/'predictions_and_decisions.json',score_records)
        results={n:replay(journal,n) for n in registered['strategies']}
    for name,result in results.items():
        if result is not None:
            verify_account(result,[s for s in data['calendar'].sessions if s.session_date.isoformat() in {r['session_date'] for r in journal['sessions']}],D(100000))
            write_report(result,PortfolioConfig(),dict(execution='frozen first-seen daily-open proxy',registration=registered),output/name,
                purpose='Local forward paper proxy; no broker or actual intraday fill evidence')
    save_json(journal_path,journal)
    status=dict(gate=gate,snapshot_anchor=anchor,inventory_counts={s:sum(r['status']==s for r in data['inventory']) for s in {r['status'] for r in data['inventory']}},
        registered_strategies=registered['strategies'],model_ready_at=model_ready,
        frozen_signal_count={n:len(journal['targets'][n]) for n in registered['strategies']},
        paper_sessions=len(journal['sessions']),automatic_schedule_created=False,broker_routing_enabled=False)
    save_json(output/'status.json',status);save_json(root/'latest_status.json',status)
    import html
    from zoneinfo import ZoneInfo
    next_close=gate.get('next_close_utc');next_cutoff=gate.get('next_cutoff_utc')
    hkt=lambda stamp:stamp.astimezone(ZoneInfo('Asia/Hong_Kong')).isoformat() if stamp else '—'
    blocked=[r for r in data['inventory'] if r['status']!='prepared_public_assumptions']
    text='<!doctype html><meta charset="utf-8"><title>前向模拟状态</title><style>body{font:17px/1.8 system-ui;max-width:900px;margin:50px auto;padding:0 24px}pre{white-space:pre-wrap;background:#eef2f7;padding:20px}</style><h1>前向模拟状态</h1>'
    text+='<p>实际运行时间：'+now.isoformat()+'。行情完整交易日至：'+str(anchor)+'。</p>'
    text+='<p>当前状态：'+html.escape(gate['status'])+'。下一信号窗口（香港时间）：'+hkt(next_close)+' 至 '+hkt(next_cutoff)+'。</p>'
    text+='<p>固定多因子、同样本5日模型、同样本20日模型均保留；实际拟订单、未来日线开盘代理成交与现金账目按调用时刻追加保存。原始数据版本和既有账目不覆盖。本入口由用户手动调用，没有后台定时器或券商连接。</p>'
    text+='<p>在窗口内运行 <code>python -m examples.run_forward_pair --fetch --run</code>；到期模型会按20个交易日规则更新。超过截止时刻则跳过该周，已有信号不补记或改写。开盘代理成交只在后续交易日行情取得后回放，不代表券商成交证据。</p>'
    text+='<pre>'+html.escape(json.dumps(dict(status=status,blocked=blocked),default=str,ensure_ascii=False,indent=2))+'</pre>'
    (root/'status.html').write_text(text,encoding='utf-8')
    print(json.dumps(status,default=str,ensure_ascii=False,indent=2));print('Saved:',output,flush=True)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'outputs/forward_pair_20261124')
    p.add_argument('--fetch',action='store_true');p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true')
    args=p.parse_args();run(args.root,args.fetch,args.prepare,args.run)
