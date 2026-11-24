"""Matched 5/20-day Qlib targets with unchanged rolling and execution rules."""
import argparse
import csv
import datetime as dt
import html
import importlib.metadata
import json
from pathlib import Path
from decimal import Decimal as D

from examples.run_portfolio import write_report
from examples.run_public_momentum import verify_account, ASSUMPTIONS
from examples.run_qlib_lgb14 import liquidity_limits, verify_limits
from examples.run_qlib_rolling import assert_replayed_account
from quant_backtest import PortfolioConfig, simulate_portfolio
from quant_backtest.execution_diagnostics import execution_diagnostics
from quant_backtest.research_metrics import performance_metrics
from quant_data.public_research import load_public_research
from quant_data.public_universe import digest, save_json
from quant_portfolio.dropout import TopKDropStrategy
from quant_portfolio.public_momentum import build_public_targets
from quant_signals.multifactor import TraditionalFactorScorer, load_factor_config
from quant_signals.qlib_bridge import feature_rows, make_dataset, prediction_provider, validate_protocol
from quant_signals.rolling import rolling_specs, merge_predictions
from quant_signals.horizon_pair import common_samples

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('FIXED14', 'ORIGINAL_H5', 'QLIB_H5_MATCHED', 'QLIB_H20_MATCHED')


def init_recorder(output, name):
    import qlib
    from mlflow import MlflowClient
    uri = 'sqlite:///'+str(output/'tracking.sqlite')
    MlflowClient(tracking_uri=uri).create_experiment(name, artifact_location=(output/'mlruns').as_uri())
    provider = output/'unused_provider'
    provider.mkdir()
    qlib.init(provider_uri=str(provider), region='us', expression_cache=None, dataset_cache=None,
        exp_manager={'class':'MLflowExpManager','module_path':'qlib.workflow.expm',
                     'kwargs':{'uri':uri,'default_exp_name':name}})


def fit_model(groups, params, directory, metadata, experiment='horizon_pair'):
    import numpy as np
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.workflow import R
    from quant_signals.horizon_pair import learning_dataset
    directory.mkdir()
    dataset, frame = make_dataset(groups) if groups['test'] else learning_dataset(groups)
    frame.to_parquet(directory/'model_dataset.parquet')
    save_json(directory/'specification.json', metadata)
    with R.start(experiment_name=experiment):
        R.log_params(**{k:str(v) for k,v in metadata.items() if k != 'split_spec'}, **params)
        model = LGBModel(**params)
        history = {}
        model.fit(dataset, evals_result=history, verbose_eval=100)
        prediction = {}
        if groups['test']:
            if not dataset.prepare('test',col_set='label').isna().all().all():
                raise AssertionError('Prediction labels present')
            values = model.predict(dataset)
            if not np.isfinite(values.to_numpy()).all() or len(values) != len(groups['test']):
                raise AssertionError('Prediction failure')
            values.rename('score').to_csv(directory/'predictions.csv')
            prediction = {(day.date(),symbol):float(v) for (day,symbol),v in values.items()}
        model.model.save_model(str(directory/'lightgbm_model.txt'))
        save_json(directory/'training_history.json',history)
        summary = dict(metadata, rows={k:len(v) for k,v in groups.items()},
            best_iteration=model.model.best_iteration, recorder_id=R.get_recorder().id,
            actual_model_ready_at=dt.datetime.now(dt.timezone.utc))
        save_json(directory/'summary.json',summary)
        for name in ('summary.json','lightgbm_model.txt','training_history.json','specification.json'):
            R.save_objects(local_path=str(directory/name))
    return prediction, summary


def save_report(output, comparison, nav):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    days=sorted(nav)
    for name,color in zip(NAMES,('#059669','#64748b','#2563eb','#9333ea')):
        ax.plot(days,[float(nav[d][name]) for d in days],label=name,color=color,linewidth=1.7)
    ax.axhline(1,color='#94a3b8',linewidth=.7);ax.grid(alpha=.2);ax.legend(frameon=False)
    ax.set(title='Matched learning samples: 5-day versus 20-day target',ylabel='Net asset value',xlabel='2026')
    fig.savefig(output/'net_values.png',dpi=160);plt.close(fig)
    rows=''
    for name,item in comparison['portfolios'].items():
        m,d=item['metrics'],item['execution']['summary']
        values=[name,'%.2f%%'%(m['cumulative_net_return']*100),'%.2f%%'%(m['maximum_drawdown']*100),
            '%.2f%%'%(m['mean_equity_exposure']*100),str(d['median_completed_holding_trading_sessions']),
            '%.2f%%'%(d['mean_unfilled_notional_fraction']*100)]
        rows+='<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>'
    page='''<!doctype html><meta charset="utf-8"><title>5日与20日受控对照</title>
<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#172033}table{width:100%;border-collapse:collapse}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}th{background:#eef2f7}img{width:100%}</style>
<h1>5日／20日预测目标：同样本滚动对照</h1>
<p>评估交易日：2026-05-11至2026-11-03。两组模型使用同一批20日标签已完全形成的训练／验证样本、相同14因子、超参数、20交易日重训及连续账户执行规则。预测候选池不因未来标签缺失而删减。</p>
<table><tr><th>组合</th><th>扣费净收益</th><th>最大回撤</th><th>平均实际仓位</th><th>已结束持仓段中位交易日</th><th>平均未成交金额代理比例</th></tr>'''+rows+'''</table><img src="net_values.png" alt="同样本对照净值">
<p>ORIGINAL_H5为上一轮未匹配20日完整标签样本的5日滚动模型；QLIB_H5_MATCHED与QLIB_H20_MATCHED才是本轮直接对照。固定多因子和原5日模型逐日复现。未成交按信号价格估算；持仓段不是逐笔买入批次。历史区间已经参与开发，不能称为独立样本外测试，也不据此挑选前向赢家。</p>
<p>详细记录见comparison.json、fold_summary.json和各轮paired_label_audit.json。所有前向方案在获取新快照前登记，三组方案均保留。</p>'''
    (output/'report.html').write_text(page,encoding='utf-8')


def run(output):
    import pandas as pd
    cfg_path=ROOT/'configs/qlib_horizon_pair_v1.json';cfg=json.loads(cfg_path.read_text())
    if cfg['horizons'] != [5,20] or cfg['broker_routing_enabled'] is not False or cfg['parameter_search_performed'] is not False:
        raise ValueError('Unsupported pair protocol')
    pp=ROOT/'configs'/cfg['parent_config_file']
    if digest(pp)!=cfg['parent_config_sha256']:raise ValueError('Parent changed')
    parent=json.loads(pp.read_text());bounds,_=validate_protocol(parent)
    baseline=ROOT/'outputs/qlib_rolling_20261124_verified'
    prior=json.loads((baseline/'run_protocol.json').read_text())
    for f,h in dict(prior['implementation_sha256'],**prior['inherited_implementation_sha256']).items():
        if digest(ROOT/f)!=h:raise ValueError('Prior implementation changed: '+f)
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    source=['examples/run_qlib_horizon_pair.py','quant_signals/horizon_pair.py']
    protocol=dict(registered_at_utc=dt.datetime.now(dt.timezone.utc),configuration_sha256=digest(cfg_path),
        implementation_sha256={f:digest(ROOT/f) for f in source},inherited_implementation_sha256=dict(prior['implementation_sha256'],**prior['inherited_implementation_sha256']),
        baseline_sha256={f:digest(baseline/f) for f in ('comparison.json','rolling_predictions.csv','input_fingerprints.json')},
        versions={p:importlib.metadata.version(p) for p in ('pyqlib','lightgbm','numpy','pandas','mlflow')},independent_out_of_sample=False,parameter_search_performed=False)
    save_json(output/'run_protocol.json',protocol);save_json(output/'config_snapshot.json',cfg)
    fp=ROOT/'configs'/parent['factor_config_file'];dp=ROOT/'configs'/parent['dropout_config_file']
    if digest(fp)!=parent['factor_config_sha256'] or digest(dp)!=parent['dropout_config_sha256']:raise ValueError('Frozen rule changed')
    factors=load_factor_config(fp);drop=json.loads(dp.read_text());base_path=fp.parent/factors['base_config_file']
    print('Loading frozen historical cache',flush=True)
    data=load_public_research(ROOT/'outputs/public_universe_20261104',base_path,ROOT/'configs/corporate_actions_review_20261104.json')
    if data['fingerprints']!=json.loads((baseline/'input_fingerprints.json').read_text()):raise ValueError('Snapshot changed')
    save_json(output/'input_fingerprints.json',data['fingerprints'])
    cal=data['calendar'];scorer=TraditionalFactorScorer(cal,data['observations'],factors)
    common=dict(as_of=cal.sessions[-1].close_available_time,minimum_signal_sessions=61)
    fixed=build_public_targets(cal,data['observations'],data['universe'],score_provider=scorer.provider(),strategy_id='FIXED14',**common)
    rows=feature_rows(fixed['decisions']);specs=rolling_specs(parent,cal.sessions,20)
    save_json(output/'fold_specs_before_training.json',specs);init_recorder(output,'horizon_pair')
    predictions={h:{} for h in cfg['horizons']};cutoffs={h:{} for h in cfg['horizons']};summaries=[]
    for i,spec in enumerate(specs):
        paired,audit=common_samples(rows,cal.sessions,data['observations'],spec)
        fold=output/('fold_%02d'%i);fold.mkdir();save_json(fold/'paired_label_audit.json',audit)
        ready=dt.datetime.fromisoformat(spec['fit_cutoff_utc'])
        for h in cfg['horizons']:
            print('Training matched fold',i,'horizon',h,{k:len(v) for k,v in paired[h].items()},flush=True)
            values,summary=fit_model(paired[h],parent['model'],fold/('h%d'%h),dict(fold=i,horizon=h,fit_cutoff=ready,split_spec=spec))
            merge_predictions(predictions[h],cutoffs[h],values,ready);summaries.append(summary)
    save_json(output/'fold_summary.json',summaries)
    for h in cfg['horizons']:
        pd.DataFrame([dict(datetime=d,instrument=s,score=v,fit_cutoff=cutoffs[h][d]) for (d,s),v in sorted(predictions[h].items())]).to_csv(output/('predictions_h%d.csv'%h),index=False)
    original=pd.read_csv(baseline/'rolling_predictions.csv',parse_dates=['datetime'])
    old={(r.datetime.date(),r.instrument):float(r.score) for r in original.itertuples()}
    old_cut={r.datetime.date():dt.datetime.fromisoformat(r.fit_cutoff) for r in original.itertuples()}
    expected=set(old)
    if any(set(predictions[h])!=expected for h in cfg['horizons']):raise AssertionError('Prediction pool differs')
    values_by_name={'ORIGINAL_H5':old,'QLIB_H5_MATCHED':predictions[5],'QLIB_H20_MATCHED':predictions[20]}
    cut_by_name={'ORIGINAL_H5':old_cut,'QLIB_H5_MATCHED':cutoffs[5],'QLIB_H20_MATCHED':cutoffs[20]}
    built={'FIXED14':fixed}
    for name in values_by_name:
        def provider(day,cutoff,candidates,name=name):
            if bounds['test'][0]<=day<bounds['test'][1] and day not in cut_by_name[name]:raise ValueError('No ready model')
            return prediction_provider(scorer.provider(),values_by_name[name],cut_by_name[name].get(day,dt.datetime.fromisoformat(parent['fit_cutoff_utc'])),bounds['test'])(day,cutoff,candidates)
        built[name]=build_public_targets(cal,data['observations'],data['universe'],score_provider=provider,strategy_id=name,**common)
    selected={n:[d for d in built[n]['decisions'] if bounds['test'][0]<=d['signal_session']<bounds['test'][1]] for n in NAMES}
    pools={}
    for d,s in expected:pools.setdefault(d,set()).add(s)
    for decisions in selected.values():
        actual={d['signal_session']:{c['symbol'] for c in d['candidates'] if c['eligible']} for d in decisions if d['status'] in ('target_ready','cash_target_ready')}
        if actual!=pools:raise AssertionError('Candidate/signal mismatch')
    first=min(pools);end=bounds['test'][1];sessions=tuple(s for s in cal.sessions if first<=s.session_date<end);start=sessions[1].session_date
    caps=liquidity_limits(data,selected['FIXED14'],drop);base=data['config']
    accounting=PortfolioConfig(initial_cash=D(base['account']['research_initial_cash']),fee_per_share=D(base['costs']['commission_usd_per_share']),minimum_fee=D(base['costs']['minimum_commission_usd_per_filled_order']),slippage_bps=D(base['costs']['slippage_bps_per_side']))
    comparison=dict(evaluation_start=start,evaluation_end_exclusive=end,common_learning_and_prediction_pools_verified=True,
        unchanged_parameters_and_execution_rules=True,independent_out_of_sample=False,assumptions=ASSUMPTIONS,portfolios={})
    prior_comparison=json.loads((baseline/'comparison.json').read_text());nav={};sectors={m.symbol:m.sector for m in data['universe']}
    for name in NAMES:
        print('Simulating',name,flush=True)
        strategy=TopKDropStrategy(selected[name],maximum_positions=drop['maximum_positions'],weight=D(drop['security_weight']),sector_cap=D(drop['sector_cap']),replacement_fraction=D(drop['replacement_fraction']),score_margin_std=D(drop['score_margin_population_std']),trade_fraction=D(drop['risk_revision']['maximum_two_way_trade_fraction_of_signal_NAV']),liquidity_caps=caps)
        result=simulate_portfolio(sessions,[b for b in data['bars'] if first<=b.session_date<end],(),accounting,corporate_actions=[a for a in data['actions'] if first<=a.effective_session<end],strategy=strategy)
        metrics=performance_metrics(result,start=start,end_exclusive=end,initial_cash=accounting.initial_cash)
        if metrics['status']!='valid_exploratory':raise AssertionError('Invalid account valuation')
        checks=verify_account(result,sessions,accounting.initial_cash);checks.update(verify_limits(result,strategy,sectors))
        if name in ('FIXED14','ORIGINAL_H5'):
            previous='FIXED14' if name=='FIXED14' else 'QLIB_ROLLING'
            assert_replayed_account(metrics,result['daily'],prior_comparison['portfolios'][previous]['metrics'],list(csv.DictReader((baseline/previous/'daily.csv').open())))
            checks['prior_daily_nav_exactly_reproduced']=True
        diagnosis=execution_diagnostics(result,strategy.audit,result['execution_limits'])
        directory=output/name;write_report(result,accounting,dict(assumptions=ASSUMPTIONS),directory,purpose='Matched horizon comparison, retrospective research only')
        save_json(directory/'strategy_audit.json',strategy.audit);save_json(directory/'execution_diagnostics.json',diagnosis)
        comparison['portfolios'][name]=dict(metrics=metrics,verification=checks,execution=diagnosis)
        for row in result['daily']:
            if row['session_date']>=start:nav.setdefault(row['session_date'],dict(session_date=row['session_date']))[name]=row['net_value']
    save_json(output/'comparison.json',comparison)
    with (output/'net_values.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['session_date',*NAMES]);writer.writeheader();writer.writerows(nav.values())
    save_report(output,comparison,nav)
    print(json.dumps({n:i['metrics'] for n,i in comparison['portfolios'].items()},indent=2,default=str));print('Saved:',output/'report.html',flush=True)
    return comparison


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'outputs/qlib_horizon_pair_20261124')
    run(parser.parse_args().output)
