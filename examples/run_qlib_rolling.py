"""Offline execution/horizon diagnostics and fixed-parameter Qlib rolling study."""
import argparse
import csv
import datetime as dt
import html
import importlib.metadata
import json
from pathlib import Path
from decimal import Decimal as D

from examples.run_portfolio import write_report
from examples.run_public_momentum import ASSUMPTIONS, verify_account
from examples.run_qlib_lgb14 import liquidity_limits, verify_limits
from quant_backtest import PortfolioConfig, simulate_portfolio
from quant_backtest.execution_diagnostics import execution_diagnostics
from quant_backtest.research_metrics import performance_metrics
from quant_data.public_research import load_public_research
from quant_data.public_universe import digest, save_json
from quant_portfolio.dropout import TopKDropStrategy
from quant_portfolio.public_momentum import build_public_targets
from quant_signals.multifactor import FEATURES, TraditionalFactorScorer, load_factor_config
from quant_signals.qlib_bridge import (feature_rows, make_dataset, prediction_provider,
    split_samples, validate_protocol)
from quant_signals.rolling import rolling_specs, assert_learning_cutoffs, merge_predictions
from quant_signals.horizon_diagnostics import mature_horizon_rows, summarize_horizons

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('MOM20', 'FIXED14', 'QLIB_SINGLE', 'QLIB_ROLLING')


def validate_config(cfg):
    expected = dict(schema_version='qlib_rolling_diagnostics_1.0', retrain_step_trading_sessions=20,
        rolling_type='expanding_train_shift_validation_and_prediction_by_20_sessions',
        first_fold='exact_parent_train_validation_and_model_parameters', model_holding_intervals=5,
        diagnostic_horizons=[5, 10, 20],
        horizon_diagnostic_scope='parent_train_and_validation_only_common_mature_pool',
        horizon_selected_from_diagnostics=False, portfolio_state='continuous_across_model_updates_no_account_reset',
        parameter_search_performed=False, independent_out_of_sample=False, broker_routing_enabled=False)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported registered rolling semantics')


def verify_baseline(root):
    protocol = json.loads((root/'run_protocol.json').read_text())
    for name, expected in protocol['implementation_sha256'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('Single-fit implementation changed: '+name)
    files = ['comparison.json', 'input_fingerprints.json', 'predictions.csv', 'lightgbm_model.txt',
             'model_dataset.parquet', 'run_protocol.json']
    return {name: digest(root/name) for name in files}


def assert_replayed_account(metrics, daily, recorded_metrics, recorded_daily):
    # JSON stores dates as strings. Normalize representation, while comparing
    # every metric and every NAV exactly, with no numerical tolerance.
    normalized = json.loads(json.dumps(metrics, default=str))
    if normalized != recorded_metrics:
        changed = [k for k in normalized if normalized[k] != recorded_metrics.get(k)]
        raise AssertionError('Baseline metrics differ: '+str(changed))
    if len(daily) != len(recorded_daily) or any(
            str(current['session_date']) != old['session_date'] or D(old['net_value']) != current['net_value']
            for old, current in zip(recorded_daily, daily)):
        raise AssertionError('Baseline daily NAV differs')


def train_rolling(rows, data, specs, model_params, output, baseline_predictions):
    import numpy as np
    import pandas as pd
    import qlib
    from mlflow import MlflowClient
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.workflow import R
    uri = 'sqlite:///'+str(output/'tracking.sqlite')
    MlflowClient(tracking_uri=uri).create_experiment('rolling20', artifact_location=(output/'mlruns').as_uri())
    provider = output/'unused_provider'
    provider.mkdir()
    qlib.init(provider_uri=str(provider), region='us', expression_cache=None, dataset_cache=None,
        exp_manager={'class': 'MLflowExpManager', 'module_path': 'qlib.workflow.expm',
                     'kwargs': {'uri': uri, 'default_exp_name': 'rolling20'}})
    predictions, cutoffs, summaries, assignment = {}, {}, [], {}
    for fold, spec in enumerate(specs):
        directory = output/('fold_%02d' % fold)
        directory.mkdir()
        bounds, fit = validate_protocol(spec)
        groups, audit, _ = split_samples(rows, data['calendar'].sessions, data['observations'], spec)
        assert_learning_cutoffs(audit, spec)
        dataset, frame = make_dataset(groups)
        if not dataset.prepare('test', col_set='label').isna().all().all():
            raise AssertionError('Fold prediction labels exposed to model')
        save_json(directory/'config.json', spec)
        save_json(directory/'label_audit.json', audit)
        frame.to_parquet(directory/'model_dataset.parquet')
        print('Training fold', fold, spec['segments'], {k: len(g) for k, g in groups.items()}, flush=True)
        with R.start(experiment_name='rolling20'):
            R.log_params(fold=fold, fit_cutoff=fit.isoformat(), **model_params)
            model = LGBModel(**model_params)
            history = {}
            model.fit(dataset, evals_result=history, verbose_eval=100)
            series = model.predict(dataset)
            if len(series) != len(groups['test']) or not np.isfinite(series.to_numpy()).all():
                raise AssertionError('Incomplete or nonfinite fold predictions')
            values = {(day.date(), symbol): float(value) for (day, symbol), value in series.items()}
            first_error = None
            if fold == 0:
                first_error = max(abs(v-baseline_predictions[k]) for k, v in values.items())
                if first_error > 1e-14:
                    raise AssertionError('First fold fails exact single-fit reproduction')
            merge_predictions(predictions, cutoffs, values, fit)
            assignment.update({key: fold for key in values})
            series.rename('score').to_csv(directory/'predictions.csv')
            model.model.save_model(str(directory/'lightgbm_model.txt'))
            save_json(directory/'training_history.json', history)
            summary = dict(fold=fold, segments=spec['segments'], fit_cutoff=fit,
                actual_trained_at_utc=dt.datetime.now(dt.timezone.utc),
                rows={k: len(g) for k, g in groups.items()},
                best_iteration=model.model.best_iteration, recorder_id=R.get_recorder().id,
                learning_cutoffs_verified=True, test_labels_absent=True,
                first_fold_reproduction_error=first_error,
                max_learning_label_known_at={k: max(a['label_known_at'] for a in audit
                    if a['segment'] == k and a['used_for_learning']) for k in ('train', 'valid')})
            summaries.append(summary)
            save_json(directory/'summary.json', summary)
            for name in ('config.json', 'summary.json', 'predictions.csv', 'lightgbm_model.txt', 'training_history.json'):
                R.save_objects(local_path=str(directory/name))
    frame = pd.DataFrame([dict(datetime=day, instrument=symbol, score=value,
        fit_cutoff=cutoffs[day], fold=assignment[day, symbol]) for (day, symbol), value in sorted(predictions.items())])
    frame.to_csv(output/'rolling_predictions.csv', index=False)
    save_json(output/'fold_summary.json', summaries)
    return predictions, cutoffs, summaries


def plot_and_report(output, comparison, horizon, nav):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    days = sorted(nav)
    for name, color in zip(NAMES, ('#d97706', '#059669', '#2563eb', '#9333ea')):
        ax.plot(days, [float(nav[d][name]) for d in days], label=name, linewidth=1.7, color=color)
    ax.axhline(1, color='#94a3b8', linewidth=.7)
    ax.set(title='Fixed parameters: single fit versus 20-session rolling retraining', ylabel='Net asset value', xlabel='2026')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(output/'net_values.png', dpi=160)
    plt.close(fig)
    def table(headers, rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    performance, execution = [], []
    for name, item in comparison['portfolios'].items():
        m, d = item['metrics'], item['execution']['summary']
        performance.append([name, '%.2f%%' % (100*m['cumulative_net_return']),
            '%.2f%%' % (100*m['maximum_drawdown']), '%.2f%%' % (100*m['mean_equity_exposure'])])
        execution.append([name, d['median_completed_holding_trading_sessions'], d['right_censored_spells'],
            '%.2f%%' % (100*d['mean_trade_budget_usage']), '%.2f%%' % (100*d['mean_unfilled_notional_fraction']),
            '%.2f%%' % (100*d['mean_next_close_risky_weight_l1_gap'])])
    horizons = [[r['stage'], r['horizon'], r['strategy'], r['signal_sessions'],
        '%.4f' % r['rank_ic'] if r['rank_ic'] is not None else '—',
        '%.2f%%' % (100*r['top_minus_bottom_gross']) if r['top_minus_bottom_gross'] is not None else '—']
        for r in horizon['summary']]
    content = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>滚动模型与执行诊断</title>'
    content += '<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#172033}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}th{background:#eef2f7}img{width:100%}small{color:#526078}</style>'
    content += '<h1>固定参数滚动重训与执行诊断</h1><p>评估交易日：'+str(comparison['evaluation_start'])+'至'+str(comparison['last_evaluation_session'])+'。各组合从相同现金开始，模型更新期间账户连续运行。</p>'
    content += table(['组合', '扣费净收益', '最大回撤', '平均实际仓位'], performance)+'<img src="net_values.png" alt="四组净值">'
    content += '<h2>执行诊断</h2><p>持仓周期按连续日终持有计算，部分卖出不重置；期末未退出的持仓单独列为右截尾。未成交比例按信号价格计算金额代理；次日收盘权重差同时包含价格变动、取整和费用，不能直接解释为限额造成的损失。</p>'
    content += table(['组合', '已完成持仓段中位交易日', '期末未结束段', '平均限额使用率', '平均未成交金额比例', '次日收盘风险资产权重L1差'], execution)
    content += '<h2>训练／验证区间的预测周期诊断</h2><p>5、10、20日使用相同且在各区间结束前完全形成的股票／日期样本。训练模型分数是拟合内结果，验证分数已参与早停；收益为毛收益统计，不含执行费用，长周期标签相互重叠。本轮没有据此选择预测周期。</p>'
    content += table(['阶段', '收益间隔', '评分', '信号日数', '平均Rank IC', '最高组减最低组平均毛收益'], horizons)
    content += '<h2>验证与边界</h2><p>首轮滚动训练须复现单次模型预测；后续每20个交易日更新，学习标签必须早于当轮截止时间。原有三组净值逐日复现后才接受新结果。测试区间此前已被研究，结果属于回溯性探索，不构成新的独立样本外证据。</p>'
    content += '<p>详细记录：comparison.json、fold_summary.json、horizon_diagnostics.json、各组合的execution_diagnostics.json。后续前向评价约定见forward_protocol.json，当前缓存未覆盖新数据。</p></html>'
    (output/'report.html').write_text(content, encoding='utf-8')


def run(output, input_path):
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    path = ROOT/'configs/qlib_rolling_v1.json'
    cfg = json.loads(path.read_text())
    validate_config(cfg)
    parent_path = ROOT/'configs'/cfg['parent_config_file']
    if digest(parent_path) != cfg['parent_config_sha256']:
        raise ValueError('Registered parent changed')
    parent = json.loads(parent_path.read_text())
    bounds, fit = validate_protocol(parent)
    baseline = ROOT/cfg['baseline_output']
    frozen_artifacts = verify_baseline(baseline)
    old_comparison = json.loads((baseline/'comparison.json').read_text())
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_paths = ['examples/run_qlib_rolling.py', 'quant_signals/rolling.py',
                    'quant_signals/horizon_diagnostics.py', 'quant_backtest/execution_diagnostics.py']
    registration = dt.datetime.now(dt.timezone.utc)
    protocol = dict(registered_at_utc=registration, config_sha256=digest(path),
        parent_sha256=digest(parent_path), baseline_artifact_sha256=frozen_artifacts,
        implementation_sha256={p: digest(ROOT/p) for p in source_paths},
        inherited_implementation_sha256=json.loads((baseline/'run_protocol.json').read_text())['implementation_sha256'],
        versions={p: importlib.metadata.version(p) for p in ('pyqlib', 'lightgbm', 'numpy', 'pandas', 'mlflow')},
        retrospective=True, independent_out_of_sample=False, parameter_search_performed=False)
    save_json(output/'run_protocol.json', protocol)
    save_json(output/'config_snapshot.json', cfg)
    fp = ROOT/'configs'/parent['factor_config_file']
    dp = ROOT/'configs'/parent['dropout_config_file']
    if digest(fp) != parent['factor_config_sha256'] or digest(dp) != parent['dropout_config_sha256']:
        raise ValueError('Frozen factor/drop configuration changed')
    factors, drop = load_factor_config(fp), json.loads(dp.read_text())
    base_path = fp.parent/factors['base_config_file']
    if digest(base_path) != factors['base_config_sha256']:
        raise ValueError('Frozen base configuration changed')
    print('Loading original cache and factors', flush=True)
    data = load_public_research(input_path, base_path, ROOT/'configs/corporate_actions_review_20261104.json')
    if data['fingerprints'] != json.loads((baseline/'input_fingerprints.json').read_text()):
        raise AssertionError('Input snapshot differs from single-fit baseline')
    save_json(output/'input_fingerprints.json', data['fingerprints'])
    cal = data['calendar']
    scorer = TraditionalFactorScorer(cal, data['observations'], factors)
    common = dict(as_of=cal.sessions[-1].close_available_time, minimum_signal_sessions=61)
    fixed = build_public_targets(cal, data['observations'], data['universe'],
        score_provider=scorer.provider(), strategy_id='FIXED14', **common)
    rows = feature_rows(fixed['decisions'])
    single_model = lgb.Booster(model_file=str(baseline/'lightgbm_model.txt'))
    single_scores = single_model.predict(np.array([[r['features'][f] for f in FEATURES] for r in rows]), num_threads=2)
    for row, value in zip(rows, single_scores):
        row['single_model_score'] = float(value)
    single = {(day.date(), symbol): float(value) for (day, symbol), value in
              pd.read_csv(baseline/'predictions.csv', parse_dates=['datetime']).set_index(['datetime', 'instrument']).score.items()}
    groups, _, _ = split_samples(rows, cal.sessions, data['observations'], parent)
    expected = {(r['signal_session'], r['symbol']) for r in groups['test']}
    if set(single) != expected:
        raise AssertionError('Baseline prediction coverage differs')
    replay_error = max(abs(r['single_model_score']-single[r['signal_session'], r['symbol']]) for r in groups['test'])
    if replay_error > 1e-14:
        raise AssertionError('Single model/feature reconstruction failure')
    records, excluded = mature_horizon_rows(rows, cal.sessions, data['observations'], parent, cfg['diagnostic_horizons'])
    horizon = summarize_horizons(records)
    save_json(output/'horizon_diagnostics.json', horizon)
    save_json(output/'horizon_label_audit.json', records)
    save_json(output/'horizon_exclusions.json', excluded)
    specs = rolling_specs(parent, cal.sessions, cfg['retrain_step_trading_sessions'])
    save_json(output/'fold_specs_before_training.json', specs)
    rolling, cutoffs, folds = train_rolling(rows, data, specs, parent['model'], output, single)
    if set(rolling) != expected:
        raise AssertionError('Rolling predictions duplicate, miss, or add candidates')
    base_provider = scorer.provider()
    def rolling_provider(day, cutoff, candidates):
        if bounds['test'][0] <= day < bounds['test'][1] and day not in cutoffs:
            raise ValueError('Missing active rolling model')
        return prediction_provider(base_provider, rolling, cutoffs.get(day, fit), bounds['test'])(day, cutoff, candidates)
    built = {'FIXED14': fixed,
        'MOM20': build_public_targets(cal, data['observations'], data['universe'],
            score_provider=scorer.provider('momentum20'), strategy_id='MOM20', **common),
        'QLIB_SINGLE': build_public_targets(cal, data['observations'], data['universe'],
            score_provider=prediction_provider(base_provider, single, fit, bounds['test']), strategy_id='QLIB_SINGLE', **common),
        'QLIB_ROLLING': build_public_targets(cal, data['observations'], data['universe'],
            score_provider=rolling_provider, strategy_id='QLIB_ROLLING', **common)}
    selected = {name: [d for d in built[name]['decisions'] if bounds['test'][0] <= d['signal_session'] < bounds['test'][1]] for name in NAMES}
    pool = {}
    for day, symbol in expected:
        pool.setdefault(day, set()).add(symbol)
    for decisions in selected.values():
        actual = {d['signal_session']: {c['symbol'] for c in d['candidates'] if c['eligible']}
                  for d in decisions if d['status'] in ('target_ready', 'cash_target_ready')}
        if actual != pool:
            raise AssertionError('Candidate/signal mismatch between portfolios')
    first = min(pool)
    sessions = tuple(s for s in cal.sessions if first <= s.session_date < bounds['test'][1])
    start, end = sessions[1].session_date, bounds['test'][1]
    caps = liquidity_limits(data, selected['FIXED14'], drop)
    base = data['config']
    accounting = PortfolioConfig(initial_cash=D(base['account']['research_initial_cash']),
        fee_per_share=D(base['costs']['commission_usd_per_share']),
        minimum_fee=D(base['costs']['minimum_commission_usd_per_filled_order']),
        slippage_bps=D(base['costs']['slippage_bps_per_side']))
    comparison = dict(evaluation_start=start, last_evaluation_session=sessions[-1].session_date,
        evaluation_end_exclusive=end, same_candidate_pools_verified=True,
        continuous_account_across_retrains=True, independent_out_of_sample=False,
        single_model_replay_error=replay_error, assumptions=ASSUMPTIONS, portfolios={})
    sectors = {m.symbol: m.sector for m in data['universe']}
    nav = {}
    for name in NAMES:
        print('Simulating and diagnosing', name, flush=True)
        strategy = TopKDropStrategy(selected[name], maximum_positions=drop['maximum_positions'],
            weight=D(drop['security_weight']), sector_cap=D(drop['sector_cap']),
            replacement_fraction=D(drop['replacement_fraction']), score_margin_std=D(drop['score_margin_population_std']),
            trade_fraction=D(drop['risk_revision']['maximum_two_way_trade_fraction_of_signal_NAV']), liquidity_caps=caps)
        result = simulate_portfolio(sessions, [b for b in data['bars'] if first <= b.session_date < end],
            (), accounting, corporate_actions=[a for a in data['actions'] if first <= a.effective_session < end], strategy=strategy)
        metrics = performance_metrics(result, start=start, end_exclusive=end, initial_cash=accounting.initial_cash)
        if metrics['status'] != 'valid_exploratory':
            raise AssertionError('Invalid valuation')
        checks = verify_account(result, sessions, accounting.initial_cash)
        checks.update(verify_limits(result, strategy, sectors))
        if name != 'QLIB_ROLLING':
            old_name = 'QLIB_LGB14' if name == 'QLIB_SINGLE' else name
            old_nav = list(csv.DictReader((baseline/old_name/'daily.csv').open()))
            assert_replayed_account(metrics, result['daily'],
                                    old_comparison['portfolios'][old_name]['metrics'], old_nav)
            checks['original_daily_nav_exactly_reproduced'] = True
        diagnostics = execution_diagnostics(result, strategy.audit, result['execution_limits'])
        directory = output/name
        write_report(result, accounting, dict(assumptions=ASSUMPTIONS), directory,
                     purpose='Fixed-parameter rolling diagnostics; retrospective exploration.')
        save_json(directory/'strategy_audit.json', strategy.audit)
        save_json(directory/'execution_diagnostics.json', diagnostics)
        save_json(directory/'execution_limits.json', result['execution_limits'])
        comparison['portfolios'][name] = dict(metrics=metrics, verification=checks, execution=diagnostics)
        for row in result['daily']:
            if row['session_date'] >= start:
                nav.setdefault(row['session_date'], dict(session_date=row['session_date']))[name] = row['net_value']
    save_json(output/'comparison.json', comparison)
    with (output/'net_values.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['session_date', *NAMES])
        writer.writeheader()
        writer.writerows(nav.values())
    save_json(output/'forward_protocol.json', dict(registered_at_utc=registration,
        status='awaiting_new_point_in_time_data_no_forward_predictions_generated',
        evaluation_signal_must_be_after=registration, data_snapshot_end_exclusive=parent['segments']['test'][1],
        schedule='20 trading sessions, frozen 14 features, unchanged 5-day label and model parameters',
        learning_labels_must_be_known_before_fit=True, horizon_selection_performed=False,
        broker_routing_enabled=False, configuration_sha256=digest(path)))
    plot_and_report(output, comparison, horizon, nav)
    print(json.dumps({k: v['metrics'] for k, v in comparison['portfolios'].items()}, indent=2, default=str))
    print('Saved:', output/'report.html', flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'outputs/public_universe_20261104')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/qlib_rolling_20261124_verified')
    args = parser.parse_args()
    run(args.output, args.input)


if __name__ == '__main__':
    main()
