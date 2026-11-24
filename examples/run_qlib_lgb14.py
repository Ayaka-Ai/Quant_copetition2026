"""Offline Qlib 14-factor learning and matched stateful portfolio comparison."""
import argparse
from collections import defaultdict
import csv
import datetime as dt
import importlib.metadata
import json
from pathlib import Path
import sys

from decimal import Decimal as D
from examples.run_portfolio import write_report
from examples.run_public_momentum import ASSUMPTIONS, verify_account
from quant_backtest import PortfolioConfig, simulate_portfolio
from quant_backtest.research_metrics import performance_metrics
from quant_data.public_research import load_public_research
from quant_data.public_universe import digest, save_json
from quant_portfolio.dropout import TopKDropStrategy
from quant_portfolio.public_momentum import build_public_targets
from quant_portfolio.risk_checks import audit_target_risk
from quant_signals.multifactor import FEATURES, TraditionalFactorScorer, load_factor_config
from quant_signals.qlib_bridge import (feature_rows, make_dataset, prediction_provider,
                                       split_samples, validate_protocol)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('MOM20', 'FIXED14', 'QLIB_LGB14')


def score_diagnostics(groups, predictions, labels):
    import pandas as pd
    truth = {(r['signal_session'], r['symbol']): r['value'] for r in labels if r['value'] is not None}
    rows = [dict(date=r['signal_session'], symbol=r['symbol'], label=truth[key],
                 MOM20=float(r['momentum']), FIXED14=float(r['fixed_score']), QLIB_LGB14=predictions[key])
            for r in groups['test'] if (key := (r['signal_session'], r['symbol'])) in truth]
    df = pd.DataFrame(rows)
    details, summary = [], {}
    if df.empty:
        return dict(status='no_mature_test_labels'), []
    for day, group in df.groupby('date'):
        for name in NAMES:
            ic = (group[name].corr(group['label']) if len(group) >= 3
                  and group[name].nunique() > 1 and group['label'].nunique() > 1 else None)
            ric = group[name].rank().corr(group['label'].rank()) if ic is not None else None
            details.append(dict(signal_session=day, strategy=name, pairs=len(group), ic=ic, rank_ic=ric))
    for name in NAMES:
        subset = [r for r in details if r['strategy'] == name and r['rank_ic'] is not None]
        summary[name] = dict(mature_pairs=len(df), scored_sessions=len(subset),
            mean_ic=sum(r['ic'] for r in subset)/len(subset) if subset else None,
            mean_rank_ic=sum(r['rank_ic'] for r in subset)/len(subset) if subset else None)
    return summary, details


def liquidity_limits(data, decisions, drop_cfg):
    cal = data['calendar']
    indices = {s.session_date: i for i, s in enumerate(cal.sessions)}
    obs = {(o.symbol, o.session_date): o for o in data['observations']}
    caps = {}
    for decision in decisions:
        day, cutoff = decision['signal_session'], decision['signal_time']
        i = indices[day]
        caps[day] = {}
        if i < 19:
            continue
        for member in data['universe']:
            history = [obs.get((member.symbol, s.session_date)) for s in cal.sessions[i-19:i+1]]
            if all(o is not None and o.model_available_at <= cutoff and o.reported_close_volume_proxy is not None
                   for o in history):
                caps[day][member.symbol] = sum((o.reported_close_volume_proxy for o in history), D(0))/20 * D(
                    drop_cfg['risk_revision']['symbol_fraction_of_mean20_close_volume_proxy'])
    return caps


def verify_limits(result, strategy, sectors):
    audits = {r['signal_session']: r for r in strategy.audit if r['status'] == 'target_ready'}
    totals, singles = defaultdict(lambda: D(0)), defaultdict(lambda: D(0))
    for row in audits.values():
        if len(row['replacements']) > row['maximum_regular_replacements']:
            raise AssertionError('Replacement limit exceeded')
        risk = audit_target_risk({s: strategy.weight for s in row['selected_symbols']}, sectors)
        if risk['violations']:
            raise AssertionError('Target risk constraints exceeded')
    for t in result['trades']:
        totals[t['signal_session']] += t['notional']
        singles[t['signal_session'], t['symbol']] += t['notional']
    if any(v > audits[d]['maximum_trade_notional'] for d, v in totals.items()):
        raise AssertionError('Two-way trading budget exceeded')
    if any(v > audits[d]['symbol_trade_notionals'][s] for (d, s), v in singles.items()):
        raise AssertionError('Symbol trading budget exceeded')
    return dict(target_risk_checks=len(audits), trading_budget_checks=len(totals)+len(singles))


def plot_nav(nav, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    days = sorted(nav)
    for name, color in zip(NAMES, ('#d97706', '#059669', '#2563eb')):
        ax.plot(days, [float(nav[d][name]) for d in days], label=name, color=color, linewidth=1.8)
    ax.axhline(1, color='#94a3b8', linewidth=.7)
    ax.set(title='Chronological holdout: same candidate pool and execution rules',
           ylabel='Net asset value / initial cash', xlabel='2026 trading sessions')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(output/'net_values.png', dpi=160)
    plt.close(fig)


def run(output, input_path, config_path):
    import numpy as np
    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.workflow import R

    cfg = json.loads(config_path.read_text())
    bounds, fit = validate_protocol(cfg)
    fp = ROOT/'configs'/cfg['factor_config_file']
    dp = ROOT/'configs'/cfg['dropout_config_file']
    if digest(fp) != cfg['factor_config_sha256'] or digest(dp) != cfg['dropout_config_sha256']:
        raise ValueError('Frozen parent configuration changed')
    factors = load_factor_config(fp)
    drop_cfg = json.loads(dp.read_text())
    base_path = fp.parent/factors['base_config_file']
    if digest(base_path) != factors['base_config_sha256']:
        raise ValueError('Frozen base configuration changed')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Register the sole chosen specification BEFORE computing data/model results.
    sources = ['examples/run_qlib_lgb14.py', 'quant_signals/qlib_bridge.py',
        'quant_signals/multifactor.py', 'quant_portfolio/public_momentum.py',
        'quant_portfolio/dropout.py', 'quant_backtest/portfolio.py',
        'quant_backtest/corporate_actions.py', 'quant_backtest/research_metrics.py',
        'quant_data/public_research.py', 'quant_data/action_basis.py', 'requirements-qlib.txt']
    protocol = dict(registered_at_utc=dt.datetime.now(dt.timezone.utc), config_sha256=digest(config_path),
        implementation_sha256={p: digest(ROOT/p) for p in sources},
        versions={p: importlib.metadata.version(p) for p in ('pyqlib', 'lightgbm', 'numpy', 'pandas', 'mlflow')},
        python=sys.version, parameter_search_performed=False, independent_out_of_sample=False,
        actual_fit_is_retrospective=True, assumed_fit_cutoff=fit,
        test_period_previously_explored=True, broker_routing_enabled=False)
    save_json(output/'run_protocol.json', protocol)
    save_json(output/'config_snapshot.json', cfg)
    print('Loading hash-pinned public cache', flush=True)
    data = load_public_research(input_path, base_path, ROOT/'configs/corporate_actions_review_20261104.json')
    save_json(output/'input_fingerprints.json', data['fingerprints'])
    cal = data['calendar']
    scorer = TraditionalFactorScorer(cal, data['observations'], factors)
    common = dict(as_of=cal.sessions[-1].close_available_time, minimum_signal_sessions=61)
    fixed = build_public_targets(cal, data['observations'], data['universe'],
        score_provider=scorer.provider(), strategy_id='FIXED14', **common)
    rows = feature_rows(fixed['decisions'])
    groups, label_audit, labels = split_samples(rows, cal.sessions, data['observations'], cfg)
    save_json(output/'label_audit.json', label_audit)
    save_json(output/'test_labels_evaluation_only.json', labels)
    save_json(output/'split_summary.json', {
        k: dict(rows=len(g), sessions=len({r['signal_session'] for r in g}),
            first_signal=min(r['signal_session'] for r in g), last_signal=max(r['signal_session'] for r in g))
        for k, g in groups.items()})
    print('Rows after purge:', {k: len(g) for k, g in groups.items()}, flush=True)
    dataset, frame = make_dataset(groups)
    frame.to_parquet(output/'model_dataset.parquet')
    test_frame = dataset.prepare('test', col_set='label')
    if not test_frame.isna().all().all():
        raise AssertionError('Test labels leaked into model DatasetH')
    provider = output/'unused_provider'
    provider.mkdir()
    # SQLite is supported by current MLflow; avoid its deprecated file backend.
    from mlflow import MlflowClient
    tracking_uri = 'sqlite:///' + str(output/'tracking.sqlite')
    MlflowClient(tracking_uri=tracking_uri).create_experiment('qlib_lgb14',
        artifact_location=(output/'mlruns').as_uri())
    qlib.init(provider_uri=str(provider), region='us', expression_cache=None, dataset_cache=None,
        exp_manager={'class': 'MLflowExpManager', 'module_path': 'qlib.workflow.expm',
            'kwargs': {'uri': tracking_uri, 'default_exp_name': 'qlib_lgb14'}})
    with R.start(experiment_name='qlib_lgb14'):
        R.log_params(config_sha256=protocol['config_sha256'], feature_count=len(FEATURES),
            train_rows=len(groups['train']), valid_rows=len(groups['valid']),
            test_rows=len(groups['test']), fit_cutoff=fit.isoformat(), **cfg['model'])
        model = LGBModel(**cfg['model'])
        evals = {}
        model.fit(dataset, evals_result=evals, verbose_eval=50)
        prediction = model.predict(dataset)
        if len(prediction) != len(groups['test']) or not np.isfinite(prediction.to_numpy()).all():
            raise AssertionError('Prediction coverage or numerical failure')
        predictions = {(day.date(), symbol): float(value) for (day, symbol), value in prediction.items()}
        prediction.rename('score').to_csv(output/'predictions.csv')
        model.model.save_model(str(output/'lightgbm_model.txt'))
        save_json(output/'training_history.json', evals)
        importance = dict(zip(FEATURES, map(float, model.model.feature_importance(importance_type='gain'))))
        save_json(output/'feature_importance_gain.json', importance)
        mom = build_public_targets(cal, data['observations'], data['universe'],
            score_provider=scorer.provider('momentum20'), strategy_id='MOM20', **common)
        ml = build_public_targets(cal, data['observations'], data['universe'],
            score_provider=prediction_provider(scorer.provider(), predictions, fit, bounds['test']),
            strategy_id='QLIB_LGB14', **common)
        selected = {}
        for name, built in zip(NAMES, (mom, fixed, ml)):
            selected[name] = [d for d in built['decisions'] if bounds['test'][0] <= d['signal_session'] < bounds['test'][1]]
        expected = {r['signal_session']: set() for r in groups['test']}
        for row in groups['test']:
            expected[row['signal_session']].add(row['symbol'])
        for decisions in selected.values():
            actual = {d['signal_session']: {c['symbol'] for c in d['candidates'] if c['eligible']}
                      for d in decisions if d['status'] in ('target_ready', 'cash_target_ready')}
            if actual != expected:
                raise AssertionError('Candidate pool or signal schedule differs across scores')
        first = min(expected)
        sessions = tuple(s for s in cal.sessions if first <= s.session_date < bounds['test'][1])
        if len(sessions) < 2:
            raise ValueError('No executable test signal')
        start, end = sessions[1].session_date, bounds['test'][1]
        limits = liquidity_limits(data, selected['FIXED14'], drop_cfg)
        base = data['config']
        accounting = PortfolioConfig(initial_cash=D(base['account']['research_initial_cash']),
            fee_per_share=D(base['costs']['commission_usd_per_share']),
            minimum_fee=D(base['costs']['minimum_commission_usd_per_filled_order']),
            slippage_bps=D(base['costs']['slippage_bps_per_side']))
        comparison = dict(evaluation_start=start, evaluation_end_exclusive=end,
            same_candidate_pools_verified=True, same_signal_dates_verified=True,
            same_portfolio_and_execution_rules=True, fresh_cash_start=True,
            best_iteration=model.model.best_iteration, model_fit_cutoff=fit,
            parameter_search_performed=False, independent_out_of_sample=False,
            assumptions=ASSUMPTIONS, protocol=protocol, portfolios={})
        nav = {}
        sectors = {m.symbol: m.sector for m in data['universe']}
        for name in NAMES:
            print('Simulating', name, flush=True)
            strategy = TopKDropStrategy(selected[name], maximum_positions=drop_cfg['maximum_positions'],
                weight=D(drop_cfg['security_weight']), sector_cap=D(drop_cfg['sector_cap']),
                replacement_fraction=D(drop_cfg['replacement_fraction']),
                score_margin_std=D(drop_cfg['score_margin_population_std']),
                trade_fraction=D(drop_cfg['risk_revision']['maximum_two_way_trade_fraction_of_signal_NAV']),
                liquidity_caps=limits)
            result = simulate_portfolio(sessions, [b for b in data['bars'] if first <= b.session_date < end],
                (), accounting, corporate_actions=[a for a in data['actions'] if first <= a.effective_session < end],
                strategy=strategy)
            metrics = performance_metrics(result, start=start, end_exclusive=end, initial_cash=accounting.initial_cash)
            checks = verify_account(result, sessions, accounting.initial_cash)
            checks.update(verify_limits(result, strategy, sectors))
            comparison['portfolios'][name] = dict(metrics=metrics, verification=checks)
            write_report(result, accounting, dict(assumptions=ASSUMPTIONS), output/name,
                         purpose='Matched three-score Qlib exploratory chronological holdout; not live execution.')
            save_json(output/name/'selection_decisions.json', selected[name])
            save_json(output/name/'strategy_audit.json', strategy.audit)
            save_json(output/name/'execution_limits.json', result['execution_limits'])
            for row in result['daily']:
                if row['session_date'] >= start:
                    nav.setdefault(row['session_date'], dict(session_date=row['session_date']))[name] = row['net_value']
            if metrics['status'] != 'valid_exploratory':
                raise AssertionError('Invalid valuation: cannot report comparative performance')
            R.log_metrics(**{name+'.'+k: metrics[k] for k in (
                'cumulative_net_return', 'maximum_drawdown', 'cumulative_two_way_turnover')})
        diagnostics, details = score_diagnostics(groups, predictions, labels)
        comparison['signal_diagnostics'] = diagnostics
        comparison['recorder_id'] = R.get_recorder().id
        save_json(output/'signal_ic_by_session.json', details)
        with (output/'net_values.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['session_date', *NAMES])
            writer.writeheader()
            writer.writerows(nav.values())
        save_json(output/'comparison.json', comparison)
        plot_nav(nav, output)
        for artifact in ('run_protocol.json', 'config_snapshot.json', 'input_fingerprints.json',
                         'split_summary.json', 'predictions.csv', 'lightgbm_model.txt',
                         'training_history.json', 'comparison.json', 'feature_importance_gain.json',
                         'net_values.png'):
            R.save_objects(local_path=str(output/artifact))
    print(json.dumps(comparison['portfolios'], default=str, indent=2))
    print('Saved:', output, flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'outputs/public_universe_20261104')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/qlib_lgb14_20261120')
    args = parser.parse_args()
    run(args.output, args.input, ROOT/'configs/qlib_lgb14_v1.json')


if __name__ == '__main__':
    main()
