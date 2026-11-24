"""Train/validation-only gross signal diagnostics, with a common mature pool."""
import datetime as dt
from .qlib_bridge import forward_open_label, validate_protocol


def mature_horizon_rows(rows, sessions, observations, parent, horizons=(5, 10, 20)):
    bounds, _ = validate_protocol(parent)
    indices = {s.session_date: i for i, s in enumerate(sessions)}
    lookup = {(o.symbol, o.session_date): o for o in observations}
    records, exclusions = [], []
    for row in rows:
        day = row['signal_session']
        stage = next((k for k in ('train', 'valid') if bounds[k][0] <= day < bounds[k][1]), None)
        if stage is None:
            continue
        boundary = dt.datetime.combine(bounds[stage][1], dt.time(), dt.timezone.utc)
        labels = {h: forward_open_label(sessions, lookup, indices[day], row['symbol'], h) for h in horizons}
        if any(label['value'] is None or label['known_at'] >= boundary for label in labels.values()):
            exclusions.append(dict(signal_session=day, symbol=row['symbol'], stage=stage,
                                   reason='not_all_horizons_mature_before_stage_end'))
            continue
        for horizon, label in labels.items():
            records.append(dict(signal_session=day, symbol=row['symbol'], stage=stage,
                horizon=horizon, forward_return=label['value'], label_known_at=label['known_at'],
                MOM20=float(row['momentum']), FIXED14=float(row['fixed_score']),
                QLIB_SINGLE=float(row['single_model_score'])))
    return records, exclusions


def summarize_horizons(records):
    import pandas as pd
    df = pd.DataFrame(records)
    details = []
    for (stage, horizon, day), g in df.groupby(['stage', 'horizon', 'signal_session']):
        for name in ('MOM20', 'FIXED14', 'QLIB_SINGLE'):
            ic = rank_ic = top = bottom = None
            if len(g) >= 5 and g[name].nunique() > 1 and g['forward_return'].nunique() > 1:
                ic = float(g[name].corr(g['forward_return']))
                rank_ic = float(g[name].rank().corr(g['forward_return'].rank()))
                ranked = g.sort_values([name, 'symbol'])
                count = len(g)//5
                bottom, top = float(ranked.iloc[:count].forward_return.mean()), float(ranked.iloc[-count:].forward_return.mean())
            details.append(dict(stage=stage, horizon=int(horizon), signal_session=day,
                strategy=name, pairs=len(g), ic=ic, rank_ic=rank_ic,
                top_quintile_gross_return=top, bottom_quintile_gross_return=bottom,
                top_minus_bottom_gross=top-bottom if top is not None else None))
    summaries = []
    for stage in ('train', 'valid'):
        for horizon in sorted(df.horizon.unique()):
            for name in ('MOM20', 'FIXED14', 'QLIB_SINGLE'):
                selected = [r for r in details if r['stage'] == stage and r['horizon'] == horizon and r['strategy'] == name]
                usable = [r for r in selected if r['rank_ic'] is not None]
                averages = {k: sum(r[k] for r in usable)/len(usable) if usable else None for k in
                    ('ic', 'rank_ic', 'top_quintile_gross_return', 'bottom_quintile_gross_return', 'top_minus_bottom_gross')}
                summaries.append(dict(stage=stage, horizon=int(horizon), strategy=name,
                    pairs=sum(r['pairs'] for r in selected), signal_sessions=len(selected), **averages))
    return dict(summary=summaries, by_session=details,
        interpretation='Gross fixed-horizon signal diagnostics, not executed long/short portfolio returns. '
        'All horizons use the same mature stock/date pool within each stage. Model train scores are in-sample; '
        'validation was used for early stopping. Longer labels overlap. No horizon is selected from this table.')
