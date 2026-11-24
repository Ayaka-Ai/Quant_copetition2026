"""Matched learning samples for 5/20-day models; test eligibility stays causal."""
import datetime as dt
from .qlib_bridge import forward_open_label, validate_protocol, make_dataset
from .multifactor import FEATURES


def common_samples(rows, sessions, observations, spec, horizons=(5, 20), require_prediction=True):
    bounds, fit = validate_protocol(spec)
    indices = {s.session_date: i for i, s in enumerate(sessions)}
    lookup = {(o.symbol, o.session_date): o for o in observations}
    if len(lookup) != len(observations):
        raise ValueError('Duplicate observations')
    groups = {h: dict(train=[], valid=[], test=[]) for h in horizons}
    audit = []
    for row in rows:
        day = row['signal_session']
        stage = next((s for s, (lo, hi) in bounds.items() if lo <= day < hi), None)
        if stage is None:
            continue
        if stage == 'test':
            # Do not inspect ANY future label when admitting prediction rows.
            for h in horizons:
                groups[h]['test'].append(dict(row, label=None))
            continue
        boundary = dt.datetime.combine(bounds['valid'][0], dt.time(), dt.timezone.utc) if stage == 'train' else fit
        labels = {h: forward_open_label(sessions, lookup, indices[day], row['symbol'], h) for h in horizons}
        allowed = row['available_at'] < boundary and all(
            label['value'] is not None and label['known_at'] < boundary for label in labels.values())
        if allowed:
            for h in horizons:
                groups[h][stage].append(dict(row, label=labels[h]['value']))
        audit.append(dict(signal_session=day, symbol=row['symbol'], stage=stage,
            used_for_learning=allowed, feature_available_at=row['available_at'], boundary=boundary,
            labels={str(h): label for h, label in labels.items()}))
    for stage in ('train', 'valid', 'test'):
        keys = [[(r['signal_session'], r['symbol']) for r in groups[h][stage]] for h in horizons]
        if any(k != keys[0] for k in keys[1:]) or (not keys[0] and (stage != 'test' or require_prediction)):
            raise ValueError('Learning/prediction cohorts differ or are empty')
    return groups, audit


def learning_dataset(groups):
    """Train/validation only, for preparing a model before a future signal exists."""
    import pandas as pd
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import StaticDataLoader
    rows = [r for stage in ('train', 'valid') for r in groups[stage]]
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(r['signal_session']), r['symbol']) for r in rows],
                                   names=['datetime', 'instrument'])
    columns = pd.MultiIndex.from_tuples([('feature', f) for f in FEATURES]+[('label', 'LABEL0')])
    frame = pd.DataFrame([[r['features'][f] for f in FEATURES]+[r['label']] for r in rows], index=idx, columns=columns).sort_index()
    handler = DataHandlerLP(data_loader=StaticDataLoader(config=frame), infer_processors=[], learn_processors=[], drop_raw=True)
    segments = {stage: (pd.Timestamp(min(r['signal_session'] for r in groups[stage])),
                        pd.Timestamp(max(r['signal_session'] for r in groups[stage]))) for stage in ('train', 'valid')}
    return DatasetH(handler=handler, segments=segments), frame
