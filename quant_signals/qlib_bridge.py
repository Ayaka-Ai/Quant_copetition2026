"""Optional Qlib adapter; pure timestamp/label contracts also work without Qlib.

No provider downloads. Test labels are kept outside the model's DatasetH.
All publication times remain the PUBLIC research model, not historical evidence.
"""
import datetime as dt
from decimal import Decimal as D
import math

from .multifactor import FEATURES
from .scores import SignalScore

UTC = dt.timezone.utc


def validate_protocol(cfg):
    if (cfg['schema_version'] != 'qlib_lgb14_research_1.0'
            or cfg['features'] != 'existing_14_sector_zscores_no_extra_fitted_preprocessing'
            or cfg['label'] != 'adjusted_open_t_plus_6_div_open_t_plus_1_minus_1'
            or cfg['holding_intervals'] != 5 or cfg['broker_routing_enabled'] is not False
            or cfg['parameter_search_performed'] is not False):
        raise ValueError('Unsupported Qlib experiment semantics')
    expected = dict(sampling='existing_weekly_signal_sessions_eligible_complete_factor_pool',
        segment_bounds='start_inclusive_end_exclusive',
        label_availability='exit_session_modeled_daily_bar_available_at',
        purge='train_labels_known_before_valid_start_and_valid_labels_known_before_fit_cutoff',
        portfolio='same_stateful_topk_drop_and_execution_caps_for_all_three_scores',
        independent_out_of_sample=False)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported sampling, timing, or comparison contract')
    bounds = {k: tuple(dt.date.fromisoformat(x) for x in cfg['segments'][k])
              for k in ('train', 'valid', 'test')}
    if not (bounds['train'][0] < bounds['train'][1] == bounds['valid'][0]
            < bounds['valid'][1] == bounds['test'][0] < bounds['test'][1]):
        raise ValueError('Need ordered, adjacent, nonoverlapping segments')
    fit = dt.datetime.fromisoformat(cfg['fit_cutoff_utc'])
    if fit.utcoffset() is None or fit != dt.datetime.combine(bounds['test'][0], dt.time(), UTC):
        raise ValueError('Model cutoff must precede all test signal sessions')
    return bounds, fit


def feature_rows(decisions):
    """Reuse exact normalized features seen by the fixed-weight scorer."""
    rows = []
    seen = set()
    for decision in decisions:
        if decision['status'] not in ('target_ready', 'cash_target_ready'):
            continue
        for c in decision['candidates']:
            if not c['eligible']:
                continue
            key = (decision['signal_session'], c['symbol'])
            if key in seen:
                raise ValueError('Duplicate feature identity')
            seen.add(key)
            values = c['score_details']['sector_zscores']
            if set(values) != set(FEATURES) or any(not math.isfinite(float(v)) for v in values.values()):
                raise ValueError('Expected all 14 finite existing factors')
            if c['model_available_at'] > decision['signal_time']:
                raise ValueError('Feature source is not yet available')
            rows.append(dict(signal_session=key[0], symbol=key[1],
                available_at=decision['signal_time'], features={k: float(values[k]) for k in FEATURES},
                fixed_score=c['score'], momentum=c['score_details']['raw_features']['mom20']))
    return rows


def forward_open_label(sessions, lookup, index, symbol, horizon=5):
    """Buy at i+1 open, exit i+1+horizon open; no missing-day compression.

    Require the whole path to be action-basis-clear. This filters learning labels
    only; never use future label availability to filter test-time candidates.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError('Positive integer holding intervals required')
    end = index + 1 + horizon
    if end >= len(sessions):
        return dict(value=None, reason='future_calendar_unavailable')
    path = [lookup.get((symbol, s.session_date)) for s in sessions[index+1:end+1]]
    if any(o is None or not o.action_basis_clear or o.adjusted_open is None for o in path):
        return dict(value=None, reason='missing_or_guarded_forward_path')
    value = path[-1].adjusted_open / path[0].adjusted_open - 1
    return dict(value=float(value), entry_session=sessions[index+1].session_date,
                exit_session=sessions[end].session_date,
                known_at=max(o.model_available_at for o in path), reason='')


def split_samples(rows, sessions, observations, cfg):
    bounds, fit = validate_protocol(cfg)
    indices = {s.session_date: i for i, s in enumerate(sessions)}
    lookup = {(o.symbol, o.session_date): o for o in observations}
    if len(lookup) != len(observations):
        raise ValueError('Duplicate source observations')
    groups = {k: [] for k in bounds}
    audit, test_labels = [], []
    for row in rows:
        day = row['signal_session']
        segment = next((k for k, (lo, hi) in bounds.items() if lo <= day < hi), None)
        if segment is None:
            continue
        label = forward_open_label(sessions, lookup, indices[day], row['symbol'], cfg['holding_intervals'])
        reason = label['reason']
        if segment == 'test':
            # Keep ALL eligible test features, including the right-censored tail.
            groups[segment].append(dict(row, label=None))
            test_labels.append(dict(signal_session=day, symbol=row['symbol'], **label))
        else:
            boundary = (dt.datetime.combine(bounds['valid'][0], dt.time(), UTC)
                        if segment == 'train' else fit)
            if label['value'] is not None and label['known_at'] >= boundary:
                reason = 'label_crosses_next_segment'
            if not reason:
                if row['available_at'] >= boundary:
                    raise ValueError('Features cross the learning cutoff')
                groups[segment].append(dict(row, label=label['value']))
        audit.append(dict(signal_session=day, symbol=row['symbol'], segment=segment,
            feature_available_at=row['available_at'], label_known_at=label.get('known_at'),
            label_exit_session=label.get('exit_session'),
            used_for_learning=segment != 'test' and not reason,
            used_for_prediction=segment == 'test', exclusion_reason=reason))
    if any(not group for group in groups.values()):
        raise ValueError('Empty train/validation/test after label purge')
    return groups, audit, test_labels


def make_dataset(groups):
    """StaticDataLoader avoids requiring Qlib binary market data or Alpha158."""
    import pandas as pd
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import StaticDataLoader

    rows = [r for name in ('train', 'valid', 'test') for r in groups[name]]
    index = pd.MultiIndex.from_tuples([(pd.Timestamp(r['signal_session']), r['symbol']) for r in rows],
                                     names=['datetime', 'instrument'])
    columns = pd.MultiIndex.from_tuples([('feature', f) for f in FEATURES] + [('label', 'LABEL0')])
    frame = pd.DataFrame([[r['features'][f] for f in FEATURES] + [r['label']] for r in rows],
                         index=index, columns=columns, dtype=float).sort_index()
    if frame.index.has_duplicates:
        raise ValueError('Duplicate Qlib index')
    handler = DataHandlerLP(data_loader=StaticDataLoader(config=frame),
        infer_processors=[], learn_processors=[], drop_raw=True)
    segments = {k: (pd.Timestamp(min(r['signal_session'] for r in group)),
                    pd.Timestamp(max(r['signal_session'] for r in group))) for k, group in groups.items()}
    return DatasetH(handler=handler, segments=segments), frame


def prediction_provider(base_provider, predictions, fit_cutoff, test_bounds):
    """Convert model output to existing SignalScore without passing any labels."""
    def score(day, cutoff, candidates):
        base = base_provider(day, cutoff, candidates)
        output = {}
        for symbol, original in base.items():
            if original.value is None:
                output[symbol] = original
            elif not test_bounds[0] <= day < test_bounds[1]:
                output[symbol] = SignalScore(symbol, day, cutoff, None, reasons=('outside_model_test_segment',))
            else:
                if fit_cutoff > cutoff:
                    raise ValueError('Prediction used before model fit cutoff')
                key = (day, symbol)
                if key not in predictions or not math.isfinite(float(predictions[key])):
                    raise ValueError('Missing/nonfinite prediction in common eligible pool')
                output[symbol] = SignalScore(symbol, day, cutoff, D(str(predictions[key])),
                    details=dict(model='qlib.LGBModel', fit_cutoff=fit_cutoff))
        return output
    return score
