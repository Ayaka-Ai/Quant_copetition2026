"""Calendar-explicit rolling folds over the existing Qlib adapter.

The first fold reproduces the registered single-fit baseline. Later folds move
validation and prediction boundaries together, while the training start stays
fixed. Only labels fully known before each boundary may enter learning.
"""
from bisect import bisect_left
import copy
import datetime as dt

from .qlib_bridge import validate_protocol


def rolling_specs(parent, sessions, step=20):
    if type(step) is not int or step < 1:
        raise ValueError('Positive integer rolling step required')
    bounds, _ = validate_protocol(parent)
    days = [s.session_date for s in sessions]
    if len(set(days)) != len(days) or days != sorted(days):
        raise ValueError('Calendar must be unique and ordered')
    start = bisect_left(days, bounds['test'][0])
    stop = bisect_left(days, bounds['test'][1])
    validation = bisect_left(days, bounds['valid'][0])
    if start >= stop:
        raise ValueError('No rolling prediction sessions')
    result = []
    for offset in range(0, stop-start, step):
        spec = copy.deepcopy(parent)
        prediction_start = bounds['test'][0] if offset == 0 else days[start+offset]
        prediction_end = days[start+offset+step] if start+offset+step < stop else bounds['test'][1]
        validation_start = bounds['valid'][0] if offset == 0 else days[validation+offset]
        spec['segments'] = dict(train=[bounds['train'][0].isoformat(), validation_start.isoformat()],
            valid=[validation_start.isoformat(), prediction_start.isoformat()],
            test=[prediction_start.isoformat(), prediction_end.isoformat()])
        spec['fit_cutoff_utc'] = dt.datetime.combine(prediction_start, dt.time(), dt.timezone.utc).isoformat()
        validate_protocol(spec)
        result.append(spec)
    return result


def assert_learning_cutoffs(audit, spec):
    bounds, fit = validate_protocol(spec)
    limits = dict(train=dt.datetime.combine(bounds['valid'][0], dt.time(), dt.timezone.utc), valid=fit)
    for row in audit:
        if row['used_for_learning']:
            boundary = limits[row['segment']]
            if row['label_known_at'] is None or not row['label_known_at'] < boundary:
                raise AssertionError('Rolling label crosses learning cutoff')
            if not row['feature_available_at'] < boundary:
                raise AssertionError('Rolling feature crosses learning cutoff')
        if row['used_for_prediction'] and row['used_for_learning']:
            raise AssertionError('Prediction rows must not enter the same fold learning')


def merge_predictions(destination, cutoffs, predictions, fit_cutoff):
    """Every prediction identity belongs to exactly one earlier-ready model."""
    import math
    for key, value in predictions.items():
        if key in destination:
            raise ValueError('Duplicate rolling prediction identity')
        if not math.isfinite(float(value)) or fit_cutoff.date() > key[0]:
            raise ValueError('Nonfinite or not-yet-ready rolling prediction')
        destination[key] = float(value)
        if key[0] in cutoffs and cutoffs[key[0]] != fit_cutoff:
            raise ValueError('One signal session maps to multiple models')
        cutoffs[key[0]] = fit_cutoff
