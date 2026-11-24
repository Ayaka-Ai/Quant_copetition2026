"""Immutable, dated public snapshots for local forward paper research."""
import datetime as dt
import json
from pathlib import Path

from quant_backtest import TradingSession
from quant_portfolio.momentum import MomentumCalendar, UniverseMember
from .public_universe import (digest, save_json, latest_completed_session, fetch_universe, raw_response)
from .public_daily import parse_yahoo_chart, parse_yahoo_events
from .public_research import adapt_public_dataset
from .action_basis import prepare_action_basis
from .us_calendar import exchange_sessions
from .daily import DataContractError

UTC = dt.timezone.utc


def registration(root, config_path, universe_path):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root/'registration.json'
    if path.exists():
        value = json.loads(path.read_text())
        if value['configuration_sha256'] != digest(config_path) or value['universe_sha256'] != digest(universe_path):
            raise ValueError('Forward protocol/universe changed: register a separate study')
        return value
    value = dict(schema_version='forward_pair_registration_1.0', registered_at_utc=dt.datetime.now(UTC),
        configuration_sha256=digest(config_path), universe_sha256=digest(universe_path),
        strategies=['FIXED14', 'QLIB_H5_MATCHED', 'QLIB_H20_MATCHED'],
        historical_test_used_for_selection=False, broker_routing_enabled=False,
        signal_policy='actual_first_seen_and_model_ready_before_current_weekly_cutoff_skip_late_signals')
    save_json(path, value)
    return json.loads(path.read_text())


def snapshot_manifest(root, universe_path, now):
    root = Path(root)
    anchor = latest_completed_session(now)
    directory = root/'snapshots'/anchor.isoformat()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'manifest.json'
    symbols = sorted([r['symbol'] for r in json.loads(Path(universe_path).read_text())['records']]+['SPY'])
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['symbols'] != symbols or manifest['universe_sha256'] != digest(universe_path):
            raise ValueError('Snapshot universe changed')
        for row in manifest['entries'].values():
            if row.get('file'):
                raw_response(directory, row)
        return directory, manifest
    manifest = dict(schema_version='forward_yahoo_snapshot_1.0', source='Yahoo Finance chart',
        created_at_utc=now, universe_sha256=digest(universe_path), expected_adjustment_anchor=anchor.isoformat(),
        start='2024-11-04', request_end_exclusive=(anchor+dt.timedelta(days=1)).isoformat(), symbols=symbols,
        entries={s: dict(symbol=s, status='not_requested') for s in symbols},
        actual_retrieval_is_first_local_evidence=True, paid_requests=0)
    save_json(path, manifest)
    return directory, manifest


def fetch_snapshot(root, universe_path):
    protocol_path=Path(root)/'registration.json'
    if not protocol_path.exists():raise ValueError('Register the forward protocol before fetching data')
    protocol=json.loads(protocol_path.read_text())
    if protocol['universe_sha256']!=digest(universe_path):raise ValueError('Registered universe changed')
    directory, manifest = snapshot_manifest(root, universe_path, dt.datetime.now(UTC))
    fetch_universe(directory, manifest)
    received = sum(r['status'] == 'received' for r in manifest['entries'].values())
    save_json(directory/'acquisition_status.json', dict(received=received, expected=len(manifest['symbols']),
        stop_reason=manifest.get('stop_reason'), complete=received == len(manifest['symbols'])))
    return directory


def carry_review(review, event, new_hash):
    """Transfer a classification only for an identical event; recheck prices.

    This is evidence lineage, not independent verification of the new response.
    Unknown/new actions block the symbol and require a separate review.
    """
    from decimal import Decimal as D
    if (review['symbol'] != event['symbol'] or review['provider_event_id'] != event['source_event_id']
            or review['provider_session'] != str(event['provider_event_time'])[:10]
            or D(review['provider_numerator']) != D(str(event['provider_fields']['numerator']))
            or D(review['provider_denominator']) != D(str(event['provider_fields']['denominator']))):
        raise DataContractError('New or changed corporate action needs review')
    return dict(review, provider_source_sha256=new_hash,
                carried_from_source_sha256=review['provider_source_sha256'],
                carry_policy='same_event_identity_and_ratio_then_recheck_new_price_basis')


def load_snapshot(directory, universe_path, review_path):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['universe_sha256'] != digest(universe_path):
        raise DataContractError('Snapshot/universe fingerprint mismatch')
    start = dt.date.fromisoformat(manifest['start'])
    end = dt.date.fromisoformat(manifest['request_end_exclusive'])
    anchor = dt.date.fromisoformat(manifest['expected_adjustment_anchor'])
    # Include a full final week and next execution session in the schedule;
    # future scheduled sessions carry no fabricated prices.
    coverage_end = min(dt.date(2026, 12, 31), anchor+dt.timedelta(days=10))
    exchange = exchange_sessions(start, coverage_end+dt.timedelta(days=1))
    cal = MomentumCalendar(tuple(TradingSession(s.session_date, s.open_time, s.close_time,
        s.close_time+dt.timedelta(minutes=30)) for s in exchange), start, coverage_end)
    review = json.loads(Path(review_path).read_text())
    reviews = {(r['symbol'], r['provider_event_id']): r for r in review['split_records']}
    source = json.loads(Path(universe_path).read_text())
    universe = tuple(UniverseMember(r['symbol'], r['sector'], r['issuer_cik']) for r in source['records'])
    observations, bars, actions, inventory, carried = [], [], [], [], []
    for symbol in manifest['symbols']:
        row = manifest['entries'][symbol]
        if row['status'] != 'received':
            inventory.append(dict(symbol=symbol, status=row['status']))
            continue
        try:
            raw = raw_response(directory, row)
            stamp = dt.datetime.fromisoformat(row['retrieved_at_utc'])
            dataset = parse_yahoo_chart(raw, symbol, retrieved_at=stamp)
            if any(not start <= b.session_date < end for b in dataset.bars):
                raise DataContractError('Response outside snapshot window')
            events = json.loads(json.dumps(parse_yahoo_events(raw, symbol, start, end), default=str))
            local_reviews = []
            for event in events:
                event['source_sha256'] = dataset.sha256
                if event['kind'] == 'splits':
                    old = reviews.get((symbol, event['source_event_id']))
                    if old is None:
                        raise DataContractError('Unreviewed split/distribution event')
                    local_reviews.append(carry_review(old, event, dataset.sha256))
            prepared = prepare_action_basis(dataset, events, local_reviews, exchange, anchor)
            observations.extend(adapt_public_dataset(dataset, prepared, exchange))
            bars.extend(prepared['bars'])
            actions.extend(prepared['actions'])
            carried.extend(local_reviews)
            inventory.append(dict(symbol=symbol, status='prepared_public_assumptions',
                rows=len(dataset.bars), last_session=dataset.bars[-1].session_date,
                actual_retrieved_at=stamp, source_sha256=dataset.sha256))
        except DataContractError as exc:
            inventory.append(dict(symbol=symbol, status='blocked_source_or_action_contract', reason=str(exc)))
    ready = [r for r in inventory if r['status'] == 'prepared_public_assumptions']
    return dict(calendar=cal, universe=universe, observations=tuple(observations), bars=tuple(bars),
        actions=tuple(actions), inventory=inventory, carried_reviews=carried, anchor=anchor,
        actual_snapshot_ready_at=max((r['actual_retrieved_at'] for r in ready), default=None),
        fingerprints=dict(manifest=digest(directory/'manifest.json'), universe=digest(universe_path),
                          review=digest(review_path)))
