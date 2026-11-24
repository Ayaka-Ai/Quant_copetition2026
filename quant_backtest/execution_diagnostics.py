"""Descriptive execution diagnostics; never change orders or infer causal alpha."""
from collections import Counter, defaultdict
from decimal import Decimal as D
import statistics


def holding_spells(daily, positions):
    """Positive close-to-close exposure spells, not FIFO lots or intraday trades.

    Partial sales do not reset a spell. End holdings are right censored; holdings
    already present at the first observation are left censored. Censored spells
    are excluded from the completed-duration median.
    """
    days = [r['session_date'] for r in daily]
    if len(set(days)) != len(days) or days != sorted(days):
        raise ValueError('Daily calendar must be unique and ordered')
    calendar = set(days)
    by_day = defaultdict(set)
    for row in positions:
        if row['session_date'] not in calendar:
            raise ValueError('Position outside calendar')
        if D(str(row['shares'])) > 0:
            by_day[row['session_date']].add(row['symbol'])
    active, rows = {}, []
    for i, day in enumerate(days):
        for symbol in list(active):
            if symbol not in by_day[day]:
                begin = active.pop(symbol)
                rows.append(dict(symbol=symbol, entry_session=days[begin], exit_session=day,
                    observed_trading_sessions=i-begin, left_censored=begin == 0, right_censored=False))
        for symbol in by_day[day]:
            active.setdefault(symbol, i)
    for symbol, begin in active.items():
        rows.append(dict(symbol=symbol, entry_session=days[begin], exit_session=None,
            observed_trading_sessions=len(days)-begin, left_censored=begin == 0, right_censored=True))
    return sorted(rows, key=lambda r: (r['entry_session'], r['symbol']))


def execution_diagnostics(result, audit, limits):
    daily, positions = result['daily'], result['positions']
    spells = holding_spells(daily, positions)
    completed = [r['observed_trading_sessions'] for r in spells
                 if not r['left_censored'] and not r['right_censored']]
    by_day = defaultdict(dict)
    for row in positions:
        if D(str(row['shares'])) > 0:
            by_day[row['session_date']][row['symbol']] = D(str(row['estimated_market_value']))
    days = [r['session_date'] for r in daily]
    day_index = {d: i for i, d in enumerate(days)}
    nav = {r['session_date']: D(str(r['equity'])) for r in daily}
    audits = {a['signal_session']: a for a in audit if a['status'] == 'target_ready'}
    trades, orders = defaultdict(list), defaultdict(list)
    for row in result['trades']:
        trades[row['signal_session']].append(row)
    for row in result['orders']:
        orders[row['signal_session']].append(row)
    details = []
    for target in result['rebalances']:
        day = target['signal_session']
        i = day_index[day]
        if target['status'] != 'planned' or i+1 >= len(days):
            continue
        execution = days[i+1]
        total = sum((D(str(t['notional'])) for t in trades[day]), D(0))
        budget = D(str(audits[day]['maximum_trade_notional']))
        desired = {s: D(str(v)) for s, v in target['weights'].items()}
        actual = {s: v/nav[execution] for s, v in by_day[execution].items()}
        missing, requested = D(0), D(0)
        for order in orders[day]:
            # Split-adjusted share quantities × correspondingly rescaled signal
            # price express both filled/unfilled requests in signal-dollar units.
            price = D(str(order['signal_close']))/D(str(order['split_ratio_applied']))
            quantity, filled = D(str(order['requested_shares'])), D(str(order['filled_shares']))
            requested += quantity*price
            missing += max(D(0), quantity-filled)*price
        details.append(dict(signal_session=day, execution_session=execution,
            budget_usage=float(total/budget) if budget else None,
            requested_signal_notional_proxy=str(requested), unfilled_signal_notional_proxy=str(missing),
            unfilled_notional_fraction=float(missing/requested) if requested else 0.,
            next_close_risky_weight_l1_gap=float(sum((abs(desired.get(s, D(0))-actual.get(s, D(0)))
                for s in desired.keys() | actual.keys()), D(0))),
            target_names_absent_at_next_close=sorted(s for s, w in desired.items() if w and s not in actual),
            previous_names_still_held=sorted(s for s in actual if not desired.get(s, D(0)))))
    usage = [r['budget_usage'] for r in details if r['budget_usage'] is not None]
    summary = dict(completed_holding_spells=len(completed),
        median_completed_holding_trading_sessions=statistics.median(completed) if completed else None,
        fraction_completed_spells_longer_than_5=sum(x > 5 for x in completed)/len(completed) if completed else None,
        right_censored_spells=sum(r['right_censored'] for r in spells),
        left_censored_spells=sum(r['left_censored'] for r in spells),
        signal_sessions=len(details), mean_trade_budget_usage=statistics.mean(usage) if usage else None,
        sessions_using_over_98pct_budget=sum(x > .98 for x in usage),
        mean_unfilled_notional_fraction=statistics.mean(r['unfilled_notional_fraction'] for r in details) if details else None,
        mean_next_close_risky_weight_l1_gap=statistics.mean(r['next_close_risky_weight_l1_gap'] for r in details) if details else None,
        order_status_counts=dict(Counter(r['status'] for r in result['orders'])),
        execution_limit_reason_counts=dict(Counter(r['reason'] for r in limits)),
        interpretation='Holding spells are not lots. Next-close weight gaps include price moves, rounding and fees; '
                       'unfilled proxy uses signal prices. Descriptive evidence, not causal performance attribution.')
    return dict(summary=summary, holding_spells=spells, decisions=details)
