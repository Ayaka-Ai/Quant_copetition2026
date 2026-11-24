"""Compare equal weight, fixed price ranks and a frozen LightGBM model on local daily prices."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quant_signals.crypto_price import FACTORS, rebuild

ROOT = Path(__file__).resolve().parents[1]


def make_panel(path, config):
    features = rebuild(path)
    opening = pd.read_csv(path, usecols=["date", "token", "open", "close"], parse_dates=["date"])
    opens = opening.pivot(index="date", columns="token", values="open").sort_index()
    closes = opening.pivot(index="date", columns="token", values="close").reindex_like(opens)
    if not np.isfinite(opens).all().all() or (opens <= 0).any().any():
        raise ValueError("Open prices must be finite and positive")
    entry = config["entry_lag_bars"]
    exit_offset = entry + config["holding_bars"]
    forward = opens.shift(-exit_offset) / opens.shift(-entry) - 1
    calendar = opens.index.to_series()
    timing = pd.DataFrame({"date": calendar, "entry": calendar.shift(-entry),
                           "exit": calendar.shift(-exit_offset)}).reset_index(drop=True)
    labels = forward.rename_axis(index="date", columns="token").stack().rename("label").reset_index()
    panel = features[["date", "token", *FACTORS]].merge(timing, on="date", validate="many_to_one")
    panel = panel.merge(labels, on=["date", "token"], how="left", validate="one_to_one")
    row_ready = np.isfinite(panel[FACTORS]).all(axis=1)
    ready = panel[row_ready.groupby(panel.date).transform("all")].sort_values(["date", "token"])
    return ready, opens, closes


def split_panel(panel, config):
    validation = pd.Timestamp(config["validation_start"])
    test = pd.Timestamp(config["test_start"])
    end = pd.Timestamp(config["test_end_exclusive"])
    if not validation < test < end:
        raise ValueError("Expected validation_start < test_start < test_end_exclusive")
    train = panel[(panel.date < validation) & (panel.exit < validation)]
    valid = panel[(panel.date >= validation) & (panel.date < test) & (panel.exit < test)]
    candidates = panel[(panel.date >= test) & (panel.date < end)].copy()
    expected_dates = pd.date_range(test, end - pd.Timedelta(days=1), freq="D")
    if not pd.DatetimeIndex(candidates.date.unique()).equals(expected_dates):
        raise ValueError("Test window requires complete daily features for every asset")
    if train.empty or valid.empty or not np.isfinite(pd.concat([train.label, valid.label])).all():
        raise ValueError("Both learning periods need complete realized labels")
    return train, valid, candidates


def plan_rebalances(candidates, config):
    date_rows = candidates.drop_duplicates("date").set_index("date")
    h = config["holding_bars"]
    dates = date_rows.iloc[::h]
    schedule = dates.loc[dates.exit.notna() & (dates.exit < pd.Timestamp(config["test_end_exclusive"])),
                         ["entry", "exit"]]
    if schedule.empty or (schedule.exit - schedule.entry != pd.Timedelta(days=h)).any():
        raise ValueError("Need at least one complete holding window")
    if not schedule.entry.iloc[1:].reset_index(drop=True).equals(schedule.exit.iloc[:-1].reset_index(drop=True)):
        raise ValueError("Scheduled windows must meet at the same rebalance open")
    return schedule


def rebalance(equity, old_values, weights, fee_rate):
    """Find the invested capital whose trades pay their own fees."""
    floor, ceiling = 0.0, equity
    for _ in range(55):
        capital = (floor + ceiling) / 2
        fees = fee_rate * np.abs(capital * weights - old_values).sum()
        if capital + fees > equity:
            ceiling = capital
        else:
            floor = capital
    target = (floor + ceiling) / 2 * weights
    turnover = float(np.abs(target - old_values).sum())
    fees = fee_rate * turnover
    if not np.isclose(target.sum() + fees, equity, rtol=1e-12, atol=1e-12):
        raise AssertionError("Fee cash balance failed")
    return target, fees, turnover / equity


def portfolio(schedule, weights, opens, closes, fee_bps):
    holdings = np.zeros(opens.shape[1])
    marks = [{"date": schedule.entry.iloc[0], "event": "initial", "equity": 1.0}]
    trades = []
    for signal, row in schedule.iterrows():
        price = opens.loc[row.entry].to_numpy()
        old = holdings * price
        equity = float(old.sum()) if trades else 1.0
        target, fees, turnover = rebalance(equity, old, weights.loc[signal].to_numpy(), fee_bps / 10000)
        holdings = target / price
        trades.append({"signal": signal, "entry": row.entry, "exit": row.exit, "fee": fees,
                       "two_way_turnover": turnover, "post_trade_equity": float(target.sum()),
                       "members": ",".join(weights.columns[weights.loc[signal] > 0])})
        for day, close in closes.loc[row.entry:row.exit - pd.Timedelta(days=1)].iterrows():
            marks.append({"date": day, "event": "close", "equity": float(holdings @ close.to_numpy())})
    last = schedule.exit.iloc[-1]
    marks.append({"date": last, "event": "terminal_open", "equity": float(holdings @ opens.loc[last].to_numpy())})
    return pd.DataFrame(marks), pd.DataFrame(trades)


def target_weights(predictions, schedule, symbols, k):
    result = {"equal_weight": pd.DataFrame(1 / len(symbols), index=schedule.index, columns=symbols)}
    for name in ("fixed_ranks", "lightgbm", "lightgbm_split_ties"):
        result[name] = pd.DataFrame(0., index=schedule.index, columns=symbols)
    tie_counts = {"fixed_ranks": 0, "lightgbm": 0, "lightgbm_all_scores_equal": 0}
    for date, group in predictions[predictions.date.isin(schedule.index)].groupby("date"):
        for name in ("fixed_ranks", "lightgbm"):
            ordered = group.sort_values([name, "token"], ascending=[False, True])
            result[name].loc[date, ordered.token.iloc[:k]] = 1 / k
            cutoff = ordered[name].iloc[k - 1]
            tie_counts[name] += int(ordered[name].iloc[k] == cutoff)
            if name == "lightgbm":
                above = ordered.loc[ordered[name] > cutoff, "token"]
                tied = ordered.loc[ordered[name] == cutoff, "token"]
                # Share the remaining top-k slots equally across the boundary tie.
                balanced = result["lightgbm_split_ties"]
                balanced.loc[date, above] = 1 / k
                balanced.loc[date, tied] = (k - len(above)) / (k * len(tied))
                tie_counts["lightgbm_all_scores_equal"] += int(len(tied) == len(symbols))
    if any(not np.allclose(w.sum(axis=1), 1) for w in result.values()):
        raise ValueError("All portfolios must invest on every scheduled date")
    return result, tie_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default=ROOT / "configs/crypto_lgb8_v1.json", type=Path)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    if config["holding_bars"] < 1 or config["entry_lag_bars"] < 1:
        raise ValueError("Holding period and entry lag must be positive integers")
    panel, opens, closes = make_panel(args.prices, config)
    if not 1 <= config["top_k"] < len(opens.columns):
        raise ValueError("Top-k must be smaller than the eligible asset count")
    train, valid, candidates = split_panel(panel, config)
    schedule = plan_rebalances(candidates, config)
    train_set = lgb.Dataset(train[FACTORS], label=train.label)
    valid_set = lgb.Dataset(valid[FACTORS], label=valid.label, reference=train_set)
    model = lgb.train(config["model"], train_set, num_boost_round=config["max_rounds"],
                      valid_sets=[valid_set], callbacks=[lgb.early_stopping(config["early_stopping_rounds"], verbose=False)])
    prediction = model.predict(candidates[FACTORS])
    restored = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(prediction, restored.predict(candidates[FACTORS]), rtol=1e-12, atol=1e-12)
    candidates["lightgbm"] = prediction
    fixed_columns = config["fixed_score_columns"]
    # Average integer/half-integer ranks so equal rank sums stay tied.
    candidates["fixed_ranks"] = candidates.groupby("date")[fixed_columns].rank(method="average").mean(axis=1)
    targets, tie_counts = target_weights(candidates, schedule, opens.columns, config["top_k"])
    daily = candidates.dropna(subset=["label"]).groupby("date")
    ic = pd.DataFrame({key: daily.apply(lambda d: d[key].rank().corr(d.label.rank())
                                       if d[key].nunique() > 1 and d.label.nunique() > 1 else np.nan,
                                       include_groups=False)
                       for key in ("fixed_ranks", "lightgbm")})
    common_ic = ic.dropna()
    comparison = []
    nav_tables, trade_tables = [], []
    for fee in config["fee_bps_one_way"]:
        if not 0 <= fee < 10000:
            raise ValueError("Invalid fee")
        for name, weights in targets.items():
            nav, trades = portfolio(schedule, weights, opens, closes, fee)
            equity = nav.equity
            comparison.append({"strategy": name, "fee_bps": fee, "net_return": float(equity.iloc[-1] - 1),
                               "max_drawdown": float(1 - (equity / equity.cummax()).min()),
                               "average_two_way_turnover": float(trades.two_way_turnover.mean())})
            nav_tables.append(nav.assign(strategy=name, fee_bps=fee))
            trade_tables.append(trades.assign(strategy=name, fee_bps=fee))
    summary = {
        "mode": "historical research on a previously reviewed sample",
        "input_sha256": hashlib.sha256(args.prices.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "features": FACTORS, "assets": len(opens.columns),
        "train_rows": len(train), "validation_rows": len(valid), "prediction_rows": len(candidates),
        "last_train_exit": str(train.exit.max().date()), "last_validation_exit": str(valid.exit.max().date()),
        "best_iteration": model.best_iteration, "rebalances": len(schedule),
        "rebalance_tie_days": tie_counts,
        "first_entry": str(schedule.entry.iloc[0].date()), "terminal_open": str(schedule.exit.iloc[-1].date()),
        "primary_fee_bps": config["primary_fee_bps"],
        "daily_ic": {c: {"defined_days": int(ic[c].count()),
                         "mean_rank_ic": float(ic[c].mean()) if ic[c].notna().any() else None} for c in ic},
        "common_defined_ic_days": len(common_ic),
        "common_defined_mean_ic": {c: float(common_ic[c].mean()) if len(common_ic) else None for c in ic},
        "comparison": comparison,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.output / "model.txt"))
    candidates[["date", "token", "entry", "exit", "label", "fixed_ranks", "lightgbm"]].to_csv(args.output / "predictions.csv", index=False)
    schedule.to_csv(args.output / "schedule.csv")
    ic.to_csv(args.output / "daily_rank_ic.csv")
    pd.concat(nav_tables, ignore_index=True).to_csv(args.output / "net_values.csv", index=False)
    pd.concat(trade_tables, ignore_index=True).to_csv(args.output / "rebalances.csv", index=False)
    result = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
