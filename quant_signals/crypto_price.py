"""Rebuild the eight factors from the received OHLCV convention, offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ["7d_return", "60d_return", "20d_trend_slope_norm", "close_dist_sma20",
           "close_dist_sma50", "60d_min_max_position", "adx_14", "di_spread_14"]
EPSILON = 1e-8


def smooth_14(values):
    return values.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()


def factors_for_asset(prices):
    close, high, low = prices.close, prices.high, prices.low
    previous_close = close.shift(1)
    true_range = pd.concat([high - low, (high - previous_close).abs(),
                            (low - previous_close).abs()], axis=1).max(axis=1)
    up, down = high.diff(), -low.diff()
    positive_move = up.where((up > down) & (up > 0), 0.0)
    negative_move = down.where((down > up) & (down > 0), 0.0)
    atr = smooth_14(true_range)
    plus_di = 100 * smooth_14(positive_move) / (atr + EPSILON)
    minus_di = 100 * smooth_14(negative_move) / (atr + EPSILON)
    di_difference = plus_di - minus_di
    dx = di_difference.abs() / (plus_di + minus_di + EPSILON)
    sma20, sma50 = close.rolling(20).mean(), close.rolling(50).mean()
    lowest, highest = low.rolling(60).min(), high.rolling(60).max()
    scores = pd.DataFrame({
        "7d_return": np.log(close / close.shift(7)),
        "60d_return": np.log(close / close.shift(60)),
        "20d_trend_slope_norm": np.log(close).rolling(20).apply(
            lambda window: np.polyfit(np.arange(20), window, 1)[0], raw=True),
        "close_dist_sma20": (close - sma20) / (sma20 + EPSILON),
        "close_dist_sma50": (close - sma50) / (sma50 + EPSILON),
        "60d_min_max_position": (close - lowest) / (highest - lowest + EPSILON),
        "adx_14": smooth_14(dx),
        "di_spread_14": di_difference / 100,
    }).shift(1)
    result = prices[["date", "token", "close"]].join(scores)
    result["future_return"] = close.shift(-1) / close - 1
    return result


def rebuild(path):
    fields = ["date", "token", "high", "low", "close"]
    prices = pd.read_csv(path, usecols=fields, parse_dates=["date"]).sort_values(["token", "date"])
    if prices.empty or prices[["date", "token"]].isna().any().any() or prices.duplicated(["token", "date"]).any():
        raise ValueError("OHLC input must contain unique, nonmissing (token, date) keys")
    price_columns = prices[["high", "low", "close"]]
    if not np.isfinite(price_columns).all().all() or (price_columns <= 0).any().any():
        raise ValueError("Price fields must be positive and finite")
    if ((prices.close < prices.low) | (prices.close > prices.high)).any():
        raise ValueError("Close must be between low and high")
    calendar = pd.date_range(prices.date.min(), prices.date.max(), freq="D")
    results = []
    for token, frame in prices.groupby("token", sort=True):
        if not pd.DatetimeIndex(frame.date).equals(calendar):
            raise ValueError(f"Incomplete daily calendar: {token}")
        results.append(factors_for_asset(frame))
    return pd.concat(results, ignore_index=True)


def compare_expected(rebuilt, path):
    keys = ["token", "date"]
    columns = ["close", *FACTORS, "future_return"]
    wanted = pd.read_csv(path, usecols=keys + columns, parse_dates=["date"]).set_index(keys).sort_index()
    actual = rebuilt.set_index(keys).sort_index()
    if not actual.index.equals(wanted.index):
        raise ValueError("Factor file and reconstructed file have different (token, date) keys")
    checks = {}
    for column in columns:
        observed, reference = actual[column], wanted[column]
        np.testing.assert_allclose(observed, reference, atol=1e-12, rtol=1e-10, equal_nan=True,
                                   err_msg=f"Comparison failed: {column}")
        nonmissing = int(observed.notna().sum())
        checks[column] = {"nonmissing_rows": nonmissing,
                          "max_absolute_difference": float((observed - reference).abs().max()) if nonmissing else None}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--expected", type=Path, help="Compare with the supplied model_dataset.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {p.resolve() for p in (args.prices, args.expected) if p is not None}
    report = args.output.with_suffix(".verification.json")
    if {args.output.resolve(), report.resolve()} & inputs:
        raise ValueError("Choose an output path separate from the input files")
    result = rebuild(args.prices)
    checks = compare_expected(result, args.expected) if args.expected else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    summary = {"rows": len(result), "assets": int(result.token.nunique()),
               "price_sha256": hashlib.sha256(args.prices.read_bytes()).hexdigest(),
               "expected_sha256": hashlib.sha256(args.expected.read_bytes()).hexdigest() if args.expected else None,
               "score_lag_bars": 1, "label": "close(t+1) / close(t) - 1",
               "rtol": 1e-10, "atol": 1e-12, "matched_reference": checks is not None, "checks": checks}
    report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
