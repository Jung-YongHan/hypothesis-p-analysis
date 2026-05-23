"""Phase 1A-A: 코인별 × 캔들별 close-to-close 변화율 분포 분석.

- 기술 통계 (mean, median, std, skew, kurtosis)
- 백분위 (0.1 ~ 99.9)
- Train/Test 분리하여 각각 산출
- 히스토그램 HTML/PNG 저장
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import COINS, CANDLE_SUFFIX, OUTPUT_DIR, PERCENTILES
from .data_loader import load_ohlcv, compute_returns, split_train_test


OUT_DIR = OUTPUT_DIR / "phase1a_a_distribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def summarize(s: pd.Series) -> dict:
    """변화율 시리즈에 대한 기술 통계 + 백분위."""
    s = s.dropna()
    out: dict = {
        "count":    int(s.size),
        "mean":     float(s.mean())     if s.size else np.nan,
        "median":   float(s.median())   if s.size else np.nan,
        "std":      float(s.std())      if s.size else np.nan,
        "skew":     float(s.skew())     if s.size else np.nan,
        "kurtosis": float(s.kurtosis()) if s.size else np.nan,
        "min":      float(s.min())      if s.size else np.nan,
        "max":      float(s.max())      if s.size else np.nan,
    }
    if s.size:
        for p in PERCENTILES:
            out[f"p{p}"] = float(np.percentile(s, p))
    else:
        for p in PERCENTILES:
            out[f"p{p}"] = np.nan
    return out


def plot_histogram(train: pd.Series, test: pd.Series, coin: str, cdl_type: int) -> None:
    """Train/Test 히스토그램 overlay, log-y로 양 꼬리 가시화."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=train, name=f"Train (n={len(train):,})",
        opacity=0.55, nbinsx=200, histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=test, name=f"Test (n={len(test):,})",
        opacity=0.55, nbinsx=200, histnorm="probability density",
    ))
    fig.update_layout(
        barmode="overlay",
        title=f"{coin} cdl_type={cdl_type}  Return Distribution (Train vs Test)",
        xaxis_title="Close-to-close return",
        yaxis_title="Density (log)",
        yaxis_type="log",
        legend=dict(x=0.01, y=0.99),
        template="plotly_white",
    )
    base = OUT_DIR / f"hist_{coin}_{cdl_type}"
    fig.write_html(base.with_suffix(".html"))
    try:
        fig.write_image(base.with_suffix(".png"), width=1200, height=600, scale=2)
    except Exception as e:
        print(f"[warn] PNG export failed for {coin}_{cdl_type}: {e}")


def main() -> None:
    rows: list[dict] = []
    for coin in COINS:
        for cdl_type in sorted(CANDLE_SUFFIX.keys()):
            try:
                df = load_ohlcv(coin, cdl_type)
            except FileNotFoundError as e:
                print(f"[skip] {e}")
                continue

            ret = compute_returns(df, cdl_type)
            train, test = split_train_test(ret)

            for label, s in [("Train", train), ("Test", test)]:
                stat = summarize(s)
                stat["coin"] = coin
                stat["cdl_type"] = cdl_type
                stat["split"] = label
                rows.append(stat)

            plot_histogram(train, test, coin, cdl_type)
            print(f"[done] {coin:9s} cdl_type={cdl_type:>4d}  "
                  f"train={len(train):>9,}  test={len(test):>8,}")

    if not rows:
        print("[error] No data processed. Check that CSV files exist in data/.")
        return

    summary = pd.DataFrame(rows)
    cols = ["coin", "cdl_type", "split", "count",
            "mean", "median", "std", "skew", "kurtosis", "min", "max"]
    cols += [f"p{p}" for p in PERCENTILES]
    summary = summary[cols].sort_values(["coin", "cdl_type", "split"])

    out_csv = OUT_DIR / "summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\n[saved] {out_csv}")


if __name__ == "__main__":
    main()
