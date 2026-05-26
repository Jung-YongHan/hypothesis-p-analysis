"""Phase 1A-A: 코인 × 캔들 × Cycle 변화율 분포 분석.

- 기술 통계 + 백분위
- Cycle 1/2/3 분할 산출
- Cycle별 히스토그램 overlay HTML/PNG
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import COINS, CANDLE_SUFFIX, OUTPUT_DIR, PERCENTILES, CYCLE_LABELS
from .data_loader import load_ohlcv, compute_returns, split_by_cycle


OUT_DIR = OUTPUT_DIR / "phase1a_a_distribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def summarize(s: pd.Series) -> dict:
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


def plot_histogram(cycle_dict: dict[str, pd.Series], coin: str, cdl_type: int) -> None:
    """Cycle별 히스토그램 overlay, log-y."""
    fig = go.Figure()
    for cycle_label, s in cycle_dict.items():
        if s.empty:
            continue
        fig.add_trace(go.Histogram(
            x=s, name=f"{cycle_label} (n={len(s):,})",
            opacity=0.45, nbinsx=200, histnorm="probability density",
        ))
    fig.update_layout(
        barmode="overlay",
        title=f"{coin} cdl_type={cdl_type}  Return Distribution by Halving Cycle",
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
        print(f"[warn] PNG export failed: {e}")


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
            cycle_dict = split_by_cycle(ret)

            for cycle_label, s in cycle_dict.items():
                stat = summarize(s)
                stat["coin"] = coin
                stat["cdl_type"] = cdl_type
                stat["cycle"] = cycle_label
                rows.append(stat)

            plot_histogram(cycle_dict, coin, cdl_type)
            counts = " / ".join(f"{cy}={len(cycle_dict[cy]):,}" for cy in CYCLE_LABELS)
            print(f"[done] {coin:9s} cdl_type={cdl_type:>4d}  {counts}")

    if not rows:
        print("[error] No data processed. Check that CSV files exist in data/.")
        return

    summary = pd.DataFrame(rows)
    cols = ["coin", "cdl_type", "cycle", "count",
            "mean", "median", "std", "skew", "kurtosis", "min", "max"]
    cols += [f"p{p}" for p in PERCENTILES]
    summary["cycle"] = pd.Categorical(summary["cycle"], categories=CYCLE_LABELS, ordered=True)
    summary = summary[cols].sort_values(["coin", "cdl_type", "cycle"])

    out_csv = OUT_DIR / "summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\n[saved] {out_csv}")


if __name__ == "__main__":
    main()
