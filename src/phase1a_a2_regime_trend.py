"""Phase 1A-A-2: 연도별 trend 분석 (Cycle 결과의 세밀 검증).

목적
----
Phase 1A-A의 Cycle 단위 변화가 macro trend인지, 단기 노이즈인지 검증.
- Cycle 변화 + 연도별 trend 일치 → 시장 진화 결론 견고
- Cycle은 명확하지만 연도별이 들쭉날쭉 → 단기 노이즈는 있어도 macro trend 유효

산출물 (output/phase1a_a2_yearly_trend/)
-------
- summary_yearly.csv          : 코인 × 캔들 × 연도 통계
- trend_yearly_daily.html/.png : 연도별 trend (cdl_type=1440, p99.5/p0.5, 코인 3개)
- key_findings_yearly.md       : 자동 핵심 발견 요약
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import COINS, CANDLE_SUFFIX, OUTPUT_DIR, PERCENTILES
from .data_loader import load_ohlcv, compute_returns, split_by_year


OUT_DIR = OUTPUT_DIR / "phase1a_a2_yearly_trend"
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


def _safe_write_image(fig, base):
    try:
        fig.write_image(base.with_suffix(".png"), scale=2)
    except Exception as e:
        print(f"[warn] PNG export failed for {base.name}: {e}")


def make_yearly_trend(df: pd.DataFrame, cdl_type: int = 1440) -> None:
    """연도별 p99.5/p0.5 trend (코인 3개, 일봉 기본). 2020/2024 반감기 수직선 표시."""
    sub = df[df["cdl_type"] == cdl_type].sort_values(["coin", "year"])
    if sub.empty:
        return

    coin_colors = {
        "KRW-BTC": ("rgb(247,147,26)", "rgb(180,100,10)"),
        "KRW-ETH": ("rgb(98,126,234)", "rgb(60,80,180)"),
        "KRW-XRP": ("rgb(0,170,140)",  "rgb(0,110,90)"),
    }

    fig = go.Figure()
    for coin in COINS:
        s = sub[sub["coin"] == coin]
        if s.empty:
            continue
        c_up, c_down = coin_colors.get(coin, ("red", "blue"))
        coin_short = coin.replace("KRW-", "")
        fig.add_trace(go.Scatter(
            x=s["year"], y=s["p99.5"],
            name=f"{coin_short} p99.5", mode="lines+markers",
            line=dict(color=c_up, width=2), marker=dict(size=7),
        ))
        fig.add_trace(go.Scatter(
            x=s["year"], y=s["p0.5"],
            name=f"{coin_short} p0.5", mode="lines+markers",
            line=dict(color=c_down, width=2, dash="dot"), marker=dict(size=7),
        ))

    for halving_year in [2020, 2024]:
        fig.add_vline(
            x=halving_year, line_dash="dash", line_color="gray", opacity=0.5,
            annotation_text=f"Halving {halving_year}",
            annotation_position="top right",
        )

    fig.update_layout(
        title=f"Yearly Tail Percentile Trend (cdl_type={cdl_type}, p99.5 solid / p0.5 dotted)",
        xaxis_title="Year",
        yaxis=dict(title="Return", tickformat=".1%"),
        template="plotly_white",
        width=1100,
        height=620,
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99, font=dict(size=10)),
    )
    base = OUT_DIR / "trend_yearly_daily"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


def _fmt_pct(v, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v * 100:+.{digits}f}%"


def generate_findings(year_df: pd.DataFrame) -> str:
    lines: list[str] = ["# Phase 1A-A-2 연도별 trend 분석 (자동 생성)", ""]
    y_sub = year_df[year_df["cdl_type"] == 1440]

    lines.append("## 1. 연도별 p99.5 trend (cdl_type=1440, 상승 꼬리)")
    lines.append("")
    for coin in COINS:
        s = y_sub[y_sub["coin"] == coin].sort_values("year")
        if s.empty:
            continue
        years = s["year"].tolist()
        vals = s["p99.5"].tolist()
        first, last = vals[0], vals[-1]
        if not pd.isna(first) and not pd.isna(last) and first != 0:
            change = (last - first) / abs(first) * 100
            direction = "감소" if abs(last) < abs(first) else "증가"
            lines.append(
                f"- {coin}: {years[0]} {_fmt_pct(first)} → {years[-1]} {_fmt_pct(last)} "
                f"({direction} {abs(change):.1f}%)"
            )
    lines.append("")

    lines.append("## 2. 연도별 p0.5 trend (cdl_type=1440, 하락 꼬리)")
    lines.append("")
    for coin in COINS:
        s = y_sub[y_sub["coin"] == coin].sort_values("year")
        if s.empty:
            continue
        years = s["year"].tolist()
        vals = s["p0.5"].tolist()
        first, last = vals[0], vals[-1]
        if not pd.isna(first) and not pd.isna(last) and first != 0:
            change = (abs(last) - abs(first)) / abs(first) * 100
            direction = "축소" if abs(last) < abs(first) else "확대"
            lines.append(
                f"- {coin}: {years[0]} {_fmt_pct(first)} → {years[-1]} {_fmt_pct(last)} "
                f"({direction} {abs(change):.1f}%)"
            )
    lines.append("")

    lines.append("## 3. 연도별 표본 크기 (cdl_type=1440 일봉)")
    lines.append("")
    for coin in COINS:
        s = y_sub[y_sub["coin"] == coin].sort_values("year")
        if s.empty:
            continue
        parts = " / ".join(f"{int(r['year'])}={int(r['count'])}" for _, r in s.iterrows())
        lines.append(f"- {coin}: {parts}")
    lines.append("")

    lines.append("---")
    lines.append("## 해석 가이드")
    lines.append("")
    lines.append("- Phase 1A-A의 Cycle 단위 변화와 연도별 trend가 **일치**하면 시장 진화 결론 견고")
    lines.append("- 연도별 trend가 들쭉날쭉하지만 Cycle 단위에서 일관 변화면 **macro trend는 유효** (단기 노이즈 있음)")
    lines.append("- **2017년**은 11~12월만 포함된 부분 연도, 표본 크기에서 다른 해와 차이 있음. 비교 시 주의")
    lines.append("- **2026년**도 진행 중 (5월까지). 부분 연도 동일하게 주의")
    return "\n".join(lines)


def main() -> None:
    year_rows: list[dict] = []
    for coin in COINS:
        for cdl_type in sorted(CANDLE_SUFFIX.keys()):
            try:
                df = load_ohlcv(coin, cdl_type)
            except FileNotFoundError as e:
                print(f"[skip] {e}")
                continue

            ret = compute_returns(df, cdl_type)
            for year, year_series in split_by_year(ret).items():
                stat = summarize(year_series)
                stat["coin"] = coin
                stat["cdl_type"] = cdl_type
                stat["year"] = year
                year_rows.append(stat)

            print(f"[done] {coin:9s} cdl_type={cdl_type:>4d}")

    if not year_rows:
        print("[error] No data processed.")
        return

    year_df = pd.DataFrame(year_rows)
    base_cols = ["count", "mean", "median", "std", "skew", "kurtosis", "min", "max"]
    pct_cols = [f"p{p}" for p in PERCENTILES]
    cols = ["coin", "cdl_type", "year"] + base_cols + pct_cols
    year_df = year_df[cols].sort_values(["coin", "cdl_type", "year"])

    year_df.to_csv(OUT_DIR / "summary_yearly.csv", index=False)
    print("[saved] summary_yearly.csv")

    make_yearly_trend(year_df, cdl_type=1440)
    print("[saved] trend_yearly_daily.{html,png}")

    md = generate_findings(year_df)
    (OUT_DIR / "key_findings_yearly.md").write_text(md, encoding="utf-8")
    print("[saved] key_findings_yearly.md")

    print(f"\n전체 산출물 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
