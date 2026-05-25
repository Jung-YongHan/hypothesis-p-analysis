"""Phase 1A-A 결과 시각화: Cycle 매트릭스 + Cycle 꼬리 곡선 + 핵심 발견."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import COINS, OUTPUT_DIR, CYCLE_LABELS


IN_DIR = OUTPUT_DIR / "phase1a_a_distribution"
OUT_DIR = IN_DIR
SUMMARY_CSV = IN_DIR / "summary.csv"

CYCLE_DASH = {
    "Cycle 1": "solid",
    "Cycle 2": "dot",
    "Cycle 3": "dashdot",
}


def load_summary() -> pd.DataFrame:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"{SUMMARY_CSV} 가 없습니다. "
            f"먼저 `python -m src.phase1a_a_distribution` 을 실행하세요."
        )
    df = pd.read_csv(SUMMARY_CSV)
    df["cycle"] = pd.Categorical(df["cycle"], categories=CYCLE_LABELS, ordered=True)
    return df


def _safe_write_image(fig: go.Figure, base) -> None:
    try:
        fig.write_image(base.with_suffix(".png"), scale=2)
    except Exception as e:
        print(f"[warn] PNG export failed for {base.name}: {e}")


def make_matrix(df: pd.DataFrame, pct_col: str, title: str, out_name: str) -> None:
    """코인×cycle = 9컬럼, cdl_type = row 인 매트릭스 히트맵."""
    pv = df.pivot_table(
        index="cdl_type",
        columns=["coin", "cycle"],
        values=pct_col,
        observed=False,
    ).sort_index()
    desired_cols = [(c, cy) for c in COINS for cy in CYCLE_LABELS]
    pv = pv.reindex(columns=desired_cols)
    text_vals = pv.map(lambda v: f"{v * 100:+.2f}%" if pd.notna(v) else "")
    col_labels = [f"{c.replace('KRW-', '')}<br>{cy}" for c, cy in pv.columns]

    fig = go.Figure(data=go.Heatmap(
        z=pv.values,
        x=col_labels,
        y=[str(i) for i in pv.index],
        text=text_vals.values,
        texttemplate="%{text}",
        textfont={"size": 10},
        colorscale="RdBu_r",
        zmid=0,
        showscale=True,
        hovertemplate="cdl_type=%{y}<br>%{x}<br>value=%{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Coin × Halving Cycle",
        yaxis_title="cdl_type (min)",
        template="plotly_white",
        width=1200,
        height=640,
    )
    base = OUT_DIR / out_name
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


def make_tail_curve(df: pd.DataFrame, coin: str) -> None:
    """꼬리 백분위 5개 × cycle 3개 = 15라인. 같은 백분위는 동일 색, cycle은 dash로 구분."""
    sub = df[df["coin"] == coin].sort_values("cdl_type")
    pcts = [
        ("p99.9", "rgb(140,0,0)"),
        ("p99.5", "rgb(200,40,40)"),
        ("p99",   "rgb(230,110,110)"),
        ("p1",    "rgb(110,110,230)"),
        ("p0.5",  "rgb(40,40,200)"),
    ]
    fig = go.Figure()
    for cycle in CYCLE_LABELS:
        dash = CYCLE_DASH[cycle]
        s = sub[sub["cycle"] == cycle]
        if s.empty:
            continue
        for col, color in pcts:
            fig.add_trace(go.Scatter(
                x=s["cdl_type"], y=s[col],
                name=f"{col} {cycle}",
                mode="lines+markers",
                line=dict(color=color, dash=dash, width=2),
                marker=dict(size=5),
                legendgroup=col,
            ))
    cdl_ticks = [1, 3, 5, 15, 30, 60, 240, 1440]
    fig.update_layout(
        title=f"{coin} Tail Percentiles by Candle Unit (Cycle1 solid / Cycle2 dot / Cycle3 dashdot)",
        xaxis=dict(
            title="cdl_type (min, log)",
            type="log",
            tickvals=cdl_ticks,
            ticktext=[str(t) for t in cdl_ticks],
        ),
        yaxis=dict(title="Return", tickformat=".1%"),
        template="plotly_white",
        width=1100,
        height=680,
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99, font=dict(size=10)),
    )
    base = OUT_DIR / f"tail_curves_{coin}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


def _fmt_pct(v, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v * 100:+.{digits}f}%"


def _get_value(df: pd.DataFrame, coin: str, cdl_type: int, cycle: str, col: str):
    sub = df[(df["coin"] == coin) & (df["cdl_type"] == cdl_type) & (df["cycle"] == cycle)]
    if sub.empty:
        return np.nan
    return float(sub[col].iloc[0])


def generate_key_findings(df: pd.DataFrame) -> str:
    lines: list[str] = ["# Phase 1A-A 핵심 발견 (자동 생성)", ""]

    # 1) Cycle 3 (최근) 기준 코인별 변동성 격차
    lines.append("## 1. 코인별 변동성 격차 (Cycle 3 = 최근, p99.5)")
    for cdl in [1, 60, 1440]:
        vals = {coin: _get_value(df, coin, cdl, "Cycle 3", "p99.5") for coin in COINS}
        btc, eth, xrp = vals.get("KRW-BTC"), vals.get("KRW-ETH"), vals.get("KRW-XRP")
        parts = [f"BTC {_fmt_pct(btc)}", f"ETH {_fmt_pct(eth)}", f"XRP {_fmt_pct(xrp)}"]
        ratio = ""
        if btc and xrp and not pd.isna(btc) and not pd.isna(xrp) and btc != 0:
            ratio = f" → XRP/BTC = {xrp / btc:.2f}배"
        lines.append(f"- cdl_type={cdl}분: " + " / ".join(parts) + ratio)
    lines.append("")

    # 2) 캔들 단위별 꼬리 두께
    lines.append("## 2. 캔들 단위별 꼬리 두께 (Cycle 3, p99.5 1분 vs 1440분)")
    for coin in COINS:
        p_short = _get_value(df, coin, 1, "Cycle 3", "p99.5")
        p_long  = _get_value(df, coin, 1440, "Cycle 3", "p99.5")
        if not pd.isna(p_short) and not pd.isna(p_long) and p_short != 0:
            ratio = p_long / p_short
            lines.append(f"- {coin}: 1분 {_fmt_pct(p_short)} → 1440분 {_fmt_pct(p_long)} ({ratio:.1f}배)")
        else:
            lines.append(f"- {coin}: 1분 {_fmt_pct(p_short)} → 1440분 {_fmt_pct(p_long)}")
    lines.append("")

    # 3) Cycle 1 → Cycle 3 변화 (시장 진화의 직접 증거)
    lines.append("## 3. Cycle 1 → Cycle 3 변화 (p99.5, 시장 진화 직접 증거)")
    for coin in COINS:
        for cdl in [1, 60, 1440]:
            c1 = _get_value(df, coin, cdl, "Cycle 1", "p99.5")
            c3 = _get_value(df, coin, cdl, "Cycle 3", "p99.5")
            if pd.isna(c1) or pd.isna(c3) or c1 == 0:
                continue
            change_pct = (c3 - c1) / abs(c1) * 100
            lines.append(f"- {coin} cdl_type={cdl}분: {_fmt_pct(c1)} → {_fmt_pct(c3)} ({change_pct:+.1f}%)")
    lines.append("")

    # 4) Cycle별 표본 크기
    lines.append("## 4. Cycle별 표본 크기 (cdl_type=1440 일봉 기준)")
    for coin in COINS:
        counts = []
        for cy in CYCLE_LABELS:
            v = _get_value(df, coin, 1440, cy, "count")
            counts.append(int(v) if not pd.isna(v) else 0)
        lines.append(f"- {coin}: " + " / ".join(f"{cy}={n}" for cy, n in zip(CYCLE_LABELS, counts)))
    lines.append("")

    # 5) 첨도 (Cycle 3)
    lines.append("## 5. 첨도 (kurtosis, Cycle 3)")
    for coin in COINS:
        k1    = _get_value(df, coin, 1, "Cycle 3", "kurtosis")
        k1440 = _get_value(df, coin, 1440, "Cycle 3", "kurtosis")
        lines.append(f"- {coin}: 1분 {k1:.1f} / 1440분 {k1440:.1f}")
    lines.append("")

    # 6) 상승/하락 비대칭 (Cycle 3)
    lines.append("## 6. 상승/하락 꼬리 비대칭 (Cycle 3, |p99.5| vs |p0.5|)")
    for coin in COINS:
        for cdl in [1, 60, 1440]:
            up   = _get_value(df, coin, cdl, "Cycle 3", "p99.5")
            down = _get_value(df, coin, cdl, "Cycle 3", "p0.5")
            if not pd.isna(up) and not pd.isna(down) and down != 0:
                asym = abs(up) / abs(down)
                lines.append(
                    f"- {coin} cdl_type={cdl}분: "
                    f"상승 {_fmt_pct(up)} vs 하락 {_fmt_pct(down)} (상승/하락 = {asym:.2f})"
                )
    lines.append("")

    lines.append("---")
    lines.append("※ 자동 생성 요약. 매트릭스/꼬리 곡선 차트와 함께 검토 필요.")
    lines.append("※ 임계값 산출 시 Cycle 3 (최근) 기준이 합리적. 단, Cycle 3는 진행 중이라 표본이 짧으므로 표본 크기 함께 확인.")
    return "\n".join(lines)


def main() -> None:
    df = load_summary()
    make_matrix(df, "p99.5", "p99.5 Return Matrix (Upper Tail, by Halving Cycle)", "matrix_p99_5")
    make_matrix(df, "p0.5",  "p0.5 Return Matrix (Lower Tail, by Halving Cycle)",  "matrix_p0_5")
    print("[saved] matrix_p99_5.{html,png}, matrix_p0_5.{html,png}")

    for coin in COINS:
        make_tail_curve(df, coin)
        print(f"[saved] tail_curves_{coin}.{{html,png}}")

    md = generate_key_findings(df)
    (OUT_DIR / "key_findings.md").write_text(md, encoding="utf-8")
    print("[saved] key_findings.md")

    print(f"\n전체 산출물 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
