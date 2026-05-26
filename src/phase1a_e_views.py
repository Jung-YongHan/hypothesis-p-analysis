"""Phase 1A-E v2 시각화 + 자동 요약.

산출물 (output/phase1a_e_concentration_v2/)
-------------------------------------------
매트릭스:
- matrix_quartile_time_{A,B}.{html,png}      : 분위별 도달 시간 (정점 기반)
- matrix_pre_post_{A,B}.{html,png}           : 사전 ↔ 사후 (마감 청산) 상관
- matrix_pre_post_max_{A,B}.{html,png}       : 사전 ↔ 사후 최대 (익절) 상관 — 신규
- matrix_threshold_{coin}_{A,B}.{html,png}   : 임계값별 평균 잔여 (마감 청산 + 익절 병기)

산점도:
- scatter_post_{coin}_{A,B}_N{n}.{html,png}     : 사전 vs 마감 청산 잔여 (42장)
- scatter_post_max_{coin}_{A,B}_N{n}.{html,png} : 사전 vs 익절 최대 잔여 (42장) — 신규

분포:
- distribution_{coin}_{A,B}.{html,png}       : 사전·사후·사후최대 box plot (6장)

자동 요약:
- key_findings_concentration.md
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import COINS, OUTPUT_DIR


IN_DIR = OUTPUT_DIR / "phase1a_e_concentration_v2"
OUT_DIR = IN_DIR

N_BARS = [1, 3, 5, 15, 30, 60, 240]
QUARTILES_PCT = [25, 50, 75, 90]
PRE_THRESHOLDS_PCT = [0.5, 1, 2, 3, 4, 5]


def load_events(coin: str, definition: str) -> pd.DataFrame | None:
    fp = IN_DIR / f"events_{coin}_{definition}.csv"
    if not fp.exists():
        return None
    return pd.read_csv(fp, parse_dates=["date"])


def _safe_write_image(fig: go.Figure, base) -> None:
    try:
        fig.write_image(base.with_suffix(".png"), scale=2)
    except Exception as e:
        print(f"[warn] PNG export failed for {base.name}: {e}")


# ===== 매트릭스 1: 분위별 도달 시간 (정점 기반) =====

def make_quartile_time_matrix(definition: str) -> None:
    rows = []
    for coin in COINS:
        events = load_events(coin, definition)
        if events is None or events.empty:
            continue
        row = {"coin": coin.replace("KRW-", "")}
        for q in QUARTILES_PCT:
            row[f"P{q}"] = events[f"t_p{q}"].mean()
        rows.append(row)

    if not rows:
        return

    df = pd.DataFrame(rows).set_index("coin")

    fig = go.Figure(data=go.Heatmap(
        z=df.values, x=df.columns, y=df.index,
        text=[[f"{v:.0f}분" if pd.notna(v) else "" for v in row] for row in df.values],
        texttemplate="%{text}", textfont={"size": 14},
        colorscale="Viridis_r", colorbar=dict(title="분"),
    ))
    fig.update_layout(
        title=f"분위별 정점 도달 시간 (정의 {definition}, intraday 기반)<br>"
              f"<sub>일봉 정점의 X%에 도달한 시점 평균. 짧을수록 집중형.</sub>",
        xaxis_title="분위", yaxis_title="코인",
        template="plotly_white", width=900, height=500,
    )
    base = OUT_DIR / f"matrix_quartile_time_{definition}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


# ===== 매트릭스 2/3: 사전-사후 / 사전-사후최대 =====

def make_pre_post_matrix(definition: str, target_col_prefix: str, target_label: str) -> None:
    """target_col_prefix: 'post' (마감 청산) 또는 'post_max' (익절)"""
    rows = []
    for coin in COINS:
        events = load_events(coin, definition)
        if events is None or events.empty:
            continue
        for N in N_BARS:
            target_col = f"{target_col_prefix}_{N}"
            sub = events.dropna(subset=[f"pre_{N}", target_col])
            if len(sub) < 2:
                continue
            rows.append({
                "coin": coin.replace("KRW-", ""),
                "N": N,
                "pre_mean": sub[f"pre_{N}"].mean(),
                "y_mean": sub[target_col].mean(),
                "corr_r": sub[f"pre_{N}"].corr(sub[target_col]),
            })

    if not rows:
        return

    df = pd.DataFrame(rows)
    coin_order = [c.replace("KRW-", "") for c in COINS]
    pv_r = df.pivot(index="coin", columns="N", values="corr_r").reindex(index=coin_order, columns=N_BARS)
    pv_pre = df.pivot(index="coin", columns="N", values="pre_mean").reindex(index=coin_order, columns=N_BARS)
    pv_y = df.pivot(index="coin", columns="N", values="y_mean").reindex(index=coin_order, columns=N_BARS)

    text_vals = []
    for i in range(len(pv_r.index)):
        row_text = []
        for j in range(len(pv_r.columns)):
            r = pv_r.iloc[i, j]
            pre = pv_pre.iloc[i, j] * 100
            y = pv_y.iloc[i, j] * 100
            if pd.notna(r):
                row_text.append(f"r={r:+.2f}<br>{pre:+.1f}%→{y:+.1f}%")
            else:
                row_text.append("")
        text_vals.append(row_text)

    suffix = "max" if target_col_prefix == "post_max" else "post"
    fig = go.Figure(data=go.Heatmap(
        z=pv_r.values, x=[f"{N}분" for N in pv_r.columns], y=list(pv_r.index),
        text=text_vals, texttemplate="%{text}", textfont={"size": 10},
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        colorbar=dict(title="상관계수 r"),
    ))
    fig.update_layout(
        title=f"사전 N분 누적 ↔ {target_label} (정의 {definition})<br>"
              f"<sub>색=상관계수 r, 텍스트=사전 평균 → {target_label} 평균. "
              f"r&gt;0.3 집중형, |r|&lt;0.2 점진형, r&lt;-0.3 평균회귀</sub>",
        xaxis_title="N분 (일봉 시작 후)", yaxis_title="코인",
        template="plotly_white", width=1100, height=420,
    )
    base = OUT_DIR / f"matrix_pre_{suffix}_{definition}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


# ===== 매트릭스 4: 임계값 × N봉 평균 잔여 (post + post_max 병기) =====

def make_threshold_matrix(coin: str, definition: str) -> None:
    events = load_events(coin, definition)
    if events is None or events.empty:
        return

    rows = []
    for thresh_pct in PRE_THRESHOLDS_PCT:
        thresh = thresh_pct / 100
        for N in N_BARS:
            mask = events[f"pre_{N}"] >= thresh
            n = int(mask.sum())
            post_mean = events.loc[mask, f"post_{N}"].mean() if n > 0 else np.nan
            post_max_mean = events.loc[mask, f"post_max_{N}"].mean() if n > 0 else np.nan
            rows.append({
                "thresh_pct": thresh_pct, "N": N, "n": n,
                "post_mean": post_mean, "post_max_mean": post_max_mean,
            })

    df = pd.DataFrame(rows)
    pv_post = df.pivot(index="thresh_pct", columns="N", values="post_mean")
    pv_post_max = df.pivot(index="thresh_pct", columns="N", values="post_max_mean")
    pv_n = df.pivot(index="thresh_pct", columns="N", values="n")

    text_vals = []
    for i in range(len(pv_post.index)):
        row_text = []
        for j in range(len(pv_post.columns)):
            p = pv_post.iloc[i, j]
            pm = pv_post_max.iloc[i, j]
            n = pv_n.iloc[i, j]
            if pd.notna(p) and n > 0:
                row_text.append(f"청산:{p * 100:+.1f}%<br>익절:{pm * 100:+.1f}%<br>n={int(n)}")
            else:
                row_text.append("n=0")
        text_vals.append(row_text)

    # 색은 익절 (post_max) 기준으로 표시
    fig = go.Figure(data=go.Heatmap(
        z=pv_post_max.values * 100,
        x=[f"{N}분" for N in pv_post_max.columns],
        y=[f"≥{p}%" for p in pv_post_max.index],
        text=text_vals, texttemplate="%{text}", textfont={"size": 9},
        colorscale="RdBu_r", zmid=0,
        colorbar=dict(title="익절 평균 (%)"),
    ))
    fig.update_layout(
        title=f"{coin} (정의 {definition}): 사전 임계값별 잔여 (마감 청산 + 익절 병기)<br>"
              f"<sub>각 셀: 청산 (마감) / 익절 (post_max) / 표본 수. 색=익절 기준.</sub>",
        xaxis_title="N분 (일봉 시작 후)", yaxis_title="사전 임계값",
        template="plotly_white", width=1100, height=550,
    )
    base = OUT_DIR / f"matrix_threshold_{coin}_{definition}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


# ===== 산점도 (사전-사후 / 사전-사후최대) =====

def make_scatter(coin: str, definition: str, N: int, target_col_prefix: str) -> None:
    events = load_events(coin, definition)
    if events is None or events.empty:
        return

    target_col = f"{target_col_prefix}_{N}"
    sub = events.dropna(subset=[f"pre_{N}", target_col]).copy()
    if len(sub) < 2:
        return

    x = sub[f"pre_{N}"] * 100
    y = sub[target_col] * 100
    r = float(sub[f"pre_{N}"].corr(sub[target_col]))

    label_text = "마감 청산" if target_col_prefix == "post" else "익절 최대"
    suffix = "max" if target_col_prefix == "post_max" else "post"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=8, color="#1D9E75" if suffix == "post" else "#7F77DD",
                    line=dict(width=0.5, color="white")),
        name=f"폭등일 (n={len(sub)})",
        hovertemplate=f"사전: %{{x:+.2f}}%<br>{label_text}: %{{y:+.2f}}%<extra></extra>",
    ))

    slope, intercept = np.polyfit(x.values, y.values, 1)
    x_min, x_max = float(x.min()), float(x.max())
    fig.add_trace(go.Scatter(
        x=[x_min, x_max], y=[slope * x_min + intercept, slope * x_max + intercept],
        mode="lines", line=dict(color="#444", dash="dash", width=2),
        name=f"추세 (r={r:+.2f})",
    ))

    threshold_stats: list[str] = []
    for thresh_pct in PRE_THRESHOLDS_PCT:
        thresh = thresh_pct / 100
        mask = sub[f"pre_{N}"] >= thresh
        n = int(mask.sum())
        if n >= 3:
            fig.add_vline(x=thresh_pct, line_dash="dot", line_color="#999", opacity=0.3)
            y_mean = float(sub.loc[mask, target_col].mean()) * 100
            threshold_stats.append(f"x ≥ +{thresh_pct}%: n={n}, ȳ={y_mean:+.1f}%")

    box_text = f"<b>n = {len(sub)}</b><br>r = {r:+.2f}"
    if threshold_stats:
        box_text += "<br><br>" + "<br>".join(threshold_stats)

    fig.add_annotation(
        xref="paper", yref="paper", x=0.02, y=0.98,
        text=box_text, showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="#ccc", borderwidth=1, borderpad=8,
        font=dict(size=10),
    )

    fig.add_hline(y=0, line_color="#ddd", line_width=1)
    fig.add_vline(x=0, line_color="#ddd", line_width=1)

    fig.update_layout(
        title=f"{coin} | 정의 {definition} | N={N}분 | {label_text}",
        xaxis_title=f"사전: 09:00 후 {N}분 누적 변화율 (%)",
        yaxis_title=f"사후: {label_text} (%)",
        template="plotly_white", width=900, height=600,
        legend=dict(x=0.98, y=0.02, xanchor="right", yanchor="bottom"),
    )
    base = OUT_DIR / f"scatter_{suffix}_{coin}_{definition}_N{N}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


# ===== 분포 차트 (사전 / 사후 청산 / 사후 익절 3분할) =====

def make_distribution_chart(coin: str, definition: str) -> None:
    events = load_events(coin, definition)
    if events is None or events.empty:
        return

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("사전: N분 누적", "사후: 마감 청산", "사후: 익절 최대"),
        horizontal_spacing=0.06,
    )

    for N in N_BARS:
        fig.add_trace(go.Box(y=events[f"pre_{N}"] * 100, name=f"{N}분",
                             boxmean=True, marker_color="#1D9E75", showlegend=False), row=1, col=1)
        fig.add_trace(go.Box(y=events[f"post_{N}"] * 100, name=f"{N}분",
                             boxmean=True, marker_color="#D85A30", showlegend=False), row=1, col=2)
        fig.add_trace(go.Box(y=events[f"post_max_{N}"] * 100, name=f"{N}분",
                             boxmean=True, marker_color="#7F77DD", showlegend=False), row=1, col=3)

    for col in [1, 2, 3]:
        fig.update_yaxes(title_text="변화율 (%)", row=1, col=col, tickformat=".1f")
        fig.update_xaxes(title_text="N분", row=1, col=col)

    fig.update_layout(
        title=f"{coin} | 정의 {definition} (n={len(events)})",
        template="plotly_white", width=1600, height=500,
    )
    base = OUT_DIR / f"distribution_{coin}_{definition}"
    fig.write_html(base.with_suffix(".html"))
    _safe_write_image(fig, base)


# ===== 자동 요약 =====

def generate_findings() -> None:
    lines: list[str] = ["# Phase 1A-E v2 핵심 발견 (intraday 기반)", ""]

    lines.append("## 변경 사항 (v1 → v2)")
    lines.append("- 폭등일 정의: close-to-close → intraday max")
    lines.append("- 분위별 도달 시간: close cum_ret → high cummax (정점 기반)")
    lines.append("- 사후 측정: post (마감 청산) + post_max (익절) 병행")
    lines.append("")

    lines.append("## 1. 폭등일 임계값 (intraday max 기준) 및 표본 크기")
    lines.append("")
    thresholds_fp = IN_DIR / "thresholds.csv"
    if thresholds_fp.exists():
        thresholds = pd.read_csv(thresholds_fp)
        for _, row in thresholds.iterrows():
            lines.append(
                f"- **{row['coin']}**: "
                f"정의 A (Cycle 3 p95) = +{row['def_A_threshold'] * 100:.2f}%, n={int(row['def_A_n_events'])} / "
                f"정의 B (전체 p99.5) = +{row['def_B_threshold'] * 100:.2f}%, n={int(row['def_B_n_events'])}"
            )
    lines.append("")

    # 상관계수 표 (마감 청산 + 익절 병기)
    for target, label in [("post", "마감 청산"), ("post_max", "익절 최대")]:
        for definition in ["A", "B"]:
            lines.append(f"## 2-{definition} ({label}). 정의 {definition}: 사전 ↔ {label} 상관계수")
            lines.append("")
            lines.append("| 코인 | 1분 | 3분 | 5분 | 15분 | 30분 | 60분 | 240분 |")
            lines.append("|------|-----|-----|-----|------|------|------|-------|")
            for coin in COINS:
                events = load_events(coin, definition)
                if events is None or events.empty:
                    lines.append(f"| {coin} | (no data) |")
                    continue
                row_text = f"| {coin} |"
                for N in N_BARS:
                    sub = events.dropna(subset=[f"pre_{N}", f"{target}_{N}"])
                    if len(sub) >= 2:
                        r = sub[f"pre_{N}"].corr(sub[f"{target}_{N}"])
                        row_text += f" {r:+.2f} |"
                    else:
                        row_text += " n/a |"
                lines.append(row_text)
            lines.append("")

    # 분위별 도달 시간 (정점 기반)
    lines.append("## 3. 분위별 정점 도달 시간 (정의 A, 평균 분)")
    lines.append("")
    lines.append("| 코인 | P25 | P50 | P75 | P90 |")
    lines.append("|------|-----|-----|-----|-----|")
    for coin in COINS:
        events = load_events(coin, "A")
        if events is None or events.empty:
            lines.append(f"| {coin} | (no data) |")
            continue
        parts = []
        for q in QUARTILES_PCT:
            t = events[f"t_p{q}"].mean()
            parts.append(f"{t:.0f}분" if pd.notna(t) else "n/a")
        lines.append(f"| {coin} | " + " | ".join(parts) + " |")
    lines.append("")
    lines.append("**해석**: P50이 짧을수록 정점이 초반에 옴 = 집중형. v1과 비교해 시간이 어떻게 달라졌는지 확인.")
    lines.append("")

    # 임계값별 잔여 (정의 A, N=60분, 마감 청산 + 익절 병기)
    lines.append("## 4. 트리거 임계값 후보 (정의 A, N=60분, 마감 청산 / 익절)")
    lines.append("")
    lines.append("| 코인 | x≥0.5% | x≥1% | x≥2% | x≥3% | x≥4% | x≥5% |")
    lines.append("|------|---------|------|------|------|------|------|")
    for coin in COINS:
        events = load_events(coin, "A")
        if events is None or events.empty:
            lines.append(f"| {coin} | (no data) |")
            continue
        row_text = f"| {coin} |"
        for thresh_pct in PRE_THRESHOLDS_PCT:
            thresh = thresh_pct / 100
            mask = events["pre_60"] >= thresh
            n = int(mask.sum())
            if n > 0:
                p = events.loc[mask, "post_60"].mean() * 100
                pm = events.loc[mask, "post_max_60"].mean() * 100
                row_text += f" 청산:{p:+.1f}%<br>익절:{pm:+.1f}%<br>(n={n}) |"
            else:
                row_text += " n=0 |"
        lines.append(row_text)
    lines.append("")
    lines.append("**해석**: 익절(post_max) 평균이 청산(post) 평균보다 훨씬 크면 → 익절 트리거 가치 ↑.")
    lines.append("")

    # intraday vs close-to-close 비교
    lines.append("## 5. intraday vs close-to-close 비교 (정의 A 폭등일 평균)")
    lines.append("")
    lines.append("| 코인 | intraday_max 평균 | total_return 평균 | 비율 |")
    lines.append("|------|------|------|------|")
    for coin in COINS:
        events = load_events(coin, "A")
        if events is None or events.empty:
            lines.append(f"| {coin} | (no data) |")
            continue
        intraday = events["intraday_max_return"].mean() * 100
        total = events["total_return"].mean() * 100
        ratio = intraday / total if total != 0 else float("nan")
        lines.append(f"| {coin} | +{intraday:.2f}% | +{total:.2f}% | {ratio:.2f} |")
    lines.append("")
    lines.append("**해석**: 비율 = intraday_max / total_return. 1에 가까우면 정점이 곧 마감 (V자 없음). "
                 "2 이상이면 정점에서 절반 이상 되돌림 (강한 V자 패턴).")
    lines.append("")

    lines.append("---")
    lines.append("※ 자동 생성 요약. 산점도 + 매트릭스 차트와 함께 검토 필요.")
    lines.append("※ 임계값 후보는 `matrix_threshold_*` 차트에서 N봉별로 비교 가능.")

    out = OUT_DIR / "key_findings_concentration.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out}")


def main() -> None:
    # 매트릭스 (분위별 도달 시간)
    for definition in ["A", "B"]:
        make_quartile_time_matrix(definition)
    print("[saved] quartile time matrices")

    # 매트릭스 (사전-사후 / 사전-사후최대)
    for definition in ["A", "B"]:
        make_pre_post_matrix(definition, "post", "마감 청산 잔여")
        make_pre_post_matrix(definition, "post_max", "익절 최대 잔여")
    print("[saved] pre-post matrices (post + post_max)")

    # 매트릭스 (임계값별, 코인별)
    for definition in ["A", "B"]:
        for coin in COINS:
            make_threshold_matrix(coin, definition)
    print("[saved] threshold matrices")

    # 산점도 (사전-사후 / 사전-사후최대)
    scatter_count = 0
    for target in ["post", "post_max"]:
        for definition in ["A", "B"]:
            for coin in COINS:
                for N in N_BARS:
                    make_scatter(coin, definition, N, target)
                    scatter_count += 1
    print(f"[saved] {scatter_count} scatter plots (post + post_max)")

    # 분포 차트
    dist_count = 0
    for definition in ["A", "B"]:
        for coin in COINS:
            make_distribution_chart(coin, definition)
            dist_count += 1
    print(f"[saved] {dist_count} distribution charts")

    # 자동 요약
    generate_findings()

    print(f"\n전체 산출물 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
