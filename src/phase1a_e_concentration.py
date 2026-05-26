"""Phase 1A-E v2: intraday 기반 폭등일 구조 분석 (raw 데이터 산출).

목적
----
일봉 정점 (분봉 high의 최댓값)이 마이크로 봉 시간 구조에 어떻게 분포되는가 판별.
v1의 종가 기반 측정 한계를 보완한 v2.

폭등일 정의
-----------
- intraday_max_return = (day_minutes["high"].max() - day_open) / day_open
- A: Cycle 3 intraday_max_return p95 이상
- B: 전체 기간 intraday_max_return p99.5 이상

각 폭등일에 대해 측정
---------------------
1. 분위별 도달 시간 (cum_max_high 기반, 정점 도달 시점)
2. 사전 N분 누적 (close 기반, 트리거 신호)
   사후 N분 후 잔여 (close 기반, 마감 청산) + 사후 최대 (high 기반, 익절)
3. 봉별 최대 N분 sliding window 변화율

산출물 (output/phase1a_e_concentration_v2/)
-------------------------------------------
- events_{coin}_{definition}.csv : 폭등일별 raw 데이터
- thresholds.csv : 코인별 정의별 임계값 + 표본 수
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .config import COINS, OUTPUT_DIR, CYCLES
from .data_loader import load_ohlcv


OUT_DIR = OUTPUT_DIR / "phase1a_e_concentration_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BARS = [1, 3, 5, 15, 30, 60, 240]
QUARTILES = [0.25, 0.5, 0.75, 0.9]
MIN_COVERAGE = 0.95


def compute_intraday_max_returns(minute_df: pd.DataFrame) -> pd.Series:
    """일봉 단위 intraday_max_return 시계열 산출.

    각 일봉 (KST 09:00 ~ 다음날 09:00) 의 high 최댓값을 그 날 open 기준 변화율로 환산.
    분봉이 부족한 날은 NaN.
    """
    # KST 09:00 기준 일자 라벨 생성 (시작 09:00을 그 날짜로 간주)
    shifted = minute_df.index - pd.Timedelta(hours=9)
    day_label = pd.Series(shifted.normalize(), index=minute_df.index)

    rows = []
    for day, group in minute_df.groupby(day_label):
        if len(group) < 1440 * MIN_COVERAGE:
            rows.append({"day_start": day + pd.Timedelta(hours=9), "intraday_max_return": np.nan})
            continue
        day_open = float(group.iloc[0]["open"])
        day_high_max = float(group["high"].max())
        ret = (day_high_max - day_open) / day_open
        rows.append({"day_start": day + pd.Timedelta(hours=9), "intraday_max_return": ret})

    df = pd.DataFrame(rows).set_index("day_start")
    return df["intraday_max_return"]


def analyze_event(day_start: pd.Timestamp, minute_df: pd.DataFrame) -> dict | None:
    """단일 폭등일 분석. 데이터 부족 시 None.

    분위별 도달 시간 = cum_max_ret (high cummax 기반)
    사전 = close 기반 / 사후 = close 기반 (post) + high 기반 (post_max)
    """
    day_end = day_start + pd.Timedelta(days=1)
    day_minutes = minute_df.loc[day_start:day_end - pd.Timedelta(seconds=1)]

    if len(day_minutes) < 1440 * MIN_COVERAGE:
        return None

    day_open = float(day_minutes.iloc[0]["open"])
    close_end = float(day_minutes.iloc[-1]["close"])
    day_high_max = float(day_minutes["high"].max())

    intraday_max_return = (day_high_max - day_open) / day_open
    if intraday_max_return <= 0:
        return None

    total_return = (close_end - day_open) / day_open

    # === 측정 1: 분위별 도달 시간 (high cummax 기반) ===
    cum_max_high = day_minutes["high"].cummax()
    cum_max_ret = (cum_max_high - day_open) / day_open

    quartile_times = {}
    for q in QUARTILES:
        target = intraday_max_return * q
        reached = cum_max_ret >= target
        if reached.any():
            first_idx = reached.idxmax()
            elapsed_min = (first_idx - day_start).total_seconds() / 60
            quartile_times[f"t_p{int(q * 100)}"] = elapsed_min
        else:
            quartile_times[f"t_p{int(q * 100)}"] = np.nan

    # === 측정 2: 사전 / 사후 (post + post_max) ===
    pre = {}
    post = {}
    post_max = {}
    for N in N_BARS:
        if len(day_minutes) >= N:
            close_at_N = float(day_minutes.iloc[N - 1]["close"])
            pre[f"pre_{N}"] = (close_at_N - day_open) / day_open
            if close_at_N > 0:
                # 사후 (마감 청산 시나리오)
                post[f"post_{N}"] = (close_end - close_at_N) / close_at_N
                # 사후 최대 (익절 시나리오) — N분 시점 이후 분봉 high 최댓값
                future_high_max = float(day_minutes["high"].iloc[N - 1:].max())
                post_max[f"post_max_{N}"] = (future_high_max - close_at_N) / close_at_N
            else:
                post[f"post_{N}"] = np.nan
                post_max[f"post_max_{N}"] = np.nan
        else:
            pre[f"pre_{N}"] = np.nan
            post[f"post_{N}"] = np.nan
            post_max[f"post_max_{N}"] = np.nan

    # === 측정 3: 봉별 최대 N분 sliding window 변화율 (close 기반) ===
    prices = day_minutes["close"].values.astype(float)
    max_changes = {}
    for N in N_BARS:
        if len(prices) > N:
            rolling = (prices[N:] - prices[:-N]) / prices[:-N]
            max_changes[f"max_{N}"] = float(np.nanmax(rolling))
        else:
            max_changes[f"max_{N}"] = np.nan

    return {
        "date": day_start,
        "intraday_max_return": intraday_max_return,
        "total_return": total_return,  # 비교용 (close-to-close)
        "n_minutes": len(day_minutes),
        **quartile_times,
        **pre,
        **post,
        **post_max,
        **max_changes,
    }


def main() -> None:
    threshold_rows: list[dict] = []

    for coin in COINS:
        print(f"\n[{coin}] loading data...")
        minute = load_ohlcv(coin, 1)
        print(f"  minute: {len(minute):,} rows")

        print("  computing intraday_max_returns...")
        intraday_max_ret = compute_intraday_max_returns(minute)
        intraday_max_ret = intraday_max_ret.dropna()
        print(f"  intraday_max_ret series: {len(intraday_max_ret):,} days")

        # 정의 A: Cycle 3 p95
        cycle3_start = pd.Timestamp(CYCLES[2][1])
        cycle3_end = pd.Timestamp(CYCLES[2][2])
        cycle3_ret = intraday_max_ret.loc[cycle3_start:cycle3_end]
        threshold_A = float(np.percentile(cycle3_ret, 95))
        flash_dates_A = cycle3_ret[cycle3_ret >= threshold_A].index

        # 정의 B: 전체 기간 p99.5
        threshold_B = float(np.percentile(intraday_max_ret, 99.5))
        flash_dates_B = intraday_max_ret[intraday_max_ret >= threshold_B].index

        print(f"  threshold A (Cycle 3 intraday p95) = {threshold_A * 100:+.2f}%, n={len(flash_dates_A)}")
        print(f"  threshold B (전체 intraday p99.5)  = {threshold_B * 100:+.2f}%, n={len(flash_dates_B)}")

        threshold_rows.append({
            "coin": coin,
            "def_A_threshold": threshold_A,
            "def_A_n_events": len(flash_dates_A),
            "def_B_threshold": threshold_B,
            "def_B_n_events": len(flash_dates_B),
        })

        for definition, flash_dates in [("A", flash_dates_A), ("B", flash_dates_B)]:
            events: list[dict] = []
            skipped = 0
            for flash_date in flash_dates:
                result = analyze_event(flash_date, minute)
                if result is None:
                    skipped += 1
                    continue
                result["coin"] = coin
                result["definition"] = definition
                events.append(result)

            if events:
                events_df = pd.DataFrame(events)
                out_csv = OUT_DIR / f"events_{coin}_{definition}.csv"
                events_df.to_csv(out_csv, index=False)
                print(f"  def {definition}: {len(events)} events (skipped {skipped}) -> {out_csv.name}")
            else:
                print(f"  def {definition}: no events")

    pd.DataFrame(threshold_rows).to_csv(OUT_DIR / "thresholds.csv", index=False)
    print(f"\n[saved] thresholds.csv")


if __name__ == "__main__":
    main()
