"""Phase 1A-F: γ 트리거 미니 분석.

기술 지표 트리거 (5분봉 + 15분봉 + 결합) 의 "선행 진입" 정보가치 검증.

선행 단계
---------
- Phase 1A-E v2: intraday 폭등일 정의 (본 모듈에서 정의 A 재활용)

본 모듈 산출
-----------
- 트리거 후보 11종 (T1~T11), 코인별 임계값 sweep
- (코인 × 트리거 × 임계 × N) 별 발동 횟수 / 수익률 / 무작위 baseline 대비 ratio
- 폭등일 대비 precision / recall
- v4 D1 진입 신호 대비 lead time (γ 의 "선행" 컨셉 평가)
- Plotly 분포 시각화 + SUMMARY.md

데이터
------
- `data/KRW-{COIN}_MINUTE_1.csv` 가 있으면 5분봉/15분봉 모두 리샘플링.
- `data/KRW-{COIN}_MINUTE_5.csv`, `MINUTE_15.csv` 가 직접 있으면 그것을 우선 사용.
- CSV 컬럼: `datetime, open, high, low, close, vol` (거래량은 `vol`).

look-ahead bias 방지
--------------------
- 모든 지표는 "직전 봉 마감 시점까지" 의 데이터로 산출 (현재 봉의 close 는 이용 가능).
  edge 발동 판정은 직전 봉 값과 현재 봉 값을 비교하므로 둘 다 마감된 봉 기준.
- 결합 트리거 T11: 현재 5분봉 시점에서 가장 최근 "이미 마감된" 15분봉 값만 사용.
- N 분 후 close 가 없는 발동 (기간 끝) 은 통계에서 제외.

D1 진입 신호
-----------
핸드오프 §3 의 v4 D1 명세 ("PDI(30) 레짐 분리 + 레짐별 MA + 공통 보조필터") 를
Python 으로 근사 재구현. 정확한 파라미터가 외부로 미공개되어 합리적 휴리스틱을 사용.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import COINS, OUTPUT_DIR, CYCLES, DATA_DIR
from .data_loader import load_ohlcv


# ============================================================================
# 모듈 설정
# ============================================================================

OUT_DIR = OUTPUT_DIR / "phase1a_f_trigger_gamma"
DIST_DIR = OUT_DIR / "distributions"
DIST_HTML_DIR = DIST_DIR / "html"
DIST_PNG_DIR = DIST_DIR / "png"
SUMMARY_PLOT_DIR = OUT_DIR / "summary"

PNG_WIDTH = 1200
PNG_HEIGHT = 700
PNG_SCALE = 2

N_MINUTES = [30, 60, 240, 720, 1440]
N_RANDOM_SAMPLES = 10_000
RANDOM_SEED = 42
MIN_TRIGGERS_FOR_STATS = 30

# 결합 트리거에서 동시 발동 허용 시간차 (분). 5분봉 시점 기준 ±이 범위 내면 동시 발동.
COMBO_WINDOW_MIN = 0  # 동일 5분봉 시점에서 동시 충족 필요

# 코인별 임계 sweep (사전 분석 §4)
COIN_THRESHOLDS = {
    "KRW-BTC": {"rsi": [65, 70, 75], "atr": [1.5, 2.0, 2.5], "vol": [2, 3, 4]},
    "KRW-ETH": {"rsi": [65, 70, 75], "atr": [2.0, 2.5, 3.0], "vol": [2.5, 3.5, 4.5]},
    "KRW-XRP": {"rsi": [70, 75, 80], "atr": [2.5, 3.0, 3.5], "vol": [3, 4, 5]},
}

# 트리거 정의 (사전 분석 §3). 의존하는 임계 타입 + base timeframe
TRIGGER_META = {
    "T1":  {"name": "5m_rsi_overbought",  "tf": "5m",  "knob": "rsi"},
    "T2":  {"name": "5m_macd_golden",     "tf": "5m",  "knob": None},
    "T3":  {"name": "5m_bb_upper_break",  "tf": "5m",  "knob": None},
    "T4":  {"name": "5m_atr_surge",       "tf": "5m",  "knob": "atr"},
    "T5":  {"name": "5m_vol_surge",       "tf": "5m",  "knob": "vol"},
    "T6":  {"name": "15m_rsi_overbought", "tf": "15m", "knob": "rsi"},
    "T7":  {"name": "15m_macd_golden",    "tf": "15m", "knob": None},
    "T8":  {"name": "15m_bb_upper_break", "tf": "15m", "knob": None},
    "T9":  {"name": "rsi_atr_combo",      "tf": "5m",  "knob": "rsi"},   # rsi knob; ATR 임계는 RSI 기반과 매핑되도록 별도 처리
    "T10": {"name": "macd_vol_combo",     "tf": "5m",  "knob": "vol"},
    "T11": {"name": "mtf_rsi",            "tf": "5m",  "knob": "rsi"},
}


# ============================================================================
# 데이터 로딩 (리샘플링 fallback 포함)
# ============================================================================

def _resample_ohlcv(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    """1분봉 OHLCV → rule (예: '5min', '15min') 로 리샘플."""
    out = pd.DataFrame({
        "open":  df_1m["open"].resample(rule, label="left", closed="left").first(),
        "high":  df_1m["high"].resample(rule, label="left", closed="left").max(),
        "low":   df_1m["low"].resample(rule, label="left", closed="left").min(),
        "close": df_1m["close"].resample(rule, label="left", closed="left").last(),
        "vol":   df_1m["vol"].resample(rule, label="left", closed="left").sum(),
    })
    return out.dropna(subset=["open", "high", "low", "close"])


def load_minute_frames(coin: str) -> dict[str, pd.DataFrame]:
    """5분봉, 15분봉을 로드. 직접 파일 우선, 없으면 1분봉 리샘플링."""
    out: dict[str, pd.DataFrame] = {}
    df_5 = None
    df_15 = None

    fp_5 = DATA_DIR / f"{coin}_MINUTE_5.csv"
    fp_15 = DATA_DIR / f"{coin}_MINUTE_15.csv"
    fp_1 = DATA_DIR / f"{coin}_MINUTE_1.csv"

    if fp_5.exists():
        df_5 = load_ohlcv(coin, 5)
    if fp_15.exists():
        df_15 = load_ohlcv(coin, 15)

    if (df_5 is None or df_15 is None) and fp_1.exists():
        df_1 = load_ohlcv(coin, 1)
        if df_5 is None:
            df_5 = _resample_ohlcv(df_1, "5min")
        if df_15 is None:
            df_15 = _resample_ohlcv(df_1, "15min")

    if df_5 is None or df_15 is None:
        raise FileNotFoundError(
            f"[{coin}] 5분봉/15분봉 데이터 없음. "
            f"MINUTE_5.csv 또는 MINUTE_15.csv 또는 MINUTE_1.csv 를 data/ 에 배치."
        )

    out["5m"] = df_5
    out["15m"] = df_15
    return out


def load_day_frame(coin: str) -> pd.DataFrame:
    fp = DATA_DIR / f"{coin}_DAY.csv"
    if not fp.exists():
        raise FileNotFoundError(f"[{coin}] 일봉 데이터 없음: {fp}")
    return load_ohlcv(coin, 1440)


# ============================================================================
# 기술 지표 (직접 구현 — 모두 직전 봉 마감 시점까지의 정보로 계산)
# ============================================================================

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder smoothing 기반 RSI(period). 현재 봉의 close 까지 사용."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    # Wilder = EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line, signal_line


def bollinger(close: pd.Series, period: int = 20, sigma: float = 2.0) -> tuple[pd.Series, pd.Series]:
    mean = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    return mean + sigma * std, mean - sigma * std


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rolling_mean_excl_current(s: pd.Series, period: int) -> pd.Series:
    """rolling mean — 현재 봉 미포함 (look-ahead 방지). 직전 period 봉의 평균."""
    return s.shift(1).rolling(period, min_periods=period).mean()


# ============================================================================
# 트리거 시점 산출
# ============================================================================

def _edge(now_bool: pd.Series, prev_bool: pd.Series) -> pd.Series:
    """now True AND prev False — rising edge."""
    return now_bool & (~prev_bool)


def _trigger_5m_rsi(df_5: pd.DataFrame, indicators: dict, threshold: float) -> pd.DatetimeIndex:
    r = indicators["rsi_5"]
    now = r > threshold
    prev = r.shift(1) <= threshold
    edge = (now & prev).fillna(False)
    return df_5.index[edge.values]


def _trigger_5m_macd_golden(df_5: pd.DataFrame, indicators: dict) -> pd.DatetimeIndex:
    m, s = indicators["macd_5"], indicators["macd_signal_5"]
    now = m > s
    prev = m.shift(1) <= s.shift(1)
    edge = (now & prev).fillna(False)
    return df_5.index[edge.values]


def _trigger_5m_bb_break(df_5: pd.DataFrame, indicators: dict) -> pd.DatetimeIndex:
    upper = indicators["bb_upper_5"]
    c = df_5["close"]
    now = c > upper
    prev = c.shift(1) <= upper.shift(1)
    edge = (now & prev).fillna(False)
    return df_5.index[edge.values]


def _trigger_5m_atr_surge(df_5: pd.DataFrame, indicators: dict, multiplier: float) -> pd.DatetimeIndex:
    a = indicators["atr_5"]
    mean = indicators["atr_mean_5"]
    cond = a >= mean * multiplier
    prev_cond = a.shift(1) < mean.shift(1) * multiplier
    edge = (cond & prev_cond).fillna(False)
    return df_5.index[edge.values]


def _trigger_5m_vol_surge(df_5: pd.DataFrame, indicators: dict, multiplier: float) -> pd.DatetimeIndex:
    v = df_5["vol"]
    mean = indicators["vol_mean_5"]
    cond = v >= mean * multiplier
    prev_cond = v.shift(1) < mean.shift(1) * multiplier
    edge = (cond & prev_cond).fillna(False)
    return df_5.index[edge.values]


def _trigger_15m_rsi(df_15: pd.DataFrame, indicators: dict, threshold: float) -> pd.DatetimeIndex:
    r = indicators["rsi_15"]
    now = r > threshold
    prev = r.shift(1) <= threshold
    edge = (now & prev).fillna(False)
    return df_15.index[edge.values]


def _trigger_15m_macd(df_15: pd.DataFrame, indicators: dict) -> pd.DatetimeIndex:
    m, s = indicators["macd_15"], indicators["macd_signal_15"]
    now = m > s
    prev = m.shift(1) <= s.shift(1)
    edge = (now & prev).fillna(False)
    return df_15.index[edge.values]


def _trigger_15m_bb(df_15: pd.DataFrame, indicators: dict) -> pd.DatetimeIndex:
    upper = indicators["bb_upper_15"]
    c = df_15["close"]
    now = c > upper
    prev = c.shift(1) <= upper.shift(1)
    edge = (now & prev).fillna(False)
    return df_15.index[edge.values]


def _to_5m_aligned(times_15: pd.DatetimeIndex, idx_5m: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """15분봉 발동 시점을, 그 봉이 마감된 직후 첫 5분봉 시점으로 정렬.

    15분봉 [t, t+15) 의 발동은 t+15 시점부터 알려진다 → 5분봉 [t+15, ...] 부터 사용 가능.
    """
    if len(times_15) == 0:
        return pd.DatetimeIndex([])
    next_close = times_15 + pd.Timedelta(minutes=15)
    # idx_5m 에서 next_close 이상인 첫 시점을 찾음
    idx_5m_sorted = idx_5m.sort_values()
    positions = idx_5m_sorted.searchsorted(next_close, side="left")
    valid = positions < len(idx_5m_sorted)
    return idx_5m_sorted[positions[valid]]


def detect_trigger_times(
    trigger_id: str,
    threshold,
    df_5: pd.DataFrame,
    df_15: pd.DataFrame,
    indicators: dict,
    rsi_threshold_for_combo: Optional[float] = None,
) -> pd.DatetimeIndex:
    """단일 트리거 (코인 + 임계 고정) 의 5분봉 시점 리스트.

    모든 결과는 5분봉 인덱스 위의 시점으로 통일된다. 15분봉 트리거의 경우 봉 마감 직후
    첫 5분봉 시점으로 정렬한다.
    """
    if trigger_id == "T1":
        return _trigger_5m_rsi(df_5, indicators, threshold)
    if trigger_id == "T2":
        return _trigger_5m_macd_golden(df_5, indicators)
    if trigger_id == "T3":
        return _trigger_5m_bb_break(df_5, indicators)
    if trigger_id == "T4":
        return _trigger_5m_atr_surge(df_5, indicators, threshold)
    if trigger_id == "T5":
        return _trigger_5m_vol_surge(df_5, indicators, threshold)
    if trigger_id == "T6":
        t15 = _trigger_15m_rsi(df_15, indicators, threshold)
        return _to_5m_aligned(t15, df_5.index)
    if trigger_id == "T7":
        t15 = _trigger_15m_macd(df_15, indicators)
        return _to_5m_aligned(t15, df_5.index)
    if trigger_id == "T8":
        t15 = _trigger_15m_bb(df_15, indicators)
        return _to_5m_aligned(t15, df_5.index)
    if trigger_id == "T9":
        # RSI 임계 + ATR 임계 결합. ATR multiplier 는 같은 코인의 가운데 값 (sweep 의 중앙) 고정.
        t_rsi = _trigger_5m_rsi(df_5, indicators, threshold)
        # ATR sweep 중앙값으로 결합 — sweep 의 의미를 RSI 임계 변화로 좁힘
        atr_mult = _median_atr_mult(indicators["_coin"])
        t_atr = _trigger_5m_atr_surge(df_5, indicators, atr_mult)
        return t_rsi.intersection(t_atr)
    if trigger_id == "T10":
        t_macd = _trigger_5m_macd_golden(df_5, indicators)
        t_vol = _trigger_5m_vol_surge(df_5, indicators, threshold)
        return t_macd.intersection(t_vol)
    if trigger_id == "T11":
        rsi_th = threshold
        # 15분봉 RSI 가 그 시점에 이미 임계 초과 상태 (= 가장 최근 마감된 15분봉 값)
        rsi_15 = indicators["rsi_15"]
        # 5분봉 시점 → 가장 최근 마감된 15분봉 시점 매핑
        # 15분봉 t의 봉 마감은 t+15 → 5분봉 시점 u 에서 사용 가능한 15분봉 = 마지막으로 t+15<=u 인 t
        t5_rsi = _trigger_5m_rsi(df_5, indicators, rsi_th)
        # 각 5분봉 시점에서 그 직전에 마감된 15분봉의 RSI 가 임계 초과인지
        rsi15_aligned = _align_15m_value_to_5m(rsi_15, df_5.index)
        ok_mask = rsi15_aligned.loc[t5_rsi] > rsi_th
        return t5_rsi[ok_mask.fillna(False).values]
    raise ValueError(f"Unknown trigger_id: {trigger_id}")


def _median_atr_mult(coin: str) -> float:
    return COIN_THRESHOLDS[coin]["atr"][1]


def _align_15m_value_to_5m(series_15: pd.Series, idx_5m: pd.DatetimeIndex) -> pd.Series:
    """15분봉 series 를 5분봉 인덱스에 맞춰 정렬. 각 5분봉 시점 u 에서 마지막으로 마감된 15분봉 값."""
    # 15분봉 인덱스 = 봉 시작 시각. 봉 마감 = start + 15min → 마감 시각이 u 이하인 마지막 15분봉.
    s = series_15.copy()
    s.index = s.index + pd.Timedelta(minutes=15)  # 이제 인덱스 = 마감 시각
    s = s.sort_index()
    return s.reindex(idx_5m, method="ffill")


# ============================================================================
# 지표 사전 계산 (코인별 1회)
# ============================================================================

def build_indicators(coin: str, df_5: pd.DataFrame, df_15: pd.DataFrame) -> dict:
    rsi_5 = rsi(df_5["close"])
    macd_5, sig_5 = macd(df_5["close"])
    bb_up_5, _ = bollinger(df_5["close"])
    atr_5 = atr(df_5["high"], df_5["low"], df_5["close"])
    atr_mean_5 = rolling_mean_excl_current(atr_5, 720)
    vol_mean_5 = rolling_mean_excl_current(df_5["vol"], 720)

    rsi_15 = rsi(df_15["close"])
    macd_15, sig_15 = macd(df_15["close"])
    bb_up_15, _ = bollinger(df_15["close"])

    return {
        "_coin": coin,
        "rsi_5": rsi_5,
        "macd_5": macd_5,
        "macd_signal_5": sig_5,
        "bb_upper_5": bb_up_5,
        "atr_5": atr_5,
        "atr_mean_5": atr_mean_5,
        "vol_mean_5": vol_mean_5,
        "rsi_15": rsi_15,
        "macd_15": macd_15,
        "macd_signal_15": sig_15,
        "bb_upper_15": bb_up_15,
    }


# ============================================================================
# N 분 후 수익률
# ============================================================================

def _future_returns(times: pd.DatetimeIndex, df_5: pd.DataFrame, n_minutes: int) -> np.ndarray:
    """각 발동 시점의 5분봉 close → n_minutes 후 close 수익률 (%)."""
    if len(times) == 0:
        return np.array([])
    bars_ahead = n_minutes // 5
    # times 가 df_5 인덱스 위에 있다고 가정. positional 매핑.
    idx = df_5.index
    pos_now = idx.get_indexer(times)
    pos_future = pos_now + bars_ahead
    valid = (pos_now >= 0) & (pos_future < len(idx))
    close = df_5["close"].values
    rets = np.full(len(times), np.nan)
    if valid.any():
        c_now = close[pos_now[valid]]
        c_fut = close[pos_future[valid]]
        rets[valid] = (c_fut - c_now) / c_now * 100.0
    return rets


# ============================================================================
# 무작위 baseline (시간대/요일 stratified)
# ============================================================================

def stratified_random_returns(
    trigger_times: pd.DatetimeIndex,
    df_5: pd.DataFrame,
    n_minutes: int,
    n_samples: int = N_RANDOM_SAMPLES,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """트리거의 시간대 (hour) × 요일 분포에 맞춰 random 시점 샘플."""
    rng = np.random.default_rng(seed)
    idx = df_5.index
    bars_ahead = n_minutes // 5

    if len(idx) <= bars_ahead + 10:
        return np.array([])

    if len(trigger_times) == 0:
        # 시간대 매칭 없이 균등 샘플
        positions = rng.integers(0, len(idx) - bars_ahead, size=n_samples)
    else:
        # stratified: (요일, 시간대) bucket 의 비율을 trigger 와 동일하게
        hours = trigger_times.hour
        dows = trigger_times.dayofweek
        bucket_counts: dict[tuple, int] = {}
        for h, d in zip(hours, dows):
            bucket_counts[(d, h)] = bucket_counts.get((d, h), 0) + 1
        total = sum(bucket_counts.values())

        idx_hours = idx.hour
        idx_dows = idx.dayofweek
        positions = []
        for (d, h), cnt in bucket_counts.items():
            quota = int(round(n_samples * cnt / total))
            mask = (idx_hours == h) & (idx_dows == d)
            # 끝부분 컷
            valid_positions = np.where(mask)[0]
            valid_positions = valid_positions[valid_positions + bars_ahead < len(idx)]
            if len(valid_positions) == 0 or quota == 0:
                continue
            sampled = rng.choice(valid_positions, size=quota, replace=True)
            positions.append(sampled)
        if not positions:
            return np.array([])
        positions = np.concatenate(positions)

    close = df_5["close"].values
    c_now = close[positions]
    c_fut = close[positions + bars_ahead]
    rets = (c_fut - c_now) / c_now * 100.0
    return rets


# ============================================================================
# 폭등일 정의 (1A-E v2 정의 A 재활용)
# ============================================================================

def _compute_intraday_max_returns_from_5m(df_5: pd.DataFrame) -> pd.Series:
    """5분봉 → 일봉 단위 intraday_max_return.

    KST 09:00 시작 라벨. 1A-E v2 (1분봉 기반) 의 근사. 1분봉 대비 정밀도 손실은
    "최대 high" 위치 추정에 영향 없음 (5분봉 high 도 5분 내 최댓값).
    """
    shifted = df_5.index - pd.Timedelta(hours=9)
    day_label = pd.Series(shifted.normalize(), index=df_5.index)
    rows = []
    for day, group in df_5.groupby(day_label):
        if len(group) < int(288 * 0.95):  # 1440/5 = 288 봉/일
            rows.append((day + pd.Timedelta(hours=9), np.nan))
            continue
        day_open = float(group.iloc[0]["open"])
        day_high_max = float(group["high"].max())
        ret = (day_high_max - day_open) / day_open
        rows.append((day + pd.Timedelta(hours=9), ret))
    return pd.Series({d: r for d, r in rows})


def get_surge_days(coin: str, df_5: pd.DataFrame) -> pd.DatetimeIndex:
    """1A-E v2 정의 A (Cycle 3 p95) 를 5분봉으로 재계산."""
    intraday = _compute_intraday_max_returns_from_5m(df_5).dropna()
    if len(intraday) == 0:
        return pd.DatetimeIndex([])
    cycle3_start = pd.Timestamp(CYCLES[2][1])
    cycle3_end = pd.Timestamp(CYCLES[2][2])
    cycle3 = intraday.loc[cycle3_start:cycle3_end]
    if len(cycle3) < 10:
        return pd.DatetimeIndex([])
    threshold = float(np.percentile(cycle3, 95))
    return pd.DatetimeIndex(cycle3[cycle3 >= threshold].index)


# ============================================================================
# v4 D1 진입 신호 (PDI(30) 레짐 분리 + 레짐별 MA + 공통 보조필터)
# ============================================================================

def _adx_components(df_d: pd.DataFrame, period: int = 30) -> tuple[pd.Series, pd.Series]:
    """+DI(period), -DI(period). Wilder smoothing."""
    high = df_d["high"]
    low = df_d["low"]
    close = df_d["close"]
    prev_close = close.shift(1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df_d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df_d.index)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_w
    return plus_di, minus_di


def d1_entry_signal_days(df_d: pd.DataFrame) -> pd.DatetimeIndex:
    """v4 D1 진입 신호 일자 추출 (KST 09:00 봉 라벨 기준).

    정확한 v4 D1 명세 (PDI(30) 레짐 분리 + 레짐별 MA + 공통 보조필터) 의 외부 명세가
    부족하여 합리적인 휴리스틱으로 재구현:
    - PDI(30) = +DI(30) - -DI(30)
    - bull regime = PDI >= 0, bear regime = PDI < 0
    - bull regime: close 가 MA(20) 상향 돌파 (직전 봉 close <= MA20 → 현재 close > MA20)
    - bear regime: close 가 MA(60) 상향 돌파 (동일 패턴)
    - 공통 보조필터: 거래량 > 거래량 MA(20)
    - 진입 신호는 "당일 봉 마감 직후 다음 날 09:00" 으로 라벨.
    """
    plus_di, minus_di = _adx_components(df_d, period=30)
    pdi = plus_di - minus_di
    bull = pdi >= 0

    close = df_d["close"]
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    cross_up_ma20 = (close > ma20) & (close.shift(1) <= ma20.shift(1))
    cross_up_ma60 = (close > ma60) & (close.shift(1) <= ma60.shift(1))

    vol_ma = df_d["vol"].rolling(20, min_periods=20).mean()
    vol_ok = df_d["vol"] > vol_ma

    bull_entry = bull & cross_up_ma20 & vol_ok
    bear_entry = (~bull) & cross_up_ma60 & vol_ok
    entry = (bull_entry | bear_entry).fillna(False)

    signal_days = df_d.index[entry.values]
    # 다음 봉 시작 = 신호 시점 (당일 봉이 KST 09:00 라벨이면 신호는 다음날 09:00)
    return pd.DatetimeIndex(signal_days + pd.Timedelta(days=1))


def lead_time_to_d1(trigger_times: pd.DatetimeIndex, d1_signals: pd.DatetimeIndex) -> np.ndarray:
    """각 트리거 시점 → 가장 가까운 D1 신호와의 분 단위 lead time.

    음수 = 트리거가 D1 보다 먼저 (선행), 양수 = 트리거가 늦음 (후행).
    """
    if len(trigger_times) == 0 or len(d1_signals) == 0:
        return np.array([])
    d1_sorted = d1_signals.sort_values()
    pos = d1_sorted.searchsorted(trigger_times, side="left")
    leads = np.empty(len(trigger_times), dtype=float)
    for i, (t, p) in enumerate(zip(trigger_times, pos)):
        cands = []
        if p > 0:
            cands.append(d1_sorted[p - 1])
        if p < len(d1_sorted):
            cands.append(d1_sorted[p])
        if not cands:
            leads[i] = np.nan
            continue
        # 가장 가까운 신호
        best = min(cands, key=lambda x: abs((x - t).total_seconds()))
        leads[i] = (t - best).total_seconds() / 60.0
    return leads


# ============================================================================
# 메인 분석 루프
# ============================================================================

def _sweep_thresholds_for(trigger_id: str, coin: str) -> list:
    """트리거별 sweep 임계 리스트. None 은 임계 없음 (단일 실행)."""
    knob = TRIGGER_META[trigger_id]["knob"]
    if knob is None:
        return [None]
    return list(COIN_THRESHOLDS[coin][knob])


def _stats(rets: np.ndarray) -> dict:
    rets = rets[~np.isnan(rets)]
    if len(rets) == 0:
        return {"n_valid": 0, "mean": np.nan, "median": np.nan,
                "p25": np.nan, "p75": np.nan, "p95": np.nan, "std": np.nan}
    return {
        "n_valid": int(len(rets)),
        "mean": float(np.mean(rets)),
        "median": float(np.median(rets)),
        "p25": float(np.percentile(rets, 25)),
        "p75": float(np.percentile(rets, 75)),
        "p95": float(np.percentile(rets, 95)),
        "std": float(np.std(rets, ddof=0)),
    }


def _bootstrap_ratio_pvalue(
    trig_rets: np.ndarray,
    base_rets: np.ndarray,
    n_iter: int = 1000,
    seed: int = RANDOM_SEED,
) -> float:
    """H0: trig_rets 의 평균 = base_rets 의 평균. 양측 bootstrap p-value (간단)."""
    trig_rets = trig_rets[~np.isnan(trig_rets)]
    base_rets = base_rets[~np.isnan(base_rets)]
    if len(trig_rets) < 5 or len(base_rets) < 50:
        return np.nan
    rng = np.random.default_rng(seed)
    obs = trig_rets.mean() - base_rets.mean()
    pooled = np.concatenate([trig_rets, base_rets])
    n_t = len(trig_rets)
    count = 0
    for _ in range(n_iter):
        perm = rng.permutation(pooled)
        diff = perm[:n_t].mean() - perm[n_t:].mean()
        if abs(diff) >= abs(obs):
            count += 1
    return count / n_iter


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.3f}") -> str:
    """DataFrame → GitHub-flavored markdown 테이블 (tabulate 의존성 없이)."""
    df_reset = df.reset_index()
    cols = [str(c) for c in df_reset.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df_reset.iterrows():
        cells = []
        for c in df_reset.columns:
            v = row[c]
            if isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, float) or isinstance(v, np.floating):
                cells.append("nan" if pd.isna(v) else float_fmt.format(float(v)))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _monthly_frequency(times: pd.DatetimeIndex, df_5: pd.DataFrame) -> float:
    if len(times) == 0 or len(df_5) == 0:
        return 0.0
    span_days = (df_5.index[-1] - df_5.index[0]).total_seconds() / 86400
    if span_days <= 0:
        return 0.0
    return float(len(times) * 30 / span_days)


def _surge_day_for_trigger_time(t: pd.Timestamp) -> pd.Timestamp:
    """5분봉 시점 t 가 속하는 KST 09:00 일자 라벨."""
    shifted = t - pd.Timedelta(hours=9)
    return shifted.normalize() + pd.Timedelta(hours=9)


def _precision_recall(
    trigger_times: pd.DatetimeIndex,
    surge_days: pd.DatetimeIndex,
) -> tuple[int, int, float, float]:
    """TP / FP / precision / recall.

    TP = 트리거 시점의 일자가 폭등일 안에 들어감.
    recall = 폭등일 중 트리거가 적어도 1회 발동한 일자 비율.
    """
    if len(trigger_times) == 0:
        return 0, 0, np.nan, (np.nan if len(surge_days) == 0 else 0.0)
    trigger_days = pd.DatetimeIndex([_surge_day_for_trigger_time(t) for t in trigger_times])
    is_surge = trigger_days.isin(surge_days)
    tp = int(is_surge.sum())
    fp = int((~is_surge).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    if len(surge_days) > 0:
        days_covered = set(trigger_days[is_surge])
        recall = len(days_covered) / len(surge_days)
    else:
        recall = np.nan
    return tp, fp, precision, recall


# ============================================================================
# 시각화
# ============================================================================

def _plot_distribution(
    trig_rets: np.ndarray,
    base_rets: np.ndarray,
    title: str,
    html_path: Path,
    png_path: Optional[Path] = None,
) -> None:
    trig_clean = trig_rets[~np.isnan(trig_rets)]
    base_clean = base_rets[~np.isnan(base_rets)]
    if len(trig_clean) == 0:
        return

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=trig_clean, name=f"trigger (n={len(trig_clean)})",
        histnorm="probability density", opacity=0.65, nbinsx=60,
    ))
    if len(base_clean) > 0:
        fig.add_trace(go.Histogram(
            x=base_clean, name=f"random baseline (n={len(base_clean)})",
            histnorm="probability density", opacity=0.45, nbinsx=60,
        ))
    if len(trig_clean) > 0:
        for q, dash in [(25, "dot"), (50, "solid"), (75, "dot")]:
            v = np.percentile(trig_clean, q)
            fig.add_vline(x=v, line=dict(dash=dash, width=1, color="firebrick"),
                          annotation_text=f"p{q}={v:.2f}%", annotation_position="top")
    fig.update_layout(
        title=title,
        xaxis_title="return (%)",
        yaxis_title="density",
        barmode="overlay",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
    )
    _save_html_and_png(fig, html_path=html_path, png_path=png_path)


def _save_html_and_png(fig: go.Figure, html_path: Path, png_path: Optional[Path]) -> None:
    """HTML 항상 저장 + PNG 가 주어지면 추가로 저장 (kaleido 사용)."""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html_path, include_plotlyjs="cdn")
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.write_image(
                str(png_path),
                width=PNG_WIDTH, height=PNG_HEIGHT, scale=PNG_SCALE,
            )
        except Exception as e:
            print(f"  [warn] PNG export failed for {png_path.name}: {e}")


def _plot_coin_comparison(efficiency_df: pd.DataFrame, lead_df: pd.DataFrame, N: int) -> None:
    """3 코인 × 각 코인 top 3 트리거 의 ratio_vs_random 막대 그래프 (특정 N)."""
    eff_N = efficiency_df[
        (efficiency_df["N"] == N) & (efficiency_df["is_significant_n"])
    ].copy()
    if eff_N.empty:
        return

    lead_keys = lead_df.set_index(["coin", "trigger_id", "threshold"])["pct_leading"]
    eff_N["pct_leading"] = eff_N.apply(
        lambda r: lead_keys.get((r["coin"], r["trigger_id"], r["threshold"]), np.nan), axis=1
    )
    eff_N["score"] = (
        eff_N["ratio_vs_random"].fillna(0)
        * np.log1p(eff_N["monthly_freq"].fillna(0))
        * np.clip(eff_N["pct_leading"].fillna(0), 0, 1)
    )

    fig = go.Figure()
    for coin in COINS:
        sub = eff_N[eff_N["coin"] == coin].sort_values("score", ascending=False).head(3)
        if sub.empty:
            continue
        labels = [f"{r['trigger_id']}@{r['threshold']}" for _, r in sub.iterrows()]
        fig.add_trace(go.Bar(
            x=labels, y=sub["ratio_vs_random"].values,
            name=coin,
            text=[f"{v:.1f}" for v in sub["ratio_vs_random"].values],
            textposition="outside",
        ))
    fig.update_layout(
        title=f"Coin comparison — top 3 triggers by composite score, N={N}m",
        xaxis_title="trigger @ threshold (per coin)",
        yaxis_title="ratio_vs_random",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
    )
    _save_html_and_png(
        fig,
        html_path=SUMMARY_PLOT_DIR / f"coin_comparison_N{N}.html",
        png_path=SUMMARY_PLOT_DIR / f"coin_comparison_N{N}.png",
    )


def _plot_lead_time_distribution(lead_df: pd.DataFrame) -> None:
    """트리거별 lead time 박스플롯 (코인 별 색)."""
    if lead_df.empty:
        return
    fig = go.Figure()
    # raw box per (coin, trigger_id, threshold). y = mean_lead_minutes
    for coin in COINS:
        sub = lead_df[lead_df["coin"] == coin].copy()
        if sub.empty:
            continue
        x_labels = [f"{r['trigger_id']}@{r['threshold']}" for _, r in sub.iterrows()]
        fig.add_trace(go.Bar(
            x=x_labels, y=sub["mean_lead_minutes"].values,
            name=coin,
            hovertext=[
                f"median={m:.0f}m, pct_leading={p:.1%}, n={int(n)}"
                for m, p, n in zip(
                    sub["median_lead_minutes"].values,
                    sub["pct_leading"].values,
                    sub["n_lead_valid"].values,
                )
            ],
        ))
    fig.add_hline(y=0, line=dict(width=2, color="black"),
                  annotation_text="0 = trigger at D1 signal time", annotation_position="top right")
    fig.update_layout(
        title="Lead time vs D1 signal — mean (minutes, negative = leading)",
        xaxis_title="trigger @ threshold",
        yaxis_title="mean lead time (minutes)",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
    )
    _save_html_and_png(
        fig,
        html_path=SUMMARY_PLOT_DIR / "lead_time_distribution.html",
        png_path=SUMMARY_PLOT_DIR / "lead_time_distribution.png",
    )


# ============================================================================
# main
# ============================================================================

def run_for_coin(coin: str) -> tuple[list[dict], list[dict], list[dict], dict]:
    """단일 코인 처리. (efficiency_rows, precision_rows, lead_rows, meta)."""
    print(f"\n[{coin}] loading frames...")
    frames = load_minute_frames(coin)
    df_5, df_15 = frames["5m"], frames["15m"]
    df_d = load_day_frame(coin)
    print(f"  5m: {len(df_5):,} rows  |  15m: {len(df_15):,} rows  |  day: {len(df_d):,} rows")

    print("  building indicators...")
    indicators = build_indicators(coin, df_5, df_15)

    print("  detecting surge days (1A-E v2 def A)...")
    surge_days = get_surge_days(coin, df_5)
    print(f"  surge days: {len(surge_days)}")

    print("  computing D1 entry signals...")
    d1_signals = d1_entry_signal_days(df_d)
    print(f"  D1 signals: {len(d1_signals)}")

    efficiency_rows: list[dict] = []
    precision_rows: list[dict] = []
    lead_rows: list[dict] = []
    trigger_counts: dict[str, int] = {}

    for trigger_id, meta in TRIGGER_META.items():
        thresholds = _sweep_thresholds_for(trigger_id, coin)
        for th in thresholds:
            print(f"  {trigger_id} | th={th} ...", end="")
            times = detect_trigger_times(trigger_id, th, df_5, df_15, indicators)
            n_trig = len(times)
            trigger_counts[f"{trigger_id}_{th}"] = n_trig
            monthly = _monthly_frequency(times, df_5)
            print(f" n={n_trig}, monthly={monthly:.1f}")

            # precision / recall
            tp, fp, prec, rec = _precision_recall(times, surge_days)
            precision_rows.append({
                "coin": coin, "trigger_id": trigger_id, "threshold": th,
                "n_triggers": n_trig, "n_true_positive": tp, "n_false_positive": fp,
                "precision": prec, "recall": rec,
            })

            # lead time vs D1
            leads = lead_time_to_d1(times, d1_signals)
            leads_clean = leads[~np.isnan(leads)]
            lead_rows.append({
                "coin": coin, "trigger_id": trigger_id, "threshold": th,
                "n_triggers": n_trig,
                "n_lead_valid": int(len(leads_clean)),
                "mean_lead_minutes": float(np.mean(leads_clean)) if len(leads_clean) else np.nan,
                "median_lead_minutes": float(np.median(leads_clean)) if len(leads_clean) else np.nan,
                "pct_leading": float((leads_clean < 0).mean()) if len(leads_clean) else np.nan,
            })

            # efficiency 메트릭 (N별)
            for N in N_MINUTES:
                rets = _future_returns(times, df_5, N)
                base = stratified_random_returns(times, df_5, N)
                trig_stats = _stats(rets)
                base_stats = _stats(base)
                ratio = (
                    trig_stats["mean"] / base_stats["mean"]
                    if base_stats["mean"] not in (0.0, np.nan) and not np.isnan(base_stats["mean"])
                    else np.nan
                )
                pval = (
                    _bootstrap_ratio_pvalue(rets, base)
                    if trig_stats["n_valid"] >= MIN_TRIGGERS_FOR_STATS else np.nan
                )
                efficiency_rows.append({
                    "coin": coin,
                    "trigger_id": trigger_id,
                    "threshold": th,
                    "N": N,
                    "n_triggers": n_trig,
                    "n_valid": trig_stats["n_valid"],
                    "monthly_freq": monthly,
                    "mean": trig_stats["mean"],
                    "median": trig_stats["median"],
                    "p25": trig_stats["p25"],
                    "p75": trig_stats["p75"],
                    "p95": trig_stats["p95"],
                    "std": trig_stats["std"],
                    "mean_random": base_stats["mean"],
                    "ratio_vs_random": ratio,
                    "ratio_significance": pval,
                    "is_significant_n": trig_stats["n_valid"] >= MIN_TRIGGERS_FOR_STATS,
                })

                # 분포 시각화 (대표값: N=60, 240 만) — HTML + PNG 동시 생성
                if N in (60, 240) and trig_stats["n_valid"] >= MIN_TRIGGERS_FOR_STATS:
                    fname_stem = f"{coin}_{trigger_id}_thresh{th}_N{N}"
                    title = f"{coin} | {trigger_id} ({meta['name']}) | thresh={th} | N={N}m | n={trig_stats['n_valid']}"
                    _plot_distribution(
                        rets, base, title,
                        html_path=DIST_HTML_DIR / f"{fname_stem}.html",
                        png_path=DIST_PNG_DIR / f"{fname_stem}.png",
                    )

    meta_out = {
        "coin": coin,
        "df_5_rows": len(df_5),
        "df_15_rows": len(df_15),
        "df_d_rows": len(df_d),
        "surge_days": len(surge_days),
        "d1_signals": len(d1_signals),
        "trigger_counts": trigger_counts,
        "start": str(df_5.index[0]) if len(df_5) else None,
        "end": str(df_5.index[-1]) if len(df_5) else None,
    }
    return efficiency_rows, precision_rows, lead_rows, meta_out


def write_summary(
    efficiency_df: pd.DataFrame,
    precision_df: pd.DataFrame,
    lead_df: pd.DataFrame,
    metas: list[dict],
) -> None:
    """SUMMARY.md 작성."""
    lines: list[str] = []
    lines.append("# Phase 1A-F — γ 트리거 미니 분석 요약")
    lines.append("")
    lines.append("## 0. 데이터 요약")
    lines.append("")
    lines.append("| 코인 | 5m rows | 15m rows | day rows | 폭등일 (1A-E def A) | D1 신호 | 기간 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in metas:
        lines.append(
            f"| {m['coin']} | {m['df_5_rows']:,} | {m['df_15_rows']:,} | "
            f"{m['df_d_rows']:,} | {m['surge_days']} | {m['d1_signals']} | "
            f"{m['start']} ~ {m['end']} |"
        )
    lines.append("")

    # 종합 점수 = ratio_vs_random × log(monthly_freq+1) × max(pct_leading, 0)
    # N=60, 240 의 평균을 사용
    lines.append("## 1. 상위 트리거 후보 (코인별 Top 3)")
    lines.append("")
    lines.append("종합 점수 = mean(ratio_vs_random for N∈{60,240}) × log(monthly_freq+1) × max(pct_leading, 0).")
    lines.append("")

    eff_sub = efficiency_df[
        (efficiency_df["N"].isin([60, 240])) & (efficiency_df["is_significant_n"])
    ].copy()
    if len(eff_sub) > 0:
        agg = eff_sub.groupby(["coin", "trigger_id", "threshold"]).agg(
            ratio_mean=("ratio_vs_random", "mean"),
            monthly_freq=("monthly_freq", "first"),
            mean_60=("mean", "first"),
        ).reset_index()
        lead_sub = lead_df[["coin", "trigger_id", "threshold", "pct_leading", "mean_lead_minutes"]]
        prec_sub = precision_df[["coin", "trigger_id", "threshold", "precision", "recall"]]
        ranked = agg.merge(lead_sub, on=["coin", "trigger_id", "threshold"], how="left")
        ranked = ranked.merge(prec_sub, on=["coin", "trigger_id", "threshold"], how="left")
        ranked["score"] = (
            ranked["ratio_mean"].fillna(0)
            * np.log1p(ranked["monthly_freq"].fillna(0))
            * np.clip(ranked["pct_leading"].fillna(0), 0, 1)
        )
        for coin in COINS:
            sub = ranked[ranked["coin"] == coin].sort_values("score", ascending=False).head(3)
            lines.append(f"### {coin}")
            lines.append("")
            lines.append("| trigger | threshold | ratio (avg N=60,240) | monthly | precision | recall | pct_leading | score |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for _, r in sub.iterrows():
                lines.append(
                    f"| {r['trigger_id']} | {r['threshold']} | "
                    f"{r['ratio_mean']:.2f} | {r['monthly_freq']:.1f} | "
                    f"{r['precision']:.2%} | {r['recall']:.2%} | "
                    f"{r['pct_leading']:.2%} | {r['score']:.3f} |"
                )
            lines.append("")
    else:
        lines.append("표본 부족 (n_valid < 30 인 트리거만 존재) — Top 3 산출 불가.")
        lines.append("")

    # N별 안정성
    lines.append("## 2. N별 안정성")
    lines.append("")
    lines.append("ratio_vs_random 의 N=30 → N=1440 변화. ratio 가 유지되면 진짜 정보, 감쇠하면 noise.")
    lines.append("")
    if len(eff_sub) > 0:
        wide = efficiency_df.pivot_table(
            index=["coin", "trigger_id", "threshold"],
            columns="N",
            values="ratio_vs_random",
        )
        wide_filt = wide.dropna(how="all").head(30)
        lines.append(_df_to_markdown(wide_filt))
        lines.append("")

    # 코인 격차
    lines.append("## 3. 코인별 차별화 필요성")
    lines.append("")
    lines.append("같은 트리거 ID 에서 코인별 ratio 격차. 격차 크면 코인별 임계 차별화 필수.")
    lines.append("")
    coin_ratio = efficiency_df[efficiency_df["N"] == 60].pivot_table(
        index="trigger_id", columns="coin", values="ratio_vs_random", aggfunc="mean",
    )
    if len(coin_ratio) > 0:
        lines.append(_df_to_markdown(coin_ratio))
        lines.append("")

    # 결론
    lines.append("## 4. 결론 (Step 3 백테스트 입력 권장)")
    lines.append("")
    lines.append("- `output/phase1a_f_trigger_gamma/trigger_efficiency.csv` 를 입력으로 ratio_vs_random > 1.2 + p < 0.05 + pct_leading > 0.5 + monthly_freq ≥ 2 조건으로 필터.")
    lines.append("- 위 조건을 만족하는 트리거를 Bulltrader v4 γ 변형 후보로 채택.")
    lines.append("- 코인별 임계는 SUMMARY §1 Top 3 의 threshold 그대로 사용.")
    lines.append("")

    lines.append("## 5. 주의사항")
    lines.append("")
    lines.append("- **표본 크기**: n_valid < 30 인 조합은 통계 의미 없음 (`is_significant_n=False`).")
    lines.append("- **FP 비율**: precision 이 낮은 트리거는 폭등일 외 발동이 많아 백테스트 시 false signal 다발.")
    lines.append("- **D1 lead time**: D1 신호 자체가 일봉 종가 기반 → 본 분석의 D1 추정은 휴리스틱 (정확한 v4 D1 명세 외부 미공개).")
    lines.append("- **N=1440 (24시간)**: 발동 시점이 끝 부분이면 데이터 부족으로 제외 → n_valid 가 n_triggers 보다 작을 수 있음.")
    lines.append("- **15분봉 정렬**: 15분봉 발동 시점은 봉 마감 후 첫 5분봉으로 정렬 (look-ahead 방지).")
    lines.append("")

    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DIST_HTML_DIR.mkdir(parents=True, exist_ok=True)
    DIST_PNG_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    all_eff: list[dict] = []
    all_prec: list[dict] = []
    all_lead: list[dict] = []
    metas: list[dict] = []

    for coin in COINS:
        eff, prec, lead, meta = run_for_coin(coin)
        all_eff.extend(eff)
        all_prec.extend(prec)
        all_lead.extend(lead)
        metas.append(meta)

    eff_df = pd.DataFrame(all_eff)
    prec_df = pd.DataFrame(all_prec)
    lead_df = pd.DataFrame(all_lead)

    eff_df.to_csv(OUT_DIR / "trigger_efficiency.csv", index=False)
    prec_df.to_csv(OUT_DIR / "precision_analysis.csv", index=False)
    lead_df.to_csv(OUT_DIR / "lead_time_vs_d1.csv", index=False)
    print(f"\n[saved] trigger_efficiency.csv  ({len(eff_df)} rows)")
    print(f"[saved] precision_analysis.csv  ({len(prec_df)} rows)")
    print(f"[saved] lead_time_vs_d1.csv     ({len(lead_df)} rows)")

    write_summary(eff_df, prec_df, lead_df, metas)
    print(f"[saved] SUMMARY.md")
    print(f"[saved] distributions/html|png/*.{{html,png}} under {DIST_DIR}")

    print("\n[summary plots]")
    for N in (60, 240, 720):
        _plot_coin_comparison(eff_df, lead_df, N)
        print(f"  coin_comparison_N{N}.{{html,png}}")
    _plot_lead_time_distribution(lead_df)
    print(f"  lead_time_distribution.{{html,png}}")


if __name__ == "__main__":
    main()
