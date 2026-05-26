"""CSV 로드, 변화율 계산, Cycle/Year 분할 유틸."""
from __future__ import annotations
import pandas as pd

from .config import (
    DATA_DIR, CANDLE_SUFFIX, CANDLE_TIMEDELTA_SEC,
    ANALYSIS_START, ANALYSIS_END,
    CYCLES,
)


def load_ohlcv(coin: str, cdl_type: int) -> pd.DataFrame:
    """주어진 코인과 캔들 단위의 OHLCV CSV를 로드."""
    suffix = CANDLE_SUFFIX[cdl_type]
    fp = DATA_DIR / f"{coin}_{suffix}.csv"
    if not fp.exists():
        raise FileNotFoundError(fp)
    df = pd.read_csv(fp, parse_dates=["datetime"])
    df = df.sort_values("datetime").set_index("datetime")
    return df


def compute_returns(df: pd.DataFrame, cdl_type: int) -> pd.Series:
    """close-to-close 변화율 계산. 인접 row 시간차가 캔들 단위와 다른 경우 무효 처리."""
    expected_sec = CANDLE_TIMEDELTA_SEC[cdl_type]
    dt_sec = df.index.to_series().diff().dt.total_seconds()
    returns = df["close"].pct_change()
    returns = returns.where(dt_sec == expected_sec)
    return returns.dropna().rename("ret")


def split_by_cycle(s: pd.Series) -> dict[str, pd.Series]:
    """반감기 사이클별 분할 (Phase 1A-A용)."""
    out: dict[str, pd.Series] = {}
    for label, start, end in CYCLES:
        out[label] = s.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return out


def split_by_year(s: pd.Series) -> dict[int, pd.Series]:
    """연도별 분할 (Phase 1A-A-2용).

    각 연도는 09:00 시작 / 다음해 09:00 직전 종료. ANALYSIS 범위 안에서만.
    2017년은 11~12월만 포함된 부분 연도가 됨.
    """
    start = pd.Timestamp(ANALYSIS_START)
    end = pd.Timestamp(ANALYSIS_END)
    out: dict[int, pd.Series] = {}
    for y in range(start.year, end.year + 1):
        y_start = pd.Timestamp(f"{y}-01-01 09:00:00")
        y_end   = pd.Timestamp(f"{y + 1}-01-01 08:59:59")
        y_start = max(y_start, start)
        y_end   = min(y_end, end)
        if y_start >= y_end:
            continue
        sub = s.loc[y_start:y_end]
        if not sub.empty:
            out[y] = sub
    return out
