"""CSV 로드, 변화율 계산, Train/Test 분리 유틸."""
from __future__ import annotations
import pandas as pd

from .config import (
    DATA_DIR, CANDLE_SUFFIX, CANDLE_TIMEDELTA_SEC,
    TRAIN_START, TRAIN_END, TEST_START, TEST_END,
)


def load_ohlcv(coin: str, cdl_type: int) -> pd.DataFrame:
    """주어진 코인과 캔들 단위의 OHLCV CSV를 로드.

    Returns
    -------
    pd.DataFrame
        datetime 인덱스, [open, high, low, close, volume, market] 컬럼
    """
    suffix = CANDLE_SUFFIX[cdl_type]
    fp = DATA_DIR / f"{coin}_{suffix}.csv"
    if not fp.exists():
        raise FileNotFoundError(fp)
    df = pd.read_csv(fp, parse_dates=["datetime"])
    df = df.sort_values("datetime").set_index("datetime")
    return df


def compute_returns(df: pd.DataFrame, cdl_type: int) -> pd.Series:
    """close-to-close 변화율 계산. 인접 row 시간차가 캔들 단위와 다른 경우 무효 처리.

    결손 캔들이 row 자체가 빠진 형태이므로, 인접 timestamp gap이 발생한 곳에서는
    변화율 계산이 오염됨 (예: 1분봉인데 30분 gap이 있으면 그 구간 변화율을 1분 변화율로
    잘못 카운트). 따라서 정상 인접 row만 변화율을 유지하고 나머지는 NaN으로 마스킹.
    """
    expected_sec = CANDLE_TIMEDELTA_SEC[cdl_type]
    dt_sec = df.index.to_series().diff().dt.total_seconds()
    returns = df["close"].pct_change()
    returns = returns.where(dt_sec == expected_sec)
    return returns.dropna().rename("ret")


def split_train_test(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """datetime-indexed Series를 Train/Test로 분리.

    경계 정확성을 위해 문자열이 아닌 pd.Timestamp로 변환하여 비교.
    Train END = 08:59:59, Test START = 09:00:00 (09:00:00 시각은 Test에만 포함).
    """
    train = s.loc[pd.Timestamp(TRAIN_START):pd.Timestamp(TRAIN_END)]
    test  = s.loc[pd.Timestamp(TEST_START):pd.Timestamp(TEST_END)]
    return train, test
