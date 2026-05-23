"""프로젝트 전역 설정."""
from pathlib import Path

# ----- 경로 -----
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

# ----- 코인 -----
COINS = ["KRW-BTC", "KRW-ETH", "KRW-XRP"]

# ----- 캔들 단위(분) → 파일명 접미사 매핑 -----
CANDLE_SUFFIX = {
    1:    "MINUTE_1",
    3:    "MINUTE_3",
    5:    "MINUTE_5",
    15:   "MINUTE_15",
    30:   "MINUTE_30",
    60:   "HOUR_1",
    240:  "HOUR_4",
    1440: "DAY",
}

# 캔들 단위(분) → 정상 인접 row 시간차(초)
CANDLE_TIMEDELTA_SEC = {k: k * 60 for k in CANDLE_SUFFIX}

# ----- Train/Test 분리 (KST, 09:00 기준) -----
TRAIN_START = "2017-10-01 09:00:00"
TRAIN_END   = "2025-07-23 08:59:59"
TEST_START  = "2025-07-23 09:00:00"
TEST_END    = "2026-05-21 08:59:59"

# ----- 분석 백분위 -----
PERCENTILES = [0.1, 0.5, 1, 5, 25, 50, 75, 95, 99, 99.5, 99.9]
