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

CANDLE_TIMEDELTA_SEC = {k: k * 60 for k in CANDLE_SUFFIX}

# ----- 분석 전체 기간 (KST, 09:00 기준) -----
# 시작일 2017-11-01: 일부 코인 데이터가 2017-10-24부터 시작하는 이슈로 일관 시작점 채택
ANALYSIS_START = "2017-11-01 09:00:00"
ANALYSIS_END   = "2026-05-21 08:59:59"

# ----- 반감기 사이클 분할 -----
# 비트코인 반감기 일자: 2020-05-11, 2024-04-20
# 학술적 근거가 있는 자연 주기 (4년 주기, crypto 시장 체제 변화의 핵심 지표)
CYCLES = [
    ("Cycle 1", "2017-11-01 09:00:00", "2020-05-11 08:59:59"),  # 데이터 시작 ~ 2차 반감기 직전 (~2.5년)
    ("Cycle 2", "2020-05-11 09:00:00", "2024-04-20 08:59:59"),  # 2차 ~ 3차 반감기 직전 (~3.9년)
    ("Cycle 3", "2024-04-20 09:00:00", "2026-05-21 08:59:59"),  # 3차 반감기 ~ 분석 종료 (~2.1년, 진행 중)
]
CYCLE_LABELS = [c[0] for c in CYCLES]

# ----- 7차 시범 구간 (백테스트 단계 전용, 분석 단계에선 사용 안 함) -----
# B-2 채택 평가 기준이 되는 구간. Cycle 3 내부 부분집합.
STAGE7_START = "2025-07-23 09:00:00"
STAGE7_END   = ANALYSIS_END

# ----- 분석 백분위 -----
PERCENTILES = [0.1, 0.5, 1, 5, 25, 50, 75, 95, 99, 99.5, 99.9]
