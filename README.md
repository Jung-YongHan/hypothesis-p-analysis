# Bulltrader v4 가설 #P 사전 분석

코인별 × 캔들별 급등/급락 캔들 구조 분석.

## 데이터 배치

`data/` 디렉토리에 24개 CSV 배치:

- `KRW-{BTC,ETH,XRP}_{MINUTE_1,MINUTE_3,MINUTE_5,MINUTE_15,MINUTE_30,HOUR_1,HOUR_4,DAY}.csv`

컬럼: `datetime, open, high, low, close, volume, market` (KST, 캔들 시작 시각 라벨)

## 설치 & 실행

```bash
# uv 사용 시
uv sync
uv run python -m src.phase1a_a_distribution

# pip 사용 시
pip install -e .
python -m src.phase1a_a_distribution
```

## 분석 기간 (KST)

- Train: 2017-10-01 09:00:00 ~ 2025-07-23 08:59:59
- Test:  2025-07-23 09:00:00 ~ 2026-05-21 08:59:59

## Phase 1A-A 산출물

`output/phase1a_a_distribution/`

- `summary.csv` — 코인 × 캔들 × Train/Test 기술 통계 + 백분위
- `hist_{coin}_{cdl_type}.html` / `.png` — 변화율 분포 히스토그램
