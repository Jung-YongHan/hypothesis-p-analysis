# Bulltrader v4 가설 #P 사전 분석

코인별 × 캔들별 급등/급락 캔들 구조 분석.

## 데이터 배치

`data/` 디렉토리에 24개 CSV 배치:

- `KRW-{BTC,ETH,XRP}_{MINUTE_1,MINUTE_3,MINUTE_5,MINUTE_15,MINUTE_30,HOUR_1,HOUR_4,DAY}.csv`

컬럼: `datetime, open, high, low, close, vol` (KST, 캔들 시작 시각 라벨, 거래량은 `vol`)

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

## Phase 1A-A 요약 뷰 (의사결정용)

분포 분석이 끝난 뒤 의사결정용 5장 차트 + 핵심 발견 요약을 생성합니다.

```bash
uv run python -m src.phase1a_a_summary_views
# 또는
python -m src.phase1a_a_summary_views
```

### 산출물 (Layer 1/2/3)

`output/phase1a_a_distribution/` 같은 폴더에 다음이 추가됩니다.

**Layer 1 — 매트릭스 (한 화면 의사결정용)**

- `matrix_p99_5.html` / `.png` — 코인×Split을 컬럼으로 한 p99.5 (상위 꼬리) 매트릭스
- `matrix_p0_5.html` / `.png` — 같은 구조의 p0.5 (하위 꼬리) 매트릭스

**Layer 2 — 코인별 꼬리 곡선**

- `tail_curves_KRW-BTC.html` / `.png`
- `tail_curves_KRW-ETH.html` / `.png`
- `tail_curves_KRW-XRP.html` / `.png`

각 차트에 p99.9 / p99.5 / p99 / p1 / p0.5 5개 라인, Train 실선 / Test 점선.

**자동 핵심 발견 요약**

- `key_findings.md` — 코인별 변동성 격차, 꼬리 두께 변화, Train/Test 편차, 첨도, 상승/하락 비대칭

**Layer 3 — 상세 (필요 시)**

- `summary.csv` — 24×2 raw 통계
- `hist_{coin}_{cdl_type}.html` × 24 — 변화율 히스토그램 (개별 분포 확인용)

## Phase 1A-F (γ 트리거 미니 분석)

기술 지표 트리거 (5분봉 + 15분봉 + 결합 11종) 의 "선행 진입" 정보가치를 검증합니다.

```bash
uv run python -m src.phase1a_f_trigger_gamma
# 또는
python -m src.phase1a_f_trigger_gamma
```

필요 데이터: `KRW-{BTC,ETH,XRP}_MINUTE_5.csv` (또는 `MINUTE_1.csv` 가 있으면 자동 리샘플),
`MINUTE_15.csv` (없으면 자동 리샘플), `DAY.csv`.

산출물 (`output/phase1a_f_trigger_gamma/`):

- `trigger_efficiency.csv` — (코인 × 트리거 × 임계 × N) 의 발동수 / 수익률 / 무작위 baseline 대비 ratio
- `precision_analysis.csv` — 1A-E v2 폭등일 대비 precision / recall
- `lead_time_vs_d1.csv` — v4 D1 진입 신호 대비 lead time (선행 비율)
- `distributions/*.html` — 코인 × 트리거 × N=60/240 히스토그램 (random baseline overlay)
- `SUMMARY.md` — 코인별 Top 3 + N별 안정성 + 코인간 격차 + 결론
