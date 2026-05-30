# KOSPI 200 Quant Trading System — Claude Context

## Project Goal
KOSPI 200 당일 종가 방향성 예측 + 자동 포지션 결정 프로토타입.
XGBoost 분류 모델(ML 신호) + Claude AI Agent(뉴스 리스크) → 신호 통합 → LONG/NEUTRAL/SHORT 결정.
장 마감 시 전량 청산 (day-trade only).

---

## File Map

| 파일 | 역할 | 핵심 진입점 |
|------|------|------------|
| `config.py` | FEATURE_COLS, TARGET_COL, 경로 상수 | `FEATURE_COLS` (9개) |
| `data_preparation.py` | KOSPI 200 원본 데이터 → 피처/타겟 생성 | 스크립트 실행형 (dataset_v4.csv 생성) |
| `data_pipeline.py` | yfinance로 당일 피처 수집 | `DataPipeline.fetch_today_features()` |
| `classification_modeling.py` | XGBoost 학습+저장 (스크립트 실행형) | `models/xgb_kospi200_*.json` |
| `signal_integration.py` | ML proba + Agent 응답 → 포지션 결정 | `SignalIntegrator.integrate()` |
| `agent.py` | Brave Search MCP agentic loop | `get_ai_agent_signal_with_mcp()` |
| `original_dataset/dataset_v4.csv` | 학습용 피처 + 타겟 (2022-05-10 ~ 2026-05-04) | 9개 피처 + target_diff_close |

---

## Feature Columns (순서 중요 — 모델 입력 순서 고정)

```python
FEATURE_COLS = [
    "volume",         # KOSPI 200 거래량 변화 (전일 대비)
    "value",          # KOSPI 200 거래대금 변화
    "futures_diff",   # 선물-현물 스프레드 (종가 차이)
    "nasdaq_diff",    # NASDAQ 종가 변화 (T-1일 기준)
    "usd_krw_diff",   # 원달러 환율 변화
    "bond_30y_diff",  # 30년물 채권 수익률 변화
    "macd_diff",      # MACD 변화 (EMA12-EMA26)
    "rsi_diff",       # RSI(14) 변화
    "futures_diff2",  # 선물 가격 전일 대비 변화
]
TARGET_COL = "target_diff_close"  # 내일 종가 - 오늘 종가 (회귀), 이진화: >0 → 1, ≤0 → 0
```

## <데이터 관련 예시>
✅ 5/8 08:30 실행 시 필요 데이터 
(모두 5/7 마감기준)                                                                                           
  ┌───────────────┬───────────────────────────────────┬────────────────────────────┐                                                              
  │     피처      │            필요 데이터            │         수집 가능?         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ volume        │ 5/7 거래량 - 5/6 거래량           │ ✅                         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤
  │ value         │ 5/7 거래대금 - 5/6 거래대금       │ ✅                         │                                                              
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤
  │ futures_diff  │ 5/7 선물 종가 - 5/7 현물 종가     │ ✅                         │                                                              
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ futures_diff2 │ 5/7 선물 종가 - 5/6 선물 종가     │ ✅                         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ nasdaq_diff   │ 5/7 NASDAQ 종가 - 5/6 NASDAQ 종가 │ ✅                         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ usd_krw_diff  │ 5/7 환율 변화                     │ ✅                         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ bond_30y_diff │ 5/7 채권 수익률 변화              │ ✅                         │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ macd_diff     │ 5/7 MACD - 5/6 MACD               │ ✅ (5/7 마감 후 계산 가능) │
  ├───────────────┼───────────────────────────────────┼────────────────────────────┤                                                              
  │ rsi_diff      │ 5/7 RSI - 5/6 RSI                 │ ✅ (5/7 마감 후 계산 가능) │
  └───────────────┴───────────────────────────────────┴────────────────────────────┘                                                          
                                                            
  → 5/7 마감 후 모든 데이터를 5/8 08:30까지 수집하면 됨 ✓  

---

## Signal Integration Logic

```
[Agent GO 신호]
ML proba > 0.6  → LONG  (size=ml_proba)           [강한 상승: 풀 사이즈]
0.5 < ML proba ≤ 0.6  → LONG  (size=ml_proba*0.5)  [약한 상승: 절반 사이즈]
ML proba ≤ 0.5  → NEUTRAL                         [중립: 매수 회피]

[Agent STOP 신호 - 엄격한 SHORT 기준]
ML proba > 0.4  → NEUTRAL (size=0.5)             [신중한 입장: 숏 회피]
ML proba ≤ 0.4  → SHORT  (size=min(1-ml_proba, agent_conf)) [약한 상승만 숏 진입]
```

Agent 출력 형식: `{"signal": "GO"|"STOP", "confidence": 0~1, "reason": str}`

**신호 기준 의도:**
- Agent GO 시 0.6/0.5 분기: 상승 신호 강도에 따라 포지션 크기 조절 (리스크 관리)
- Agent STOP 시 0.4 기준: SHORT는 가장 엄격하게 검증 (무분별한 공매도 방지)
  - 0.4 < ml_proba: Agent의 악재 신호만으로는 부족 → NEUTRAL (관망)
  - ml_proba ≤ 0.4: Agent STOP + 약한 상승만 → 하락 확신 → SHORT

---

## Model Details (v2 — Time-Decay XGBoost)

- **알고리즘**: XGBClassifier(n_estimators=500, max_depth=5, lr=0.01, subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
- **학습 방식**: 전체 데이터 + 지수 감쇠 가중치 (half_life=126일, 6개월 반감기)
- **신호 임계값**: 0.48 (기본값 0.5 아님 — A-3에서 Precision ≥ 60% 조건으로 선정)
- **검증**: Walk-Forward 11창 (2023-07 ~ 2026-01) — Avg Acc 73.3%, Avg Prec 69.0%
- **모델 저장**: `models/xgb_kospi200_{YYYYMMDD}_{acc:.3f}.json` + `models/model_metadata.json`
- **참고 문서**: `v2_model_summary.md`

---

## AI Agent Stack

- **Claude 모델**: `claude-3-5-sonnet-20241022` (agentic loop)
- **검색 도구**: Brave Search MCP (`@modelcontextprotocol/server-brave-search`, npx 구동)
- **검색 항목**: KOSPI 200 뉴스, 원달러 환율, 글로벌 매크로/지정학 리스크
- **API 키**: `.env` → `config.py`에서 `load_dotenv()` 로드

---

## Environment & Commands

```bash
# 가상환경 활성화
source /home/najunho/quant_project/qenv/bin/activate

# 1. 데이터 전처리 (원본 CSV → dataset_v4.csv 생성)
python data_preparation.py

# 2. v2 모델 학습 (전체 데이터 + time-decay 가중치 + threshold=0.48)
python classification_modeling.py

# 3. 당일 데이터 파이프라인 테스트
python -c "from data_pipeline import DataPipeline; DataPipeline().fetch_today_features()"

# 4. AI Agent 단독 실행 (Brave Search 필요)
python agent.py

# 5. 신호 통합 테스트
python -c "from signal_integration import SignalIntegrator; print('SignalIntegrator loaded')"

# [검증 재실행]
python project_test/validation/v2_walk_forward_validation.py    # Walk-Forward 11창
python project_test/integration_test/backtester.py               # Agent+ML 통합 테스트
python project_test/integration_test/evaluator.py                # 통합 테스트 평가
```

---

## Pending TODOs (구현 안 된 부분)

| 우선순위 | 항목 | 상태 |
|---------|------|------|
| ✅ | `futures_diff` — dataset_v4.csv에 포함됨 | 완료 |
| ✅ | `bond_30y_diff` — dataset_v4.csv에 포함됨 | 완료 |
| P1 | 신호 통합 메인 실행 스크립트 (`main.py`) | 미구현 |
| P1 | 백테스팅 프레임워크 | 미구현 |
| P2 | 증권사 API 연동 (자동 주문) | 미구현 |
| P2 | Kelly Criterion 기반 포지션 크기 최적화 | 미구현 |
| P2 | 당일 피처 수집 자동화 (data_pipeline.py 개선) | 진행 중 |

---

## Coding Conventions

- Python 3.12, venv: `qenv/`
- 타입 힌트 사용 (`-> dict`, `-> float` 등)
- 모든 수치는 `round(x, 4)` 정규화
- 한국어 print 로그 허용 (프로토타입)
- `.env`에 API 키 보관 — 절대 코드에 하드코딩 금지
