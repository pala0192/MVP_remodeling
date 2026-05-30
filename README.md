# KOSPI 200 Quant Trading System

당일 종가 방향성 예측 + 자동 포지션 결정 프로토타입

**현재 프로젝트는 프로토타입이므로 실제 예측 시에 선물데이터 자동 매집 불가. 그리고 자동 매매가 불가능한 상황입니다. 마지막으로
아직 실제 환경에서의 테스트를 진행하지 않은 상태입니다. 제시되는 정확도/예측도는 전부 Walk_Forward 방식으로 LAB환경에서 검증한
Test - Validation임을 인지해야 합니다. 

**핵심**: XGBoost 분류 모델(ML 신호) + Claude AI Agent(뉴스 리스크) → 신호 통합 → LONG/NEUTRAL/SHORT 결정 (일중 매매)

---

## 🏗️ System Architecture

```
┌─────────────────────┐
│  시장 데이터 수집    │ (yfinance, 환율, 채권, 선물)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Feature 엔지니어링  │ (MACD, RSI, 스프레드 계산)
└──────────┬──────────┘
           │
      ┌────┴────┐
      ▼         ▼
  ┌─────────┐ ┌──────────────────┐
  │ XGBoost │ │ Claude AI Agent  │
  │ (ML신호)│ │ (뉴스/리스크분석) │
  └────┬────┘ └────────┬─────────┘
       │               │
       └───────┬───────┘
               ▼
       ┌──────────────────┐
       │ Signal Integration
       │ (포지션 결정)    │
       └────────┬────────┘
               ▼
       ┌──────────────────┐
       │ LONG/NEUTRAL/SHORT
       │ (장 마감시 청산) │
       └──────────────────┘
```

---

## 📊 Feature Set (9개)

| 피처 | 설명 | 계산 방식 |
|------|------|---------|
| `volume` | KOSPI 200 거래량 변화 | 당일 거래량 - 전일 거래량 |
| `value` | KOSPI 200 거래대금 변화 | 당일 거래대금 - 전일 거래대금 |
| `futures_diff` | 선물-현물 스프레드 | KOSPI 200 선물 종가 - 현물 종가 |
| `futures_diff2` | 선물 전일 대비 변화 | 당일 선물 종가 - 전일 선물 종가 |
| `nasdaq_diff` | NASDAQ 변화 | 당일 종가 - 전일 종가 |
| `usd_krw_diff` | 원달러 환율 변화 | 당일 - 전일 |
| `bond_30y_diff` | 채권 수익률 변화 | 당일 30년물 - 전일 |
| `macd_diff` | MACD 변화 | 당일 (EMA12-EMA26) - 전일 |
| `rsi_diff` | RSI(14) 변화 | 당일 RSI - 전일 RSI |

**학습 데이터**: 2022-05-10 ~ 2026-05-04 (총 ~1000일)  
**타겟**: `target_diff_close` = (내일 종가 - 당일 종가) > 0 ? 1 : 0

EX: 5/8 08:30에 5/8 코스피200 종가 예측 시 필요한 현장 데이터: 5/7데이터 (당일 데이터), 5/6일 데이터(전일 데이터)

---

## 🤖 Model Details

**알고리즘**: XGBoost Classifier (Time-Decay Weight)
- n_estimators=500, max_depth=5, learning_rate=0.01
- subsample=0.8, colsample_bytree=0.8
- min_child_weight=3

**학습 방식**:
- 전체 학습 데이터에 지수 감쇠 가중치 적용
- 반감기: 126일 (최근 데이터에 더 높은 가중치)
- 임계값: 0.48 (precision ≥ 60% 조건)

**성능** (Walk-Forward 11창, 2023-07 ~ 2026-01):
- 평균 정확도: 73.3%
- 평균 정밀도: 69.0% -> 실제 현장 예측도와 연관된 수치

---

## 🚀 Quick Start

### 1️⃣ 환경 설정

```bash
# 가상환경 활성화
source qenv/bin/activate

# 환경변수 확인 (.env 파일에 API 키 저장)
# ANTHROPIC_API_KEY, BRAVE_SEARCH_API_KEY 필요
```

### 2️⃣ 데이터 준비

```bash
# 원본 데이터 → dataset_v4.csv 생성
python data_preparation.py
```

### 3️⃣ 모델 학습

```bash
# XGBoost 모델 학습 (time-decay weight + threshold=0.48)
python classification_modeling.py
# → models/xgb_kospi200_{YYYYMMDD}_{acc:.3f}.json 생성
```

### 4️⃣ 당일 신호 생성

```bash
# 당일 피처 수집
python -c "from data_pipeline import DataPipeline; DataPipeline().fetch_today_features()"

# AI Agent 실행 (뉴스 기반 신호)
python agent.py

# 신호 통합 (ML + Agent)
python -c "from signal_integration import SignalIntegrator; SignalIntegrator().integrate()"
```

---

## 📁 Project Structure

```
quant_project/
├── README.md                          # 이 파일
├── CLAUDE.md                          # 상세 기술 문서
├── config.py                          # 설정 (FEATURE_COLS, 경로 등)
├── data_preparation.py                # 원본 데이터 → dataset_v4.csv
├── data_pipeline.py                   # 당일 피처 수집 (yfinance)
├── classification_modeling.py          # XGBoost 학습
├── agent.py                           # Claude AI Agent (Brave Search MCP)
├── signal_integration.py               # ML + Agent 신호 통합
│
├── original_dataset/                  # 원본 학습 데이터
│   └── dataset_v4.csv                # FEATURE_COLS + target_diff_close
│
├── models/                            # 학습된 모델
│   └── xgb_kospi200_{date}_{acc}.json
│
├── logs/                              # 실행 로그
├── project_test/                      # 검증 & 테스트
│   ├── validation/
│   │   └── v2_walk_forward_validation.py
│   └── integration_test/
│       ├── backtester.py
│       └── evaluator.py
│
└── qenv/                              # Python 가상환경
```

---

## 🔄 Signal Integration Logic

### Agent GO 신호 (상승 신호)

| ML Probability | 포지션 | 크기 |
|----------------|--------|------|
| > 0.6 | LONG | 100% |
| 0.5 ~ 0.6 | LONG | 50% |
| ≤ 0.5 | NEUTRAL | — |

### Agent STOP 신호 (하락 신호) — 엄격한 기준

| ML Probability | 포지션 | 크기 |
|----------------|--------|------|
| > 0.4 | NEUTRAL | 50% |
| ≤ 0.4 | SHORT | min(1-ml_proba, agent_conf) |

**의도**:
- GO: ML 강도에 따라 포지션 크기 조절 (리스크 관리)
- STOP: 공매도는 가장 엄격하게 검증 (0.4 이하에서만)
- ML Probability는 1에 가까울수록 상승 예측 / 0에 가까울수록 하락 예측

---

## ⚙️ AI Agent Stack

- **모델**: Claude Haiku 4.5 
- **검색 도구**: Brave Search MCP
- **검색 항목**: KOSPI 200 뉴스, 원달러 환율, 글로벌 매크로/지정학 리스크
- **응답 형식**: `{"signal": "GO"|"STOP", "confidence": 0~1, "reason": str}`

---

## 🧪 Validation & Backtesting

```bash
# Walk-Forward 검증 (11 folds, 2023-07 ~ 2026-01)
python project_test/validation/v2_walk_forward_validation.py

# 통합 백테스트 (Agent + ML)
python project_test/integration_test/backtester.py

# 결과 평가
python project_test/integration_test/evaluator.py
```

---

## 📝 Notes

- **Day-Trade Only**: 모든 포지션은 장 마감 시 전량 청산
- **Feature 순서 중요**: config.py의 FEATURE_COLS 순서는 모델 입력과 일치해야 함
- **수치 정규화**: 모든 결과는 `round(x, 4)` 적용
- **API 보안**: .env 파일에 키 보관 (절대 코드에 하드코딩 금지)

---

## 📚 References

- 상세 기술 문서: `CLAUDE.md`
- 모델 상세: `project_test/validation/v2_model_summary.md`
