# 01. 시스템 아키텍처 설계서

## 1. 아키텍처 원칙

본 시스템은 다음 원칙을 따른다.

1. **분리된 학습/추론(Training/Inference Separation)**  
   학습 파이프라인은 배치(offline)로만 동작하며, 추론 서비스는 학습된 아티팩트(모델, calibrator, scaler 메타데이터)만 로드한다.

2. **ML과 LLM의 병렬 독립성**  
   ML 추론과 LLM macro 분석은 서로의 결과에 **의존하지 않고 병렬로 실행**된다. Fusion 계층에서만 합쳐진다. 한쪽이 실패해도 다른 쪽으로 degraded response 가능.

3. **데이터 freshness는 명시적 staleness check로 강제**  
   모든 feature는 `as_of_date` 컬럼을 가지며, 인퍼런스는 staleness가 정책 한도를 넘으면 503 응답.

4. **단방향 데이터 흐름**  
   `raw → bronze → silver(features) → model artifacts → inference`. 역방향 의존 금지.

5. **모델 버전 핀(pin)으로만 추론**  
   추론 서비스는 환경변수로 명시된 `MODEL_VERSION`만 사용한다. 학습 파이프라인이 자동으로 prod 모델을 바꾸지 않는다.

---

## 2. 컴포넌트 구성도 (Logical)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                            CLIENT LAYER                                    │
│              Web UI (Next.js / SPA)   |   API Client (curl/SDK)            │
└─────────────────────────────────┬──────────────────────────────────────────┘
                                  │ HTTPS / JSON
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                          API GATEWAY (FastAPI)                              │
│  · Request validation (Pydantic)                                            │
│  · Whitelist enforcement (5 stocks, period set, return set)                 │
│  · Rate limiting (slowapi)                                                  │
│  · Request logging (correlation_id)                                         │
└──────────────┬──────────────────────────┬──────────────────────────────────┘
               │                          │
               │ (parallel asyncio.gather)│
               ▼                          ▼
┌──────────────────────────┐   ┌────────────────────────────────────────────┐
│   ML INFERENCE SERVICE   │   │       LLM MACRO ANALYSIS SERVICE           │
│  ┌────────────────────┐  │   │  ┌──────────────────────────────────────┐  │
│  │ Feature Loader     │  │   │  │ Macro Context Builder                │  │
│  │  · DB query        │  │   │  │  · Recent news (RSS / DB)            │  │
│  │  · staleness chk   │  │   │  │  · Current regime snapshot (5d)      │  │
│  └─────────┬──────────┘  │   │  │  · ML base_prob (passed in)          │  │
│            ▼             │   │  └────────────┬─────────────────────────┘  │
│  ┌────────────────────┐  │   │               ▼                            │
│  │ Model Router       │  │   │  ┌──────────────────────────────────────┐  │
│  │  hp ∈{1,3,5}→Short │  │   │  │ Prompt Renderer (Jinja2)             │  │
│  │  hp ∈{7,14}→Mid    │  │   │  └────────────┬─────────────────────────┘  │
│  │  hp ∈{21,30}→Long  │  │   │               ▼                            │
│  └─────────┬──────────┘  │   │  ┌──────────────────────────────────────┐  │
│            ▼             │   │  │ Claude API Caller                    │  │
│  ┌────────────────────┐  │   │  │  · response_format = JSON            │  │
│  │ XGBoost Predict    │  │   │  │  · retry w/ exponential backoff      │  │
│  └─────────┬──────────┘  │   │  └────────────┬─────────────────────────┘  │
│            ▼             │   │               ▼                            │
│  ┌────────────────────┐  │   │  ┌──────────────────────────────────────┐  │
│  │ Calibrator (Platt) │  │   │  │ Response Validator & Clipper         │  │
│  │ → base_probability │  │   │  │  · JSON schema validate              │  │
│  └─────────┬──────────┘  │   │  │  · bias score clip [-0.1,+0.1]       │  │
│            │             │   │  └────────────┬─────────────────────────┘  │
└────────────┼─────────────┘   └───────────────┼────────────────────────────┘
             │                                 │
             └────────────┬────────────────────┘
                          ▼
            ┌──────────────────────────────────┐
            │       FUSION & DECISION LAYER    │
            │  final = clip(base + bias, 0, 1) │
            │  decision = threshold_rule(final)│
            │  - <0.25 → "불가능한 수치입니다"  │
            │  - ≥0.70 → GO                    │
            │  - 0.40~0.70 → HOLD              │
            │  - <0.40 → STOP                  │
            └────────────┬─────────────────────┘
                         ▼
            ┌──────────────────────────────────┐
            │    RESPONSE BUILDER              │
            │  { probability, decision,        │
            │    analysis, debug_info }        │
            └────────────┬─────────────────────┘
                         ▼
                     Client
```

---

## 3. 컴포넌트별 책임 분리

### 3.1 API Gateway (`api/`)

**책임**
- 입력 검증 (Pydantic). 모든 enum 위반은 400 응답.
- 인증/Rate limiting (MVP는 IP 기반 60req/min)
- 요청 라우팅
- 상관관계 ID 발행 (UUID v4) 후 모든 downstream에 전파
- 응답 직렬화

**해선 안 되는 것**
- 비즈니스 로직, ML 호출 직접 처리, DB 쿼리

### 3.2 ML Inference Service (`services/ml/`)

**책임**
- Feature Loader: 인퍼런스 시점의 최신 feature row를 DB에서 조회
- Model Router: holding_period → Short/Mid/Long 모델 선택
- Predict: XGBoost `predict_proba` 호출
- Calibrate: Platt scaling 적용
- Staleness check

**해선 안 되는 것**
- 학습, hyperparameter 튜닝, 모델 파일 쓰기
- LLM 호출

### 3.3 LLM Macro Analysis Service (`services/macro/`)

**책임**
- 최근 macro 뉴스 / regime snapshot 수집 (이미 ingest된 데이터 조회)
- Prompt 렌더링
- Claude API 호출
- 출력 JSON 검증 + clipping
- 캐시 (Redis, key = `macro_v1::{hash(news_window+regime)}`, TTL 60분)

**해선 안 되는 것**
- ML 결과를 LLM이 "재계산"하게 하지 않음 (LLM은 보조 보정자)
- bias 절대값 0.1 초과 출력 허용 안 함

### 3.4 Fusion / Decision Layer (`services/fusion/`)

**책임**
- Probability 합산 및 clipping
- Threshold 룰 적용
- LLM analysis 텍스트를 사용자 응답에 포함

**해선 안 되는 것**
- 추가 ML 추론, 외부 호출 (순수 함수 계층)

### 3.5 Data / Feature Pipeline (`pipelines/`)

**책임 (배치, scheduler가 트리거)**
- raw 데이터 수집 (가격, 거래량, 옵션, macro)
- 기술지표/regime feature 계산
- DB에 silver 테이블로 저장
- 데이터 품질 체크 (null ratio, outlier)

**해선 안 되는 것**
- 인퍼런스 경로 호출
- 모델 학습 (학습은 별도 파이프라인)

### 3.6 Training Pipeline (`training/`)

**책임 (수동/주기 트리거)**
- silver feature 테이블에서 학습셋 생성 (label 생성 포함)
- Walk-Forward CV
- XGBoost 학습 + Platt Scaling 학습
- 평가 (Precision/Recall/F1/Confusion Matrix)
- MLflow에 metric 로그 + 모델 등록
- 데이터 leakage 진단 리포트

---

## 4. 데이터 흐름 (End-to-End)

### 4.1 학습 시 (Offline)

```
[Data Sources]
   ├─ KRX / 증권사 API (가격, 거래량)         ─┐
   ├─ KRX 옵션데이터 (nullable)              │
   ├─ FRED / 한국은행 (국고채 30Y, 환율)     ├─→ raw_table (Parquet on S3)
   ├─ NASDAQ (Yahoo / Stooq)                 │
   └─ News RSS (한경/매경/Reuters/Bloomberg) ─┘
                          │
                          ▼ [pipelines/ingest.py]
                  ┌────────────────────┐
                  │  bronze_*  tables  │  (cleaned, deduped, typed)
                  └─────────┬──────────┘
                            ▼ [pipelines/features.py]
                  ┌────────────────────┐
                  │  silver_features   │  (RSI/MACD/ATR/regime/diffs)
                  │  + as_of_date      │
                  └─────────┬──────────┘
                            ▼ [training/build_dataset.py]
                  ┌────────────────────┐
                  │  training_rows     │  (long format: one row per
                  │                    │   (date, stock, hp, tr))
                  │  + label           │
                  └─────────┬──────────┘
                            ▼ [training/train.py]
                  ┌────────────────────┐
                  │   Walk-Forward CV  │
                  └─────────┬──────────┘
                            ▼
                  ┌────────────────────┐
                  │ MLflow Registry    │
                  │  · xgb_short_vN    │
                  │  · xgb_mid_vN      │
                  │  · xgb_long_vN     │
                  │  · platt_*_vN      │
                  └────────────────────┘
```

### 4.2 추론 시 (Online)

```
User Request → API Gateway
                  │
                  ▼ (validate)
          ┌──────────────────────────────────────┐
          │  asyncio.gather                      │
          │  ├─ ml_inference(req)                │
          │  │    ├─ fetch latest silver row     │
          │  │    ├─ check staleness ≤ 24h       │
          │  │    ├─ route model (S/M/L)         │
          │  │    ├─ predict_proba               │
          │  │    └─ calibrate → base_prob       │
          │  └─ macro_analysis(req, base_prob*)  │
          │       *passed AFTER ml returns or    │
          │       in parallel w/ pending future  │
          │       (see §5 for trade-off)         │
          └──────────────────────────────────────┘
                  │
                  ▼
            fusion(base, bias) → final, decision
                  │
                  ▼
              response
```

> **§5 병렬성 트레이드오프 결정**:
> LLM은 ML의 `base_probability`를 입력으로 받는 것이 PRD(9장)에 명시되어 있다. 따라서 엄밀히는 **ML → LLM 순차**가 정합적이나, 응답 지연이 누적된다.  
> **결정**: ML 호출을 먼저 시작 → ML 완료 시점에 LLM 호출 시작 (순차). 단, LLM 입력에 base_prob을 넣되, LLM 출력은 어차피 `[-0.1, +0.1]`로 강제 clip되므로 base_prob 값에 LLM이 과적합되지 않도록 **base_prob을 5단계로 양자화해서 전달**한다(`very_low/low/mid/high/very_high`).

---

## 5. 운영 환경 (Logical)

```
                  ┌─────────────────────────────────┐
                  │      Cloud (AWS)         │
                  │                                 │
                  │  ┌───────────────────────────┐  │
                  │  │  ECS / Cloud Run (api)    │  │
                  │  └───────────┬───────────────┘  │
                  │              │                  │
                  │  ┌───────────┴───────────────┐  │
                  │  │  Redis (cache)            │  │
                  │  └───────────────────────────┘  │
                  │  ┌───────────────────────────┐  │
                  │  │  PostgreSQL (features,    │  │
                  │  │  prediction logs)         │  │
                  │  └───────────────────────────┘  │
                  │  ┌───────────────────────────┐  │
                  │  │  S3 (raw / bronze / model │  │
                  │  │       artifacts / MLflow) │  │
                  │  └───────────────────────────┘  │
                  │  ┌───────────────────────────┐  │
                  │  │  Batch Worker             │  │
                  │  │  (Airflow / Cloud         │  │
                  │  │   Scheduler + worker)     │  │
                  │  └───────────────────────────┘  │
                  └─────────────────────────────────┘
                            │
                            ▼ (egress)
                   Anthropic Claude API
                   Stooq / Yahoo / FRED / etc.
```

---

## 6. 인터페이스 정의 (요약 — 상세는 06, 07 참조)

### 6.1 API 경계
- `POST /v1/predict` : 사용자 요청 진입점
- `GET  /v1/healthz` : liveness
- `GET  /v1/readyz` : 모델 로드/DB 연결 확인
- `GET  /v1/model/info` : 현재 active 모델 버전

### 6.2 내부 함수 시그니처 (Python)
```python
# services/ml/predict.py
def ml_predict(req: PredictRequest, *, as_of: datetime) -> MLResult: ...

# services/macro/analyze.py
async def macro_analyze(req: PredictRequest, base_prob: float, *, as_of: datetime) -> MacroResult: ...

# services/fusion/combine.py
def fuse(ml: MLResult, macro: MacroResult) -> FusionResult: ...
```

(상세 자료형 정의는 `07_pipeline_io_contract.md` 참조)

---

## 7. 장애 시나리오와 Degraded Mode

| 시나리오 | 시스템 동작 |
|----------|------------|
| LLM API 실패/타임아웃 (>10s) | `macro_bias_score=0`, `analysis="현재 거시 분석 모듈이 일시적으로 응답하지 않아, 모델 기본 확률만 제공합니다."` |
| ML 모델 파일 로드 실패 | `503 Service Unavailable` (전체 서비스 down — base가 없으면 의미 없음) |
| Feature staleness > 24h | `503` + `error_code: STALE_FEATURES` |
| Feature row 결측 (DB empty) | `503` + `error_code: NO_FEATURES_FOR_STOCK` |
| 옵션 데이터 결측 | 정상 처리 (XGBoost native missing) |
| 사용자 입력 enum 위반 | `400` + `error_code: INVALID_INPUT` |

---

## 8. 보안 / 비밀 관리

- 모든 외부 API 키는 환경변수 또는 AWS Secrets Manager로 주입
- `ANTHROPIC_API_KEY`, `DB_URL`, `S3_BUCKET` 코드 내 하드코딩 금지
- DB는 VPC 내부에서만 접근, 백엔드만 직접 연결
- 클라이언트 → API는 HTTPS only

---

## 9. 확장 시 고려 (post-MVP, 본 문서 범위 외)

- 종목 확장 시: `models_by_(holding_period × stock_group)` 전략으로 확장 가능. 현재는 stock_id를 categorical feature로 한 단일 모델 군.
- 인트라데이 확장 시: feature pipeline의 트리거 빈도를 일 1회 → 분 단위로 변경 필요.
- A/B 테스트: API Gateway에 traffic split logic 필요 (현재는 단일 모델 버전).
