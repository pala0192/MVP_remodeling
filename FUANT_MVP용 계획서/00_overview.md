# 조건부 목표수익률 실현 가능성 예측 시스템 — 엔지니어링 문서 인덱스

## 0. 문서 개요

본 문서 세트는 PRD(`최종_프로젝트_계획서.pdf`)를 기반으로,  
**실제 코드 구현에 바로 착수할 수 있는 수준**의 엔지니어링 명세를 다룬다.

본 문서들은 다음의 관점에서 작성되었다:

- **결정론적 명세**: "어떻게 할지 모호한 부분"을 제거. 모든 input/output 타입, 자료형, 단위, 시점을 명시.
- **단계 간 계약(Contract) 명시**: 파이프라인의 각 단계 사이 데이터 계약을 정의 → 모듈 간 충돌 방지.
- **재현 가능성 확보**: 학습 데이터의 수집 시점, 처리 절차, 검증 방식이 모두 명시적.
- **MVP 우선**: PRD의 MVP 선언에 따라, 5종목 / XGBoost 3개 모델 / 단일 LLM macro layer 구조에 집중.

---

## 1. 문서 구성

| # | 파일명 | 역할 | 주 독자 |
|---|--------|------|---------|
| 01 | `01_architecture.md` | 시스템 아키텍처 (전체 구성도, 데이터 흐름, 컴포넌트 책임) | 전체 팀 |
| 02 | `02_tech_stack.md` | 기술 스택, 라이브러리 버전, 디렉토리 구조 | 전체 팀 |
| 03 | `03_data_engineering.md` | 데이터 소스, 수집 절차, 학습/검증 데이터셋 구축법 | Data / ML |
| 04 | `04_ml_engineering.md` | XGBoost 3-Model 학습 / 평가 / 캘리브레이션 / 추론 명세 | ML |
| 05 | `05_llm_macro_module.md` | LLM Macro 분석 모듈, 프롬프트, 출력 스키마, 보정 로직 | ML / Backend |
| 06 | `06_api_specification.md` | REST API 명세 (요청/응답 스키마, 에러 코드) | Backend / Frontend |
| 07 | `07_pipeline_io_contract.md` | 파이프라인 8단계 각각의 I/O 계약 (타입/단위/시점) | 전체 팀 |
| 08 | `08_database_schema.md` | DB 테이블 스키마 (PostgreSQL + Parquet) | Data / Backend |
| 09 | `09_deployment_devops.md` | 배포, 환경, 일배치 스케줄링, 모니터링 | DevOps |
| 10 | `10_testing_validation.md` | 단위 테스트, Leakage 검증, Walk-Forward 백테스트 | ML / QA |

---

## 2. 시스템 한눈에 보기

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          User (Web / API Client)                          │
└──────────────────────┬───────────────────────────────────────────────────┘
                       │ POST /v1/predict { stock, target_return, holding_period }
                       ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       API Gateway (FastAPI)                               │
│              - 입력 검증 (whitelist of 5 stocks)                          │
│              - rate-limit / auth                                          │
└──────────────────────┬───────────────────────────────────────────────────┘
                       │
       ┌───────────────┴────────────────┐  병렬 실행
       ▼                                ▼
┌──────────────────┐            ┌────────────────────────┐
│ ML Inference Svc │            │  LLM Macro Service     │
│ - feature loader │            │  - news fetcher        │
│ - XGB (S/M/L)    │            │  - prompt builder      │
│ - calibrator     │            │  - Claude API call     │
│ - base_prob ∈    │            │  - macro_bias_score ∈  │
│   [0,1]          │            │    [-0.1, +0.1]        │
└────────┬─────────┘            └───────────┬────────────┘
         │                                  │
         └──────────────┬───────────────────┘
                        ▼
        ┌────────────────────────────────────────┐
        │       Fusion / Decision Layer          │
        │  final = clip(base + bias, 0, 1)       │
        │  decision = threshold(final)           │
        └────────────────┬───────────────────────┘
                         ▼
        ┌────────────────────────────────────────┐
        │ Response: { probability, decision,      │
        │             analysis (자연어) }          │
        └────────────────────────────────────────┘
```

---

## 3. 본 문서 세트가 해결한 PRD의 모호함

PRD에 명시되지 않았지만, 구현을 위해 본 문서 세트가 명시적으로 **결정**한 사항:

| 항목 | 결정 | 근거 문서 |
|------|------|-----------|
| 종목 식별자 | KRX 6자리 종목코드 (string) | 03, 08 |
| `final_probability` 산식의 base 시점 | inference 요청 시각의 **직전 거래일 종가 기준** | 04, 07 |
| 학습/검증 분할 | Walk-Forward (PRD 13장) + 종목별 stratified | 04 |
| Calibration | Platt Scaling (Sigmoid) — XGBoost 출력은 raw score → calibrated probability | 04 |
| Class imbalance 처리 | `scale_pos_weight` (XGB 파라미터) + threshold 재조정 (`isotonic` X, calibration 후 0.5 fix) | 04 |
| LLM 호출 빈도 | 사용자 요청당 1회 (캐시: macro 분석은 1시간 TTL) | 05, 09 |
| LLM 모델 | `claude-sonnet-4-6` (정확도 / 속도 균형) | 02, 05 |
| 거시 뉴스 수집 채널 | Brave Search MCP에서 뉴스 분석 기능 사용 |
| 옵션 데이터 결측 처리 | XGBoost native missing 처리 (np.nan 그대로) + missing_flag 컬럼 추가 | 03, 04 |
| Feature freshness 보장 | `feature_pipeline` 일배치 (KST 18:00) + 인퍼런스 시 staleness 체크 | 09 |
| 모델 버저닝 | MLflow Model Registry + semver | 04, 09 |

---

## 4. 용어 사전 (Glossary)

| 용어 | 정의 |
|------|------|
| **base_probability** | XGBoost classifier가 calibration 후 출력한 [0,1] 확률 |
| **macro_bias_score** | LLM이 산출한 거시 보정값. 강제 clipping `[-0.1, +0.1]` |
| **final_probability** | `clip(base + bias, 0, 1)` |
| **holding_period** | 사용자가 입력한 보유 기간(영업일). MVP에서는 `{1,3,5,7,14,21,30}` |
| **target_return** | 사용자가 입력한 목표 수익률(%). MVP에서는 `{3,5,7,10,15,30}` |
| **regime feature** | 시장 전반의 상태를 묘사하는 macro-level 연속 변수 (예: kospi_volatility) |
| **leakage** | 학습 시점에서 알 수 없는 미래 정보가 feature에 섞이는 현상 |
| **Walk-Forward Validation** | 시계열 검증 방식. train 구간을 점진적으로 확장하며 다음 시점 평가 |

---

## 5. 본 프로젝트의 비-목표 (Non-goals)

본 문서들은 다음을 **다루지 않는다** (PRD MVP 범위와 일치):

- 5종목 외의 종목 확장
- 인트라데이(intraday) 시그널 또는 실시간 streaming 예측
- 자동 주문 집행 (broker API 연동)
- 포트폴리오 최적화 / 자산 배분
- 사용자 인증/결제 비즈니스 로직 (MVP는 무인증)
- 모바일 앱 UI

---

## 6. 읽는 순서 권장

- **신규 합류 엔지니어**: 00 → 01 → 02 → 07 → 본인 담당 모듈 문서
- **ML 엔지니어**: 01 → 03 → 04 → 10
- **백엔드 엔지니어**: 01 → 02 → 06 → 07 → 08 → 09
- **DevOps**: 01 → 02 → 08 → 09
