# 02. 기술 스택 명세서

## 1. 선정 원칙

- **검증된 안정 버전 우선**: 출시 6개월 이상 경과 + 활성 메인테넌스
- **Python 단일 언어로 통일**: 데이터/ML/백엔드 전체. 운영 단순화 (TypeScript는 web UI에만)
- **MVP에 과한 인프라 회피**: Spark/Flink 같은 분산 처리 미도입. 단일 머신 + Parquet + Polars/Pandas로 충분 (학습 데이터 < 10M rows 예상)
- **모든 의존성은 lock file로 고정**: `uv.lock` 또는 `poetry.lock`

---

## 2. 언어 / 런타임

| 영역 | 언어 / 런타임 | 버전 |
|------|---------------|------|
| 백엔드 / ML / 데이터 | Python | 3.11.x |
| 의존성 관리 | uv (Astral) | latest |
| 컨테이너 | Docker | 24.x |
| (선택) 프론트엔드 | TypeScript + Next.js | 14.x |

**Python 3.11 선정 근거**: 3.12는 일부 ML 라이브러리(특히 TA-Lib 바인딩) 호환성 불완전. 3.11은 성능 개선이 충분하며 모든 의존성 호환.

---

## 3. 핵심 라이브러리

### 3.1 ML / 데이터 사이언스

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `xgboost` | `^2.0.3` | 메인 분류기 |
| `scikit-learn` | `^1.4.0` | Platt scaling, metrics, CV utils |
| `numpy` | `^1.26.0` | 수치 연산 |
| `pandas` | `^2.2.0` | 학습 데이터 조작 |
| `polars` | `^0.20.0` | 대용량 feature 계산 (옵션) |
| `mlflow` | `^2.10.0` | 실험 추적 / 모델 레지스트리 |
| `joblib` | `^1.3.0` | calibrator 직렬화 |
| `pyarrow` | `^15.0.0` | Parquet I/O |
| `ta-lib` (혹은 `pandas-ta`) | `^0.4.28` / `^0.3.14b` | RSI/MACD/ATR 계산 |

**TA-Lib vs pandas-ta**: TA-Lib는 C 의존성으로 컨테이너 빌드가 까다롭다. **결정: `pandas-ta` 사용** (순수 파이썬, 충분히 빠름).

### 3.2 백엔드

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `fastapi` | `^0.110.0` | API framework |
| `uvicorn[standard]` | `^0.27.0` | ASGI 서버 |
| `pydantic` | `^2.6.0` | 입출력 검증 |
| `httpx` | `^0.27.0` | 비동기 HTTP (Claude API 호출) |
| `redis` | `^5.0.0` | 캐시 클라이언트 |
| `psycopg[binary]` | `^3.1.0` | PostgreSQL 드라이버 |
| `sqlalchemy` | `^2.0.25` | ORM / 쿼리 빌더 |
| `slowapi` | `^0.1.9` | rate limiting |
| `structlog` | `^24.1.0` | 구조화 로깅 |
| `tenacity` | `^8.2.3` | 재시도 |

### 3.3 LLM

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `anthropic` | `^0.25.0` | Claude API 공식 SDK |
| `jinja2` | `^3.1.0` | 프롬프트 템플릿 |

**LLM 모델**: `claude-sonnet-4-6` (PRD 9장의 macro 분석 작업에 가성비 최적). 환경변수 `ANTHROPIC_MODEL`로 변경 가능.

### 3.4 데이터 수집

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `pykrx` | `^1.0.45` | KRX 가격/거래량 |
| `yfinance` | `^0.2.36` | NASDAQ |
| `fredapi` | `^0.5.1` | FRED macro 데이터 (필요시) |
| `pandas-datareader` | `^0.10.0` | Stooq 등 fallback |
| `feedparser` | `^6.0.11` | 뉴스 RSS |
| `aiohttp` | `^3.9.0` | 비동기 수집 |

### 3.5 스케줄링 / 오케스트레이션

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `apache-airflow` 또는 `prefect` | Airflow `^2.8` / Prefect `^2.16` | 일배치 |
| `croniter` | `^2.0.0` | cron 표현식 파싱 |

**결정**: MVP에서는 `Prefect 2` 추천 (운영 단순, K8s 미필요). 학습 파이프라인 트리거에 더 가볍다.

### 3.6 테스트 / 품질

| 라이브러리 | 버전 | 용도 |
|------------|------|------|
| `pytest` | `^8.0.0` | 테스트 러너 |
| `pytest-asyncio` | `^0.23.0` | async 테스트 |
| `pytest-cov` | `^4.1.0` | 커버리지 |
| `hypothesis` | `^6.98.0` | property-based 테스트 (leakage 검증) |
| `ruff` | `^0.3.0` | linter + formatter |
| `mypy` | `^1.8.0` | 타입 체크 |
| `pre-commit` | `^3.6.0` | git hook |

---

## 4. 인프라 컴포넌트

| 컴포넌트 | 선택 | 비고 |
|----------|------|------|
| 객체 저장소 | S3 (또는 GCS) | raw / bronze / model artifacts |
| RDBMS | PostgreSQL 15.x | silver features, prediction logs |
| 캐시 | Redis 7.x | macro 캐시, idempotency |
| 컨테이너 오케스트레이션 | ECS Fargate / Cloud Run | MVP는 단일 서비스라 K8s 과함 |
| CI/CD | GitHub Actions | test → build → deploy |
| 비밀 관리 | AWS Secrets Manager | API 키 |
| 모니터링 | OpenTelemetry → Datadog / Grafana | metrics, traces, logs |

---

## 5. 디렉토리 구조

```
project-root/
├── pyproject.toml                # uv project file
├── uv.lock
├── Dockerfile.api
├── Dockerfile.worker
├── docker-compose.yml            # local dev
├── README.md
├── .env.example
├── Makefile
│
├── app/                          # 백엔드 API (FastAPI)
│   ├── __init__.py
│   ├── main.py                   # FastAPI app factory
│   ├── api/
│   │   ├── routes/
│   │   │   ├── predict.py
│   │   │   ├── health.py
│   │   │   └── model_info.py
│   │   └── deps.py               # 의존성 주입 (DB, redis, model loader)
│   ├── schemas/                  # Pydantic models
│   │   ├── predict.py
│   │   └── common.py
│   ├── core/
│   │   ├── config.py             # 환경설정 (pydantic-settings)
│   │   ├── logging.py
│   │   └── errors.py
│   └── middleware/
│       ├── correlation_id.py
│       └── ratelimit.py
│
├── services/                     # 도메인 서비스
│   ├── ml/
│   │   ├── loader.py             # 모델 로드 (MLflow)
│   │   ├── router.py             # holding_period → 모델 선택
│   │   ├── feature_loader.py     # DB에서 latest feature row
│   │   ├── calibrator.py         # Platt scaling 적용
│   │   └── predict.py            # ml_predict()
│   ├── macro/
│   │   ├── context_builder.py
│   │   ├── prompt.py             # Jinja2 템플릿
│   │   ├── prompts/
│   │   │   └── macro_v1.j2
│   │   ├── client.py             # Anthropic SDK 래퍼
│   │   ├── validator.py
│   │   └── analyze.py
│   └── fusion/
│       └── combine.py
│
├── pipelines/                    # 배치 파이프라인
│   ├── ingest/
│   │   ├── prices.py
│   │   ├── options.py
│   │   ├── macro.py
│   │   └── news.py
│   ├── features/
│   │   ├── technical.py          # RSI/MACD/ATR
│   │   ├── volume.py
│   │   ├── regime.py             # kospi_volatility, 국고채/환율 change
│   │   └── build.py              # 통합 빌더 (silver_features 생성)
│   └── quality/
│       └── checks.py
│
├── training/                     # 학습 파이프라인
│   ├── build_dataset.py          # silver → training_rows (label 포함)
│   ├── labels.py
│   ├── splits.py                 # Walk-Forward CV split
│   ├── train.py                  # XGBoost + Platt
│   ├── evaluate.py               # P/R/F1/CM
│   ├── leakage_check.py
│   └── configs/
│       ├── short.yaml
│       ├── mid.yaml
│       └── long.yaml
│
├── data_models/                  # SQLAlchemy ORM
│   ├── base.py
│   ├── features.py
│   ├── predictions.py
│   └── news.py
│
├── migrations/                   # Alembic
│   └── versions/
│
├── prompts/                      # LLM 프롬프트 (버저닝 별도)
│   └── macro_v1.j2
│
├── notebooks/                    # EDA / 실험용 (production import 금지)
│
├── tests/
│   ├── unit/
│   │   ├── test_calibrator.py
│   │   ├── test_fusion.py
│   │   ├── test_router.py
│   │   └── test_macro_validator.py
│   ├── integration/
│   │   ├── test_predict_endpoint.py
│   │   └── test_feature_loader.py
│   ├── ml/
│   │   ├── test_no_leakage.py    # property-based
│   │   └── test_calibration_quality.py
│   └── fixtures/
│
├── scripts/                      # 운영 보조 스크립트
│   ├── backfill_prices.py
│   ├── retrain.sh
│   └── promote_model.py
│
└── docs/
    └── (본 엔지니어링 문서들)
```

---

## 6. 환경변수 명세 (`.env`)

```bash
# === Core ===
APP_ENV=local|staging|prod
LOG_LEVEL=INFO
APP_PORT=8080
CORRELATION_ID_HEADER=X-Request-ID

# === Model ===
MODEL_VERSION_SHORT=xgb_short_v1.0.0
MODEL_VERSION_MID=xgb_mid_v1.0.0
MODEL_VERSION_LONG=xgb_long_v1.0.0
CALIBRATOR_VERSION_SHORT=platt_short_v1.0.0
CALIBRATOR_VERSION_MID=platt_mid_v1.0.0
CALIBRATOR_VERSION_LONG=platt_long_v1.0.0
MLFLOW_TRACKING_URI=https://mlflow.internal/

# === Feature freshness ===
FEATURE_STALENESS_MAX_HOURS=24

# === LLM ===
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6
ANTHROPIC_TIMEOUT_SECONDS=10
ANTHROPIC_MAX_RETRIES=2
MACRO_CACHE_TTL_SECONDS=3600

# === Database ===
DATABASE_URL=postgresql+psycopg://user:pass@host:5432/db

# === Cache ===
REDIS_URL=redis://host:6379/0

# === Object storage ===
S3_BUCKET=conditional-return-mvp
AWS_REGION=ap-northeast-2

# === Rate limit ===
RATE_LIMIT_PER_MINUTE=60

# === Decision thresholds (override 가능) ===
THRESHOLD_LOW=0.25
THRESHOLD_STOP=0.40
THRESHOLD_GO=0.70

# === Macro bias clipping ===
MACRO_BIAS_MIN=-0.10
MACRO_BIAS_MAX=0.10
```

---

## 7. 도커 이미지 전략

| 이미지 | 베이스 | 용도 |
|--------|--------|------|
| `app-api` | `python:3.11-slim` | FastAPI 추론 서버 |
| `app-worker` | `python:3.11-slim` + extras | 배치 (ingest/features/training) |
| `app-mlflow` | `ghcr.io/mlflow/mlflow:v2.10.x` | 트래킹 서버 |

워커 이미지는 학습 라이브러리(xgboost, mlflow, pandas-ta)까지 포함하므로 더 크다. API 이미지는 추론에 필요한 것만 포함해서 가볍게 유지.

---

## 8. 라이브러리 선정 시 명시적으로 거부한 것들

| 거부 항목 | 사유 |
|-----------|------|
| TensorFlow / PyTorch | XGBoost로 충분. 딥러닝 도입은 PRD 비-목표. |
| Spark / Dask | 데이터 규모(< 10M rows) 대비 운영 비용 과함. |
| MongoDB | 정형 데이터. PostgreSQL이 더 적합. |
| Kafka | streaming 미요구. 배치로 충분. |
| LangChain | LLM 호출 1군데. wrapper로 인한 추상화 비용이 가치보다 큼. SDK 직접 호출. |
| Optuna (튜닝) | MVP에서는 grid search + 수동 튜닝으로 충분. |
| AutoML(Auto-sklearn 등) | feature/label 명확. AutoML 도입 시 leakage 진단이 어려워짐. |

---

## 9. 버전 업그레이드 정책

- **patch 버전**: 자동 (renovate-bot)
- **minor 버전**: 매 분기 검토
- **major 버전**: 별도 마이그레이션 티켓
- **xgboost, scikit-learn**: 학습 환경과 추론 환경이 같은 버전이어야 함. lock file 필수.
