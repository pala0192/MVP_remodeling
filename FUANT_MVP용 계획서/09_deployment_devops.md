# 09. Deployment & DevOps 계획서

> **목적**: 컨테이너화, CI/CD, 배치 스케줄링, 모니터링/관측, Secrets 관리, 배포 전략 등 운영 환경 전반을 정의한다.
> **관련 문서**: 01(Architecture), 02(Tech Stack), 07(Pipeline I/O), 08(DB Schema)

---

## 1. 배포 환경 개요

### 1.1 환경 분리
| 환경 | 용도 | 인프라 | 데이터 |
|---|---|---|---|
| `local` | 개발자 로컬 | docker-compose | Postgres/Redis 컨테이너, MinIO(S3 호환) |
| `dev` | 통합 테스트 | AWS ECS Fargate (소형) | dev DB, dev S3 버킷 |
| `staging` | UAT, 배포 리허설 | prod와 동일 토폴로지 (1대) | prod 스냅샷 복원 |
| `prod` | 서비스 운영 | AWS ECS Fargate (2 task 이상) | prod RDS, prod S3 |

**MVP에서는 `local` + `prod` 2개만 운영**하고, `staging`은 prod 배포 직전 동일 이미지로 검증한다. `dev`는 옵션.

### 1.2 인프라 구성 요소 (prod 기준)
| 구성요소 | 서비스 | 사양 (MVP) |
|---|---|---|
| API 컨테이너 | ECS Fargate Service | 1 vCPU / 2GB × 2 task (HA) |
| 배치 컨테이너 | ECS Fargate Task (스케줄러 trigger) | 2 vCPU / 4GB, 단발성 |
| DB | RDS PostgreSQL 15 | db.t4g.medium, Multi-AZ off (MVP) |
| 캐시 | ElastiCache Redis 7 | cache.t4g.micro |
| 오브젝트 스토리지 | S3 | bucket: `prj-cond-prob-prod` |
| 모델 레지스트리 | MLflow (ECS Fargate Service) | 1 vCPU / 2GB, RDS 백엔드 |
| 메시지/잡 큐 | (MVP는 미사용, EventBridge로 cron) | — |
| 로드밸런서 | ALB | HTTPS, ACM 인증서 |
| DNS | Route53 | `api.<도메인>` |

> **GCP/Azure 대안**: GCP Cloud Run + Cloud SQL + Memorystore + GCS / Azure Container Apps + Postgres Flexible Server + Azure Cache for Redis + Blob Storage. 본 문서는 AWS 기준으로 기술하되, IaC(Terraform)에서 provider 변수로 분기 가능하도록 한다.

---

## 2. 컨테이너 이미지

### 2.1 이미지 종류
| 이미지 | 베이스 | 용도 | 태그 규칙 |
|---|---|---|---|
| `api` | `python:3.11-slim` | FastAPI 서버 | `api-<git_sha>` / `api-<semver>` |
| `batch` | `python:3.11-slim` | 데이터 수집·피처·학습·캘리브레이션 배치 | `batch-<git_sha>` |
| `mlflow` | `python:3.11-slim` | MLflow tracking server | `mlflow-<semver>` (드물게 갱신) |

> API와 batch는 공통 코드(`src/`)를 공유하므로 **단일 베이스 이미지**를 만들고 entrypoint만 다르게 가져가는 방식도 가능. MVP는 단일 이미지 + 다른 CMD로 운영한다.

### 2.2 Dockerfile (단일 이미지 예시)
```dockerfile
# Dockerfile
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

# uv 설치 (lockfile 기반 reproducible install)
RUN pip install --no-cache-dir uv==0.4.30

# 의존성 먼저 복사 → 캐시 최적화
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# 애플리케이션 코드 복사
COPY src/ ./src/
COPY conf/ ./conf/
COPY prompts/ ./prompts/

# 비루트 사용자
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 기본 CMD = API. 배치는 ECS Task에서 override.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### 2.3 헬스체크
- API: `GET /healthz` (liveness, 200ms 이내), `GET /readyz` (readiness, DB/Redis/모델 로드 확인)
- ECS Task definition의 `healthCheck`는 `/healthz`를 30초 간격으로 호출, 3회 실패 시 재시작.

### 2.4 이미지 크기/보안
- 최종 이미지 ≤ 1GB 목표 (pandas/xgboost/numpy 포함하면 ~800MB)
- `trivy image` 스캔을 CI에서 실행, **HIGH 이상 취약점 0건**을 머지 조건으로 한다.
- 베이스 이미지는 분기마다 (3개월) 갱신 후 재빌드.

---

## 3. 배치 스케줄 (KST 기준)

장 마감(15:30 KST) 이후 데이터를 수집·가공·재학습 트리거하는 일별 배치를 운영한다. AWS EventBridge cron이 ECS Fargate Task를 trigger한다.

### 3.1 일별 배치 스케줄
| 시각(KST) | Job | 설명 | 의존성 | SLA |
|---|---|---|---|---|
| 16:30 | `ingest_prices` | pykrx로 5개 종목 일별 OHLCV·거래대금 수집, bronze 적재 | 한국 장 마감 | 17:00까지 완료 |
| 16:40 | `ingest_market` | KOSPI, 국고채30년, USD/KRW 수집 | — | 17:00까지 완료 |
| 16:50 | `ingest_macro_us` | NASDAQ(전일 close), FRED 지표 수집 (yfinance/FRED API) | — | 17:00까지 완료 |
| 17:30 | `build_features_silver` | bronze → silver, RSI/MACD/ATR 등 피처 생성 | ingest_prices, ingest_market, ingest_macro_us | 17:45까지 완료 |
| 17:45 | `refresh_features_latest` | `features.features_latest` MERGE (08 문서 §3.1) | build_features_silver | 18:00까지 완료 |
| 18:00 | `backfill_realized_labels` | 만기 도래한 예측에 대해 `realized_label` 백필 (08 문서 §4) | ingest_prices | 18:15까지 완료 |
| 18:15 | `compute_daily_metrics` | 전일 prediction의 precision/recall 누적 집계 | backfill_realized_labels | 18:30까지 완료 |
| **18:30** | **배치 SLA 마감** | 이 시각 이후 API는 당일 신선 피처를 반환 | — | — |

> **공시 수집 배치 없음**: Brave Search MCP를 통한 공시 조회는 `/v1/predict` 요청 시 on-demand로 처리. 별도 배치 잡 불필요. (05 문서 §2.3 참조)

### 3.2 주별/월별 배치
| 주기 | Job | 설명 |
|---|---|---|
| 토요일 06:00 | `retrain_models_weekly` | Short/Mid/Long 3개 모델 walk-forward 재학습. MLflow Run 생성. **자동 promote는 하지 않음** (10 문서 §4.3 게이트 통과 시 수동 promote). |
| 일요일 06:00 | `calibration_check` | Platt scaling 검증, ECE 계산, drift 감지 (10 문서 §3.4) |
| 매월 1일 02:00 | `archive_old_data` | 90일 경과 raw S3 → Glacier transition (S3 lifecycle로 자동화 가능) |

### 3.3 배치 실패 처리
- **재시도**: EventBridge → Step Functions 래핑. 각 Task 실패 시 최대 2회 재시도 (지수 백오프 5분, 15분).
- **알림**: 최종 실패 시 SNS → Slack 채널 `#ml-alerts`로 webhook 발송.
- **다운스트림 보호**: `ingest_*`가 실패하면 `build_features_silver`는 시작하지 않음(Step Functions의 `Catch`+`Fail`로 단락). API는 자동으로 `STALE_FEATURES` 응답을 반환 (06 문서 §4 에러 코드).
- **수동 재실행**: 운영자가 `make rerun-batch DATE=2026-05-15`로 멱등 재실행 가능. 모든 배치 잡은 `as_of_date`를 입력받아 멱등하게 동작해야 함.

### 3.4 오케스트레이션 도구 선택
**MVP**: AWS EventBridge cron + ECS RunTask + Step Functions. 별도 워크플로 엔진 미도입.
**Phase 2**: Prefect 2 도입 검토 (Python 친화, UI 양호). Airflow는 운영 부담이 커서 보류.

---

## 4. CI/CD

### 4.1 브랜치 전략
- `main`: prod 배포 가능 상태 항상 유지. 직접 push 금지, PR + 1인 리뷰 + CI green 필수.
- `develop`: dev 환경 자동 배포. feature 브랜치들의 통합 지점.
- `feature/*`, `fix/*`, `chore/*`: 단기 브랜치, PR로 `develop`에 머지.
- `release/x.y.z`: 릴리즈 후보. QA 완료 후 `main`에 머지하고 `vX.Y.Z` 태그 생성.

### 4.2 GitHub Actions Workflow

#### 4.2.1 PR CI (`.github/workflows/ci.yml`)
```yaml
name: CI
on:
  pull_request:
    branches: [main, develop]

jobs:
  lint-test:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:15
        env:
          POSTGRES_PASSWORD: test
        ports: ['5432:5432']
        options: >-
          --health-cmd pg_isready --health-interval 10s
      redis:
        image: redis:7
        ports: ['6379:6379']
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install uv
        run: pip install uv==0.4.30
      - name: Install deps
        run: uv sync --frozen
      - name: Lint (ruff)
        run: uv run ruff check src tests
      - name: Type check (mypy)
        run: uv run mypy src
      - name: Unit + Integration tests
        env:
          DATABASE_URL: postgresql://postgres:test@localhost:5432/postgres
          REDIS_URL: redis://localhost:6379/0
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY_TEST }}
        run: uv run pytest -q --cov=src --cov-report=xml --cov-fail-under=80
      - name: ML smoke test (leakage gate)
        run: uv run pytest tests/ml -m smoke
      - uses: codecov/codecov-action@v4
```

#### 4.2.2 Build & Push (`.github/workflows/build.yml`)
- 트리거: `main`, `develop` push 또는 `v*` 태그
- 단계:
  1. `docker buildx build --platform=linux/amd64` (멀티스테이지)
  2. `trivy image` 스캔 (HIGH/CRITICAL 0건 게이트)
  3. ECR push: `<account>.dkr.ecr.ap-northeast-2.amazonaws.com/cond-prob:<sha>`
  4. SemVer 태그가 있으면 `:vX.Y.Z`도 push.

#### 4.2.3 Deploy (`.github/workflows/deploy.yml`)
- 트리거: `build.yml` 성공 후 `workflow_run` 또는 수동 `workflow_dispatch`
- 환경 매트릭스: dev → staging → prod (각 환경은 GitHub Environments로 보호, prod는 manual approval)
- 단계:
  1. Terraform plan/apply (변경 있을 때만)
  2. ECS task definition 갱신 (이미지 태그만 교체)
  3. `aws ecs update-service --force-new-deployment`로 rolling deploy
  4. Deploy circuit breaker가 헬스체크 실패 시 자동 rollback
  5. Smoke test (`POST /v1/predict` 1건 호출, 200 응답 확인)
  6. Slack 알림 `#deploys`

### 4.3 ML 모델 배포 파이프라인 (별도)
모델 코드 변경과 모델 가중치 배포는 분리한다.
1. `retrain_models_weekly` 배치가 MLflow Run을 생성.
2. 운영자가 MLflow UI에서 메트릭 확인 (precision/recall, calibration ECE, leakage 게이트).
3. 게이트 통과 시 `Staging` → `Production` stage transition.
4. API는 시작 시점에 MLflow Registry에서 `Production` stage 모델을 로드 (lazy load + 캐시). **반영 시점**은 다음 ECS task restart 또는 `POST /admin/reload-model` (인증 보호) 호출 시.
5. 모델 버전 변경은 `predictions.prediction_logs.model_version`으로 추적되어 변경 전후 비교 가능.

### 4.4 Rollback 절차
| 시나리오 | 액션 | 소요 |
|---|---|---|
| 코드 배포 실패 (헬스체크) | ECS Deploy circuit breaker 자동 rollback | 자동, <5분 |
| 코드 배포 성공했으나 사용자 영향 | 이전 task definition revision으로 service update | 수동, <10분 |
| 모델 품질 저하 | MLflow에서 이전 `Production` 버전으로 stage transition + API restart | 수동, <15분 |
| DB 마이그레이션 실패 | alembic downgrade + 이전 이미지로 재배포 | 수동, <30분 (DB 백업 RPO 5분) |

---

## 5. Secrets & 설정 관리

### 5.1 Secrets 저장소
- **AWS Secrets Manager**: 모든 민감 정보 (ANTHROPIC_API_KEY, DB 비밀번호, FRED API key 등)
- ECS Task definition의 `secrets` 필드로 컨테이너 환경변수에 주입. 코드에 평문 노출 금지.
- 로컬 개발: `.env.local` (gitignore). 절대 commit 금지. `.env.example`만 repo에 포함.

### 5.2 비밀 키 리스트
| 키 | 환경 | 회전 주기 |
|---|---|---|
| `ANTHROPIC_API_KEY` | dev/prod 분리 | 90일 |
| `BRAVE_API_KEY` | dev/prod 분리 | 90일 |
| `DATABASE_URL` | env별 분리 | 180일 (수동) |
| `REDIS_URL` | env별 분리 | 변경 시 |
| `FRED_API_KEY` | 공용 | 연 1회 |
| `MLFLOW_TRACKING_URI` | env별 분리 | — |
| `S3_BUCKET_NAME` | env별 분리 | — (설정값) |

### 5.3 환경변수와 설정 분리
- **Secrets** (Secrets Manager): API 키, 비밀번호
- **Config** (ECS task env 또는 SSM Parameter Store): `THRESHOLD_GO=0.70`, `MACRO_BIAS_MAX=0.1`, `MODEL_VERSION_SHORT=short-v3` 등 02 문서 §6에 정의된 항목
- **Code**: 코드 내 상수는 없음. 모두 설정으로 외부화.

### 5.4 회전 절차
1. Secrets Manager에서 신규 버전 생성
2. ECS service `update-service` (force new deployment) → 새 task가 신규 secret 로드
3. 구 secret 24h 후 disable, 30일 후 delete

---

## 6. Observability

### 6.1 로깅
- 포맷: **JSON 구조화 로그** (loguru + json sink). stdout으로만 출력 (12-factor).
- 필드: `timestamp`, `level`, `service`, `request_id`, `user_id` (있으면), `stock_code`, `latency_ms`, `event`, `message`, `error.type`, `error.stack`
- 수집: ECS → CloudWatch Logs → (옵션) Datadog Logs forwarder
- PII 정책: 사용자 식별 정보는 해시 후 로깅. 뉴스 본문은 로깅 금지(저작권), URL과 published_at만.

### 6.2 메트릭 (OpenTelemetry → Datadog 또는 Prometheus + Grafana)
| 메트릭 | 타입 | 라벨 | 알람 임계값 |
|---|---|---|---|
| `api_request_duration_seconds` | histogram | `endpoint`, `status_code` | p95 > 1.2s 5분 지속 |
| `api_request_total` | counter | `endpoint`, `status_code` | 5xx 비율 > 1% 5분 지속 |
| `predict_latency_ms` | histogram | `mode`(full/ml_only/cached) | p95 > 1500ms |
| `ml_inference_duration_ms` | histogram | `model`(short/mid/long) | p95 > 50ms |
| `llm_call_duration_ms` | histogram | `outcome`(success/timeout/error) | p95 > 5000ms |
| `llm_call_total` | counter | `outcome` | timeout 비율 > 5% |
| `feature_staleness_hours` | gauge | `stock_code` | > 24 |
| `prediction_total` | counter | `decision`(GO/HOLD/STOP/IMPOSSIBLE), `model_version` | — (대시보드용) |
| `realized_precision_30d` | gauge | `model`(short/mid/long), `target_return` | < 0.4 (장기 추세) |
| `batch_job_success` | counter | `job_name` | 실패 1건 즉시 알림 |
| `batch_job_duration_seconds` | histogram | `job_name` | SLA 초과 시 알림 |

### 6.3 트레이싱
- OpenTelemetry SDK로 자동 instrumentation (FastAPI, requests, psycopg, redis).
- 주요 span: `predict.total` → (`feature_load`, `ml_inference`, `llm_call`, `fusion`, `db_write`)
- 샘플링: prod 1%, dev 100%. 에러 trace는 100% 샘플링.

### 6.4 대시보드 (Grafana / Datadog)
- **API 대시보드**: RPS, latency p50/p95/p99, error rate, decision 분포, 종목별 호출량
- **ML 대시보드**: 모델별 추론 latency, 일별 예측 분포, calibration drift
- **데이터 대시보드**: 배치 잡 성공률, feature staleness, 데이터 행수 추이
- **품질 대시보드**: 30일 rolling precision/recall by model & target_return, 백테스트 vs 실현 metric 갭

### 6.5 알람 채널
- **Critical**: PagerDuty → 담당자 전화 (예: 5xx 비율 급증, prod DB down)
- **Warning**: Slack `#ml-alerts` (예: 배치 SLA 1회 초과, LLM timeout 비율 증가)
- **Info**: Slack `#ml-metrics` (예: 일별 메트릭 요약 봇 메시지)

---

## 7. 배포 전략

### 7.1 API 배포: Rolling
- ECS Service의 `deploymentConfiguration`: `minimumHealthyPercent=100`, `maximumPercent=200`
- 새 task 헬스 OK → 기존 task drain (default 30s) → 종료. 무중단 배포.
- 환경별 단계적 rollout: dev (자동) → staging (자동) → prod (manual approval).

### 7.2 모델 배포: Shadow → Canary (Phase 2)
**MVP**: MLflow stage transition + ECS restart의 일괄 교체.
**Phase 2** 권장:
1. **Shadow**: 신규 모델이 prod 트래픽을 받되, 응답은 기존 모델로 반환. `prediction_logs`에 두 결과 모두 기록 → 오프라인 비교.
2. **Canary**: 10% 트래픽에 신규 모델 노출, 24h 모니터링. precision/recall 회귀 없으면 100% 확대.

### 7.3 DB 마이그레이션
- 도구: **alembic**
- 원칙: **expand-and-contract**. 컬럼 추가는 nullable로 먼저 → 코드 배포 → 데이터 백필 → 제약 강화 → 구 컬럼 제거.
- CI에서 `alembic upgrade head` 후 `alembic check`로 모델 ↔ 마이그레이션 sync 확인.
- prod 마이그레이션은 배포 파이프라인에서 `alembic upgrade head`를 별도 step으로 실행 (앱 시작 시 자동 실행 금지 — 다중 task race 방지).

### 7.4 Feature Flag
MVP 단계 도입은 과함. 다음 항목은 환경변수로 토글 가능하게 둔다:
- `LLM_ENABLED=true/false` (false면 항상 macro_bias=0)
- `MACRO_BIAS_MAX=0.1` (튜닝용)
- `THRESHOLD_GO/HOLD/STOP` (튜닝용)
변경은 ECS task definition 갱신 + restart 필요.

---

## 8. 백업·복구

### 8.1 백업
| 대상 | 방식 | 빈도 | 보존 |
|---|---|---|---|
| RDS Postgres | automated snapshot | 일 1회 + PITR 5분 | 7일 (MVP), 30일 (Phase 2) |
| S3 raw/bronze/silver | versioning + lifecycle | 실시간 | 90일 → Glacier |
| S3 training (학습 데이터셋) | versioning | 실시간 | 무기한 (재현성) |
| MLflow artifacts (S3) | versioning | 실시간 | 무기한 |
| Secrets Manager | AWS 자체 백업 | 자동 | 30일 |

### 8.2 RTO / RPO 목표 (MVP)
| 시나리오 | RTO | RPO |
|---|---|---|
| API 컨테이너 장애 | < 5분 (auto recovery) | 0 |
| RDS 장애 (Single-AZ) | < 30분 (snapshot restore) | < 5분 (PITR) |
| 리전 장애 | 미대응 (MVP). Phase 2에서 Multi-AZ + cross-region replica 검토 | — |

### 8.3 재해 복구 리허설
- 분기 1회 staging에서 RDS snapshot restore 훈련.
- 절차서는 `docs/runbook/disaster_recovery.md`로 별도 관리.

---

## 9. 비용 관리 (MVP 추정, 월 USD)
| 항목 | 추정 |
|---|---|
| ECS Fargate (API 2 task × 24h + batch ~2h/day) | $80 |
| RDS db.t4g.medium | $90 |
| ElastiCache cache.t4g.micro | $20 |
| S3 (50GB + 요청) | $5 |
| ALB | $20 |
| CloudWatch Logs + 메트릭 | $30 |
| Anthropic API (LLM, 일 ~500 호출 가정) | $30 |
| 데이터 트래픽 | $10 |
| **합계** | **≈ $285 / 월** |

> 비용 알람: AWS Budgets로 월 $400 임계값 알람 설정.

---

## 10. 보안

### 10.1 네트워크
- VPC 분리: public subnet(ALB) / private subnet(ECS, RDS, Redis)
- Security Group: ALB → ECS(8000), ECS → RDS(5432), ECS → Redis(6379)만 허용
- RDS/Redis는 외부 인터넷 불가
- API는 ALB 뒤에서 HTTPS 종료, 백엔드는 HTTP

### 10.2 인증·인가
- MVP API: 단순 API key 기반 (`X-API-Key` 헤더). Secrets Manager에 발급된 키 보관, 클라이언트별 분리.
- Phase 2: JWT + OAuth2(Cognito)
- 관리자 endpoint (`/admin/*`)는 별도 키 + IP allowlist.

### 10.3 감사
- 모든 prediction 요청은 `predictions.prediction_logs`에 저장 (08 문서 §2)
- IAM, Secrets Manager 액세스는 CloudTrail로 기록, 90일 보존

### 10.4 의존성 보안
- `pip-audit` 또는 `uv pip audit`를 CI에 추가 (주 1회 cron으로 main 브랜치 스캔)
- Dependabot 활성화 (security update PR 자동 생성)

---

## 11. Runbook 항목 (별도 문서로 작성)
- `runbook/api_5xx_spike.md` — 5xx 급증 대응
- `runbook/batch_failure.md` — 일별 배치 실패 시 수동 재실행
- `runbook/stale_features.md` — feature staleness >24h 시 점검 절차
- `runbook/llm_outage.md` — Anthropic API 장애 시 LLM 비활성화 토글
- `runbook/brave_search_outage.md` — Brave Search MCP 장애 시 공시 조회 폴백 처리 (`dart_disclosures=[]`로 LLM 계속 호출)
- `runbook/model_rollback.md` — 모델 품질 저하 시 rollback
- `runbook/db_failover.md` — RDS 장애 시 복구 절차

---

## 12. 인수 기준 (Acceptance Criteria)

- [ ] Dockerfile로 API/배치 이미지가 단일 명령으로 빌드되고 이미지 ≤ 1GB
- [ ] PR CI가 lint/typecheck/test/leakage smoke를 모두 실행하고, coverage ≥ 80% 가드 통과
- [ ] `develop` 머지 시 dev 환경에 자동 배포되어 `/healthz`가 200을 반환
- [ ] 일별 배치 8개 잡이 EventBridge 스케줄로 18:30 KST까지 완료
- [ ] 배치 실패 시 Slack `#ml-alerts`에 자동 알림이 도착
- [ ] Secrets는 코드/이미지에 평문으로 존재하지 않고 Secrets Manager에서 주입됨
- [ ] OpenTelemetry로 `predict.total` trace가 수집되고 5개 핵심 메트릭이 대시보드에 표시됨
- [ ] RDS PITR 5분, 자동 백업 7일이 활성화되어 있음
- [ ] ECS Deploy circuit breaker가 헬스체크 실패 시 자동 rollback 수행 (배포 리허설로 확인)
- [ ] MLflow Production stage 모델 교체 후 API restart로 5분 내 반영 가능
- [ ] 모든 관리자 endpoint는 별도 인증·IP allowlist로 보호됨
