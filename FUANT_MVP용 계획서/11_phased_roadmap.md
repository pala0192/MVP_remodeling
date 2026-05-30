# 11. Phase별 개발 로드맵

> **목적**: MVP 출시까지의 작업을 Phase로 나누어 의존성, 산출물, 인수 기준, 리스크를 정의한다. 본 문서는 일정·우선순위·게이트 관리의 단일 출처(SSoT)이다.
> **관련 문서**: 전 문서. 특히 03(Data), 04(ML), 05(LLM), 06(API), 09(DevOps), 10(Testing)

---

## 0. 전체 개요

### 0.1 Phase 구조
```
Phase 0  ─ 셋업 & 스캐폴딩      (1주)
Phase 1  ─ 데이터 파이프라인    (2주)
Phase 2  ─ ML 학습 & 검증       (2주)
Phase 3  ─ LLM 매크로 모듈      (1주)   ← Phase 2와 일부 병렬
Phase 4  ─ API 서빙 & 통합      (1.5주)
Phase 5  ─ 운영 인프라 & 배포    (1주)
Phase 6  ─ MVP 출시 & 안정화    (1주)
─────────────────────────────────────
        총 ≈ 8.5주 (1인 풀타임 기준)
```

> 인력이 2인 이상이면 Phase 2(ML)와 Phase 3(LLM)을 병렬로 진행해 약 1주 단축 가능. 본 로드맵은 보수적으로 직렬 가정.

### 0.2 Phase Gate 원칙
- 각 Phase 종료 시 **Exit Criteria**(인수 기준)를 모두 충족해야 다음 Phase로 진입.
- 충족 못 한 항목은 **Carry-over** 백로그로 명시하고, 의존성을 막지 않을 때만 carry-over 허용.
- ML/데이터 관련 게이트(특히 **leakage gate**)는 carry-over 불가. 무조건 통과해야 한다.

### 0.3 마일스톤 요약
| 마일스톤 | 시점 | 산출물 |
|---|---|---|
| **M0**: 코드베이스 부팅 | Phase 0 종료 | repo, CI, docker-compose, 빈 FastAPI 헬스체크 |
| **M1**: 학습 데이터셋 완성 | Phase 1 종료 | silver/training S3, 5종목 × 15년 + 거시 피처 |
| **M2**: 모델 등록 가능 | Phase 2 종료 | Short/Mid/Long XGBoost + Platt, MLflow Production stage |
| **M3**: LLM 매크로 응답 | Phase 3 종료 | macro_bias_score 정상 반환, 캐시/폴백 동작 |
| **M4**: API 통합 완료 | Phase 4 종료 | `/v1/predict` E2E 200 응답, decision/analysis 포함 |
| **M5**: prod 인프라 가동 | Phase 5 종료 | ECS prod 환경, 일별 배치 정상 동작 |
| **M6**: MVP 출시 | Phase 6 종료 | 외부 호출 가능, 모니터링/알람 활성화 |

---

## 1. Phase 0 — 셋업 & 스캐폴딩 (1주)

### 1.1 목표
개발에 필요한 최소 도구·인프라·코드 골격을 갖춘다.

### 1.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 0.1 | Git repo 생성, 브랜치 보호, CODEOWNERS | repo 설정 | — |
| 0.2 | `pyproject.toml` + `uv` 셋업, 02 문서 §2의 의존성 1차 설치 | `pyproject.toml`, `uv.lock` | — |
| 0.3 | `src/` 디렉토리 구조 (02 문서 §4) 생성 | 빈 모듈 + `__init__.py` | 0.2 |
| 0.4 | docker-compose (postgres, redis, minio, mlflow) | `docker-compose.yml`, `.env.example` | — |
| 0.5 | 빈 FastAPI 앱 + `/healthz`, `/readyz` | `src/api/main.py` | 0.3 |
| 0.6 | GitHub Actions CI: lint(ruff)/typecheck(mypy)/test(pytest) | `.github/workflows/ci.yml` | 0.5 |
| 0.7 | pre-commit hooks (ruff format, ruff check, mypy) | `.pre-commit-config.yaml` | 0.2 |
| 0.8 | alembic 초기 마이그레이션 (빈 스키마, 08 문서 §1 스키마 생성만) | `alembic/versions/0001_*.py` | 0.4 |
| 0.9 | 설정 로더 (`src/config.py`, pydantic-settings) | 02 문서 §6 변수 정의 | 0.3 |
| 0.10 | 로깅 셋업 (loguru, JSON sink) | `src/observability/logging.py` | 0.3 |

### 1.3 Exit Criteria
- [ ] `docker-compose up`으로 postgres/redis/minio/mlflow 가 모두 헬스
- [ ] `uv run uvicorn src.api.main:app` 후 `GET /healthz` 200
- [ ] PR 1건이 CI를 green으로 통과 (실패 코드 1건도 추가하여 red 확인)
- [ ] `alembic upgrade head` 성공 (5개 스키마 생성)
- [ ] `pre-commit run --all-files` 통과
- [ ] `.env.example`에 02 문서 §6의 모든 변수 포함

### 1.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| 로컬 mac M1/M2에서 xgboost arm64 wheel 이슈 | conda 보조 또는 도커로 우회. Linux/amd64 컨테이너로 표준화 |
| Anthropic API 키 발급 지연 | Phase 3 이전까지 mock으로 진행 가능. 미리 신청. |

---

## 2. Phase 1 — 데이터 파이프라인 (2주)

### 2.1 목표
5종목 × 15년 학습 데이터셋을 leakage 없이 빌드하고 S3 silver/training 레이어로 저장한다.

### 2.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 1.1 | pykrx 어댑터 (`src/data/ingest/krx.py`) | 5종목 OHLCV·거래대금 일별 수집 | Phase 0 |
| 1.2 | yfinance/FRED 어댑터 — NASDAQ, USD/KRW, 국고채30년 | 03 문서 §2 spec | 0 |
| 1.3 | KOSPI 변동성 계산 (rolling std of returns, 20일) | `src/data/derived/kospi_vol.py` | 1.2 |
| 1.4 | 옵션 데이터 어댑터 (nullable, MVP에서는 미입력 허용) | placeholder + flag | — |
| 1.5 | S3 레이어링 (`raw → bronze → silver → training`) | 03 문서 §3 prefix 규칙 | 0.4 |
| 1.6 | 피처 엔지니어링: RSI/MACD/ATR/거래량 회전율 등 (03 문서 §4) | `src/features/indicators.py` | 1.1 |
| 1.7 | NASDAQ T-1 shift 강제 (`shift(1)`) | 누수 차단 단위 테스트 포함 | 1.2 |
| 1.8 | 라벨 생성: `(holding_period, target_return)` × 종목별 forward return | `src/training/labels.py` | 1.1 |
| 1.9 | Walk-Forward split 빌더 (PURGE_DAYS=30) | 03 문서 §6 | 1.6, 1.8 |
| 1.10 | 데이터 품질 테스트 (10 문서 §8) | `tests/ml/test_data_quality.py` | 1.6 |
| 1.11 | 누수 단위 테스트 (10 문서 §3.1) | `tests/ml/test_no_leakage.py` | 1.9 |
| 1.12 | 배치 잡 멱등화 (`as_of_date` 입력) | `scripts/run_batch.py` | 1.1~1.6 |
| 1.13 | features.features_latest MERGE (08 문서 §3) | `scripts/refresh_features_latest.py` | 1.6 |

### 2.3 Exit Criteria
- [ ] 5종목 × (15년) × 영업일 ≈ 18,000행 silver 적재 완료
- [ ] (holding_period, target_return) 42개 조합 × 5종목 학습 라벨 생성 완료
- [ ] `test_no_leakage.py` 전부 통과 — forward 컬럼 없음, PURGE_DAYS ≥ 30, NASDAQ shift(1)
- [ ] `test_data_quality.py` 통과 — 중복/음수/RSI 범위/balance
- [ ] `features.features_latest` MERGE가 5종목에 대해 정상 동작
- [ ] 배치 잡이 멱등 (`as_of_date=2025-12-01`로 2회 실행 시 silver 동일)
- [ ] 양성 비율 < 0.5%인 조합 식별·로그·`EXCLUDED_COMBOS`에 등록

### 2.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| pykrx rate limit / 차단 | 종목별·날짜 chunk 분할, 캐싱, 야간 1회만 호출 |
| 극단 target_return(30%) × 짧은 기간(1일) 조합의 양성 0% | 학습 대상 제외 + API 에러 코드 `EXTREME_RETURN_NOT_SUPPORTED` |
| 거시 데이터 결측 | forward-fill + 결측 플래그 컬럼 |
| **leakage 잠재 위험** | 03 문서 §6 체크리스트 전부 자동화. PR 머지 차단 게이트. |

---

## 3. Phase 2 — ML 학습 & 검증 (2주)

### 3.1 목표
Short/Mid/Long 3개 XGBoost 분류기와 Platt scaling calibrator를 학습·검증하고 MLflow Registry에 등록한다.

### 3.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 2.1 | XGBoost config YAML 3종 (04 문서 §3) | `conf/models/{short,mid,long}.yaml` | Phase 1 |
| 2.2 | 학습 스크립트 (`scripts/train_model.py`) | walk-forward, MLflow logging | 2.1 |
| 2.3 | `scale_pos_weight` 자동 계산 (클래스 불균형 대응) | 04 문서 §4 | 2.2 |
| 2.4 | Platt scaling 학습·저장 (sklearn `CalibratedClassifierCV` 또는 직접) | `src/ml/calibration.py` | 2.2 |
| 2.5 | 메트릭 계산: precision/recall/F1/Brier/ECE | `src/ml/metrics.py` | 2.2 |
| 2.6 | **Leakage gate**: val_precision ≥ 0.97 → 등록 거부 | 04 문서 §6, 10 문서 §3.1.1 | 2.5 |
| 2.7 | MLflow Registry에 Short/Mid/Long 등록 (Staging) | `models:/<name>` URI | 2.2~2.6 |
| 2.8 | Calibration 품질 테스트 (10 문서 §3.3, ECE < 0.10) | `tests/ml/test_calibration_quality.py` | 2.4 |
| 2.9 | Walk-forward 안정성 테스트 (CV < 0.30) | `tests/ml/test_walk_forward.py` | 2.2 |
| 2.10 | Feature importance, SHAP 요약 (디버깅 보조) | MLflow artifact | 2.2 |
| 2.11 | 모델 로딩 유틸 (API에서 사용) | `src/ml/loader.py` (lazy + cache) | 2.7 |
| 2.12 | 재학습 배치 잡 등록 (주간 cron) | 09 문서 §3.2 | 2.2 |

### 3.3 Exit Criteria
- [ ] 3개 모델 모두 walk-forward 5 split 학습 완료, MLflow Run 기록됨
- [ ] 각 모델 val_precision **< 0.97** (게이트 통과)
- [ ] 각 모델 ECE < 0.10, Brier < base-rate baseline
- [ ] F1 CV(표준편차/평균) < 0.30
- [ ] Platt calibrator 학습되어 model artifact와 함께 저장
- [ ] MLflow Registry에 Short/Mid/Long이 **Production** stage로 promote (수동)
- [ ] `STOCK_CODE_MAP`, `FEATURE_COLUMNS`, `EXCLUDED_COMBOS` 코드에 반영
- [ ] 모델 로더가 5초 이내에 3개 모델 + calibrator 로드 가능

### 3.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| 양성 클래스 극단 부족(<0.5%) | `EXCLUDED_COMBOS`로 학습 제외 + API 차단 |
| Precision이 너무 높아 leakage 의심 | gate 자동 거부 → 데이터 파이프라인 재검토 |
| 캘리브레이션 부족 | isotonic regression으로 대체 검토 (Phase 2 carry-over 가능) |
| 모델 파일 용량 (XGBoost dump) | per-(period, return) sub-classifier 분리는 보류, 단일 multi-output 유지 |

---

## 4. Phase 3 — LLM 매크로 모듈 (1주)

### 4.1 목표
뉴스/매크로 입력에서 `macro_bias_score ∈ [-0.1, +0.1]`을 안정적으로 산출하는 모듈을 완성한다.

### 4.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 3.1 | Brave Search MCP 클라이언트 (`src/macro/brave_client.py`) | `BraveSearchMCP.search()` 래퍼, 에러 시 `[]` 폴백 | Phase 0 |
| 3.2 | `DisclosureItem` 모델 + 컨텍스트 빌더 (05 문서 §2.3) | `src/macro/context_builder.py` | 3.1 |
| 3.3 | base_prob band quantizer (5단계) | `src/macro/bands.py` | — |
| 3.4 | Jinja2 프롬프트 템플릿 `macro_v1.j2` (공시 섹션 포함) | 05 문서 §3 | — |
| 3.5 | Anthropic SDK 호출 클라이언트 (timeout, retry, 모델: `claude-sonnet-4-6`) | `src/macro/client.py` | — |
| 3.6 | 결과 JSON validator + clipping (05 문서 §5) | `src/macro/validator.py` | — |
| 3.7 | Redis 캐시 (TTL 3600s, key=공시 URL 해시+macro+band+...) | `src/macro/cache.py` | Phase 0 |
| 3.8 | 폴백: LLM 실패 시 `bias=0`, `fallback=true` 마킹 | 클라이언트에 통합 | 3.5, 3.6 |
| 3.9 | Brave Search 실패 폴백: `dart_disclosures=[]`로 LLM 호출 계속 | 3.1에 통합 | 3.1 |
| 3.10 | LLM consistency 테스트 (동일 공시 입력 stdev < 0.02) | 10 문서 §6.1 | 3.5 |
| 3.11 | 공시 snippet injection 방어 테스트 | 10 문서 §6.2 | 3.6 |
| 3.12 | Prompt 골든 스냅샷 테스트 | 10 문서 §6.3 | 3.4 |
| 3.13 | `BRAVE_API_KEY` Secrets Manager 등록 + ECS 주입 | 09 문서 §5 | Phase 0 |

### 4.3 Exit Criteria
- [ ] 5종목에 대해 Brave Search MCP 공시 조회 + LLM 호출 1회 성공 (real API)
- [ ] 동일 공시 입력 5회 호출 시 `macro_bias_score` 표준편차 < 0.02
- [ ] 범위 밖 값(예: 0.5)을 LLM이 반환해도 validator가 [-0.1, +0.1]로 clip
- [ ] 공시 snippet 내 instruction injection이 있어도 bias 범위 유지
- [ ] Brave Search 장애 시 `dart_disclosures=[]`로 폴백, LLM 호출 계속 진행 확인
- [ ] LLM 타임아웃/5xx 시 fallback 객체 반환, `fallback=true`
- [ ] Redis 캐시 hit 시 Brave Search + LLM 호출 0회 확인 (동일 키 두 번째 호출)
- [ ] `BRAVE_API_KEY`가 Secrets Manager에 등록되어 ECS Task에 주입됨

### 4.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| Anthropic API 장애 | `LLM_ENABLED=false` feature flag로 즉시 off, ML-only 응답 |
| Brave Search MCP 장애 | `dart_disclosures=[]`로 자동 폴백, LLM 호출 계속 (공시 없이 매크로 분석) |
| Brave Search snippet에 injection 포함 | 시스템 프롬프트 방어 + snippet 200자 truncate |
| temperature=0.2여도 변동 큼 | 입력 정규화(band quantization, 공시 URL 정렬) 강화 |
| 프롬프트 변경 시 회귀 | 골든 스냅샷 + diff 리뷰 필수 |
| Brave API 쿼터 초과 | Redis 캐시 TTL 3600s로 중복 호출 방지, 쿼터 알람 설정 |

---

## 5. Phase 4 — API 서빙 & 통합 (1.5주)

### 5.1 목표
`/v1/predict`가 ML + LLM 결과를 융합해 최종 응답을 반환하고, 모든 결정이 DB에 기록되도록 한다.

### 5.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 4.1 | Feature loader (Postgres `features_latest` + Redis 캐시) | `src/features/loader.py` | Phase 1 |
| 4.2 | Staleness 검사(24h) → `STALE_FEATURES` 503 | 06 문서 §4 | 4.1 |
| 4.3 | ML 추론 라우터 (holding_period → Short/Mid/Long 선택) | `src/ml/router.py` | Phase 2 |
| 4.4 | Calibrator 적용 → `base_probability` | 4.3에 포함 | 2.4 |
| 4.5 | Fusion 계층 (`final = clip(base + bias, 0, 1)`) | `src/fusion.py` | 4.4, Phase 3 |
| 4.6 | Decision router (0.25/0.40/0.70) | `src/decision.py` | 4.5 |
| 4.7 | `/v1/predict` 엔드포인트 (06 문서 §3 spec) | `src/api/routes/predict.py` | 4.1~4.6 |
| 4.8 | 입력 validation (Pydantic): stock_code, holding_period, target_return | 06 문서 §2 | 4.7 |
| 4.9 | 에러 코드 (06 문서 §4): INVALID_INPUT, EXTREME_RETURN_NOT_SUPPORTED, STALE_FEATURES, LLM_TIMEOUT(폴백 처리) | 4.7 | 4.7 |
| 4.10 | `/healthz`, `/readyz` (DB/Redis/모델 확인) | 4.7 | — |
| 4.11 | `/model/info`, `/stocks` 보조 엔드포인트 | 4.7 | — |
| 4.12 | `prediction_logs` 기록 (08 문서 §2) | `src/persistence/predictions.py` | 4.7 |
| 4.13 | Rate limit 60/min (간단 in-memory or redis-based) | `src/api/middleware/ratelimit.py` | — |
| 4.14 | API key 인증(`X-API-Key`) | `src/api/middleware/auth.py` | — |
| 4.15 | OpenAPI 스키마 검토·정리 | `/docs` 페이지 확인 | 4.7 |
| 4.16 | 통합 테스트 (10 문서 §4) | `tests/integration/*` | 4.7 |

### 5.3 Exit Criteria
- [ ] `POST /v1/predict`가 5종목 × 7 holding × 6 return 조합 중 임의 입력에 대해 200 응답
- [ ] 응답에 `base_probability`, `macro.macro_bias_score`, `final_probability`, `decision`, `analysis`, `model_version` 포함
- [ ] 잘못된 입력에 대해 06 문서 §4의 에러 코드 정확히 반환
- [ ] LLM 폴백 시 `final == base`, `macro.fallback == true`
- [ ] 모든 호출이 `prediction_logs`에 row 1건씩 저장됨
- [ ] 50회 호출 통합 테스트에서 p95 < 1500ms
- [ ] OpenAPI 스펙이 06 문서와 일치
- [ ] `/readyz`가 DB/Redis/모델 로드 모두 OK여야 200

### 5.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| LLM 호출이 p95를 끌어올림 | LLM 타임아웃 800ms, Redis 캐시 적극 활용, 비동기 처리 |
| `features_latest`가 비어 있음 | Phase 1의 refresh 잡이 우선 실행되도록 의존성 명시 |
| Decision 경계값 동률(예: 0.40) 처리 | 10 문서 §2.2 테스트로 명시 (≥ 0.40은 HOLD) |

---

## 6. Phase 5 — 운영 인프라 & 배포 (1주)

### 6.1 목표
prod 환경(ECS Fargate + RDS + ElastiCache + S3 + ALB)을 IaC로 구성하고 자동 배포 파이프라인을 가동한다.

### 6.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 5.1 | Terraform 모듈 (VPC, ECS, RDS, ElastiCache, S3, ALB, Route53) | `infra/terraform/` | — |
| 5.2 | Secrets Manager 시크릿 등록 (ANTHROPIC_API_KEY, DB pw 등) | 09 문서 §5 | 5.1 |
| 5.3 | Dockerfile 최적화, multi-stage, trivy 스캔 통과 | `Dockerfile` | Phase 4 |
| 5.4 | GitHub Actions `build.yml` (ECR push) | 09 문서 §4.2.2 | 5.3 |
| 5.5 | GitHub Actions `deploy.yml` (dev → staging → prod 게이트) | 09 문서 §4.2.3 | 5.4 |
| 5.6 | ECS Task Definition (API/배치) + service | 5.1에 포함 | 5.4 |
| 5.7 | RDS 마이그레이션 자동화 (배포 파이프라인 step) | 09 문서 §7.3 | 5.1 |
| 5.8 | EventBridge cron + Step Functions로 일별 배치 (09 문서 §3.1) | 8개 잡 스케줄 | Phase 1 |
| 5.9 | OpenTelemetry instrumentation + Datadog/CloudWatch 연결 | 09 문서 §6 | — |
| 5.10 | 알람 설정: 5xx 비율, p95, batch 실패, staleness | 09 문서 §6.2 | 5.9 |
| 5.11 | Slack webhook 연동 (`#ml-alerts`, `#deploys`, `#ml-metrics`) | — | 5.10 |
| 5.12 | MLflow tracking server prod 가동 (별도 ECS service, RDS 백엔드) | 09 문서 §1.2 | 5.1 |
| 5.13 | E2E smoke 테스트 (10 문서 §5) prod 배포 후 자동 실행 | `tests/e2e/*` | 5.5 |
| 5.14 | Runbook 초안 6종 작성 (09 문서 §11) | `docs/runbook/*.md` | — |

### 6.3 Exit Criteria
- [ ] Terraform `apply`로 prod 인프라 0→1 구축 완료
- [ ] `develop` 머지 → dev 자동 배포 → `/healthz` 200
- [ ] `main` 머지 + manual approve → prod 배포 → E2E smoke 통과
- [ ] 일별 배치 8개 잡이 EventBridge 스케줄로 18:30 KST까지 완료 (2일 연속)
- [ ] CloudWatch/Datadog 대시보드에 5개 핵심 메트릭(09 §6.2) 표시
- [ ] 5xx 비율 알람을 인위적으로 발생시켜 Slack 알림 도착 확인
- [ ] Secrets는 코드/이미지에 평문 없음 (`grep -r "sk-ant-"` 0건)
- [ ] Runbook 6종 초안 작성 완료, on-call 1인이 1건 시나리오 수행 가능
- [ ] RDS PITR(5분), 자동 백업(7일) 활성
- [ ] Deploy circuit breaker로 헬스체크 실패 시 자동 rollback 확인

### 6.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| Terraform state 충돌 | S3 + DynamoDB lock 백엔드 + CI에서만 apply |
| 첫 prod 배포 시 환경변수 누락 | `.env.example` ↔ Secrets Manager ↔ task definition 매핑 체크리스트 |
| 배치 잡 시간대 혼동 | 모든 cron을 KST 명시 + UTC 변환 코멘트 (EventBridge는 UTC 사용) |
| Datadog 비용 폭증 | prod 1% 샘플링, 메트릭 카디널리티 제한 |

---

## 7. Phase 6 — MVP 출시 & 안정화 (1주)

### 7.1 목표
실제 사용자(내부 베타)에게 API를 노출하고 7일간 안정화·관찰한다.

### 7.2 작업 항목
| # | 작업 | 산출물 | 의존 |
|---|---|---|---|
| 6.1 | 내부 베타 사용자 API key 발급 (3~5개) | Secrets Manager | Phase 5 |
| 6.2 | 사용자 문서 작성 (06 문서를 사용자 친화형으로 발췌) | `docs/user/api_guide.md` | — |
| 6.3 | `compute_daily_metrics` 배치로 일별 prediction 분포 집계 | 09 §3.1 | Phase 5 |
| 6.4 | 실현 라벨 백필 잡으로 30일 rolling precision 추적 | 08 문서 §4 | Phase 1 |
| 6.5 | 백테스트 vs 실현 메트릭 drift 알람 (gap > 0.10) | 10 문서 §9 | 6.4 |
| 6.6 | 7일 일일 점검: latency, error rate, decision 분포, staleness | 운영 일지 | 6.1 |
| 6.7 | 알려진 이슈 트리아지, P0/P1 핫픽스 | — | 6.6 |
| 6.8 | Phase 2 carry-over 항목 처리 (있을 경우) | 백로그 정리 | — |
| 6.9 | Retro: 무엇이 잘됐고/막혔는지 회고 + Phase 7 백로그 | 회고 문서 | 6.6 |

### 7.3 Exit Criteria
- [ ] 내부 베타 사용자 1명 이상이 실제로 API를 호출하고 의미 있는 응답 수신
- [ ] 7일 연속 일별 배치 SLA(18:30 KST) 준수
- [ ] 7일 평균 p95 < 1500ms, 5xx 비율 < 0.5%
- [ ] 실현 라벨이 만기 도래한 prediction의 ≥ 95%에 대해 백필 완료
- [ ] 30일 rolling precision이 백테스트 대비 갭 < 0.10
- [ ] P0 이슈 0건, P1 이슈는 1주 내 마감 계획 수립
- [ ] Retro 문서 작성, Phase 7+ 백로그 우선순위 정렬

### 7.4 리스크 / 카운터액션
| 리스크 | 카운터 |
|---|---|
| 베타 사용자 응답 분포가 IMPOSSIBLE/STOP에 편중 | threshold 튜닝(GO 0.65 시뮬레이션) 또는 calibration 재학습 |
| 실현 precision이 백테스트보다 크게 낮음 | leakage 재점검 + walk-forward 윈도우 재설계 |
| LLM 비용 예상 초과 | Redis TTL 연장(6h), band 단순화(5→3단계) 검토 |

---

## 8. Phase 7+ (포스트 MVP 백로그)

MVP 이후 우선순위가 높은 항목을 미리 적재. **본 로드맵의 인수 기준에는 포함되지 않는다.**

| 우선 | 항목 | 비고 |
|---|---|---|
| P1 | 종목 확대 (5 → 20) | 학습 파이프라인 재사용, 멀티 종목 fit 자동화 |
| P1 | Shadow/Canary 모델 배포 | 09 문서 §7.2 |
| P1 | Prefect 2 도입으로 배치 가시화 | 09 문서 §3.4 |
| P2 | 옵션 데이터 정식 통합 (Implied vol, Put/Call ratio) | 03 문서 §4의 nullable 컬럼 활성화 |
| P2 | JWT/OAuth2 인증, 사용자 quota 관리 | API key → Cognito |
| P2 | Multi-AZ RDS, cross-region replica | DR RTO/RPO 향상 |
| P3 | LLM 모델 비교 (Sonnet vs Opus) A/B | macro 정확도 평가 |
| P3 | 사용자 피드백 루프(실현 결과 ↔ 모델 튜닝) | RLHF 식 접근 보류 |

---

## 9. 의존성 시각화

```
Phase 0 ──┬──> Phase 1 ──┬──> Phase 2 ──┐
          │              │              ├──> Phase 4 ──> Phase 5 ──> Phase 6
          └──────────────┴──> Phase 3 ──┘
                       (병렬 가능)
```

- **Phase 4**는 Phase 2 (ML 모델 등록) + Phase 3 (LLM 모듈) 모두에 의존.
- **Phase 5** 인프라 작업의 Terraform 골격은 Phase 0~1과 병렬로 시작 가능 (인력 여유 시).
- **Phase 6** 출시 게이트는 Phase 5 인프라 완료가 hard prerequisite.

---

## 10. 통합 인수 기준 (MVP Definition of Done)

다음을 모두 충족해야 MVP 출시 종료 선언:

### 데이터 & ML
- [ ] 5종목 × 15년 silver 데이터셋 적재, 데이터 품질·누수 테스트 통과
- [ ] Short/Mid/Long 3개 모델이 MLflow Production stage
- [ ] 각 모델 val_precision < 0.97, ECE < 0.10, F1 CV < 0.30
- [ ] `EXCLUDED_COMBOS` 명시, 극단 조합은 API에서 차단

### LLM
- [ ] `macro_bias_score`가 [-0.1, +0.1]에 100% 수렴 (clip 검증)
- [ ] 동일 입력 5회 stdev < 0.02
- [ ] LLM 실패 시 자동 fallback, `fallback=true` 응답
- [ ] Redis 캐시 hit rate ≥ 30% (배포 후 7일 측정)

### API
- [ ] `POST /v1/predict` 200 응답, 06 문서 §3 스키마 일치
- [ ] 모든 에러 코드 정확히 반환
- [ ] p95 < 1500ms, 5xx < 0.5%
- [ ] `prediction_logs`에 100% 기록

### 운영
- [ ] 일별 배치 8개 잡이 18:30 KST SLA 준수 (7일 연속)
- [ ] CloudWatch/Datadog 대시보드 + 알람 활성
- [ ] Secrets는 Secrets Manager에서만 주입
- [ ] Runbook 6종 작성, on-call 인수인계 완료

### 검증
- [ ] CI green, coverage ≥ 80%, 핵심 모듈 ≥ 95%
- [ ] E2E smoke가 prod 배포 후 자동 실행되어 통과
- [ ] 실현 라벨 vs 백테스트 메트릭 갭 < 0.10 (30일 rolling)

---

## 11. 일정 요약 (Gantt, 1인 풀타임 기준)

```
주차:        1   2   3   4   5   6   7   8   9
Phase 0:    ██
Phase 1:        ████████
Phase 2:                ████████
Phase 3:                    ████          (Phase 2와 일부 병렬)
Phase 4:                            ██████
Phase 5:                                    ████
Phase 6:                                        ████
```

> 2인 풀타임: Phase 2와 Phase 3 완전 병렬 → 약 7.5주.
> 3인 이상: Phase 5 인프라를 Phase 1~2와 병렬 → 약 6.5주.

---

## 12. 변경 관리

- 본 로드맵 변경 시 PR로 수정하고 영향받는 다른 문서(00 index, 09 DevOps 등) 동시 업데이트.
- Phase Gate 미통과 carry-over 발생 시 본 문서 §1.2의 carry-over 원칙에 따라 명시적으로 기록.
- 일정 변경(±1주 이상)은 stakeholder 공지 + 회의록 첨부.
