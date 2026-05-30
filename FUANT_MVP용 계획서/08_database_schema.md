# 08. 데이터베이스 스키마 설계서

> PostgreSQL 15.x 기준. S3 Parquet은 별도 (03 문서의 데이터 레이크 레이어 참고).  
> 본 문서는 **운영 RDB**의 스키마만 다룬다.

---

## 1. 데이터베이스 분할 원칙

| 저장소 | 용도 | 보유 기간 |
|--------|------|-----------|
| **PostgreSQL** | 실시간 인퍼런스용 (features_latest, predictions, news_recent) | 운영 hot 데이터 |
| **S3 (Parquet)** | 전체 historical (bronze, silver), 모델 학습용 | 무한 (cold) |
| **Redis** | 캐시 (LLM macro 결과, rate limit 카운터) | TTL |
| **MLflow Tracking DB** | 실험 메타데이터 (별도 PostgreSQL 또는 SQLite) | 별도 |

→ 운영 PostgreSQL은 가능한 한 가볍게 유지. 학습 데이터는 절대 운영 DB로 옮기지 않는다.

---

## 2. 스키마 (Schema) 분리

```sql
CREATE SCHEMA features;
CREATE SCHEMA predictions;
CREATE SCHEMA audit;
```

| 스키마 | 테이블 |
|--------|--------|
| `features` | `features_latest`, `feature_metadata` |
| `predictions` | `prediction_logs` |
| `audit` | `model_promotions`, `batch_runs` |

---

## 3. 테이블 정의

### 3.1 `features.features_latest`

추론 시 종목당 최신 feature row 1행만 보관.

```sql
CREATE TABLE features.features_latest (
    stock_code        VARCHAR(6)         PRIMARY KEY,
    as_of_date        DATE               NOT NULL,
    -- === 기술지표 ===
    rsi_14            DOUBLE PRECISION,
    macd              DOUBLE PRECISION,
    macd_signal       DOUBLE PRECISION,
    macd_hist         DOUBLE PRECISION,
    atr_14            DOUBLE PRECISION,
    -- === 거래 ===
    volume            BIGINT,
    value             DOUBLE PRECISION,
    volume_z20        DOUBLE PRECISION,
    value_z20         DOUBLE PRECISION,
    close_minus_open  DOUBLE PRECISION,
    intraday_return   DOUBLE PRECISION,
    -- === 가격 dynamics ===
    close             DOUBLE PRECISION,
    adj_close         DOUBLE PRECISION,
    ret_1d            DOUBLE PRECISION,
    ret_5d            DOUBLE PRECISION,
    ret_20d           DOUBLE PRECISION,
    vol_20d           DOUBLE PRECISION,
    -- === 옵션 (nullable) ===
    option_atm_iv         DOUBLE PRECISION,
    option_volume         BIGINT,
    option_open_interest  BIGINT,
    has_option            SMALLINT       NOT NULL DEFAULT 0,
    -- === 시장 regime ===
    kospi_volatility       DOUBLE PRECISION  NOT NULL,
    kr_gov_30y_level       DOUBLE PRECISION  NOT NULL,
    kr_gov_30y_chg_1d      DOUBLE PRECISION  NOT NULL,
    kr_gov_30y_chg_5d      DOUBLE PRECISION  NOT NULL,
    usdkrw_level           DOUBLE PRECISION  NOT NULL,
    usdkrw_ret_1d          DOUBLE PRECISION  NOT NULL,
    usdkrw_ret_5d          DOUBLE PRECISION  NOT NULL,
    nasdaq_ret_1d          DOUBLE PRECISION  NOT NULL,
    nasdaq_ret_5d          DOUBLE PRECISION  NOT NULL,
    nasdaq_ret_20d         DOUBLE PRECISION  NOT NULL,
    -- === 메타 ===
    feature_version    VARCHAR(20)        NOT NULL,
    refreshed_at       TIMESTAMPTZ        NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_features_latest_as_of ON features.features_latest(as_of_date);
COMMENT ON TABLE features.features_latest IS '추론용 종목별 최신 feature snapshot. 일배치로 매일 18:00 KST 갱신.';
```

**갱신 정책**: `pipelines/features/build.py` 완료 후 silver의 최신 row를 INSERT ... ON CONFLICT (stock_code) DO UPDATE.

---

### 3.2 `features.feature_metadata`

```sql
CREATE TABLE features.feature_metadata (
    feature_version    VARCHAR(20)        PRIMARY KEY,
    columns            JSONB              NOT NULL,    -- ["rsi_14", ...]
    created_at         TIMESTAMPTZ        NOT NULL DEFAULT NOW(),
    description        TEXT
);
```

학습 시점의 컬럼 리스트를 보존하여, 미래의 스키마 변경과 모델 버전을 매칭.

---

### 3.3 `predictions.prediction_logs`

추론 요청/응답 전체 로깅. (실현 여부 백필 → 운영 monitoring에 사용)

```sql
CREATE TABLE predictions.prediction_logs (
    id                  BIGSERIAL          PRIMARY KEY,
    correlation_id      UUID               NOT NULL,
    requested_at        TIMESTAMPTZ        NOT NULL DEFAULT NOW(),
    -- === 입력 ===
    stock_code          VARCHAR(6)         NOT NULL,
    target_return       SMALLINT           NOT NULL,    -- % (3,5,7,10,15,30)
    holding_period      SMALLINT           NOT NULL,    -- 영업일
    -- === ML 결과 ===
    base_probability    DOUBLE PRECISION   NOT NULL,
    ml_model_name       VARCHAR(50)        NOT NULL,
    ml_model_version    VARCHAR(20)        NOT NULL,
    feature_as_of_date  DATE               NOT NULL,
    feature_version     VARCHAR(20)        NOT NULL,
    -- === LLM 결과 ===
    macro_bias_score    DOUBLE PRECISION   NOT NULL,
    macro_confidence    DOUBLE PRECISION   NOT NULL,
    macro_was_clipped   BOOLEAN            NOT NULL DEFAULT FALSE,
    macro_fallback      BOOLEAN            NOT NULL DEFAULT FALSE,
    macro_cache_hit     BOOLEAN            NOT NULL DEFAULT FALSE,
    llm_model           VARCHAR(50)        NOT NULL,
    prompt_version      VARCHAR(20)        NOT NULL,
    -- === Fusion ===
    final_probability   DOUBLE PRECISION   NOT NULL,
    decision            VARCHAR(10)        NOT NULL,    -- 'GO','HOLD','STOP','IMPOSSIBLE'
    -- === 운영 ===
    latency_ml_ms       INTEGER            NOT NULL,
    latency_macro_ms    INTEGER            NOT NULL,
    latency_total_ms    INTEGER            NOT NULL,
    -- === 실현 여부 백필 (NULL = 아직 미관측) ===
    realized_label      SMALLINT           NULL,        -- 0/1
    realized_at         TIMESTAMPTZ        NULL,
    realized_close      DOUBLE PRECISION   NULL,
    -- 인덱스용
    request_date        DATE               GENERATED ALWAYS AS ((requested_at AT TIME ZONE 'Asia/Seoul')::date) STORED
);

CREATE INDEX idx_pred_request_date ON predictions.prediction_logs(request_date);
CREATE INDEX idx_pred_stock ON predictions.prediction_logs(stock_code, request_date);
CREATE INDEX idx_pred_realized_pending ON predictions.prediction_logs(request_date) 
    WHERE realized_label IS NULL;
COMMENT ON TABLE predictions.prediction_logs IS '모든 /predict 요청을 로깅. 실현 여부는 일배치로 백필됨.';
```

**백필 잡 의사코드**:
```python
# scripts/backfill_realized_labels.py (일배치)
# 오늘 - holding_period 영업일에 요청된 prediction들의 실현 여부 채우기
def run(today: date):
    pending = db.query(PredictionLog).filter(
        PredictionLog.realized_label.is_(None),
        PredictionLog.request_date <= business_days_subtract(today, max(HOLDING_PERIODS))
    )
    for p in pending:
        end_date = business_days_add(p.request_date, p.holding_period)
        if end_date > today: continue
        end_close = get_close(p.stock_code, end_date)
        start_close = get_close(p.stock_code, p.request_date)
        if end_close is None or start_close is None: continue
        realized_return = end_close / start_close - 1
        p.realized_label = int(realized_return >= p.target_return / 100)
        p.realized_close = end_close
        p.realized_at = datetime.now(tz=KST)
    db.commit()
```

---

### 3.4 공시 데이터 저장 정책

**`news` 스키마 및 `news_recent` 테이블은 사용하지 않는다.**

공시 분석은 **Brave Search MCP on-demand 조회** 방식으로 전환됨 (03 문서 §1.4 참조). 조회 결과 원문은 DB에 저장하지 않으며, LLM이 생성한 분석 결과(`macro_bias_score`, `analysis`)만 `predictions.prediction_logs`에 기록한다.

| 항목 | 결정 |
|------|------|
| 공시 원문 저장 | ❌ 미저장 (저작권, 저장 부담 제거) |
| 공시 URL 저장 | ❌ 미저장 (Redis 캐시 키에만 활용, TTL 3600s) |
| LLM 분석 결과 | ✅ `prediction_logs.macro_*` 컬럼에 기록 |
| 장기 공시 이력 | ❌ 미보관 (필요 시 DART OpenAPI 직접 조회) |

> 향후 공시 이력 분석이 필요해지면 `audit.disclosure_snapshots` 테이블을 신설하고 URL + 제목만 저장하는 방식으로 확장 가능. MVP에서는 불필요.

---

### 3.5 `audit.model_promotions`

모델 prod 승격 이력.

```sql
CREATE TABLE audit.model_promotions (
    id                  BIGSERIAL          PRIMARY KEY,
    model_name          VARCHAR(50)        NOT NULL,    -- 'xgb_short' 등
    model_version       VARCHAR(20)        NOT NULL,
    from_stage          VARCHAR(20),
    to_stage            VARCHAR(20)        NOT NULL,
    promoted_by         VARCHAR(80)        NOT NULL,    -- 사용자/시스템
    promoted_at         TIMESTAMPTZ        NOT NULL DEFAULT NOW(),
    cv_metrics          JSONB,                          -- {"mean_f1": 0.34, ...}
    notes               TEXT
);
```

---

### 3.6 `audit.batch_runs`

배치 잡 실행 이력 (SLA monitoring).

```sql
CREATE TABLE audit.batch_runs (
    id                  BIGSERIAL          PRIMARY KEY,
    job_name            VARCHAR(80)        NOT NULL,    -- 'ingest_prices', 'build_features' 등
    started_at          TIMESTAMPTZ        NOT NULL,
    ended_at            TIMESTAMPTZ,
    status              VARCHAR(20)        NOT NULL,    -- 'running','success','failed','warning'
    rows_processed      BIGINT,
    error_message       TEXT,
    metadata            JSONB
);

CREATE INDEX idx_batch_runs_job ON audit.batch_runs(job_name, started_at DESC);
```

---

## 4. 외부 키 / 무결성

본 MVP에서는 외부 키를 도입하지 않는다 (테이블 간 cross-schema FK가 운영을 복잡하게 만들고, prediction_logs의 model_version 같은 항목은 자유 텍스트 — MLflow가 진실의 원천).

대신:
- `prediction_logs.stock_code`는 애플리케이션 단에서 enum 검증
- `prediction_logs.ml_model_version`은 MLflow Registry 진실 (DB에는 snapshot)

---

## 5. 인덱스 / 파티셔닝

### 5.1 `prediction_logs` 파티셔닝 (운영 6개월 후 검토)

월 단위 PARTITION BY RANGE (`request_date`). MVP에서는 도입 보류 (예상 row < 1M/년).

### 5.2 자주 사용되는 쿼리 패턴
```sql
-- /predict의 ML 단계: features_latest에서 1 row
SELECT * FROM features.features_latest WHERE stock_code = $1;
-- → PK 조회, O(1)

-- 운영 대시보드: 일별 예측 분포
SELECT request_date, decision, COUNT(*) 
FROM predictions.prediction_logs 
WHERE request_date >= CURRENT_DATE - 30
GROUP BY request_date, decision;
-- → idx_pred_request_date
```

> LLM macro 모듈의 공시 조회는 Brave Search MCP 호출로 처리하므로 DB 쿼리 없음.

---

## 6. 마이그레이션 (Alembic)

```bash
alembic init migrations
alembic revision --autogenerate -m "init schema"
alembic upgrade head
```

**규칙**:
- 운영 환경 마이그레이션은 **항상 backwards-compatible** (additive)
- 컬럼 제거는 2-step (rename + 다음 릴리즈에서 삭제)
- `features_latest` 스키마 변경 시 `feature_metadata`에 새 row 추가

---

## 7. 백업 / DR

| 데이터 | 백업 정책 |
|--------|-----------|
| `features.features_latest` | 매일 갱신되므로 1주 보존 백업으로 충분 |
| `predictions.prediction_logs` | **장기 보존** (운영 분석 자산). 일별 S3 dump |
| `audit.*` | 백업 7년 보존 (감사용) |
| S3 (raw/bronze/silver) | versioning + cross-region replication |

> 공시 원문은 DB에 저장하지 않으므로 별도 백업 정책 불필요.

---

## 8. 운영 권장 사항

### 8.1 vacuum / 통계
- `prediction_logs`는 INSERT-heavy → autovacuum 적극 유지
- `features_latest`는 5 rows뿐 → analyze 주기적 실행 불필요

### 8.2 connection pool
- FastAPI 워커당 pool: min 2, max 10
- 배치 워커는 별도 pool

### 8.3 권한
- `app_api` 사용자: features.features_latest SELECT, predictions.prediction_logs INSERT/SELECT/UPDATE(realized_*) 권한
- `app_batch` 사용자: features/predictions/audit 스키마 ALL
- `app_readonly`: 모든 스키마 SELECT (분석가용)

---

## 9. ORM (SQLAlchemy) 매핑 예시

```python
# data_models/features.py
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Date, Float, Integer, BigInteger, SmallInteger, DateTime
import datetime as dt

class Base(DeclarativeBase): ...

class FeaturesLatest(Base):
    __tablename__ = "features_latest"
    __table_args__ = {"schema": "features"}
    
    stock_code: Mapped[str] = mapped_column(String(6), primary_key=True)
    as_of_date: Mapped[dt.date] = mapped_column(Date, nullable=False)
    
    rsi_14: Mapped[float | None] = mapped_column(Float)
    macd: Mapped[float | None] = mapped_column(Float)
    # ... (생략)
    kospi_volatility: Mapped[float] = mapped_column(Float, nullable=False)
    
    has_option: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    option_atm_iv: Mapped[float | None] = mapped_column(Float)
    
    feature_version: Mapped[str] = mapped_column(String(20), nullable=False)
    refreshed_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
```

---

## 10. 인수 기준

- [ ] Alembic 마이그레이션이 깨끗하게 실행 (`alembic upgrade head`)
- [ ] 모든 PK / index 생성 확인
- [ ] `features_latest`가 일배치로 5종목 모두 갱신
- [ ] `prediction_logs`에 모든 요청이 기록되며 응답시간 영향 < 5ms
- [ ] 백필 잡이 30일 전 prediction의 `realized_label`을 채움
- [ ] 권한 분리(`app_api`, `app_batch`, `app_readonly`) 동작
- [ ] `news` 스키마 및 테이블이 존재하지 않음 (Brave Search on-demand 방식으로 전환 완료)
