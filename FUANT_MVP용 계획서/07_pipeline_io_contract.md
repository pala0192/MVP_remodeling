# 07. 파이프라인 I/O 계약서 (Input/Output Contract per Stage)

> PRD 15장(STEP 1~8)을 **각 단계의 입력/출력 타입과 단위, 시점**까지 결정론적으로 정의한 문서.  
> 본 문서는 **모듈 간 충돌 / 단위 혼동 / 시점 누설을 막기 위한 최후의 명세**다.

---

## 0. 표기 규약

- 모든 시각은 **KST**, ISO8601 (예: `2026-05-15T16:30:00+09:00`)
- 모든 날짜는 **영업일 기준**
- 모든 수익률은 **비율(decimal)** 사용 — `0.10` = +10%
  - **예외**: 사용자 input `target_return`은 **integer(%)** — API 경계에서만 사용. 내부로 들어오는 즉시 `/100`으로 변환하여 비율로 통일.
- 모든 가격은 **원(KRW)**. macro 가격 데이터는 source 단위 유지(`usdkrw`는 원/달러)
- `as_of_date`는 "이 데이터가 알려진 최신 시점"

---

## 1. 파이프라인 전체 (배치 + 인퍼런스)

```
[BATCH]                                        [INFERENCE]
STEP 1  데이터 수집                            STEP 6  실시간 Inference (ML)
STEP 2  Feature Engineering                    STEP 7  LLM Macro 분석
STEP 3  Label 생성                             STEP 8  최종 결과 생성
STEP 4  모델 학습
STEP 5  Walk-Forward Validation
```

---

## 2. STEP 1: 데이터 수집 (Ingestion)

### 2.1 STEP 1A — Prices

| 항목 | 내용 |
|------|------|
| **입력** | 5개 종목코드, [start_date, end_date] (KST) |
| **외부 의존** | `pykrx` API (또는 fallback) |
| **출력** | `bronze.prices` 테이블 / `s3://.../bronze/prices.parquet` |
| **시점 보장** | end_date의 데이터는 그 날 16:30 KST 이후에만 사용 가능 |
| **재실행 정책** | idempotent (PK = `(date, stock_code)` upsert) |

**출력 스키마**:
```
date           : DATE                 (KST)
stock_code     : VARCHAR(6)           ("373220" 등)
open           : DOUBLE  (원)
high           : DOUBLE  (원)
low            : DOUBLE  (원)
close          : DOUBLE  (원)
volume         : BIGINT  (주)
value          : DOUBLE  (원)
adj_close      : DOUBLE  (원, 분할/배당 조정 종가)
ingested_at    : TIMESTAMP
```

**무결성 조건**:
- `high >= max(open, close, low)`
- `low  <= min(open, close, high)`
- `volume >= 0`
- 단일 (date, stock_code)당 1행

### 2.2 STEP 1B — Macro

| 항목 | 내용 |
|------|------|
| **입력** | series 식별자 set (`kr_gov_30y`, `usdkrw`, `nasdaq`, `kospi`, `vkospi`(optional)), [start_date, end_date] |
| **외부 의존** | FRED / 한국은행 ECOS / yfinance |
| **출력** | `bronze.macro` (long format) |
| **시점 보장** | 미국 시장 데이터는 t일자 종가가 t+1일 09:30 KST 시점에야 안정적으로 확보됨 → feature 빌드 시 lag=1 적용 (§3.2 참조) |

**출력 스키마**: `(date, series_id, value, ingested_at)` ; PK `(date, series_id)`

### 2.3 STEP 1C — Options (nullable)

| 항목 | 내용 |
|------|------|
| **출력** | `bronze.options` |
| **결측 정책** | 옵션 미상장 종목은 row 자체 미생성. silver join 시 LEFT JOIN으로 NaN |

**출력 스키마**: `(date, stock_code, option_atm_iv, option_volume, option_open_interest, ingested_at)`

### 2.4 STEP 1D — 공시 조회 (Brave Search MCP, on-demand)

| 항목 | 내용 |
|------|------|
| **입력** | 종목명, `as_of_date` (기준일) |
| **외부 의존** | Brave Search MCP (`brave_web_search` 도구) |
| **출력** | `list[DisclosureItem]` — 메모리 내 객체. DB 미저장. |
| **호출 시점** | 배치 잡 아님. `/v1/predict` 요청 처리 중 STEP 7(LLM Macro) 직전 on-demand 실행 |
| **시점 보장** | 쿼리에 `as_of_date` 명시, 프롬프트에 "이 날짜 이전 공개 정보만 분석" 지시 |
| **실패 정책** | Brave Search 오류 시 `[]`로 폴백, STEP 7은 공시 없이 계속 진행 |

**출력 스키마 (메모리)**:
```
title    : str   (공시 제목)
snippet  : str   (Brave 반환 요약, 최대 200자 truncate)
url      : str   (DART / KIND 원문 링크)
```

**무결성 조건**:
- snippet은 200자 초과 시 잘라서 프롬프트에 전달 (token 비용 + injection 방어)
- DB에 저장하지 않으므로 PK / index / 보존 정책 없음
- 캐시: Redis에 `disclosure_urls` 해시로 TTL 3600s 보관 (LLM 결과 캐시의 일부)

---

## 3. STEP 2: Feature Engineering

### 3.1 STEP 2A — Stock Features (per stock × date)

| 항목 | 내용 |
|------|------|
| **입력** | `bronze.prices` (1종목, 시간순 정렬) |
| **함수** | `compute_stock_features(df)` (03 문서 §4.1) |
| **출력** | `silver.stock_features` |

**Leakage 제약**:
- 모든 rolling은 과거만 사용. `pandas.rolling(window=N)`은 default가 right-closed → 안전.
- 어떤 컬럼도 `shift(-k)`를 적용해선 안 됨 (label은 별도 단계).

### 3.2 STEP 2B — Market Features

| 항목 | 내용 |
|------|------|
| **입력** | `bronze.macro` (모든 series, [start, end+1]) |
| **함수** | `compute_market_features(macro_df)` |
| **출력** | `silver.market_features` (KRX 영업일 기준 reindex) |

**Lag 정책**:
- `nasdaq_*`: 시점 t의 KRX 장에서 알 수 있는 NASDAQ 종가는 **t-1**의 종가. → `nasdaq_close.shift(1)` 후 변화율 계산.
- `usdkrw`: KRX와 동일 시간대 → lag 없음.
- `kr_gov_30y`: KRX와 동일 시간대 → lag 없음.

```python
def compute_market_features(macro_df):
    m = macro_df.copy()
    # NASDAQ은 1일 lag (KRX 입장에서 직전 close)
    m["nasdaq"] = m["nasdaq"].shift(1)
    # 이후 ret_1d/5d/20d 계산
    ...
```

### 3.3 STEP 2C — Joined Features

| 항목 | 내용 |
|------|------|
| **입력** | `silver.stock_features`, `silver.market_features`, `bronze.options` (LEFT JOIN) |
| **출력** | `silver.joined_features` (PK `(date, stock_code)`) |

**Schema**: 03 문서 §4.4 참조 (28 feature + meta)

**무결성 검증** (배치 후 자동):
- 종목 5개 × 영업일 = expected row 수와 실제 비교
- regime 컬럼 null 0
- 옵션 컬럼은 null 허용

---

## 4. STEP 3: Label 생성 → training_rows

| 항목 | 내용 |
|------|------|
| **입력** | `silver.joined_features` (전체 기간) |
| **함수** | `build_training_rows(silver_df)` (03 문서 §5.2) |
| **출력** | `training/training_rows.parquet` |

**Output schema (long format)**:
```
date              DATE
stock_code        VARCHAR(6)
... (silver의 28 feature 모두 그대로) ...
holding_period    INT8   ∈ {1,3,5,7,14,21,30}
target_return     FLOAT  (% 단위 유지: 3, 5, 7, 10, 15, 30)
forward_return    FLOAT  (학습 X에서 제외할 것)
label             INT8   ∈ {0, 1}
```

**시점 누설 제약**:
- `label`은 `close[t+h] / close[t] - 1 >= r/100`로 계산. 이 계산식이 **shift(-h)를 사용하는 유일한 곳**.
- 학습 시 `(date + holding_period 영업일) > train_end_date`인 row는 train에서 자동 제거 (purge, 04 문서 §6.1)

**누락 정책**:
- 마지막 `max(holding_period)=30` 영업일은 label NA → dropna로 학습에서 제외

---

## 5. STEP 4-5: 학습 + Walk-Forward Validation

> 상세는 `04_ml_engineering.md` 참조. 본 문서는 I/O 계약만.

### 5.1 입력
- `training/training_rows.parquet`
- `training/configs/{short,mid,long}.yaml`

### 5.2 출력
- MLflow Run 1건 per 모델 with:
  - XGBoost model artifact
  - Platt calibrator (joblib)
  - `feature_list.json` (정확한 컬럼 순서)
  - `dropped_combos.json`
  - metric set
- Model Registry에 `xgb_{short,mid,long}_v{N}` 등록 (stage: Staging)

### 5.3 학습 X 컬럼 명시 계약

```python
# 학습/추론 둘 다 정확히 같은 컬럼 순서 사용
FEATURE_COLUMNS = [
    # === numeric (29) ===
    "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14",
    "volume_z20", "value_z20", "close_minus_open", "intraday_return",
    "ret_1d", "ret_5d", "ret_20d", "vol_20d",
    "option_atm_iv", "option_volume", "option_open_interest",
    "kospi_volatility",
    "kr_gov_30y_level", "kr_gov_30y_chg_1d", "kr_gov_30y_chg_5d",
    "usdkrw_level", "usdkrw_ret_1d", "usdkrw_ret_5d",
    "nasdaq_ret_1d", "nasdaq_ret_5d", "nasdaq_ret_20d",
    "holding_period", "target_return",
    # === categorical (2) ===
    "stock_code",      # label-encoded numeric 0~4
    "has_option",      # 0/1
]
assert len(FEATURE_COLUMNS) == 29  # 학습/추론에서 동일 검증
```

> 학습/추론에서 이 리스트의 **순서가 다르면** XGBoost 결과가 달라질 수 있음(특히 categorical일 때). MLflow에 저장된 `feature_list.json`을 추론 시 그대로 사용하여 정합성 보장.

---

## 6. STEP 6: 실시간 ML Inference

### 6.1 함수 시그니처

```python
def ml_predict(req: PredictRequest, *, as_of: datetime) -> MLResult:
    ...
```

### 6.2 입력 계약

| 필드 | 타입 | 단위/형식 | 검증 |
|------|------|-----------|------|
| `req.stock_code` | str | KRX 6자리 | whitelist 5개 |
| `req.target_return` | int | % (3,5,7,10,15,30) | enum |
| `req.holding_period` | int | 영업일 (1,3,5,7,14,21,30) | enum |
| `as_of` | datetime (aware, KST) | — | < now+1min |

### 6.3 출력 계약

```python
class MLResult(BaseModel):
    base_probability: float       # in [0, 1], Platt calibrated
    model_name: str               # "xgb_short" | "xgb_mid" | "xgb_long"
    model_version: str            # semver, e.g. "v1.0.0"
    feature_version: str          # feature schema version
    as_of_date: date              # feature row의 date (KST)
    confidence_flag: Literal["normal", "low_support"]
```

### 6.4 내부 시점 처리

- `as_of`: API 요청 처리 시각
- `as_of_date = features_latest.as_of_date` (가장 최신 feature row의 date)
- staleness check: `as_of - as_of_date_local_now > 24h` → 503
- 단, **장 마감 직후~다음 배치 완료 전(16:00~18:00 KST)**에는 전일 데이터를 사용해도 정상으로 간주 (배치 SLA 18:00이므로)

### 6.5 단일 행 X 구성 시 명세

1. `features_latest`에서 stock_code로 1행 조회
2. `holding_period`, `target_return`을 row에 주입 (target_return은 그대로 정수% 유지, 학습과 동일)
3. `stock_code`를 STOCK_CODE_MAP으로 numeric 변환
4. `has_option = 0 if option_atm_iv is None else 1`
5. `FEATURE_COLUMNS` 순서대로 DataFrame 1×29 구성
6. XGBoost `predict_proba` → raw[:, 1]
7. Platt apply → base_probability

---

## 7. STEP 7: LLM Macro 분석

### 7.1 함수 시그니처

```python
async def macro_analyze(input: MacroInput) -> MacroResult:
    ...
```

### 7.2 입력 계약

```python
class MacroInput(BaseModel):
    as_of: datetime              # API 호출 시각 (aware, KST)
    base_probability: float      # ML 결과
    stock_code: str
    stock_name: str
    holding_period: int
    target_return: float         # 비율(decimal). API에서 받은 %를 /100 한 값 사용 권장
                                 # — 또는 % 그대로 (LLM에 표시 시 % 명시) ★결정: % 그대로 LLM에 전달
    correlation_id: str
```

### 7.3 출력 계약

```python
class MacroResult(BaseModel):
    macro_bias_score: float       # in [-0.10, +0.10] STRICTLY (clipped)
    confidence: float             # in [0, 1]
    analysis: str                 # 한국어, 10~600자
    cache_hit: bool
    was_clipped: bool
    fallback: bool                # True면 LLM 호출 실패로 인한 default 응답
    prompt_version: str
    llm_model: str
```

**제약**:
- `macro_bias_score`는 절대 clip 범위를 벗어나지 않는다 (validator 강제)
- `analysis`는 LLM 호출 실패 시에도 안내문이 반드시 포함됨
- 동일 input + 캐시 hit 시 동일 출력 보장

---

## 8. STEP 8: Fusion / Decision

### 8.1 함수 시그니처

```python
def fuse(ml: MLResult, macro: MacroResult) -> FusionResult:
    ...
```

### 8.2 산식 (PRD 10장)

```python
def fuse(ml, macro):
    final = ml.base_probability + macro.macro_bias_score
    final = max(0.0, min(1.0, final))
    decision = decide(final)  # GO/HOLD/STOP/IMPOSSIBLE
    return FusionResult(
        final_probability=round(final, 4),    # 응답은 0.01 단위로 한 번 더 round
        decision=decision,
        ml=ml, macro=macro,
    )
```

### 8.3 Decision 규칙 (PRD 11장)

| `final_probability` | `decision` | 응답 `analysis` 처리 |
|---------------------|-----------|---------------------|
| `< 0.25` | `IMPOSSIBLE` | "현재 시장 환경에서는 입력하신 목표가 실현될 가능성이 매우 낮습니다(<25%). 목표 수익률 또는 보유 기간을 조정해 보세요." (LLM analysis 대체) |
| `0.25 ≤ x < 0.40` | `STOP` | LLM analysis 그대로 |
| `0.40 ≤ x < 0.70` | `HOLD` | LLM analysis 그대로 |
| `x ≥ 0.70` | `GO` | LLM analysis 그대로 |

> IMPOSSIBLE의 경우, LLM이 무엇을 출력했든 UI에는 정해진 안내문이 표시된다 (PRD 11장 일관성).  
> 단, 응답의 `details.base_probability`와 `details.macro_bias_score`는 그대로 노출 (디버깅용).

---

## 9. 단계 간 충돌 / 단위 혼동 방지 체크리스트

| 충돌 가능 지점 | 결정 |
|----------------|------|
| `target_return` 단위 (% vs decimal) | API 경계: % (int). 학습 데이터: % (그대로). LLM 프롬프트: % 표시 ("+{r}%"). 내부 산식에서 비교 시: `>= r/100`. |
| `holding_period` 단위 | 항상 **영업일**. 달력일 아님. (KRX 영업일 캘린더 사용) |
| `date` 시간대 | 모든 date는 KST. timestamp는 aware datetime (KST tzinfo). |
| `forward_return` 컬럼 | 학습 row에 존재하지만 **X에 절대 포함하지 않음** (`EXCLUDED_COLUMNS` enforce) |
| `as_of_date` vs `date` | 같은 값. 단 features_latest는 종목당 1 row이므로 `as_of_date`로 명명 |
| `adj_close` vs `close` | 학습 label 계산: `adj_close` (분할/배당 보정). feature 계산: `close` OR `adj_close` 일관 사용. **결정**: 둘 다 silver에 보존하고, **feature 계산은 close, label 계산은 adj_close**. PRD 3장의 "close" 표기는 본 결정에 따라 `adj_close`로 해석. |
| NASDAQ 시차 | feature builder에서 `shift(1)` 강제 (§3.2) |
| 옵션 결측 | `np.nan` 그대로 XGBoost에 전달 + `has_option` flag 추가 |
| LLM에 전달되는 base_probability | **양자화 후 전달** (5단계 band) — 04 문서와 05 문서 일관 |
| LLM `macro_bias_score` 범위 | strict clip [-0.10, +0.10], clip 발생 시 메트릭 카운터 |
| Final probability 반올림 | 응답 표기는 소수 2자리(0.67), 내부 산식은 4자리 |

---

## 10. 시점 누설 방지 — 모든 단계의 시간 윈도 점검

```
inference 시점 t (KST, now)
 │
 ├─ feature row의 as_of_date  ≤  t.date()                  ← OK
 │   (보통 t.date() 또는 t.date()-1)
 │
 ├─ macro_features의 NASDAQ   ≤  as_of_date - 1            ← OK (lag=1)
 │
 ├─ Brave Search 공시 조회    as_of_date 기준일 명시        ← OK
 │   (프롬프트에 "이 날짜 이전 공개 정보만 분석" 지시)
 │
 └─ training label에 사용된 close[t+h]는 t에는 알 수 없음
    → 학습 시 walk_forward purge로 격리                     ← OK
```

각 단계에서 위 시간 윈도가 일관되게 강제되는지 테스트는 `10_testing_validation.md` §4 참조.

---

## 11. 파이프라인 의존 그래프 (한눈에)

```
                ┌──────────────────────────────────┐
                │   STEP 1 Ingestion (배치)        │
                │   prices, macro, options         │
                └────────┬─────────────────────────┘
                         │ raw → bronze
                         ▼
                ┌──────────────────────────────────┐
                │   STEP 2 Feature Eng (배치)      │
                │   silver.joined_features 생성    │
                └────────┬───────────────────┬─────┘
                         │                   │
                         │            (refresh latest)
                         │                   │
                         ▼                   ▼
            ┌──────────────────┐   ┌────────────────────┐
            │ STEP 3 Label gen │   │ features_latest    │
            │ training_rows    │   │ (PostgreSQL)       │
            └─────────┬────────┘   └─────────┬──────────┘
                      │                      │
                      ▼                      │
            ┌──────────────────┐             │
            │ STEP 4 Train     │             │
            │ + STEP 5 WF eval │             │
            │ MLflow Registry  │             │
            └─────────┬────────┘             │
                      │ (Stage = Production) │
                      ▼                      ▼
              ┌────────────────────────────────────────┐
              │      STEP 6 ML Inference (online)      │
              │      base_probability                  │
              └───────────────┬────────────────────────┘
                              │ (band 양자화)
                              ▼
              ┌────────────────────────────────────────┐
              │      STEP 7 LLM Macro                  │
              │  ┌─ Brave Search MCP (on-demand) ──┐   │
              │  │  공시 조회 → DisclosureItem[]    │   │
              │  └─────────────────────────────────┘   │
              │      macro_bias_score, analysis        │
              └───────────────┬────────────────────────┘
                              │
                              ▼
              ┌────────────────────────────────────────┐
              │      STEP 8 Fusion / Decision          │
              └────────────────────────────────────────┘
```

---

## 12. 인수 기준

- [ ] 각 STEP의 입력/출력 스키마가 코드에 Pydantic/SQLAlchemy로 정의됨
- [ ] 단위(% vs decimal)에 대한 변환 위치가 1~2군데로 제한됨 (`api/schemas/predict.py`, `services/ml/predict.py`)
- [ ] `FEATURE_COLUMNS`가 학습/추론에서 동일 (assert 강제)
- [ ] forward_return이 X에 포함되지 않는 테스트가 CI에 존재
- [ ] NASDAQ shift(1)이 적용되었는지 단위 테스트 존재
- [ ] STEP 6→7→8의 input/output 타입 매칭이 mypy로 통과
