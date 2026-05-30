# 03. 데이터 엔지니어링 명세서 (ML 학습/검증 데이터셋 구비 포함)

> 본 문서는 PRD 5장 (학습 데이터 구조) + 7장 (Feature 구조) + 15장 (Pipeline STEP 1~3)을  
> **실제 수집/처리 코드 단위까지 떨어지는 결정론적 명세**로 풀어쓴 것이다.

---

## 1. 데이터 소스 (PRD 종목 5개 + macro)

### 1.1 종목 데이터 (한국 주식)

| 종목 | 종목코드 | 비고 |
|------|----------|------|
| LG에너지솔루션 | `373220` | 상장일 2022-01-27 → 학습 데이터 시작점 다름 (§4.2 참조) |
| 두산에너빌리티 | `034020` | 구.두산중공업, 2022-03 사명변경 |
| 셀트리온 | `068270` | 2018-02 코스피 이전상장 (그 전 코스닥) |
| 메리츠금융지주 | `138040` | 2023-11 메리츠증권/화재 통합 |
| 삼양식품 | `003230` | 1975부터 상장 |

**소스 우선순위**
1. `pykrx` (KRX 공식, 일봉, 거래량, 거래대금)
2. `yfinance` (보조, 종목코드 `.KS` 접미사: `373220.KS`)
3. 증권사 API (예: 한국투자증권 OpenAPI) — 옵션 데이터 확보 시

### 1.2 옵션 데이터 (개별 종목 옵션)

한국 주식 개별주식옵션은 KRX에서 제공하나, 위 5종목 중 **상시 거래 옵션이 존재하는 종목은 제한적**.

| 종목 | 개별주식옵션 존재 여부 (2025-Q4 기준 확인 필요) |
|------|------------------------------------------------|
| LG에너지솔루션 | △ 종목옵션 거래 있음 (유동성 부족 구간 다수) |
| 두산에너빌리티 | △ |
| 셀트리온 | △ |
| 메리츠금융지주 | ✕ (보통 미상장) |
| 삼양식품 | ✕ |

→ **결정**: 옵션 데이터는 **nullable feature**로 처리 (PRD 7장). 미존재 시 `option_price=NaN`, `option_iv=NaN`, `has_option=0`. **XGBoost는 native missing 처리 가능하므로 NaN 그대로 학습**.

**수집 가능 시**: `pykrx.get_market_ohlcv_by_date`의 옵션 instrument 식별자 활용. 어려움 시 KOSPI200 옵션의 **선물 IV 곡선**을 종목별 proxy로 사용 (별도 ticket).

### 1.3 Macro / Regime 데이터

| 변수 | 소스 | 수집 방법 |
|------|------|-----------|
| 국고채 30년 수익률 | 한국은행 ECOS API, 또는 FRED `IRLTLT01KRM156N` (장기금리 대용) | 일자별, 종가 기준 |
| USD/KRW 환율 | `yfinance("KRW=X")` 또는 한국은행 ECOS | 일종가 |
| NASDAQ Composite | `yfinance("^IXIC")` | 일종가 |
| KOSPI Volatility | `yfinance("^KS11")`에서 **historical realized vol** 직접 계산 (§5.3) | 일자별 20일 rolling std |

> KOSPI Volatility Index(VKOSPI)가 존재(`yfinance("^VKOSPI")` 또는 KRX)하지만 데이터 가용성이 종목별 비대칭. **결정**: VKOSPI를 1차로 시도, 실패하면 KOSPI return의 20일 rolling annualized std를 사용. 컬럼명은 `kospi_volatility`로 통일.

### 1.4 공시 데이터 (LLM Macro 분석용)

RSS 크롤링 방식 대신 **Brave Search MCP**를 통해 LLM 호출 시점에 실시간으로 최근 공시/뉴스를 조회한다. 별도 수집 배치 잡과 뉴스 DB 테이블을 두지 않아 파이프라인이 단순해진다.

| 항목 | 내용 |
|------|------|
| 도구 | Brave Search MCP (`brave_web_search` 도구) |
| 호출 주체 | LLM Macro 모듈 (`05_llm_macro_module.md`) — 분석 프롬프트 내에서 직접 실행 |
| 조회 시점 | `/v1/predict` 요청 처리 중, LLM 호출 직전 (on-demand) |
| 조회 쿼리 예시 | `"{종목명} 공시 OR 실적 OR 주요뉴스 site:dart.fss.or.kr OR site:kind.krx.co.kr"` |
| 결과 활용 | Brave가 반환한 제목·snippet(요약)·URL을 프롬프트에 포함 → LLM이 직접 분석 |
| 저장 정책 | **DB에 저장하지 않음**. LLM 응답(`macro_bias_score`, `analysis`)만 prediction_logs에 기록. |
| 캐시 | Redis 캐시 키에 조회 쿼리 결과 해시 포함 → 동일 공시 환경이면 LLM 재호출 생략 (TTL 3600s) |

**주요 검색 대상 공시 유형** (DART / KRX KIND):
- 분기·연간 실적 (매출, 영업이익)
- 주요 계약 체결 / 해제
- 유상증자 / 주식 발행
- 대규모 투자 / M&A
- 경영진 변경
- 거래소 공시 (조회공시, 투자주의종목 지정 등)

> **결정 이유**: RSS 크롤러는 미래 공시를 실시간으로 반영하지 못하고 저작권 이슈가 있다. Brave Search MCP를 통한 on-demand 조회는 항상 최신 공시를 반영하며, 별도 ingest 잡·DB 테이블·저작권 검토가 불필요하다.

---

## 2. 데이터 레이크 레이어링

```
s3://conditional-return-mvp/
├── raw/                              # 외부 API에서 받은 원본 응답
│   ├── prices/{stock}/{YYYY-MM-DD}.parquet
│   ├── options/{stock}/{YYYY-MM-DD}.parquet
│   └── macro/{series_id}/{YYYY-MM-DD}.parquet
│
├── bronze/                           # 클렌징 + 타입 캐스팅 + dedup
│   ├── prices.parquet                # partitioned by stock, year
│   ├── options.parquet
│   └── macro.parquet
│
├── silver/                           # feature 계산 완료
│   ├── stock_features.parquet        # 종목별 일별 feature (RSI/MACD/ATR…)
│   ├── market_features.parquet       # 시장 regime feature
│   └── joined_features.parquet       # silver_features 통합 테이블
│
├── training/                         # 학습/검증용 long-format 데이터
│   └── training_rows.parquet
│
└── artifacts/                        # 학습 산출물 (mlflow와 별개로 백업)
    └── {model_name}/{version}/
```

> RDBMS(PostgreSQL)는 **추론용 silver의 latest snapshot**만 유지. 학습은 항상 Parquet에서 직접 읽는다. (RDBMS는 latency-critical inference에만 사용)

---

## 3. 수집 절차 (배치 파이프라인)

### 3.1 스케줄

| 작업 | 빈도 | 시각 (KST) | 비고 |
|------|------|------------|------|
| `ingest_prices` | 매 영업일 | 16:30 | 장 마감 후 |
| `ingest_options` | 매 영업일 | 17:00 | |
| `ingest_macro` | 매일 | 17:00 | (해외장 종가는 다음 영업일 보정) |
| `build_features` | 매 영업일 | 17:30 | bronze → silver |
| `refresh_inference_cache` | 매 영업일 | 17:45 | silver의 latest → PostgreSQL |
| `quality_checks` | 매 영업일 | 18:00 | null ratio, outlier |

> **공시/뉴스 수집 배치 없음**: Brave Search MCP를 통해 LLM 호출 시점에 on-demand 조회. 별도 배치 잡 불필요.

전체 배치 SLA: 18:30 KST까지 완료. 18:00 알람.

### 3.2 ingest_prices 의사코드

```python
# pipelines/ingest/prices.py
from pykrx import stock
from datetime import date, timedelta

STOCKS = ["373220", "034020", "068270", "138040", "003230"]

def run(start: date, end: date):
    for code in STOCKS:
        df = stock.get_market_ohlcv(start.strftime("%Y%m%d"),
                                    end.strftime("%Y%m%d"),
                                    code)
        # 컬럼: 시가, 고가, 저가, 종가, 거래량, 거래대금
        df = (df
              .rename_axis("date").reset_index()
              .assign(stock_code=code))
        write_parquet(df, f"raw/prices/{code}/{end:%Y-%m-%d}.parquet")
    
    # bronze upsert (idempotent)
    merge_into_bronze("prices")
```

### 3.3 Bronze 정의 (스키마)

**`bronze.prices`**

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `date` | DATE | 거래일 (KST) |
| `stock_code` | VARCHAR(6) | KRX 종목코드 |
| `open` | DOUBLE | 시가 (원) |
| `high` | DOUBLE | 고가 |
| `low` | DOUBLE | 저가 |
| `close` | DOUBLE | 종가 |
| `volume` | BIGINT | 거래량 (주) |
| `value` | DOUBLE | 거래대금 (원) |
| `adj_close` | DOUBLE | 수정종가 (분할/배당 조정) |
| `ingested_at` | TIMESTAMP | 수집 시각 |

**PK**: `(date, stock_code)`

**`bronze.options`** (nullable)

| 컬럼 | 타입 |
|------|------|
| `date` | DATE |
| `stock_code` | VARCHAR(6) |
| `option_atm_iv` | DOUBLE NULL |
| `option_volume` | BIGINT NULL |
| `option_open_interest` | BIGINT NULL |
| `ingested_at` | TIMESTAMP |

**`bronze.macro`**

| 컬럼 | 타입 |
|------|------|
| `date` | DATE |
| `series_id` | VARCHAR | `kr_gov_30y`, `usdkrw`, `nasdaq`, `kospi` 등 |
| `value` | DOUBLE |
| `ingested_at` | TIMESTAMP |

> **공시 데이터는 bronze에 적재하지 않는다.** Brave Search MCP on-demand 조회 결과는 LLM 응답(`macro_bias_score`, `analysis`)으로만 남고, 원문은 저장하지 않는다. (저작권, 저장 부담 제거)

---

## 4. Feature Engineering (silver 생성)

### 4.1 종목 Feature (per stock × date)

```python
# pipelines/features/technical.py
import pandas_ta as ta

def compute_stock_features(prices_df):  # prices_df: per-stock DataFrame, sorted by date
    p = prices_df.copy()
    
    # === 기술지표 (PRD 7-A) ===
    p["rsi_14"]      = ta.rsi(p["close"], length=14)
    macd = ta.macd(p["close"], fast=12, slow=26, signal=9)
    p["macd"]        = macd["MACD_12_26_9"]
    p["macd_signal"] = macd["MACDs_12_26_9"]
    p["macd_hist"]   = macd["MACDh_12_26_9"]
    p["atr_14"]      = ta.atr(p["high"], p["low"], p["close"], length=14)
    
    # === 거래 관련 (PRD 7-A) ===
    p["volume_z20"]  = (p["volume"] - p["volume"].rolling(20).mean()) / p["volume"].rolling(20).std()
    p["value_z20"]   = (p["value"]  - p["value"].rolling(20).mean())  / p["value"].rolling(20).std()
    p["close_minus_open"]   = p["close"] - p["open"]
    p["intraday_return"]    = p["close"] / p["open"] - 1
    
    # === 가격 dynamics ===
    p["ret_1d"]   = p["close"].pct_change(1)
    p["ret_5d"]   = p["close"].pct_change(5)
    p["ret_20d"]  = p["close"].pct_change(20)
    p["vol_20d"]  = p["ret_1d"].rolling(20).std() * (252 ** 0.5)  # 연환산
    
    return p
```

> **모든 rolling 계산은 `shift(0)` 시점까지만 사용**. label 계산은 별도 단계에서 `shift(-h)` 적용하므로 leakage 위험은 label 생성 단계로 분리됨.

### 4.2 종목별 데이터 시작점

| 종목 | 학습 데이터 시작 | 사유 |
|------|------------------|------|
| 셀트리온 | 2010-01 | 기존 상장 |
| 삼양식품 | 2010-01 | 기존 상장 |
| 두산에너빌리티 | 2010-01 | 기존 상장 (구.두산중공업) |
| 메리츠금융지주 | 2010-01 | 합병 전 기간은 동일 종목코드 종가 시리즈로 사용 (KRX 보정 종가) |
| LG에너지솔루션 | **2022-02-01** (상장 후 1주 안정화 제외) | 상장 2022-01-27 |

→ 데이터 row 생성 시 종목별 사용 가능 구간이 다름에 주의.

### 4.3 시장 Regime Feature

```python
# pipelines/features/regime.py
def compute_market_features(macro_df):
    """
    macro_df: bronze.macro pivoted: index=date, columns=[kr_gov_30y, usdkrw, nasdaq, kospi]
    """
    m = macro_df.copy()
    
    # 1) kospi_volatility (VKOSPI 우선, fallback rolling std)
    if "vkospi" in m.columns:
        m["kospi_volatility"] = m["vkospi"]
    else:
        kospi_ret = m["kospi"].pct_change()
        m["kospi_volatility"] = kospi_ret.rolling(20).std() * (252 ** 0.5)
    
    # 2) 국고채 30년 — level + diff 둘 다 유지 (PRD 8장)
    m["kr_gov_30y_level"] = m["kr_gov_30y"]
    m["kr_gov_30y_chg_1d"] = m["kr_gov_30y"].diff(1)
    m["kr_gov_30y_chg_5d"] = m["kr_gov_30y"].diff(5)
    
    # 3) USD/KRW
    m["usdkrw_level"]  = m["usdkrw"]
    m["usdkrw_ret_1d"] = m["usdkrw"].pct_change(1)
    m["usdkrw_ret_5d"] = m["usdkrw"].pct_change(5)
    
    # 4) NASDAQ
    m["nasdaq_ret_1d"]  = m["nasdaq"].pct_change(1)
    m["nasdaq_ret_5d"]  = m["nasdaq"].pct_change(5)
    m["nasdaq_ret_20d"] = m["nasdaq"].pct_change(20)
    
    return m[[
        "kospi_volatility",
        "kr_gov_30y_level", "kr_gov_30y_chg_1d", "kr_gov_30y_chg_5d",
        "usdkrw_level", "usdkrw_ret_1d", "usdkrw_ret_5d",
        "nasdaq_ret_1d", "nasdaq_ret_5d", "nasdaq_ret_20d",
    ]]
```

### 4.4 Joined Silver Feature 스키마

**`silver.joined_features`** (PK: `(date, stock_code)`)

| 그룹 | 컬럼 |
|------|------|
| 식별자 | `date`, `stock_code` |
| 기술지표 | `rsi_14`, `macd`, `macd_signal`, `macd_hist`, `atr_14` |
| 거래 | `volume`, `value`, `volume_z20`, `value_z20`, `close_minus_open`, `intraday_return` |
| 가격 dynamics | `close`, `ret_1d`, `ret_5d`, `ret_20d`, `vol_20d` |
| 옵션 (nullable) | `option_atm_iv`, `option_volume`, `option_open_interest`, `has_option` |
| 시장 regime | `kospi_volatility`, `kr_gov_30y_level`, `kr_gov_30y_chg_1d`, `kr_gov_30y_chg_5d`, `usdkrw_level`, `usdkrw_ret_1d`, `usdkrw_ret_5d`, `nasdaq_ret_1d`, `nasdaq_ret_5d`, `nasdaq_ret_20d` |
| 메타 | `as_of_date` (= date), `feature_version` (semver), `ingested_at` |

**총 컬럼 수**: 식별자 2 + feature 28 + 메타 3 = 33개.

---

## 5. Label 생성 (training_rows)

### 5.1 정의 (PRD 3장 재확인)

기준 시점 `t`, holding period `h`, target return `r`:
```
label(t, h, r) = 1  if  (close[t+h] / close[t]) - 1 >= r/100
              = 0  otherwise
```

- `close`: 수정종가(`adj_close`) 사용 (분할/배당 처리). PRD에는 명시되지 않았으나, 이 결정이 backtest 일관성에 필수.
- **intraday 최고가 사용 X** (PRD 3장에 명시).

### 5.2 Long Format 변환

학습 데이터는 **(date, stock, holding_period, target_return) 4-튜플 단위로 1 row**. PRD 5장 그대로.

```python
# training/build_dataset.py
import itertools
import pandas as pd

HOLDING_PERIODS = [1, 3, 5, 7, 14, 21, 30]
TARGET_RETURNS  = [3, 5, 7, 10, 15, 30]  # 단위: %

def build_training_rows(silver_df: pd.DataFrame) -> pd.DataFrame:
    """silver_df: silver.joined_features"""
    rows = []
    
    for (stock_code), grp in silver_df.groupby("stock_code"):
        grp = grp.sort_values("date").reset_index(drop=True)
        close = grp["adj_close"].values  # 또는 close
        
        for h, r in itertools.product(HOLDING_PERIODS, TARGET_RETURNS):
            # forward return
            fwd = pd.Series(close).shift(-h) / pd.Series(close) - 1
            label = (fwd >= r / 100).astype("Int8")  # nullable int (NA for last h rows)
            
            sub = grp.copy()
            sub["holding_period"] = h
            sub["target_return"]  = r  # 단위 일관성: % (즉 3.0 == 3%)
            sub["forward_return"] = fwd.values
            sub["label"]          = label.values
            rows.append(sub)
    
    out = pd.concat(rows, ignore_index=True)
    # 마지막 h개 row는 label=NA → 학습에서 제외
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype("int8")
    return out
```

**중요**:
- **`forward_return` 컬럼은 학습 feature로 사용 금지** (leakage). 디버깅/EDA 용도. 학습 시 drop.
- `holding_period`, `target_return`은 PRD 6장에 따라 **단일 numeric column** (one-hot 아님).

### 5.3 산출 데이터 규모 추정

- 종목 5개
- 영업일 약 250일/년 × 16년(2010~2025) = 4,000일 (LG엔솔은 ~800일)
- (h × r) 조합 = 7 × 6 = 42

평균 row 수 ≈ 4 × 4000 × 42 + 1 × 800 × 42 = 672,000 + 33,600 ≈ **705,600 rows**. → 단일 머신에서 충분히 처리 가능.

---

## 6. 학습/검증 데이터 분할

### 6.1 Walk-Forward (PRD 13장)

```
fold 1: train 2010-01-01 ~ 2018-12-31 | valid 2019
fold 2: train 2010-01-01 ~ 2019-12-31 | valid 2020
fold 3: train 2010-01-01 ~ 2020-12-31 | valid 2021
fold 4: train 2010-01-01 ~ 2021-12-31 | valid 2022
fold 5: train 2010-01-01 ~ 2022-12-31 | valid 2023
fold 6: train 2010-01-01 ~ 2023-12-31 | valid 2024
fold 7: train 2010-01-01 ~ 2024-12-31 | valid 2025
```

**중요 제약**:
1. valid 구간의 `date + holding_period`가 train 구간에 들어가면 안 됨 → train의 마지막 `max(holding_period)=30 영업일`은 **버퍼(purge) 처리**.
2. 종목별로 stratification은 하지 않음 (시계열 분할이 우선).

```python
# training/splits.py
PURGE_DAYS = 30  # max holding_period

def walk_forward_splits(df, start_year=2019, end_year=2025):
    for valid_year in range(start_year, end_year + 1):
        train_end = pd.Timestamp(f"{valid_year-1}-12-31") - pd.Timedelta(days=PURGE_DAYS)
        train_mask = df["date"] <= train_end
        valid_mask = (df["date"] >= f"{valid_year}-01-01") & (df["date"] <= f"{valid_year}-12-31")
        yield df[train_mask], df[valid_mask]
```

### 6.2 모델별 학습 데이터 필터

PRD 4장 (기간별 모델 분리):

| 모델 | 사용 `holding_period` |
|------|------------------------|
| Short | 1, 3, 5 |
| Mid | 7, 14 |
| Long | 21, 30 |

→ training_rows에서 `holding_period.isin(...)` 필터링 후 각각 학습.

---

## 7. 데이터 품질 체크

### 7.1 일별 체크 (배치 후 자동)

```python
# pipelines/quality/checks.py
def daily_quality_check(silver_df, expected_stocks=5):
    failed = []
    
    today = silver_df["date"].max()
    today_df = silver_df[silver_df["date"] == today]
    
    # 1. 종목 수
    if today_df["stock_code"].nunique() < expected_stocks:
        failed.append(f"missing stocks: got {today_df['stock_code'].nunique()}")
    
    # 2. null ratio (regime은 0 허용 안 함, 옵션은 nullable)
    required = ["close", "rsi_14", "macd", "atr_14", "kospi_volatility",
                "kr_gov_30y_level", "usdkrw_level"]
    for c in required:
        null_ratio = today_df[c].isna().mean()
        if null_ratio > 0:
            failed.append(f"{c} null_ratio={null_ratio:.3f}")
    
    # 3. outlier (close가 전일 대비 ±30% 이상이면 의심)
    yest = silver_df[silver_df["date"] == silver_df["date"].max() - pd.Timedelta(days=1)]
    merged = today_df.merge(yest[["stock_code", "close"]], on="stock_code", suffixes=("", "_y"))
    merged["ret"] = merged["close"] / merged["close_y"] - 1
    extreme = merged[merged["ret"].abs() > 0.30]
    if len(extreme) > 0:
        failed.append(f"extreme moves: {extreme[['stock_code','ret']].to_dict('records')}")
    
    # 4. freshness
    age_h = (datetime.now(KST) - today_df["ingested_at"].max()).total_seconds() / 3600
    if age_h > 24:
        failed.append(f"stale: {age_h:.1f}h")
    
    return failed
```

배치 실패는 Slack/Email 알람.

### 7.2 학습 데이터 무결성 체크

```python
def training_data_integrity_check(df):
    # label 분포
    print(df.groupby(["holding_period","target_return"])["label"].mean())
    
    # extreme target은 class imbalance 강함 (PRD 16장 risk #1)
    pos_rate = df.groupby(["holding_period","target_return"])["label"].mean()
    if (pos_rate < 0.01).any():
        warn(f"extreme imbalance combos: {pos_rate[pos_rate<0.01].to_dict()}")
    
    # leakage proxy: feature와 label의 Spearman corr이 |0.95| 이상이면 의심
    # (특히 forward_return이 실수로 feature에 들어간 경우 잡힘)
```

---

## 8. Leakage 방지 체크리스트

| 항목 | 검증 방법 |
|------|----------|
| `forward_return` 컬럼이 학습 X에 포함되지 않음 | `assert "forward_return" not in X.columns` (training/train.py에 명시) |
| Rolling feature가 미래 데이터 미포함 | rolling 계산 시 `closed='left'` 또는 shift 검증 단위 테스트 |
| Walk-Forward purge가 holding_period보다 길거나 같음 | `assert PURGE_DAYS >= max(HOLDING_PERIODS)` |
| Adj close 사용 시 split/dividend 보정이 train/inference에서 동일 | 학습 시 dataset의 adj_close 정의를 모델 메타데이터에 기록 |
| News의 `published_at`이 시점 `t`보다 미래가 아님 | Brave Search 쿼리에 `as_of` 기준 날짜 범위 파라미터 포함 → LLM이 미래 공시를 볼 수 없도록 프롬프트에 명시 (`"as_of_date 이전에 공개된 정보만 분석"`) |
| Macro 데이터의 `as_of_date`가 시점 `t` 이전 | feature loader가 `as_of_date <= t`로 필터링 |

자세한 leakage 테스트는 `10_testing_validation.md` 참조.

---

## 9. 인퍼런스용 Latest Snapshot 테이블

**`features_latest`** (PostgreSQL, refresh: 일배치 후)

스키마는 silver.joined_features와 동일. **단**, 종목당 1행 (가장 최신 `date`만 유지).

```sql
CREATE TABLE features_latest (
    stock_code   VARCHAR(6)  PRIMARY KEY,
    as_of_date   DATE        NOT NULL,
    -- 모든 feature 컬럼 (silver와 동일)
    rsi_14       DOUBLE PRECISION,
    macd         DOUBLE PRECISION,
    -- ... (생략)
    kospi_volatility DOUBLE PRECISION,
    feature_version  VARCHAR(20) NOT NULL,
    refreshed_at     TIMESTAMP   NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_features_latest_as_of ON features_latest(as_of_date);
```

추론 시 feature loader는 이 테이블만 읽는다.

---

## 10. 백필(Backfill) 가이드

초기 셋업 시 또는 데이터 누락 시:

```bash
# 가격
python scripts/backfill_prices.py --start 2010-01-01 --end 2025-12-31

# macro
python scripts/backfill_macro.py --start 2010-01-01 --end 2025-12-31

# silver 재계산 (idempotent)
python pipelines/features/build.py --start 2010-01-01 --end 2025-12-31 --rebuild

# training rows
python training/build_dataset.py --output s3://.../training/training_rows.parquet
```

각 스크립트는 **idempotent**: 동일 인자로 여러 번 실행해도 결과 동일. Parquet은 partition overwrite.

---

## 11. 데이터 라이선스 / 컴플라이언스

| 소스 | 라이선스 / 약관 | 액션 |
|------|----------------|------|
| KRX (pykrx) | 크롤링 약관 — 비상업적 사용 권장 | 상업화 시 KRX 정보몰 유료 데이터 전환 |
| Yahoo Finance (yfinance) | 비공식 — 약관 회색지대 | Stooq 등 대안 데이터로 검증 가능하도록 redundant 수집 |
| FRED | 공공 | 자유 사용 |
| Brave Search MCP | Brave Search API 약관 적용 | 검색 결과 snippet만 LLM 프롬프트에 사용. 본문 재저장 금지. 상업적 사용 시 API 플랜 확인 필요. |
| DART / KRX KIND (공시) | 공공 데이터 | 공시 원문은 저장하지 않고 Brave snippet만 활용. 필요 시 DART OpenAPI 직접 연동 검토. |

LLM에 공시를 전달할 때도 **제목 + snippet 요약만** 전달 (저작권 + token 비용 둘 다 고려).

---

## 12. 데이터 엔지니어링 산출물 체크리스트 (인수 기준)

학습 가능 상태로 인수되려면 아래 모두 충족:

- [ ] `bronze.prices`에 5종목 × 2010~present 데이터 존재, null 0
- [ ] `bronze.macro`에 4개 series 데이터 존재, null < 1%
- [ ] `silver.joined_features` PK 무결, feature 28컬럼 모두 채워짐 (옵션 제외)
- [ ] `training_rows.parquet` 약 700K rows, label 분포 EDA 리포트 작성
- [ ] Leakage 단위 테스트 통과 (10_testing_validation.md §3 참고)
- [ ] `features_latest` 테이블이 매일 18:00 KST 갱신
- [ ] 일배치 SLA monitoring 알람 설정
- [ ] Brave Search MCP가 5종목 공시 쿼리에 정상 응답 (LLM 호출 통합 테스트에서 확인)
