# 06. API 명세서 (REST API Specification)

> 외부에 노출되는 HTTP API의 결정론적 명세.  
> Base URL: `https://api.example.com/v1` (운영) / `http://localhost:8080/v1` (로컬)

---

## 1. 공통 사항

### 1.1 헤더

| 헤더 | 설명 | 필수 |
|------|------|------|
| `Content-Type` | `application/json` (요청 시) | Y (POST) |
| `X-Request-ID` | 클라이언트가 발급한 UUID v4. 없으면 서버가 발급 | N |

### 1.2 응답 공통 헤더

| 헤더 | 설명 |
|------|------|
| `X-Request-ID` | 처리에 사용된 상관관계 ID (echo or generated) |
| `X-Model-Version-Short` | 추론에 사용된 short 모델 버전 (`/predict`만) |
| `X-Model-Version-Mid` | 동일 |
| `X-Model-Version-Long` | 동일 |
| `X-Feature-Version` | 사용된 feature 스키마 버전 |

### 1.3 에러 응답 공통 스키마

```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "holding_period must be one of [1,3,5,7,14,21,30]",
    "details": { "field": "holding_period", "value": 4 },
    "correlation_id": "f3a..."
  }
}
```

### 1.4 에러 코드 목록

| HTTP | code | 설명 |
|------|------|------|
| 400 | `INVALID_INPUT` | 입력 enum / 범위 위반 |
| 400 | `EXTREME_RETURN_NOT_SUPPORTED` | (h, r) 조합이 학습에서 차단됨 |
| 429 | `RATE_LIMITED` | rate limit 초과 |
| 503 | `STALE_FEATURES` | feature 데이터가 정책 한도(24h) 초과로 stale |
| 503 | `NO_FEATURES_FOR_STOCK` | 해당 종목의 feature row 없음 |
| 503 | `MODEL_NOT_READY` | 모델 로드 실패 |
| 500 | `INTERNAL_ERROR` | 미분류 서버 에러 |

> LLM 실패는 200 + degraded response로 처리 (§3 참조).

### 1.5 인증 (MVP)

MVP에서는 인증 없음. IP 기반 rate limit만 적용 (`60 req/min/IP`). 운영 단계에서는 API Key 도입 예정 (스코프 외).

---

## 2. POST `/v1/predict` — 핵심 엔드포인트

### 2.1 요청

```http
POST /v1/predict HTTP/1.1
Content-Type: application/json
X-Request-ID: 8d7c2a1f-...

{
  "stock_code": "068270",
  "target_return": 10,
  "holding_period": 14
}
```

#### 2.1.1 요청 스키마 (Pydantic)

```python
class PredictRequest(BaseModel):
    stock_code: Literal["373220", "034020", "068270", "138040", "003230"]
    target_return: Literal[3, 5, 7, 10, 15, 30]    # 단위: %
    holding_period: Literal[1, 3, 5, 7, 14, 21, 30] # 영업일
```

#### 2.1.2 필드 의미

| 필드 | 타입 | 단위 | 비고 |
|------|------|------|------|
| `stock_code` | string | — | KRX 6자리 종목코드, MVP 5종목 화이트리스트 |
| `target_return` | integer | 퍼센트(%) | 예: `10` = +10% |
| `holding_period` | integer | 영업일 | 예: `14` = 14영업일 |

> `target_return`이 float가 아닌 integer인 점에 주의. MVP는 enum 고정.

### 2.2 응답 (200 OK — 정상)

```json
{
  "probability": 0.67,
  "decision": "HOLD",
  "analysis": "최근 KOSPI 변동성 안정화와 NASDAQ 5일 +3.2% 상승이 단기 risk-on 분위기를 강화하고 있습니다. 다만 USD/KRW 환율 변동성이 잔존해 단기 리스크는 남아 있습니다.",
  "details": {
    "base_probability": 0.65,
    "macro_bias_score": 0.02,
    "macro_confidence": 0.72,
    "macro_fallback": false,
    "stock_name": "셀트리온",
    "as_of_date": "2026-05-15"
  },
  "meta": {
    "correlation_id": "8d7c2a1f-...",
    "model": {
      "name": "xgb_mid",
      "version": "v1.0.0",
      "feature_version": "1.2.0"
    },
    "llm": {
      "model": "claude-sonnet-4-6",
      "prompt_version": "v1",
      "cache_hit": false,
      "was_clipped": false
    },
    "latency_ms": {
      "ml": 38,
      "macro": 1840,
      "total": 1920
    }
  }
}
```

#### 2.2.1 응답 스키마

```python
class PredictResponse(BaseModel):
    probability: float                    # final_probability in [0,1], 소수 둘째 자리까지 반올림
    decision: Literal["GO", "HOLD", "STOP", "IMPOSSIBLE"]
    analysis: str                         # 한국어 자연어, LLM 또는 fallback 메시지
    details: PredictDetails
    meta: PredictMeta

class PredictDetails(BaseModel):
    base_probability: float
    macro_bias_score: float
    macro_confidence: float
    macro_fallback: bool
    stock_name: str                       # 한글 종목명
    as_of_date: date                      # feature 기준일

class PredictMeta(BaseModel):
    correlation_id: str
    model: ModelMeta
    llm: LLMMeta
    latency_ms: LatencyMeta
```

### 2.3 Decision 매핑 룰 (PRD 11장)

```python
def decide(final_probability: float) -> str:
    if final_probability < 0.25:
        return "IMPOSSIBLE"           # → analysis는 "불가능한 수치입니다" 안내
    if final_probability < 0.40:
        return "STOP"
    if final_probability < 0.70:
        return "HOLD"
    return "GO"
```

> **IMPOSSIBLE 케이스 처리**: PRD 11장에 "불가능한 수치입니다" 출력 명시.  
> 본 API에서는 이 경우 `decision="IMPOSSIBLE"`, `analysis="현재 시장 환경에서는 입력하신 목표가 실현될 가능성이 매우 낮습니다(<25%). 목표 수익률 또는 보유 기간을 조정해 보세요."`로 응답.  
> 이때도 `probability`, `details.base_probability` 등은 반환한다 (디버깅용).

### 2.4 에러 응답 예시

#### 2.4.1 입력 위반 (400)
```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "stock_code must be one of [373220, 034020, 068270, 138040, 003230]",
    "details": { "field": "stock_code", "value": "005930" },
    "correlation_id": "8d7c2a1f-..."
  }
}
```

#### 2.4.2 차단된 (h,r) 조합 (400)
```json
{
  "error": {
    "code": "EXTREME_RETURN_NOT_SUPPORTED",
    "message": "Combination (holding_period=1, target_return=30) is not supported by the current model due to insufficient training data.",
    "details": { "holding_period": 1, "target_return": 30 },
    "correlation_id": "8d7c2a1f-..."
  }
}
```

#### 2.4.3 데이터 stale (503)
```json
{
  "error": {
    "code": "STALE_FEATURES",
    "message": "Feature data for 068270 is older than the allowed threshold (24h).",
    "details": { "stock_code": "068270", "as_of_date": "2026-05-12" },
    "correlation_id": "8d7c2a1f-..."
  }
}
```

---

## 3. LLM 실패 시 Degraded Response (200 OK)

```json
{
  "probability": 0.65,
  "decision": "HOLD",
  "analysis": "현재 거시 분석 모듈이 일시적으로 응답하지 않아, 모델 기본 확률만 제공합니다.",
  "details": {
    "base_probability": 0.65,
    "macro_bias_score": 0.0,
    "macro_confidence": 0.0,
    "macro_fallback": true,
    "stock_name": "셀트리온",
    "as_of_date": "2026-05-15"
  },
  "meta": { ... "llm": { "fallback": true } ... }
}
```

> `final_probability = base_probability + 0 = base_probability`. Decision은 그대로 계산.

---

## 4. GET `/v1/healthz` — Liveness

처리 비용 무한히 적어야 한다.

```http
GET /v1/healthz
```

응답:
```json
{ "status": "ok" }
```

---

## 5. GET `/v1/readyz` — Readiness

다음을 점검 후 응답:
- DB 연결
- Redis 연결
- 3개 모델 로드 상태
- Anthropic API key 환경변수 존재 (실제 호출 X)

```json
{
  "status": "ok",
  "checks": {
    "db": "ok",
    "redis": "ok",
    "model_short": "loaded:v1.0.0",
    "model_mid":   "loaded:v1.0.0",
    "model_long":  "loaded:v1.0.0",
    "anthropic":   "configured"
  }
}
```

실패 시:
```json
{ "status": "degraded", "checks": { ... "model_short": "load_failed: ..." } }
```
HTTP 503.

---

## 6. GET `/v1/model/info` — Active 모델 정보

```http
GET /v1/model/info
```

```json
{
  "models": [
    {
      "name": "xgb_short",
      "version": "v1.0.0",
      "trained_at": "2026-04-01T03:00:00Z",
      "holding_periods": [1, 3, 5],
      "dropped_combos": [[1, 30], [3, 30]],
      "feature_version": "1.2.0",
      "cv_metrics": {
        "mean_f1": 0.34,
        "mean_pr_auc": 0.41,
        "mean_precision": 0.39,
        "mean_recall": 0.31
      }
    },
    { "name": "xgb_mid", ... },
    { "name": "xgb_long", ... }
  ]
}
```

---

## 7. GET `/v1/stocks` — 지원 종목 목록

```http
GET /v1/stocks
```

```json
{
  "stocks": [
    { "code": "373220", "name": "LG에너지솔루션" },
    { "code": "034020", "name": "두산에너빌리티" },
    { "code": "068270", "name": "셀트리온" },
    { "code": "138040", "name": "메리츠금융지주" },
    { "code": "003230", "name": "삼양식품" }
  ],
  "target_returns": [3, 5, 7, 10, 15, 30],
  "holding_periods": [1, 3, 5, 7, 14, 21, 30]
}
```

> 프론트엔드 UI 드롭다운에 이 응답을 사용 (하드코딩 회피).

---

## 8. Rate Limit

### 8.1 정책
- 기본: 60 req/min per IP
- 헤더 응답:
  - `X-RateLimit-Limit: 60`
  - `X-RateLimit-Remaining: 42`
  - `X-RateLimit-Reset: 1747300000` (Unix epoch)

### 8.2 초과 시
```http
HTTP/1.1 429 Too Many Requests
Retry-After: 17

{
  "error": {
    "code": "RATE_LIMITED",
    "message": "Rate limit exceeded. Try again in 17 seconds.",
    "correlation_id": "..."
  }
}
```

---

## 9. 응답 시간 SLA

| 엔드포인트 | p50 | p95 | p99 |
|-----------|-----|-----|-----|
| `/predict` (cache hit) | 50ms | 200ms | 500ms |
| `/predict` (cache miss, LLM 호출) | 2,000ms | 4,000ms | 6,000ms |
| `/healthz` | 5ms | 20ms | 50ms |
| `/readyz` | 30ms | 100ms | 200ms |
| `/model/info` | 50ms | 100ms | 200ms |

LLM 호출이 SLA 95%를 점유하므로 캐시 적중률 향상이 핵심.

---

## 10. OpenAPI 문서

FastAPI 자동 생성:
- Swagger UI: `GET /docs`
- ReDoc: `GET /redoc`
- OpenAPI JSON: `GET /openapi.json`

운영 환경에서는 `/docs`를 인증 게이트 뒤로 숨길 것 (운영 단계 결정).

---

## 11. 클라이언트 SDK 예시 (Python)

```python
# 외부 클라이언트가 사용할 reference 예시
import httpx

resp = httpx.post(
    "https://api.example.com/v1/predict",
    json={
        "stock_code": "068270",
        "target_return": 10,
        "holding_period": 14,
    },
    timeout=10,
)
resp.raise_for_status()
data = resp.json()
print(f"확률: {data['probability']}, 판단: {data['decision']}")
print(data["analysis"])
```

---

## 12. API 인수 기준

- [ ] OpenAPI 스펙이 `GET /openapi.json`으로 노출
- [ ] 모든 4xx/5xx 응답이 §1.3 공통 에러 스키마 준수
- [ ] `X-Request-ID` 헤더가 응답에 echo됨
- [ ] LLM 실패 시 200 + degraded response 동작
- [ ] Rate limit 동작 + 헤더 노출
- [ ] `/readyz`가 모델 로드 실패를 503으로 정확히 반영
- [ ] `/predict`의 응답 시간이 SLA 만족
