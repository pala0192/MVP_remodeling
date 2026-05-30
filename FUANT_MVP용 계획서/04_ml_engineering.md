# 04. ML 모델 엔지니어링 명세서

> PRD 4장(모델 구조), 5장(학습 데이터), 12장(평가), 13장(백테스트)을 구현 단위로 풀어쓴 문서.

---

## 1. 모델군 정의

PRD 4장에 따라 **holding_period에 따라 3개의 분류기**를 학습한다.

| 모델 | holding_period 범위 | 학습 row 수 추정 | 모델 ID 명명 규칙 |
|------|---------------------|------------------|-------------------|
| `xgb_short` | `{1, 3, 5}` | ~300K | `xgb_short_v{semver}` |
| `xgb_mid`   | `{7, 14}`   | ~200K | `xgb_mid_v{semver}` |
| `xgb_long`  | `{21, 30}`  | ~200K | `xgb_long_v{semver}` |

세 모델 모두:
- **동일한 feature space** 사용 (silver의 28개 feature + `holding_period`(numeric) + `target_return`(numeric) + `stock_code`(categorical, label-encoded))
- **동일한 label 정의** (PRD 3장)
- 단, 학습 row의 holding_period 필터만 다름

---

## 2. Feature 명세 (모델 입력 X)

### 2.1 Feature 리스트 (총 31개)

```python
NUMERIC_FEATURES = [
    # 기술지표 (5)
    "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14",
    # 거래 (4)
    "volume_z20", "value_z20", "close_minus_open", "intraday_return",
    # 가격 dynamics (4)
    "ret_1d", "ret_5d", "ret_20d", "vol_20d",
    # 옵션 (3, nullable)
    "option_atm_iv", "option_volume", "option_open_interest",
    # 시장 regime (10)
    "kospi_volatility",
    "kr_gov_30y_level", "kr_gov_30y_chg_1d", "kr_gov_30y_chg_5d",
    "usdkrw_level", "usdkrw_ret_1d", "usdkrw_ret_5d",
    "nasdaq_ret_1d", "nasdaq_ret_5d", "nasdaq_ret_20d",
    # 조건 (2)
    "holding_period", "target_return",
]
CATEGORICAL_FEATURES = ["stock_code", "has_option"]  # has_option ∈ {0,1}, stock_code label-encoded

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # 총 31개
LABEL = "label"
```

### 2.2 학습 시 명시적 제외 컬럼

```python
EXCLUDED_COLUMNS = {
    "forward_return",   # leakage 가능
    "date",             # 시간 누설 가능 (단, 일부 패턴 학습 위해 별도 feature로 변환 가능 — MVP에서는 제외)
    "as_of_date",
    "feature_version",
    "ingested_at",
}
```

학습 코드는 `assert set(X.columns).isdisjoint(EXCLUDED_COLUMNS)`로 강제.

### 2.3 stock_code 인코딩

```python
STOCK_CODE_MAP = {
    "373220": 0,  # LG에너지솔루션
    "034020": 1,  # 두산에너빌리티
    "068270": 2,  # 셀트리온
    "138040": 3,  # 메리츠금융지주
    "003230": 4,  # 삼양식품
}
```

XGBoost는 categorical을 numeric으로 받아도 동작하지만, `enable_categorical=True` + `pd.CategoricalDtype` 사용을 권장. **결정**: MVP에서는 단순히 label-encoded numeric으로 처리하고, future work에서 native categorical로 전환.

---

## 3. XGBoost 하이퍼파라미터 (3 모델 동일 base, period별 미세조정)

### 3.1 Base 설정

```yaml
# training/configs/_base.yaml
objective: binary:logistic
eval_metric: [logloss, aucpr]
tree_method: hist
device: cpu
seed: 42

# Regularization 우선 — 금융 시계열은 노이즈가 큼
max_depth: 5
min_child_weight: 50
gamma: 0.1
reg_alpha: 0.1
reg_lambda: 1.0
subsample: 0.8
colsample_bytree: 0.8

# Learning
learning_rate: 0.05
n_estimators: 1000
early_stopping_rounds: 50
```

### 3.2 모델별 차이

```yaml
# training/configs/short.yaml (1,3,5일)
holding_periods: [1, 3, 5]
max_depth: 4              # 단기는 노이즈 더 큼 → 얕게
learning_rate: 0.03
n_estimators: 1500

# training/configs/mid.yaml (7,14일)
holding_periods: [7, 14]
max_depth: 5
learning_rate: 0.05
n_estimators: 1000

# training/configs/long.yaml (21,30일)
holding_periods: [21, 30]
max_depth: 6
learning_rate: 0.05
n_estimators: 1000
```

### 3.3 Class Imbalance 처리

PRD 16장 risk #1. `target_return=30, holding_period=1`처럼 극단적 조합은 양성 비율 < 1%.

**전략**:
1. 학습 시 `scale_pos_weight = (#neg / #pos)` 적용 (모델별로 계산)
2. (h, r) 조합별 imbalance가 너무 심한 경우(< 0.5%), 해당 조합 row를 학습에서 **제외**하고 추론 시 "데이터 부족" 응답

```python
def compute_scale_pos_weight(y):
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return float(neg) / max(pos, 1)

EXTREME_IMBALANCE_THRESHOLD = 0.005  # 0.5%
def filter_extreme_combos(df):
    rate = df.groupby(["holding_period","target_return"])["label"].mean()
    bad = rate[rate < EXTREME_IMBALANCE_THRESHOLD].index
    mask = df.set_index(["holding_period","target_return"]).index.isin(bad)
    return df[~mask], list(bad)
```

제외된 조합은 모델 메타데이터에 기록 → 인퍼런스에서 해당 조합 요청 시 `error_code: EXTREME_RETURN_NOT_SUPPORTED`.

---

## 4. 학습 절차 (Pseudocode + 핵심 코드)

### 4.1 메인 학습 함수

```python
# training/train.py
import xgboost as xgb
import mlflow
from sklearn.calibration import CalibratedClassifierCV

def train_one_model(name: str, cfg: dict, training_rows: pd.DataFrame):
    df = training_rows[training_rows["holding_period"].isin(cfg["holding_periods"])]
    df, dropped_combos = filter_extreme_combos(df)
    
    # === Walk-Forward Validation ===
    fold_metrics = []
    final_model = None  # 마지막 fold (전체 데이터) 학습 모델
    final_calibrator = None
    
    splits = list(walk_forward_splits(df))
    for i, (train_df, valid_df) in enumerate(splits):
        X_tr, y_tr = train_df[FEATURES], train_df["label"]
        X_va, y_va = valid_df[FEATURES], valid_df["label"]
        
        spw = compute_scale_pos_weight(y_tr)
        
        model = xgb.XGBClassifier(
            **cfg["xgb_params"],
            scale_pos_weight=spw,
            use_label_encoder=False,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        
        # Calibration (Platt) on validation
        raw_va = model.predict_proba(X_va)[:, 1]
        calibrator = fit_platt_scaler(raw_va, y_va)
        cal_va = apply_platt(calibrator, raw_va)
        
        metrics = evaluate(y_va, cal_va, threshold=0.5)
        metrics["fold"] = i
        fold_metrics.append(metrics)
        
        final_model = model
        final_calibrator = calibrator
        
        mlflow.log_metrics({f"fold{i}_{k}": v for k, v in metrics.items() if isinstance(v, (int,float))})
    
    # === 최종 모델 학습 (전체 기간 train) ===
    # → MVP: 마지막 fold의 train+valid를 합쳐 한 번 더 fit (안정성)
    full_train = df  # purge는 walk_forward 안에서만 의미가 있고, 최종 모델은 전체 사용
    X_full, y_full = full_train[FEATURES], full_train["label"]
    spw_full = compute_scale_pos_weight(y_full)
    
    final_model = xgb.XGBClassifier(**cfg["xgb_params"], scale_pos_weight=spw_full)
    final_model.fit(X_full, y_full, verbose=False)
    
    # Calibration: 마지막 fold valid에서 학습된 것을 그대로 사용
    # (전체에 대해 calibration은 적합한 holdout이 없음 → fold 기반 calibrator 채택)
    
    # === MLflow logging ===
    with mlflow.start_run(run_name=name):
        mlflow.log_params(cfg["xgb_params"])
        mlflow.log_metric("cv_mean_pr_auc", np.mean([m["pr_auc"] for m in fold_metrics]))
        mlflow.log_metric("cv_mean_f1",     np.mean([m["f1"] for m in fold_metrics]))
        mlflow.log_metric("cv_mean_precision", np.mean([m["precision"] for m in fold_metrics]))
        mlflow.log_metric("cv_mean_recall", np.mean([m["recall"] for m in fold_metrics]))
        
        mlflow.xgboost.log_model(final_model, name)
        mlflow.log_dict({"dropped_combos": dropped_combos}, "dropped_combos.json")
        joblib.dump(final_calibrator, f"/tmp/{name}_calibrator.joblib")
        mlflow.log_artifact(f"/tmp/{name}_calibrator.joblib")
        
        return final_model, final_calibrator, fold_metrics
```

### 4.2 Platt Scaling 구현

```python
# training/calibration.py
from sklearn.linear_model import LogisticRegression
import numpy as np

def fit_platt_scaler(raw_scores: np.ndarray, y: np.ndarray):
    """raw_scores: XGBoost predict_proba[:,1]"""
    # logit 변환 후 LR 적합
    eps = 1e-6
    raw_scores = np.clip(raw_scores, eps, 1 - eps)
    logits = np.log(raw_scores / (1 - raw_scores)).reshape(-1, 1)
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logits, y)
    return lr  # 직렬화 후 추론 시 그대로 사용

def apply_platt(calibrator, raw_scores: np.ndarray) -> np.ndarray:
    eps = 1e-6
    raw_scores = np.clip(raw_scores, eps, 1 - eps)
    logits = np.log(raw_scores / (1 - raw_scores)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]
```

### 4.3 평가 (PRD 12장)

```python
# training/evaluate.py
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             confusion_matrix, average_precision_score)

def evaluate(y_true, p_pred, threshold=0.5) -> dict:
    y_hat = (p_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_hat)
    return {
        "precision": precision_score(y_true, y_hat, zero_division=0),
        "recall":    recall_score(y_true, y_hat, zero_division=0),
        "f1":        f1_score(y_true, y_hat, zero_division=0),
        "pr_auc":    average_precision_score(y_true, p_pred),
        "tn": int(cm[0,0]), "fp": int(cm[0,1]),
        "fn": int(cm[1,0]), "tp": int(cm[1,1]),
        "positive_rate": float((y_true==1).mean()),
    }
```

### 4.4 Leakage 의심 신호 자동 감지 (PRD 13장)

```python
# training/leakage_check.py
def warn_if_suspicious(metrics: dict) -> list[str]:
    warnings = []
    if metrics["precision"] >= 0.95:
        warnings.append("Precision ≥ 0.95 — possible leakage")
    if metrics["pr_auc"] >= 0.95 and metrics["positive_rate"] < 0.30:
        warnings.append("PR-AUC suspiciously high vs base rate")
    return warnings
```

CI 게이트: precision ≥ 0.97인 fold가 1개라도 있으면 **학습 산출물 promote 차단**.

---

## 5. 모델 저장 / 로드

### 5.1 MLflow에 저장되는 아티팩트

```
mlflow_runs/
└── runs/{run_id}/
    ├── artifacts/
    │   ├── xgb_short/           # MLflow XGBoost flavor
    │   │   └── model.xgb
    │   ├── xgb_short_calibrator.joblib
    │   ├── dropped_combos.json
    │   └── feature_list.json    # 학습 시 사용된 컬럼 순서
    ├── metrics
    └── params
```

### 5.2 Model Registry 단계

| Stage | 의미 |
|-------|------|
| `Staging` | 학습 완료, 시험 중 |
| `Production` | 인퍼런스 서비스가 로드하는 버전 |
| `Archived` | 이전 prod 모델 |

승격 절차 (`scripts/promote_model.py`):
```bash
python scripts/promote_model.py --name xgb_short --version 3 --stage Production
```
승격 시 자동 검사:
- 모든 fold의 precision/recall이 leakage 의심 신호 미발생
- 이전 prod 대비 평균 PR-AUC ≥ 95% (성능 회귀 방지)

### 5.3 추론 시 로드

```python
# services/ml/loader.py
from functools import lru_cache
import mlflow.xgboost
import joblib

@lru_cache(maxsize=3)
def load_model_bundle(name: str, version: str):
    model = mlflow.xgboost.load_model(f"models:/{name}/{version}")
    cal_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{name}/{version}",
        dst_path="/tmp/mdl",
    )
    calibrator = joblib.load(f"{cal_path}/{name}_calibrator.joblib")
    feature_list = json.load(open(f"{cal_path}/feature_list.json"))
    return model, calibrator, feature_list
```

`lru_cache(maxsize=3)`: Short/Mid/Long 3개를 메모리에 상주.

---

## 6. 모델 라우팅 (추론)

```python
# services/ml/router.py
SHORT = {1, 3, 5}
MID   = {7, 14}
LONG  = {21, 30}

def route(holding_period: int) -> str:
    if holding_period in SHORT: return "xgb_short"
    if holding_period in MID:   return "xgb_mid"
    if holding_period in LONG:  return "xgb_long"
    raise ValueError(f"invalid holding_period: {holding_period}")
```

추론 함수:
```python
# services/ml/predict.py
def ml_predict(req: PredictRequest, *, as_of: datetime) -> MLResult:
    feat_row = load_features_latest(req.stock_code)
    check_staleness(feat_row.as_of_date, as_of)
    
    # extreme combo 차단
    name = route(req.holding_period)
    bundle = load_model_bundle(name, MODEL_VERSIONS[name])
    if (req.holding_period, req.target_return) in bundle.dropped_combos:
        raise ExtremeReturnNotSupported(req.holding_period, req.target_return)
    
    X = build_inference_x(feat_row, req)  # DataFrame 1 row, 컬럼 순서 = feature_list
    raw = bundle.model.predict_proba(X)[:, 1][0]
    base = float(apply_platt(bundle.calibrator, np.array([raw]))[0])
    
    return MLResult(
        base_probability=base,
        model_name=name,
        model_version=MODEL_VERSIONS[name],
        feature_version=feat_row.feature_version,
        as_of_date=feat_row.as_of_date,
    )
```

---

## 7. 단일 행 추론 입력 X 구성

```python
def build_inference_x(feat_row, req):
    row = {c: getattr(feat_row, c) for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
           if c not in {"holding_period", "target_return"}}
    row["holding_period"] = req.holding_period
    row["target_return"]  = float(req.target_return)
    row["stock_code"]     = STOCK_CODE_MAP[req.stock_code]
    
    # 옵션 결측 처리
    row["has_option"] = 0 if feat_row.option_atm_iv is None else 1
    
    # feature_list 순서대로 DataFrame
    return pd.DataFrame([row])[bundle.feature_list]
```

---

## 8. 학습 재현성

### 8.1 시드 고정
- `seed: 42` (xgb), `random_state: 42` (sklearn), `np.random.seed(42)`

### 8.2 학습 메타데이터 (MLflow에 저장 필수)
- Python / xgboost / sklearn / pandas 버전
- `feature_version` (silver 스키마 버전)
- training_rows.parquet 의 sha256
- git commit hash

### 8.3 재학습 트리거
- 정기: 분기 1회 (수동 트리거)
- 강제: feature pipeline 변경 시, 종목 추가 시
- **자동 재학습은 MVP 단계에서 도입하지 않는다** — 운영 안정성 우선

---

## 9. 평가 리포트 자동 생성

`training/evaluate.py` 실행 시 다음을 산출:

1. **fold별 P/R/F1/PR-AUC 표**
2. **fold별 Confusion Matrix**
3. **(h, r) 조합별 평균 양성률 vs 평균 예측확률 calibration plot** (reliability diagram)
4. **Feature importance** (xgb.feature_importances_, gain 기준 top 15)
5. **Leakage 의심 신호 리스트**

리포트는 markdown으로 MLflow artifact에 저장 + Slack 자동 첨부.

---

## 10. 예측 신뢰도 게이트 (운영 시)

추론 응답에 다음 메타데이터 함께 반환:
```python
class MLResult(BaseModel):
    base_probability: float
    model_name: str
    model_version: str
    feature_version: str
    as_of_date: date
    confidence_flag: Literal["normal", "low_support"]  # train 데이터의 해당 (h, r) 조합에 row 수가 적으면 "low_support"
```

`low_support`는 학습 시 (h, r) 조합 row 수 < 500이면 표시. Fusion 단계에서 응답 메시지에 반영.

---

## 11. 모델 모니터링 (운영 후)

### 11.1 일배치 점검 (운영 7일차 이후 활성화)

- 매일 자정, 30일 전 추론 결과들에 대해 **실현 여부 라벨 백필**
- 일자별 precision/recall 트래킹 (Datadog dashboard)
- **drift 알람**: precision이 학습 시 대비 -20%p 이상 하락 시 알람

### 11.2 Feature drift 점검

- 각 numeric feature의 분포(p50/p95)를 학습셋 vs 최근 30일 운영 데이터로 비교
- PSI(Population Stability Index) > 0.25면 경고

---

## 12. 학습 파이프라인 실행

```bash
# 1. training_rows 빌드 (data_engineering의 outputs)
python training/build_dataset.py \
    --silver s3://.../silver/joined_features.parquet \
    --output s3://.../training/training_rows.parquet

# 2. 3개 모델 학습 (각자 5~30분)
python training/train.py --config training/configs/short.yaml
python training/train.py --config training/configs/mid.yaml
python training/train.py --config training/configs/long.yaml

# 3. 평가 리포트 생성
python training/evaluate.py --run-ids xxx,yyy,zzz --output report.md

# 4. 검증 후 promote
python scripts/promote_model.py --name xgb_short --version 3 --stage Production
python scripts/promote_model.py --name xgb_mid   --version 3 --stage Production
python scripts/promote_model.py --name xgb_long  --version 3 --stage Production
```

---

## 13. ML 모듈 인수 기준

- [ ] 3개 모델(xgb_short/mid/long)이 모두 MLflow에 등록되어 있다
- [ ] 각 모델의 walk-forward 평균 F1 ≥ 0.30 (PRD에 수치 목표 없음, 베이스라인으로 설정)
- [ ] Calibration plot이 reasonable (Expected Calibration Error < 0.1)
- [ ] 어떤 fold도 precision ≥ 0.97이 아니다 (leakage 게이트)
- [ ] `services/ml/predict.py`가 응답 시간 < 100ms (캐시된 모델로)
- [ ] `dropped_combos.json`에 차단된 (h,r) 조합이 명시되어 있음 (예: (1, 30))
