"""
v2 모델 기반 Mock Agent 백테스트 (15일).

- ML 모델: v2 (time-decay weights, half_life=126, 확정 파라미터)
- 학습 기간: TRAIN_END_DATE 이전 전체 데이터
- 검증 기간: 2024-04-08 ~ 2024-04-29 (15일, 상승률 46.7% 균형 구간)
- ML 신호 임계값: 0.48 (v2 A-3 선정)
- 결과: project_test/output/backtest_results.csv + test_metadata.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from mock_agent import get_mock_agent_signal
from signal_integration import SignalIntegrator
from config import FEATURE_COLS, TARGET_COL, DATASET_FILE

TRAIN_END_DATE = "2024-04-05"
TEST_START_DATE = "2024-04-08"
TEST_END_DATE   = "2024-04-29"
THRESHOLD       = 0.48    # v2 A-3 확정 임계값
HALF_LIFE_DAYS  = 126

OUTPUT_DIR  = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

V2_PARAMS = {
    "n_estimators":     500,
    "max_depth":        5,
    "learning_rate":    0.01,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "objective":        "binary:logistic",
    "eval_metric":      "logloss",
    "random_state":     42,
}


def make_time_weights(dates: pd.Series, half_life_days: int) -> np.ndarray:
    days_ago = (dates.max() - dates).dt.days.astype(float).values
    weights = np.exp(-np.log(2) * days_ago / half_life_days)
    return weights / weights.mean()


# ============================================================
# 1. 데이터 로드 및 분리
# ============================================================
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

df_train = df[df["Date"] <= TRAIN_END_DATE].copy()
df_test  = df[(df["Date"] >= TEST_START_DATE) & (df["Date"] <= TEST_END_DATE)].copy()

print(f"학습 데이터: {df_train['Date'].iloc[0].date()} ~ {df_train['Date'].iloc[-1].date()} ({len(df_train)}일)")
print(f"검증 데이터: {df_test['Date'].iloc[0].date()} ~ {df_test['Date'].iloc[-1].date()} ({len(df_test)}일)")

# ============================================================
# 2. v2 모델 학습 (time-decay weights 적용)
# ============================================================
X_train = df_train[FEATURE_COLS]
y_train = np.where(df_train[TARGET_COL] > 0, 1, 0)
w_train = make_time_weights(df_train["Date"], HALF_LIFE_DAYS)

model = xgb.XGBClassifier(**V2_PARAMS)
model.fit(X_train, y_train, sample_weight=w_train)
print(f"v2 모델 학습 완료 (half_life={HALF_LIFE_DAYS}, threshold={THRESHOLD})")

integrator = SignalIntegrator(model)

# ============================================================
# 3. 일별 신호 생성 및 실제 결과 비교
# ============================================================
print("\n" + "=" * 75)
print(f"{'Date':<12} {'ML_Proba':>9} {'ML':>6} {'Agent':>6} {'Conf':>6} {'Pos':<8} {'Actual':>6} {'ML_OK':>6} {'Int_OK':>6}")
print("=" * 75)

records = []

for _, row in df_test.iterrows():
    ref_date  = row["Date"].date()
    X         = pd.DataFrame([row[FEATURE_COLS]])
    ml_proba  = float(model.predict_proba(X)[0, 1])

    actual_up = bool(row[TARGET_COL] > 0)
    actual    = "상승" if actual_up else "하락"

    # v2 임계값 0.48 적용
    ml_signal  = "BUY" if ml_proba >= THRESHOLD else "HOLD"
    ml_correct = (ml_proba >= THRESHOLD) == actual_up

    agent_resp = get_mock_agent_signal(ml_proba, ref_date)
    result     = integrator.integrate(ml_proba, agent_resp)
    position   = result["position"]
    size       = result["size"]

    if position == "LONG":
        integrated_correct = actual_up
    elif position == "SHORT":
        integrated_correct = not actual_up
    else:
        integrated_correct = None  # NEUTRAL

    records.append({
        "Date":               str(ref_date),
        "ML_Proba":           round(ml_proba, 4),
        "ML_Signal":          ml_signal,
        "Agent_Signal":       agent_resp["signal"],
        "Agent_Conf":         agent_resp["confidence"],
        "Final_Position":     position,
        "Size":               size,
        "Actual_Result":      actual,
        "ML_Correct":         ml_correct,
        "Integrated_Correct": integrated_correct,
    })

    ml_ok  = "✓" if ml_correct else "✗"
    int_ok = "✓" if integrated_correct is True else ("✗" if integrated_correct is False else "-")
    print(f"{str(ref_date):<12} {ml_proba:>9.4f} {ml_signal:>6} {agent_resp['signal']:>6} "
          f"{agent_resp['confidence']:>6.3f} {position:<8} {actual:>6} {ml_ok:>6} {int_ok:>6}")

print("=" * 75)

# ============================================================
# 4. 저장
# ============================================================
results_df = pd.DataFrame(records)
results_df.to_csv(OUTPUT_DIR / "backtest_results.csv", index=False, encoding="utf-8")

metadata = {
    "test_start_date": str(df_test["Date"].iloc[0].date()),
    "test_end_date":   str(df_test["Date"].iloc[-1].date()),
    "train_end_date":  TRAIN_END_DATE,
    "model_version":   "v2",
    "half_life_days":  HALF_LIFE_DAYS,
    "threshold":       THRESHOLD,
    "train_days":      len(df_train),
    "test_days":       len(df_test),
}
with open(OUTPUT_DIR / "test_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"\n결과 저장: {OUTPUT_DIR / 'backtest_results.csv'}")
print("백테스트 완료 — evaluator.py를 실행하여 결과를 분석하세요.")
