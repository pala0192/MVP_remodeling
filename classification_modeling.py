import json
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
from datetime import datetime
from config import FEATURE_COLS, TARGET_COL, DATASET_FILE, MODEL_DIR

warnings.filterwarnings("ignore")

# ============================================================
# v2 파라미터 (A-2 Phase 3 확정)
# ============================================================
HALF_LIFE_DAYS = 126  # 6개월 반감기
THRESHOLD = 0.48       # A-3 선정 임계값

PARAMS = {
    "n_estimators":     500,
    "max_depth":        3,
    "learning_rate":    0.01,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "objective":        "binary:logistic",
    "eval_metric":      "logloss",
    "random_state":     42,
}


def make_time_weights(dates: pd.Series, half_life_days: int) -> np.ndarray:
    """지수 감쇠 가중치 - 최신 데이터일수록 높은 가중치."""
    days_ago = (dates.max() - dates).dt.days.astype(float).values
    weights = np.exp(-np.log(2) * days_ago / half_life_days)
    return weights / weights.mean()  # 평균 = 1 정규화


# ============================================================
# 1. 데이터 로드
# ============================================================
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# 오버피팅/데이터 누수 방지를 위한 In-Sample 분리 (2024년 말까지만 학습)
df_train = df[df["Date"] <= "2024-12-31"].copy().reset_index(drop=True)

X = df_train[FEATURE_COLS]
y_clf = np.where(df_train[TARGET_COL] > 0, 1, 0)

# ============================================================
# 2. TimeSeriesSplit CV (v2 파라미터 적용)
# ============================================================
print("=" * 55)
print("v2 분류 모델 - 시계열 교차 검증 (half_life=126)")
print("=" * 55)

tscv = TimeSeriesSplit(n_splits=5)
acc_list, prec_list, rec_list, f1_list = [], [], [], []

for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
    X_tr, y_tr = X.iloc[tr_idx], y_clf[tr_idx]
    X_te, y_te = X.iloc[te_idx], y_clf[te_idx]

    # time-decay 가중치 (각 fold 학습 데이터 기준)
    w = make_time_weights(df_train["Date"].iloc[tr_idx], HALF_LIFE_DAYS)

    model = xgb.XGBClassifier(**PARAMS)
    model.fit(X_tr, y_tr, sample_weight=w)

    y_pred = (model.predict_proba(X_te)[:, 1] >= THRESHOLD).astype(int)

    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred, zero_division=0)
    f1   = f1_score(y_te, y_pred, zero_division=0)

    acc_list.append(acc)
    prec_list.append(prec)
    rec_list.append(rec)
    f1_list.append(f1)

    s = df_train["Date"].iloc[te_idx[0]].strftime("%Y-%m")
    e = df_train["Date"].iloc[te_idx[-1]].strftime("%Y-%m")
    print(f"Fold {fold+1} | {s} ~ {e} | Acc: {acc*100:.2f}% | Prec: {prec*100:.2f}%")

print("-" * 55)
print(f"평균 Accuracy  : {np.mean(acc_list)*100:.2f}%")
print(f"평균 Precision : {np.mean(prec_list)*100:.2f}%")
print(f"평균 Recall    : {np.mean(rec_list)*100:.2f}%")
print(f"평균 F1        : {np.mean(f1_list):.4f}")
print("=" * 55)

# ============================================================
# 3. 최종 모델 - 전체 데이터 + time-decay 가중치
# ============================================================
print("\n전체 학습 데이터(In-Sample) + time-decay 가중치로 최종 모델 학습...")

w_all = make_time_weights(df_train["Date"], HALF_LIFE_DAYS)
final_model = xgb.XGBClassifier(**PARAMS)
final_model.fit(X, y_clf, sample_weight=w_all)

MODEL_DIR.mkdir(exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d")
avg_acc = np.mean(acc_list)
model_filename = f"xgb_kospi200_v4_{timestamp}_{avg_acc:.3f}.json"
model_path = MODEL_DIR / model_filename
final_model.save_model(model_path)

metadata = {
    "model_path":      str(model_path),
    "train_date":      timestamp,
    "model_version":   "v4",
    "half_life_days":  HALF_LIFE_DAYS,
    "threshold":       THRESHOLD,
    "accuracy":        round(avg_acc, 4),
    "precision":       round(np.mean(prec_list), 4),
    "recall":          round(np.mean(rec_list), 4),
    "f1":              round(np.mean(f1_list), 4),
    "features":        FEATURE_COLS,
    "trained_samples": len(X),
}
with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"모델 저장: {model_path}")
print(f"메타데이터: {MODEL_DIR / 'model_metadata.json'}")
print("완료.")
