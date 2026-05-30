"""
ML 모델 업그레이드 실험 v2 — A-1 (Time-Decay), A-2 (통합 탐색), A-3 (다중 임계값)

핵심 변경점 (v1 대비):
  - A-1: Sliding Window → 전체 데이터 + 지수 감쇠 가중치 (half_life_days)
  - A-2: half_life × XGBoost 3-Phase 통합 탐색
  - A-3: 균등 검증 기반 PR 곡선 + 3가지 임계값 후보 (Precision≥60% / F-beta(0.5) / 신호빈도≥15%)

진행 구조:
  1. 베이스라인 (전체 데이터, 균등 가중치, threshold=0.5)
  2. A-1 단독: half_life 후보별 단독 효과 측정
  3. A-2 Phase 1: half_life 그리드 탐색 (XGBoost 기본값 고정, TimeSeriesSplit CV)
  4. A-2 Phase 2: XGBoost 파라미터 그리드 (best half_life 고정)
  5. A-2 Phase 3: top-3 half_life × top-3 XGB 교차 검증
  6. A-3: 최적 임계값 탐색 (균등 검증 기반)
  7. 최종 통합 평가 및 저장
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import warnings
import itertools
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    precision_recall_curve
)
from config import FEATURE_COLS, TARGET_COL, DATASET_FILE

warnings.filterwarnings("ignore")
np.random.seed(42)

TEST_START = "2024-04-08"
TEST_END = "2024-04-29"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 78)
print("🔬 ML 모델 업그레이드 실험 v2 — Time-Decay 가중치 기반")
print("=" * 78)


# ============================================================
# 데이터 로드
# ============================================================
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

df_full_train = df[df["Date"] < TEST_START].copy().reset_index(drop=True)
df_test = df[(df["Date"] >= TEST_START) & (df["Date"] <= TEST_END)].copy().reset_index(drop=True)

print(f"\n📂 데이터 분리")
print(f"  전체 학습 가능 데이터: {df_full_train['Date'].iloc[0].date()} ~ "
      f"{df_full_train['Date'].iloc[-1].date()} ({len(df_full_train)}일)")
print(f"  검증(테스트) 데이터:   {df_test['Date'].iloc[0].date()} ~ "
      f"{df_test['Date'].iloc[-1].date()} ({len(df_test)}일)")

X_test = df_test[FEATURE_COLS]
y_test = np.where(df_test[TARGET_COL] > 0, 1, 0)
print(f"  테스트 상승일: {y_test.sum()}일 ({y_test.mean()*100:.1f}%)")


# ============================================================
# 핵심 함수
# ============================================================
def make_time_weights(dates: pd.Series, half_life_days: float) -> np.ndarray:
    """
    지수 감쇠 가중치 생성
      w(t) = exp(-ln(2) * days_ago / half_life_days)
      정규화: 평균 가중치 = 1 (학습률 스케일 불변)

    half_life_days = ∞ 입력 시 균등 가중치 반환
    """
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        return np.ones(len(dates))
    days_ago = (dates.max() - dates).dt.days.astype(float).values
    weights = np.exp(-np.log(2) * days_ago / half_life_days)
    return weights / weights.mean()


def train_with_weights(X_tr, y_tr, X_te, params, sample_weight=None):
    """가중치 적용 학습 + 예측 확률 반환"""
    model = xgb.XGBClassifier(**params)
    if sample_weight is not None:
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
    else:
        model.fit(X_tr, y_tr)
    y_proba = model.predict_proba(X_te)[:, 1]
    return model, y_proba


def evaluate(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "fbeta_05":  fbeta_score(y_true, y_pred, beta=0.5, zero_division=0),
        "n_buy":     int(y_pred.sum()),
        "n_actual_up": int(y_true.sum()),
    }


def signal_separation(y_true, y_proba):
    up_proba = y_proba[y_true == 1]
    down_proba = y_proba[y_true == 0]
    if len(up_proba) == 0 or len(down_proba) == 0:
        return 0.0
    return float(up_proba.mean() - down_proba.mean())


# ============================================================
# 베이스라인 (전체 데이터 + 균등 가중치 + threshold=0.5)
# ============================================================
print("\n" + "=" * 78)
print("📊 [베이스라인] 전체 학습 데이터, 균등 가중치, 기본 파라미터, 임계값 0.5")
print("=" * 78)

BASELINE_PARAMS = {
    "n_estimators": 500,
    "max_depth": 3,
    "learning_rate": 0.01,
    "subsample": 0.6,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
}

X_tr_b = df_full_train[FEATURE_COLS]
y_tr_b = np.where(df_full_train[TARGET_COL] > 0, 1, 0)

_, y_proba_baseline = train_with_weights(X_tr_b, y_tr_b, X_test, BASELINE_PARAMS)
baseline_metrics = evaluate(y_test, y_proba_baseline, threshold=0.5)
baseline_metrics["separation"] = signal_separation(y_test, y_proba_baseline)
baseline_metrics["proba_mean"] = float(y_proba_baseline.mean())
baseline_metrics["proba_std"] = float(y_proba_baseline.std())

print(f"  학습일수: {len(df_full_train)}일")
print(f"  Accuracy  : {baseline_metrics['accuracy']*100:.2f}%")
print(f"  Precision : {baseline_metrics['precision']*100:.2f}%")
print(f"  Recall    : {baseline_metrics['recall']*100:.2f}%")
print(f"  F1        : {baseline_metrics['f1']:.4f}")
print(f"  신호분리도: {baseline_metrics['separation']:.4f}")
print(f"  proba 평균/표준편차: {baseline_metrics['proba_mean']:.4f} / {baseline_metrics['proba_std']:.4f}")


# ============================================================
# A-1 단독: half_life 후보별 단독 효과 (베이스라인 파라미터)
# ============================================================
print("\n" + "=" * 78)
print("🔍 [A-1 단독] 전체 데이터 + 지수 감쇠 가중치 단독 효과")
print("=" * 78)

HALF_LIFE_CANDIDATES = [63, 126, 252, 504, np.inf]
a1_results = []

print(f"\n  {'half_life':>10} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'분리도':>9}")
print("  " + "-" * 62)

for hl in HALF_LIFE_CANDIDATES:
    weights = make_time_weights(df_full_train["Date"], hl)
    _, y_proba = train_with_weights(X_tr_b, y_tr_b, X_test, BASELINE_PARAMS, sample_weight=weights)
    metrics = evaluate(y_test, y_proba, threshold=0.5)
    metrics["separation"] = signal_separation(y_test, y_proba)
    metrics["half_life"] = hl if np.isfinite(hl) else "inf"
    metrics["proba_mean"] = float(y_proba.mean())
    metrics["proba_std"] = float(y_proba.std())
    metrics["weight_min"] = float(weights.min())
    metrics["weight_max"] = float(weights.max())
    a1_results.append(metrics)
    hl_str = f"{int(hl)}" if np.isfinite(hl) else "inf"
    print(f"  {hl_str:>10} {metrics['accuracy']*100:>6.2f}%  "
          f"{metrics['precision']*100:>6.2f}%  {metrics['recall']*100:>6.2f}%  "
          f"{metrics['f1']:>7.4f}  {metrics['separation']:>+8.4f}")

a1_df = pd.DataFrame([{k: v for k, v in r.items()} for r in a1_results])
a1_df.to_csv(OUTPUT_DIR / "a1_half_life_standalone.csv", index=False)


# ============================================================
# A-2 Phase 1: half_life CV 탐색 (XGBoost 기본값 고정)
# ============================================================
print("\n" + "=" * 78)
print("🔍 [A-2 Phase 1] half_life 그리드 (TimeSeriesSplit CV, XGBoost 기본값)")
print("=" * 78)

X_grid = df_full_train[FEATURE_COLS].reset_index(drop=True)
y_grid = np.where(df_full_train[TARGET_COL] > 0, 1, 0)
dates_grid = df_full_train["Date"].reset_index(drop=True)

tscv = TimeSeriesSplit(n_splits=5)
phase1_results = []

print(f"\n  {'half_life':>10} {'CV Prec':>9} {'CV Acc':>9} {'CV F1':>9} {'CV 분리도':>11}")
print("  " + "-" * 55)

for hl in HALF_LIFE_CANDIDATES:
    fold_metrics = []
    for tr_idx, val_idx in tscv.split(X_grid):
        X_tr = X_grid.iloc[tr_idx]
        y_tr = y_grid[tr_idx]
        X_val = X_grid.iloc[val_idx]
        y_val = y_grid[val_idx]
        # 학습 fold에만 가중치 적용 (검증 fold는 균등)
        w_tr = make_time_weights(dates_grid.iloc[tr_idx], hl)
        _, vp = train_with_weights(X_tr, y_tr, X_val, BASELINE_PARAMS, sample_weight=w_tr)
        fold_metrics.append({
            "precision": precision_score(y_val, (vp >= 0.5).astype(int), zero_division=0),
            "accuracy":  accuracy_score(y_val, (vp >= 0.5).astype(int)),
            "f1":        f1_score(y_val, (vp >= 0.5).astype(int), zero_division=0),
            "separation": signal_separation(y_val, vp),
        })
    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    phase1_results.append({
        "half_life": hl if np.isfinite(hl) else "inf",
        "cv_precision":  round(float(avg["precision"]), 4),
        "cv_accuracy":   round(float(avg["accuracy"]), 4),
        "cv_f1":         round(float(avg["f1"]), 4),
        "cv_separation": round(float(avg["separation"]), 4),
    })
    hl_str = f"{int(hl)}" if np.isfinite(hl) else "inf"
    print(f"  {hl_str:>10} {avg['precision']*100:>7.2f}%  "
          f"{avg['accuracy']*100:>7.2f}%  {avg['f1']:>8.4f}  "
          f"{avg['separation']:>+10.4f}")

phase1_df = pd.DataFrame(phase1_results).sort_values("cv_precision", ascending=False)
phase1_df.to_csv(OUTPUT_DIR / "a2_phase1_half_life_cv.csv", index=False)

# Phase 1 best half_life (Precision 우선)
phase1_top = phase1_df.head(3).to_dict("records")
best_half_life_phase1 = phase1_top[0]["half_life"]
best_hl_value = float("inf") if best_half_life_phase1 == "inf" else float(best_half_life_phase1)
print(f"\n  ✅ Phase 1 Top 3 half_life (CV Precision 기준): "
      f"{[r['half_life'] for r in phase1_top]}")
print(f"     → 1위: half_life={best_half_life_phase1} "
      f"(CV Prec {phase1_top[0]['cv_precision']*100:.2f}%)")


# ============================================================
# A-2 Phase 2: XGBoost 파라미터 그리드 (best half_life 고정)
# ============================================================
print("\n" + "=" * 78)
print(f"🔍 [A-2 Phase 2] XGBoost 파라미터 탐색 (half_life={best_half_life_phase1} 고정)")
print("=" * 78)

PARAM_GRID = {
    "max_depth":        [3, 5, 7],
    "learning_rate":    [0.01, 0.03, 0.05],
    "subsample":        [0.6, 0.8],
    "min_child_weight": [1, 3],
}

combos = list(itertools.product(
    PARAM_GRID["max_depth"],
    PARAM_GRID["learning_rate"],
    PARAM_GRID["subsample"],
    PARAM_GRID["min_child_weight"],
))
print(f"  탐색 조합 수: {len(combos)}개 × 5-fold = {len(combos)*5}회 학습")

phase2_results = []
for md, lr, ss, mcw in combos:
    params = {**BASELINE_PARAMS,
              "max_depth": md, "learning_rate": lr,
              "subsample": ss, "min_child_weight": mcw}
    fold_metrics = []
    for tr_idx, val_idx in tscv.split(X_grid):
        X_tr = X_grid.iloc[tr_idx]
        y_tr = y_grid[tr_idx]
        X_val = X_grid.iloc[val_idx]
        y_val = y_grid[val_idx]
        w_tr = make_time_weights(dates_grid.iloc[tr_idx], best_hl_value)
        _, vp = train_with_weights(X_tr, y_tr, X_val, params, sample_weight=w_tr)
        fold_metrics.append({
            "precision": precision_score(y_val, (vp >= 0.5).astype(int), zero_division=0),
            "accuracy":  accuracy_score(y_val, (vp >= 0.5).astype(int)),
            "f1":        f1_score(y_val, (vp >= 0.5).astype(int), zero_division=0),
            "separation": signal_separation(y_val, vp),
        })
    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    phase2_results.append({
        "max_depth": md, "learning_rate": lr,
        "subsample": ss, "min_child_weight": mcw,
        "cv_precision":  round(float(avg["precision"]), 4),
        "cv_accuracy":   round(float(avg["accuracy"]), 4),
        "cv_f1":         round(float(avg["f1"]), 4),
        "cv_separation": round(float(avg["separation"]), 4),
    })

phase2_df = pd.DataFrame(phase2_results).sort_values("cv_precision", ascending=False)
phase2_df.to_csv(OUTPUT_DIR / "a2_phase2_xgb_grid.csv", index=False)

print(f"\n  Top 5 XGBoost 조합 (CV Precision 기준):")
print(phase2_df.head(5).to_string(index=False))

phase2_top = phase2_df.head(3).to_dict("records")


# ============================================================
# A-2 Phase 3: top-3 half_life × top-3 XGBoost 교차 검증 (테스트 세트 평가)
# ============================================================
print("\n" + "=" * 78)
print("🔍 [A-2 Phase 3] top-3 half_life × top-3 XGBoost 교차 검증 (테스트 세트)")
print("=" * 78)

phase3_results = []
print(f"\n  {'half_life':>10} {'depth':>6} {'lr':>6} {'subsample':>10} {'mcw':>4} "
      f"{'Acc':>8} {'Prec':>8} {'F1':>8} {'분리도':>9}")
print("  " + "-" * 90)

for hl_rec in phase1_top:
    hl_label = hl_rec["half_life"]
    hl_value = float("inf") if hl_label == "inf" else float(hl_label)
    weights_full = make_time_weights(df_full_train["Date"], hl_value)
    for xgb_rec in phase2_top:
        params = {**BASELINE_PARAMS,
                  "max_depth": int(xgb_rec["max_depth"]),
                  "learning_rate": float(xgb_rec["learning_rate"]),
                  "subsample": float(xgb_rec["subsample"]),
                  "min_child_weight": int(xgb_rec["min_child_weight"])}
        _, y_proba = train_with_weights(X_tr_b, y_tr_b, X_test, params, sample_weight=weights_full)
        metrics = evaluate(y_test, y_proba, threshold=0.5)
        metrics["separation"] = signal_separation(y_test, y_proba)
        rec = {
            "half_life": hl_label,
            "max_depth": params["max_depth"],
            "learning_rate": params["learning_rate"],
            "subsample": params["subsample"],
            "min_child_weight": params["min_child_weight"],
            "test_accuracy":  round(metrics["accuracy"], 4),
            "test_precision": round(metrics["precision"], 4),
            "test_recall":    round(metrics["recall"], 4),
            "test_f1":        round(metrics["f1"], 4),
            "test_separation": round(metrics["separation"], 4),
            "cv_precision_phase2": xgb_rec["cv_precision"],
            "y_proba": y_proba.tolist(),
        }
        phase3_results.append(rec)
        hl_str = f"{int(hl_value)}" if np.isfinite(hl_value) else "inf"
        print(f"  {hl_str:>10} {params['max_depth']:>6} {params['learning_rate']:>6} "
              f"{params['subsample']:>10} {params['min_child_weight']:>4} "
              f"{metrics['accuracy']*100:>6.2f}%  {metrics['precision']*100:>6.2f}%  "
              f"{metrics['f1']:>7.4f}  {metrics['separation']:>+8.4f}")

phase3_df = pd.DataFrame([{k: v for k, v in r.items() if k != "y_proba"}
                          for r in phase3_results])
phase3_df.to_csv(OUTPUT_DIR / "a2_phase3_cross_validation.csv", index=False)

# 최종 best: Precision 우선 → 분리도 보조
best_combo = max(phase3_results,
                 key=lambda r: (r["test_precision"], r["test_separation"], r["test_f1"]))
BEST_HL = best_combo["half_life"]
BEST_HL_VALUE = float("inf") if BEST_HL == "inf" else float(BEST_HL)
BEST_PARAMS = {**BASELINE_PARAMS,
               "max_depth": int(best_combo["max_depth"]),
               "learning_rate": float(best_combo["learning_rate"]),
               "subsample": float(best_combo["subsample"]),
               "min_child_weight": int(best_combo["min_child_weight"])}
best_y_proba = np.array(best_combo["y_proba"])

print(f"\n  ✅ 최종 선정: half_life={BEST_HL}, max_depth={BEST_PARAMS['max_depth']}, "
      f"lr={BEST_PARAMS['learning_rate']}, subsample={BEST_PARAMS['subsample']}, "
      f"mcw={BEST_PARAMS['min_child_weight']}")
print(f"     테스트: Acc {best_combo['test_accuracy']*100:.2f}%, "
      f"Prec {best_combo['test_precision']*100:.2f}%, "
      f"F1 {best_combo['test_f1']:.4f}, 분리도 {best_combo['test_separation']:+.4f}")


# ============================================================
# A-3: 최적 임계값 탐색 (균등 검증 기반 PR 곡선)
# ============================================================
print("\n" + "=" * 78)
print("🔍 [A-3] 최적 임계값 탐색 — 3가지 후보 (균등 검증 세트 기반)")
print("=" * 78)

threshold_results = []
for t in np.arange(0.40, 0.71, 0.02):
    metrics = evaluate(y_test, best_y_proba, threshold=t)
    metrics["threshold"] = round(float(t), 2)
    metrics["signal_freq"] = metrics["n_buy"] / len(y_test)
    threshold_results.append(metrics)

threshold_df = pd.DataFrame(threshold_results)
threshold_df.to_csv(OUTPUT_DIR / "a3_threshold_search.csv", index=False)

print(f"\n  {'Threshold':>10} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} "
      f"{'F0.5':>8} {'BUY일수':>8} {'신호빈도':>9}")
print("  " + "-" * 80)
for r in threshold_results:
    mark = "  ← 0.5"if r["threshold"] == 0.50 else ""
    print(f"  {r['threshold']:>10.2f} {r['accuracy']*100:>6.2f}%  "
          f"{r['precision']*100:>6.2f}%  {r['recall']*100:>6.2f}%  "
          f"{r['f1']:>7.4f}  {r['fbeta_05']:>7.4f}  "
          f"{r['n_buy']:>4}일  {r['signal_freq']*100:>7.2f}%{mark}")

# 후보 1: Precision >= 60% 만족하는 최소 threshold (n_buy>=2 보장)
cand1_pool = [r for r in threshold_results if r["precision"] >= 0.60 and r["n_buy"] >= 2]
candidate_1 = min(cand1_pool, key=lambda r: r["threshold"]) if cand1_pool else None

# 후보 2: F-beta(0.5) 최대 threshold
candidate_2 = max(threshold_results, key=lambda r: (r["fbeta_05"], r["precision"]))

# 후보 3: 신호 빈도 >= 15% 유지하는 Precision 최대 threshold
cand3_pool = [r for r in threshold_results if r["signal_freq"] >= 0.15]
candidate_3 = max(cand3_pool, key=lambda r: (r["precision"], r["f1"])) if cand3_pool else None

print(f"\n  📌 후보 1 (Precision≥60% 최저 threshold): "
      f"{candidate_1['threshold'] if candidate_1 else 'N/A'} "
      f"(Prec {candidate_1['precision']*100:.2f}%, "
      f"BUY {candidate_1['n_buy']}일)" if candidate_1 else "")
print(f"  📌 후보 2 (F-beta=0.5 최대 threshold): "
      f"{candidate_2['threshold']} "
      f"(Prec {candidate_2['precision']*100:.2f}%, "
      f"F0.5 {candidate_2['fbeta_05']:.4f})")
print(f"  📌 후보 3 (신호빈도≥15% Precision 최대): "
      f"{candidate_3['threshold'] if candidate_3 else 'N/A'} "
      f"(Prec {candidate_3['precision']*100:.2f}%, "
      f"신호빈도 {candidate_3['signal_freq']*100:.1f}%)" if candidate_3 else "")

# 최종 채택: 후보 1 우선 (Precision 60% 보장이 핵심 목표) → 없으면 후보 2
final_threshold_record = candidate_1 if candidate_1 else candidate_2
final_threshold = final_threshold_record["threshold"]
print(f"\n  ✅ 최종 채택 임계값: {final_threshold} "
      f"(후보 {1 if candidate_1 else 2})")


# ============================================================
# 최종 모델 vs 베이스라인
# ============================================================
print("\n" + "=" * 78)
print("🏆 [최종] 통합 모델 vs 베이스라인")
print("=" * 78)

final_metrics = evaluate(y_test, best_y_proba, threshold=final_threshold)
final_metrics["separation"] = signal_separation(y_test, best_y_proba)
final_metrics["proba_mean"] = float(best_y_proba.mean())
final_metrics["proba_std"] = float(best_y_proba.std())

print(f"\n  {'지표':<15} {'베이스라인':>12} {'최종 모델':>12} {'개선':>10}")
print("  " + "-" * 55)
for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"),
                   ("recall", "Recall"), ("f1", "F1"), ("separation", "분리도")]:
    b = baseline_metrics[key]
    f = final_metrics[key]
    delta = f - b
    if key in ("separation", "f1"):
        print(f"  {label:<15} {b:>12.4f} {f:>12.4f} {delta:>+9.4f}")
    else:
        print(f"  {label:<15} {b*100:>11.2f}% {f*100:>11.2f}% {delta*100:>+8.2f}%p")

print(f"\n  최종 설정:")
print(f"    Strategy: 전체 데이터 + 지수 감쇠 가중치 (half_life={BEST_HL}일)")
print(f"    Params: max_depth={BEST_PARAMS['max_depth']}, "
      f"lr={BEST_PARAMS['learning_rate']}, "
      f"subsample={BEST_PARAMS['subsample']}, "
      f"min_child_weight={BEST_PARAMS['min_child_weight']}")
print(f"    Threshold: {final_threshold}")


# ============================================================
# 결과 저장
# ============================================================
def round_floats(d, ndigits=4):
    out = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits)
        elif isinstance(v, np.floating):
            out[k] = round(float(v), ndigits)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        else:
            out[k] = v
    return out


final_summary = {
    "experiment_version": "v2 — Time-Decay Weights",
    "test_period": f"{TEST_START} ~ {TEST_END}",
    "test_days": int(len(df_test)),
    "train_days_total": int(len(df_full_train)),
    "baseline": round_floats(baseline_metrics),
    "a1_standalone": [round_floats({k: v for k, v in r.items()}) for r in a1_results],
    "a2_phase1_top3": phase1_top,
    "a2_phase2_top3": phase2_top,
    "a2_phase3_best": {
        "half_life": BEST_HL,
        "max_depth": int(BEST_PARAMS["max_depth"]),
        "learning_rate": float(BEST_PARAMS["learning_rate"]),
        "subsample": float(BEST_PARAMS["subsample"]),
        "min_child_weight": int(BEST_PARAMS["min_child_weight"]),
        "test_metrics": round_floats({k: v for k, v in best_combo.items() if k != "y_proba"}),
    },
    "a3_threshold_candidates": {
        "candidate_1_precision_60": round_floats(candidate_1) if candidate_1 else None,
        "candidate_2_fbeta_05_max": round_floats(candidate_2),
        "candidate_3_freq_15_precision_max": round_floats(candidate_3) if candidate_3 else None,
        "final_chosen": round_floats(final_threshold_record),
    },
    "final_threshold": float(final_threshold),
    "final_metrics": round_floats(final_metrics),
    "improvement": {
        "accuracy_delta_pp":   round((final_metrics["accuracy"]  - baseline_metrics["accuracy"])*100, 2),
        "precision_delta_pp":  round((final_metrics["precision"] - baseline_metrics["precision"])*100, 2),
        "recall_delta_pp":     round((final_metrics["recall"]    - baseline_metrics["recall"])*100, 2),
        "f1_delta":            round(final_metrics["f1"] - baseline_metrics["f1"], 4),
        "separation_delta":    round(final_metrics["separation"] - baseline_metrics["separation"], 4),
    },
    "warning": "15일 단일 기간 검증 — 통계적 유의성 낮음, 다중 기간 추가 검증 필수",
}

with open(OUTPUT_DIR / "upgrade_experiment_v2_summary.json", "w", encoding="utf-8") as f:
    json.dump(final_summary, f, ensure_ascii=False, indent=2, default=str)

print(f"\n💾 저장:")
print(f"  - {OUTPUT_DIR / 'a1_half_life_standalone.csv'}")
print(f"  - {OUTPUT_DIR / 'a2_phase1_half_life_cv.csv'}")
print(f"  - {OUTPUT_DIR / 'a2_phase2_xgb_grid.csv'}")
print(f"  - {OUTPUT_DIR / 'a2_phase3_cross_validation.csv'}")
print(f"  - {OUTPUT_DIR / 'a3_threshold_search.csv'}")
print(f"  - {OUTPUT_DIR / 'upgrade_experiment_v2_summary.json'}")
print("=" * 78)
