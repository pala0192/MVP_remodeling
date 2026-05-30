"""
P0 다중 기간 검증 — v2 (Time-Decay) 일반화 가능성 확인

핵심 설계:
  - 각 검증 기간마다 그 시점 이전의 모든 데이터를 학습에 사용
  - 시간 감쇠 가중치(half_life=126일) 적용
  - 검증 기간이 최신일수록 학습 데이터 양 증가 (471~950일)
    → A-1의 본래 의도("전체 데이터 + 가중치")에 정확히 부합

비교 대상 3가지:
  - Baseline:    균등 가중치, depth=3, mcw=1, threshold=0.5
  - v1 (Window): 최근 100일만 학습, depth=9, mcw=3, threshold=0.52
  - v2 (Decay):  전체 데이터 + HL=126, depth=5, mcw=3, threshold=0.48

검증 기간 (7개, 각 15일):
  1. 2024-04-08 ~ 2024-04-29 (학습 471일)  ← v2 원본 검증 기간
  2. 2024-08-01 ~ 2024-08-22 (학습 549일)
  3. 2024-12-02 ~ 2024-12-20 (학습 629일)
  4. 2025-04-01 ~ 2025-04-21 (학습 707일)
  5. 2025-08-01 ~ 2025-08-22 (학습 790일)
  6. 2025-12-01 ~ 2025-12-19 (학습 870일)
  7. 2026-04-01 ~ 2026-04-21 (학습 950일)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
)
from config import FEATURE_COLS, TARGET_COL, DATASET_FILE

warnings.filterwarnings("ignore")
np.random.seed(42)

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 90)
print("🔬 P0 다중 기간 검증 — v2 (Time-Decay) 일반화 가능성 확인")
print("=" * 90)


# ============================================================
# 데이터 로드 & 검증 기간 정의
# ============================================================
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
print(f"\n📂 전체 데이터: {df['Date'].iloc[0].date()} ~ {df['Date'].iloc[-1].date()} ({len(df)}일)")

TEST_ANCHORS = [
    "2024-04-08",
    "2024-08-01",
    "2024-12-02",
    "2025-04-01",
    "2025-08-01",
    "2025-12-01",
    "2026-04-01",
]
TEST_DAYS = 15

# 각 anchor에서 15일 검증 기간 생성
test_periods = []
for anchor in TEST_ANCHORS:
    after = df[df["Date"] >= anchor]
    if len(after) >= TEST_DAYS:
        period_df = after.head(TEST_DAYS)
        test_periods.append({
            "label": anchor[:7],  # YYYY-MM
            "start": period_df["Date"].iloc[0],
            "end":   period_df["Date"].iloc[-1],
            "df_test": period_df.reset_index(drop=True),
        })

print(f"\n📅 검증 기간 ({len(test_periods)}개):")
for p in test_periods:
    df_train = df[df["Date"] < p["start"]]
    print(f"  [{p['label']}] {p['start'].date()} ~ {p['end'].date()} "
          f"({TEST_DAYS}일) | 학습 데이터 {len(df_train)}일")


# ============================================================
# 핵심 함수
# ============================================================
def make_time_weights(dates, half_life_days):
    """지수 감쇠 가중치 (정규화: 평균 = 1)"""
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        return np.ones(len(dates))
    days_ago = (dates.max() - dates).dt.days.astype(float).values
    weights = np.exp(-np.log(2) * days_ago / half_life_days)
    return weights / weights.mean()


def evaluate(y_true, y_proba, threshold):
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
# 모델 설정 정의
# ============================================================
COMMON_BASE = {
    "n_estimators": 500,
    "learning_rate": 0.01,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
}

CONFIGS = {
    "baseline": {
        "label":       "Baseline (균등 가중치)",
        "use_decay":   False,
        "window_days": None,                    # 전체 사용
        "params":      {**COMMON_BASE, "max_depth": 3, "subsample": 0.6, "min_child_weight": 1},
        "threshold":   0.50,
    },
    "v1_window": {
        "label":       "v1 (Window=100)",
        "use_decay":   False,
        "window_days": 100,                     # 최근 100일만
        "params":      {**COMMON_BASE, "max_depth": 9, "subsample": 0.6, "min_child_weight": 3},
        "threshold":   0.52,
    },
    "v2_decay": {
        "label":       "v2 (HL=126, 전체 데이터)",
        "use_decay":   True,
        "half_life":   126,
        "window_days": None,                    # 전체 사용
        "params":      {**COMMON_BASE, "max_depth": 5, "subsample": 0.8, "min_child_weight": 3},
        "threshold":   0.48,
    },
}


def run_config(cfg, df_train_full, df_test, period_label):
    """단일 설정으로 학습 + 테스트 실행"""
    # 학습 데이터 결정 (window 적용 시 자르기)
    if cfg["window_days"] is not None:
        df_train = df_train_full.tail(cfg["window_days"])
    else:
        df_train = df_train_full

    X_train = df_train[FEATURE_COLS]
    y_train = np.where(df_train[TARGET_COL] > 0, 1, 0)
    X_test  = df_test[FEATURE_COLS]
    y_test  = np.where(df_test[TARGET_COL] > 0, 1, 0)

    # 가중치 결정
    if cfg["use_decay"]:
        weights = make_time_weights(df_train["Date"], cfg["half_life"])
    else:
        weights = None

    # 학습
    model = xgb.XGBClassifier(**cfg["params"])
    if weights is not None:
        model.fit(X_train, y_train, sample_weight=weights)
    else:
        model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, y_proba, cfg["threshold"])
    metrics["separation"] = signal_separation(y_test, y_proba)
    metrics["proba_mean"] = float(y_proba.mean())
    metrics["proba_std"]  = float(y_proba.std())
    metrics["train_days"] = len(df_train)
    metrics["test_period"] = period_label
    metrics["weight_min"] = float(weights.min()) if weights is not None else 1.0
    metrics["weight_max"] = float(weights.max()) if weights is not None else 1.0
    return metrics, y_proba


# ============================================================
# 다중 기간 검증 실행
# ============================================================
print("\n" + "=" * 90)
print("🔄 [실행] 각 검증 기간에서 3개 설정 비교")
print("=" * 90)

all_results = []  # 모든 (config, period) 조합 결과

for p in test_periods:
    df_train_full = df[df["Date"] < p["start"]].copy()
    df_test = p["df_test"]
    print(f"\n  [{p['label']}] {p['start'].date()} ~ {p['end'].date()} "
          f"(전체 학습 가능 {len(df_train_full)}일)")
    print(f"  {'설정':<28} {'학습일':>6} {'Acc':>8} {'Prec':>8} {'Recall':>8} "
          f"{'F1':>8} {'분리도':>9} {'BUY':>4}")
    print("  " + "-" * 88)

    for cfg_name, cfg in CONFIGS.items():
        metrics, y_proba = run_config(cfg, df_train_full, df_test, p["label"])
        metrics["config"] = cfg_name
        metrics["config_label"] = cfg["label"]
        metrics["test_start"] = str(p["start"].date())
        metrics["test_end"]   = str(p["end"].date())
        all_results.append(metrics)
        print(f"  {cfg['label']:<28} {metrics['train_days']:>6} "
              f"{metrics['accuracy']*100:>6.2f}%  "
              f"{metrics['precision']*100:>6.2f}%  "
              f"{metrics['recall']*100:>6.2f}%  "
              f"{metrics['f1']:>7.4f}  "
              f"{metrics['separation']:>+8.4f}  "
              f"{metrics['n_buy']:>3}일")


# ============================================================
# 통계 집계
# ============================================================
print("\n" + "=" * 90)
print("📊 [통계 집계] 설정별 평균 / 표준편차 / 안정성")
print("=" * 90)

agg_results = []
for cfg_name, cfg in CONFIGS.items():
    rows = [r for r in all_results if r["config"] == cfg_name]
    metrics_avg = {}
    for key in ["accuracy", "precision", "recall", "f1", "fbeta_05",
                "separation", "proba_mean", "proba_std"]:
        vals = [r[key] for r in rows]
        metrics_avg[key] = {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
            "min":  float(np.min(vals)),
            "max":  float(np.max(vals)),
        }
    metrics_avg["n_buy_avg"] = float(np.mean([r["n_buy"] for r in rows]))
    metrics_avg["periods_above_50_acc"] = sum(1 for r in rows if r["accuracy"] >= 0.50)
    metrics_avg["periods_above_60_prec"] = sum(1 for r in rows if r["precision"] >= 0.60)
    metrics_avg["config"] = cfg_name
    metrics_avg["label"]  = cfg["label"]
    agg_results.append(metrics_avg)

print(f"\n  {'설정':<28} {'평균Acc':>10} {'평균Prec':>10} {'평균Recall':>10} "
      f"{'평균F1':>10} {'평균분리도':>11}")
print("  " + "-" * 85)
for a in agg_results:
    print(f"  {a['label']:<28} "
          f"{a['accuracy']['mean']*100:>7.2f}±{a['accuracy']['std']*100:>4.1f}  "
          f"{a['precision']['mean']*100:>7.2f}±{a['precision']['std']*100:>4.1f}  "
          f"{a['recall']['mean']*100:>7.2f}±{a['recall']['std']*100:>4.1f}  "
          f"{a['f1']['mean']:>6.4f}±{a['f1']['std']:>5.3f}  "
          f"{a['separation']['mean']:>+7.4f}±{a['separation']['std']:>5.3f}")

print(f"\n  {'설정':<28} {'Acc Min':>9} {'Acc Max':>9} {'Prec Min':>9} {'Prec Max':>9}")
print("  " + "-" * 75)
for a in agg_results:
    print(f"  {a['label']:<28} "
          f"{a['accuracy']['min']*100:>7.2f}%  "
          f"{a['accuracy']['max']*100:>7.2f}%  "
          f"{a['precision']['min']*100:>7.2f}%  "
          f"{a['precision']['max']*100:>7.2f}%")

print(f"\n  {'설정':<28} {'Acc≥50% 기간 수':>18} {'Prec≥60% 기간 수':>18}")
print("  " + "-" * 70)
for a in agg_results:
    print(f"  {a['label']:<28} "
          f"{a['periods_above_50_acc']:>10}/{len(test_periods)}      "
          f"{a['periods_above_60_prec']:>10}/{len(test_periods)}")


# ============================================================
# 채택 기준 검증
# ============================================================
print("\n" + "=" * 90)
print("✅ [채택 기준 검증]")
print("=" * 90)

PASS_CRITERIA = {
    "mean_accuracy":  0.55,    # 평균 Acc ≥ 55%
    "mean_precision": 0.60,    # 평균 Prec ≥ 60%
    "min_accuracy":   0.40,    # 최저 Acc ≥ 40% (랜덤 이상)
    "std_accuracy":   0.10,    # Acc 표준편차 ≤ 10%p
}

print(f"\n  채택 기준:")
print(f"    - 평균 Accuracy   ≥ {PASS_CRITERIA['mean_accuracy']*100:.0f}%")
print(f"    - 평균 Precision  ≥ {PASS_CRITERIA['mean_precision']*100:.0f}%")
print(f"    - 최저 Accuracy   ≥ {PASS_CRITERIA['min_accuracy']*100:.0f}% (랜덤 이상)")
print(f"    - Accuracy 표준편차 ≤ {PASS_CRITERIA['std_accuracy']*100:.0f}%p")

print(f"\n  {'설정':<28} {'평균Acc':>10} {'평균Prec':>10} {'최저Acc':>9} {'Acc 표준편차':>13} {'판정':>8}")
print("  " + "-" * 90)
for a in agg_results:
    pass_acc_mean  = a["accuracy"]["mean"]  >= PASS_CRITERIA["mean_accuracy"]
    pass_prec_mean = a["precision"]["mean"] >= PASS_CRITERIA["mean_precision"]
    pass_acc_min   = a["accuracy"]["min"]   >= PASS_CRITERIA["min_accuracy"]
    pass_acc_std   = a["accuracy"]["std"]   <= PASS_CRITERIA["std_accuracy"]
    all_pass = pass_acc_mean and pass_prec_mean and pass_acc_min and pass_acc_std
    verdict = "✅ 통과" if all_pass else "❌ 실패"
    print(f"  {a['label']:<28} "
          f"{a['accuracy']['mean']*100:>8.2f}%{'✓' if pass_acc_mean else '✗'}  "
          f"{a['precision']['mean']*100:>8.2f}%{'✓' if pass_prec_mean else '✗'}  "
          f"{a['accuracy']['min']*100:>7.2f}%{'✓' if pass_acc_min else '✗'}  "
          f"{a['accuracy']['std']*100:>10.2f}%p{'✓' if pass_acc_std else '✗'}  "
          f"{verdict:>10}")


# ============================================================
# 페어 비교: v2 vs Baseline, v2 vs v1 (각 기간별)
# ============================================================
print("\n" + "=" * 90)
print("🔍 [페어 비교] v2 vs Baseline, v2 vs v1 (기간별 승패)")
print("=" * 90)

baseline_rows = sorted([r for r in all_results if r["config"] == "baseline"], key=lambda r: r["test_start"])
v1_rows       = sorted([r for r in all_results if r["config"] == "v1_window"], key=lambda r: r["test_start"])
v2_rows       = sorted([r for r in all_results if r["config"] == "v2_decay"], key=lambda r: r["test_start"])

print(f"\n  v2 vs Baseline (Precision 기준):")
v2_win_b, base_win, tie_b = 0, 0, 0
for v2, b in zip(v2_rows, baseline_rows):
    if v2["precision"] > b["precision"]: v2_win_b += 1
    elif v2["precision"] < b["precision"]: base_win += 1
    else: tie_b += 1
    diff = (v2["precision"] - b["precision"]) * 100
    mark = "✅" if diff > 0 else ("❌" if diff < 0 else "—")
    print(f"    [{v2['test_period']}] v2 {v2['precision']*100:>5.2f}% vs "
          f"baseline {b['precision']*100:>5.2f}%  Δ {diff:>+5.2f}%p  {mark}")
print(f"  → 결과: v2 승 {v2_win_b}회, baseline 승 {base_win}회, 무승부 {tie_b}회")

print(f"\n  v2 vs v1 (Precision 기준):")
v2_win_v1, v1_win, tie_v1 = 0, 0, 0
for v2, v1 in zip(v2_rows, v1_rows):
    if v2["precision"] > v1["precision"]: v2_win_v1 += 1
    elif v2["precision"] < v1["precision"]: v1_win += 1
    else: tie_v1 += 1
    diff = (v2["precision"] - v1["precision"]) * 100
    mark = "✅" if diff > 0 else ("❌" if diff < 0 else "—")
    print(f"    [{v2['test_period']}] v2 {v2['precision']*100:>5.2f}% vs "
          f"v1 {v1['precision']*100:>5.2f}%  Δ {diff:>+5.2f}%p  {mark}")
print(f"  → 결과: v2 승 {v2_win_v1}회, v1 승 {v1_win}회, 무승부 {tie_v1}회")


# ============================================================
# 결과 저장
# ============================================================
results_df = pd.DataFrame(all_results)
results_df.to_csv(OUTPUT_DIR / "p0_multi_period_per_period.csv", index=False)

agg_df_rows = []
for a in agg_results:
    agg_df_rows.append({
        "config": a["config"],
        "label": a["label"],
        "acc_mean":  a["accuracy"]["mean"],
        "acc_std":   a["accuracy"]["std"],
        "acc_min":   a["accuracy"]["min"],
        "acc_max":   a["accuracy"]["max"],
        "prec_mean": a["precision"]["mean"],
        "prec_std":  a["precision"]["std"],
        "prec_min":  a["precision"]["min"],
        "prec_max":  a["precision"]["max"],
        "recall_mean": a["recall"]["mean"],
        "f1_mean":     a["f1"]["mean"],
        "sep_mean":    a["separation"]["mean"],
        "sep_std":     a["separation"]["std"],
        "n_buy_avg":   a["n_buy_avg"],
        "periods_above_50_acc":  a["periods_above_50_acc"],
        "periods_above_60_prec": a["periods_above_60_prec"],
    })
pd.DataFrame(agg_df_rows).to_csv(OUTPUT_DIR / "p0_multi_period_aggregate.csv", index=False)

summary = {
    "experiment": "P0 Multi-Period Validation",
    "test_periods": [
        {"label": p["label"], "start": str(p["start"].date()), "end": str(p["end"].date())}
        for p in test_periods
    ],
    "n_periods": len(test_periods),
    "configs": {name: {k: v for k, v in cfg.items() if k != "params"}
                for name, cfg in CONFIGS.items()},
    "aggregate": agg_df_rows,
    "pair_comparison": {
        "v2_vs_baseline_precision": {"v2_wins": v2_win_b, "baseline_wins": base_win, "ties": tie_b},
        "v2_vs_v1_precision":       {"v2_wins": v2_win_v1, "v1_wins": v1_win, "ties": tie_v1},
    },
    "pass_criteria": PASS_CRITERIA,
}

with open(OUTPUT_DIR / "p0_multi_period_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print(f"\n💾 저장:")
print(f"  - {OUTPUT_DIR / 'p0_multi_period_per_period.csv'}")
print(f"  - {OUTPUT_DIR / 'p0_multi_period_aggregate.csv'}")
print(f"  - {OUTPUT_DIR / 'p0_multi_period_summary.json'}")
print("=" * 90)
