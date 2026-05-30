"""
v2 모델 Walk-Forward Validation — 11창 (2023-07 ~ 2026-01)

설계 (model_upgrade_plan.md 기준):
  - v2 모델 = 전체 데이터 학습 + 지수 감쇠 가중치 (half_life=126)
  - Walk-Forward = 각 검증 창마다 그 이전 모든 데이터로 학습 (검증 창 hold-out)
  - 검증 창 = 분기별 15일 × 11개 (2023-07 ~ 2026-01)
  - 비교 대상 = v2 vs Baseline (v1은 폐기)

확정 파라미터 (A-2 Phase 3 결과):
  half_life_days = 126
  XGB: max_depth=5, lr=0.01, subsample=0.8, min_child_weight=3
  threshold = 0.48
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

print("=" * 95)
print("🔬 v2 모델 Walk-Forward Validation — 11창 (2023-07 ~ 2026-01)")
print("=" * 95)


# ============================================================
# 데이터 로드
# ============================================================
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
print(f"\n📂 전체 데이터: {df['Date'].iloc[0].date()} ~ {df['Date'].iloc[-1].date()} ({len(df)}일)")


# ============================================================
# 검증 창 정의 (분기별 11개)
# ============================================================
TEST_ANCHORS = [
    "2023-07-01",  # 창 1 — 2023 여름
    "2023-10-01",  # 창 2 — 2023 가을
    "2024-01-01",  # 창 3 — 2024 초
    "2024-04-01",  # 창 4 — 2024 봄
    "2024-07-01",  # 창 5 — 2024 여름
    "2024-10-01",  # 창 6 — 2024 가을
    "2025-01-01",  # 창 7 — 2025 초
    "2025-04-01",  # 창 8 — 2025 봄
    "2025-07-01",  # 창 9 — 2025 여름
    "2025-10-01",  # 창 10 — 2025 가을
    "2026-01-01",  # 창 11 — 2026 초
]
TEST_DAYS = 15

test_periods = []
for anchor in TEST_ANCHORS:
    after = df[df["Date"] >= anchor]
    if len(after) < TEST_DAYS:
        continue
    period_df = after.head(TEST_DAYS).reset_index(drop=True)
    test_periods.append({
        "label":   period_df["Date"].iloc[0].strftime("%Y-%m"),
        "start":   period_df["Date"].iloc[0],
        "end":     period_df["Date"].iloc[-1],
        "df_test": period_df,
    })

print(f"\n📅 검증 창 ({len(test_periods)}개):")
for i, p in enumerate(test_periods, 1):
    df_train = df[df["Date"] < p["start"]]
    print(f"  창 {i:>2}: {p['start'].date()} ~ {p['end'].date()} "
          f"({TEST_DAYS}일, 학습 {len(df_train)}일)")


# ============================================================
# 핵심 함수
# ============================================================
HALF_LIFE_DAYS = 126

def make_time_weights(dates, half_life_days):
    """지수 감쇠 가중치 (정규화: mean=1)"""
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
# 모델 설정 (v2 vs Baseline)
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
        "label":     "Baseline (균등 가중치)",
        "use_decay": False,
        "params":    {**COMMON_BASE, "max_depth": 3, "subsample": 0.6, "min_child_weight": 1},
        "threshold": 0.50,
    },
    "v2_decay": {
        "label":     "v2 (HL=126, 전체 데이터 + 가중치)",
        "use_decay": True,
        "half_life": HALF_LIFE_DAYS,
        "params":    {**COMMON_BASE, "max_depth": 5, "subsample": 0.8, "min_child_weight": 3},
        "threshold": 0.48,
    },
}


def run_config(cfg, df_train, df_test):
    """단일 설정으로 학습 + 검증"""
    X_train = df_train[FEATURE_COLS]
    y_train = np.where(df_train[TARGET_COL] > 0, 1, 0)
    X_test  = df_test[FEATURE_COLS]
    y_test  = np.where(df_test[TARGET_COL] > 0, 1, 0)

    weights = None
    if cfg["use_decay"]:
        weights = make_time_weights(df_train["Date"], cfg["half_life"])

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
    metrics["weight_min"] = float(weights.min()) if weights is not None else 1.0
    metrics["weight_max"] = float(weights.max()) if weights is not None else 1.0
    return metrics, y_proba


# ============================================================
# Walk-Forward 검증 실행
# ============================================================
print("\n" + "=" * 95)
print("🔄 [실행] Walk-Forward Validation — 각 창마다 직전 데이터로만 학습")
print("=" * 95)

all_results = []

for i, p in enumerate(test_periods, 1):
    df_train = df[df["Date"] < p["start"]].copy()
    df_test  = p["df_test"]
    y_test_arr = np.where(df_test[TARGET_COL] > 0, 1, 0)
    n_up = int(y_test_arr.sum())

    print(f"\n  ━━ 창 {i:>2} [{p['label']}] {p['start'].date()} ~ {p['end'].date()} "
          f"(학습 {len(df_train)}일, 실제 상승 {n_up}/{TEST_DAYS}) ━━")
    print(f"  {'설정':<38} {'Acc':>7} {'Prec':>7} {'Recall':>7} "
          f"{'F1':>7} {'분리도':>9} {'BUY':>4}")
    print("  " + "-" * 85)

    for cfg_name, cfg in CONFIGS.items():
        metrics, _ = run_config(cfg, df_train, df_test)
        metrics["config"]       = cfg_name
        metrics["config_label"] = cfg["label"]
        metrics["window"]       = i
        metrics["test_period"]  = p["label"]
        metrics["test_start"]   = str(p["start"].date())
        metrics["test_end"]     = str(p["end"].date())
        metrics["n_actual_up_test"] = n_up
        all_results.append(metrics)
        print(f"  {cfg['label']:<38} "
              f"{metrics['accuracy']*100:>5.2f}%  "
              f"{metrics['precision']*100:>5.2f}%  "
              f"{metrics['recall']*100:>5.2f}%  "
              f"{metrics['f1']:>6.4f}  "
              f"{metrics['separation']:>+8.4f}  "
              f"{metrics['n_buy']:>3}일")


# ============================================================
# 통계 집계
# ============================================================
print("\n" + "=" * 95)
print("📊 [통계 집계] 11창 평균 / 표준편차 / 일관성")
print("=" * 95)

agg_results = []
for cfg_name, cfg in CONFIGS.items():
    rows = [r for r in all_results if r["config"] == cfg_name]
    metrics_avg = {}
    for key in ["accuracy", "precision", "recall", "f1", "fbeta_05",
                "separation", "proba_mean", "proba_std"]:
        vals = [r[key] for r in rows]
        metrics_avg[key] = {
            "mean":   float(np.mean(vals)),
            "std":    float(np.std(vals)),
            "min":    float(np.min(vals)),
            "max":    float(np.max(vals)),
            "median": float(np.median(vals)),
        }
    metrics_avg["n_buy_avg"] = float(np.mean([r["n_buy"] for r in rows]))
    metrics_avg["periods_above_50_acc"]    = sum(1 for r in rows if r["accuracy"]   >= 0.50)
    metrics_avg["periods_above_60_prec"]   = sum(1 for r in rows if r["precision"]  >= 0.60)
    metrics_avg["periods_above_05_sep"]    = sum(1 for r in rows if r["separation"] >= 0.05)
    metrics_avg["config"] = cfg_name
    metrics_avg["label"]  = cfg["label"]
    agg_results.append(metrics_avg)

print(f"\n  {'설정':<38} {'Acc 평균':>11} {'Prec 평균':>11} {'Recall 평균':>11} "
      f"{'F1 평균':>10} {'분리도 평균':>12}")
print("  " + "-" * 95)
for a in agg_results:
    print(f"  {a['label']:<38} "
          f"{a['accuracy']['mean']*100:>6.2f}±{a['accuracy']['std']*100:>4.1f}  "
          f"{a['precision']['mean']*100:>6.2f}±{a['precision']['std']*100:>4.1f}  "
          f"{a['recall']['mean']*100:>6.2f}±{a['recall']['std']*100:>4.1f}  "
          f"{a['f1']['mean']:>5.4f}±{a['f1']['std']:>4.3f}  "
          f"{a['separation']['mean']:>+7.4f}±{a['separation']['std']:>5.3f}")

print(f"\n  {'설정':<38} {'Acc Min':>9} {'Acc Max':>9} {'Prec Min':>9} {'Prec Max':>9}")
print("  " + "-" * 85)
for a in agg_results:
    print(f"  {a['label']:<38} "
          f"{a['accuracy']['min']*100:>7.2f}%  "
          f"{a['accuracy']['max']*100:>7.2f}%  "
          f"{a['precision']['min']*100:>7.2f}%  "
          f"{a['precision']['max']*100:>7.2f}%")

print(f"\n  {'설정':<38} {'Acc≥50%':>10} {'Prec≥60%':>10} {'분리도≥0.05':>13}")
print("  " + "-" * 80)
for a in agg_results:
    print(f"  {a['label']:<38} "
          f"{a['periods_above_50_acc']:>4}/{len(test_periods)}      "
          f"{a['periods_above_60_prec']:>4}/{len(test_periods)}      "
          f"{a['periods_above_05_sep']:>6}/{len(test_periods)}")


# ============================================================
# 채택 기준 판정
# ============================================================
print("\n" + "=" * 95)
print("✅ [채택 기준 판정] (model_upgrade_plan.md §3.2)")
print("=" * 95)

PASS_CRITERIA = {
    "mean_accuracy":      0.58,    # 평균 Acc ≥ 58%
    "mean_precision":     0.63,    # 평균 Prec ≥ 63%
    "min_accuracy":       0.47,    # 최저 Acc ≥ 47%
    "std_accuracy":       0.15,    # Acc 표준편차 ≤ 15%p
    "sep_periods_min":    6,       # 분리도≥0.05 창 수 ≥ 6/11
}

print(f"\n  채택 기준:")
print(f"    1. 평균 Accuracy   ≥ {PASS_CRITERIA['mean_accuracy']*100:.0f}%")
print(f"    2. 평균 Precision  ≥ {PASS_CRITERIA['mean_precision']*100:.0f}%")
print(f"    3. 최저 Accuracy   ≥ {PASS_CRITERIA['min_accuracy']*100:.0f}% (랜덤 이상)")
print(f"    4. Accuracy 표준편차 ≤ {PASS_CRITERIA['std_accuracy']*100:.0f}%p")
print(f"    5. 분리도≥0.05 창 수 ≥ {PASS_CRITERIA['sep_periods_min']}/{len(test_periods)}")

print(f"\n  {'설정':<38} {'기준1':>7} {'기준2':>7} {'기준3':>7} {'기준4':>7} "
      f"{'기준5':>7} {'종합':>10}")
print("  " + "-" * 95)
verdicts = {}
for a in agg_results:
    p1 = a["accuracy"]["mean"]    >= PASS_CRITERIA["mean_accuracy"]
    p2 = a["precision"]["mean"]   >= PASS_CRITERIA["mean_precision"]
    p3 = a["accuracy"]["min"]     >= PASS_CRITERIA["min_accuracy"]
    p4 = a["accuracy"]["std"]     <= PASS_CRITERIA["std_accuracy"]
    p5 = a["periods_above_05_sep"] >= PASS_CRITERIA["sep_periods_min"]
    n_pass = sum([p1, p2, p3, p4, p5])
    if n_pass == 5:
        verdict = "✅ 통과"
    elif n_pass >= 3:
        verdict = "⚠️ 부분"
    else:
        verdict = "❌ 실패"
    verdicts[a["config"]] = {"n_pass": n_pass, "verdict": verdict,
                              "p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}
    def m(passed): return "✓" if passed else "✗"
    print(f"  {a['label']:<38} "
          f"{m(p1):>6}   {m(p2):>6}   {m(p3):>6}   {m(p4):>6}   {m(p5):>6}   "
          f"{verdict:>10} ({n_pass}/5)")


# ============================================================
# v2 vs Baseline 페어 비교 (창별 승패)
# ============================================================
print("\n" + "=" * 95)
print("🔍 [페어 비교] v2 vs Baseline (창별 Precision/Accuracy 승패)")
print("=" * 95)

baseline_rows = sorted([r for r in all_results if r["config"] == "baseline"], key=lambda r: r["window"])
v2_rows       = sorted([r for r in all_results if r["config"] == "v2_decay"], key=lambda r: r["window"])

prec_v2_win, prec_b_win, prec_tie = 0, 0, 0
acc_v2_win,  acc_b_win,  acc_tie  = 0, 0, 0
sep_v2_win,  sep_b_win,  sep_tie  = 0, 0, 0

print(f"\n  {'창':>3} {'기간':>10} | {'Acc B':>7} {'Acc v2':>7} {'ΔAcc':>7} | "
      f"{'Prec B':>7} {'Prec v2':>7} {'ΔPrec':>7} | {'Sep B':>9} {'Sep v2':>9}")
print("  " + "-" * 95)
for v2, b in zip(v2_rows, baseline_rows):
    da = (v2["accuracy"]  - b["accuracy"]) * 100
    dp = (v2["precision"] - b["precision"]) * 100
    ds = (v2["separation"] - b["separation"])
    if v2["precision"]  > b["precision"]:  prec_v2_win += 1
    elif v2["precision"]  < b["precision"]:  prec_b_win  += 1
    else:                                    prec_tie    += 1
    if v2["accuracy"]   > b["accuracy"]:   acc_v2_win  += 1
    elif v2["accuracy"]   < b["accuracy"]:   acc_b_win   += 1
    else:                                    acc_tie     += 1
    if v2["separation"] > b["separation"]: sep_v2_win  += 1
    elif v2["separation"] < b["separation"]: sep_b_win   += 1
    else:                                    sep_tie     += 1

    mark_a = "▲" if da > 0 else ("▼" if da < 0 else "—")
    mark_p = "▲" if dp > 0 else ("▼" if dp < 0 else "—")
    print(f"  {v2['window']:>3} {v2['test_period']:>10} | "
          f"{b['accuracy']*100:>5.2f}%  {v2['accuracy']*100:>5.2f}%  {da:>+5.2f}{mark_a} | "
          f"{b['precision']*100:>5.2f}%  {v2['precision']*100:>5.2f}%  {dp:>+5.2f}{mark_p} | "
          f"{b['separation']:>+8.4f}  {v2['separation']:>+8.4f}")

print(f"\n  Accuracy   승패: v2 {acc_v2_win}승  Baseline {acc_b_win}승  무승부 {acc_tie}회")
print(f"  Precision  승패: v2 {prec_v2_win}승  Baseline {prec_b_win}승  무승부 {prec_tie}회")
print(f"  분리도     승패: v2 {sep_v2_win}승  Baseline {sep_b_win}승  무승부 {sep_tie}회")


# ============================================================
# 결과 저장
# ============================================================
results_df = pd.DataFrame(all_results)
results_df.to_csv(OUTPUT_DIR / "v2_walk_forward_per_window.csv", index=False)

agg_df_rows = []
for a in agg_results:
    agg_df_rows.append({
        "config":     a["config"],
        "label":      a["label"],
        "acc_mean":   a["accuracy"]["mean"],
        "acc_std":    a["accuracy"]["std"],
        "acc_min":    a["accuracy"]["min"],
        "acc_max":    a["accuracy"]["max"],
        "acc_median": a["accuracy"]["median"],
        "prec_mean":  a["precision"]["mean"],
        "prec_std":   a["precision"]["std"],
        "prec_min":   a["precision"]["min"],
        "prec_max":   a["precision"]["max"],
        "recall_mean":  a["recall"]["mean"],
        "recall_std":   a["recall"]["std"],
        "f1_mean":      a["f1"]["mean"],
        "f1_std":       a["f1"]["std"],
        "sep_mean":     a["separation"]["mean"],
        "sep_std":      a["separation"]["std"],
        "sep_min":      a["separation"]["min"],
        "sep_max":      a["separation"]["max"],
        "n_buy_avg":    a["n_buy_avg"],
        "periods_above_50_acc":   a["periods_above_50_acc"],
        "periods_above_60_prec":  a["periods_above_60_prec"],
        "periods_above_05_sep":   a["periods_above_05_sep"],
    })
pd.DataFrame(agg_df_rows).to_csv(OUTPUT_DIR / "v2_walk_forward_aggregate.csv", index=False)

summary = {
    "experiment": "v2 Walk-Forward Validation",
    "design": {
        "v2_definition": "전체 데이터 + 지수 감쇠 가중치 (half_life=126)",
        "validation_method": "Walk-Forward (각 창은 직전 데이터로만 학습, 검증 창 hold-out)",
        "n_windows": len(test_periods),
        "window_size_days": TEST_DAYS,
        "total_validation_days": len(test_periods) * TEST_DAYS,
    },
    "test_periods": [
        {"window": i+1, "label": p["label"],
         "start": str(p["start"].date()), "end": str(p["end"].date()),
         "train_days": int((df["Date"] < p["start"]).sum())}
        for i, p in enumerate(test_periods)
    ],
    "configs": {name: {k: v for k, v in cfg.items() if k != "params"}
                for name, cfg in CONFIGS.items()},
    "params_v2": CONFIGS["v2_decay"]["params"],
    "aggregate": agg_df_rows,
    "pair_comparison": {
        "accuracy":   {"v2_wins": acc_v2_win,  "baseline_wins": acc_b_win,  "ties": acc_tie},
        "precision":  {"v2_wins": prec_v2_win, "baseline_wins": prec_b_win, "ties": prec_tie},
        "separation": {"v2_wins": sep_v2_win,  "baseline_wins": sep_b_win,  "ties": sep_tie},
    },
    "pass_criteria": PASS_CRITERIA,
    "verdicts": verdicts,
}

with open(OUTPUT_DIR / "v2_walk_forward_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print(f"\n💾 저장:")
print(f"  - {OUTPUT_DIR / 'v2_walk_forward_per_window.csv'}")
print(f"  - {OUTPUT_DIR / 'v2_walk_forward_aggregate.csv'}")
print(f"  - {OUTPUT_DIR / 'v2_walk_forward_summary.json'}")
print("=" * 95)
