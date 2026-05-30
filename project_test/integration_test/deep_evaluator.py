import sys
import glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
import xgboost as xgb
from mock_agent import get_mock_agent_signal
from signal_integration import SignalIntegrator
from config import FEATURE_COLS, TARGET_COL, DATASET_FILE

# Configuration
TEST_START = "2025-01-01"
TEST_END = "2026-05-30"
THRESHOLD = 0.48

# 1. Load data
df = pd.read_csv(DATASET_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df_test = df[(df["Date"] >= TEST_START) & (df["Date"] <= TEST_END)].copy()

# 2. Load model
model = xgb.XGBClassifier()
model_dir = Path(__file__).parent.parent.parent / "models"
model_files = glob.glob(str(model_dir / "xgb_kospi200_v4_*.json"))
latest_model = sorted(model_files)[-1]
model.load_model(latest_model)
integrator = SignalIntegrator(model)

print(f"Loaded Model: {Path(latest_model).name}")

# 3. Simulate and collect results
records = []
for _, row in df_test.iterrows():
    ref_date = row["Date"].date()
    X = pd.DataFrame([row[FEATURE_COLS]])
    ml_proba = float(model.predict_proba(X)[0, 1])
    target_diff = row[TARGET_COL]
    actual_up = target_diff > 0

    ml_signal = "BUY" if ml_proba >= THRESHOLD else "HOLD"
    agent_resp = get_mock_agent_signal(ml_proba, ref_date)
    result = integrator.integrate(ml_proba, agent_resp)
    pos = result["position"]
    size = result["size"]

    profit_pts = 0.0
    if pos == "LONG":
        profit_pts = target_diff * size
    elif pos == "SHORT":
        profit_pts = -target_diff * size

    records.append({
        "Date": ref_date,
        "TargetDiff": target_diff,
        "ActualUp": actual_up,
        "ML_Proba": ml_proba,
        "ML_Signal": ml_signal,
        "Position": pos,
        "Size": size,
        "Profit": profit_pts
    })

res_df = pd.DataFrame(records)

# 4. Evaluate Criteria

# C1: 수익 상황에서 수익 획득 (Recall)
up_days = res_df[res_df["ActualUp"] == True]
c1_recall_ml = (up_days["ML_Signal"] == "BUY").mean()
c1_recall_int = (up_days["Position"] == "LONG").mean()

# C2: 손실 상황에서 회피 (Specificity)
down_days = res_df[res_df["ActualUp"] == False]
c2_spec_ml = (down_days["ML_Signal"] == "HOLD").mean()
c2_spec_int = (down_days["Position"] != "LONG").mean()

# C3: 가장 비싼 순간 (Top 10% Up days)
pct_10 = int(len(res_df) * 0.1)
top_up_days = res_df.nlargest(pct_10, "TargetDiff")
c3_top_acc_ml = (top_up_days["ML_Signal"] == "BUY").mean()
c3_top_acc_int = (top_up_days["Position"] == "LONG").mean()

# C4: 가장 싼 순간 (Bottom 10% Down days)
top_down_days = res_df.nsmallest(pct_10, "TargetDiff")
c4_bot_acc_ml = (top_down_days["ML_Signal"] == "HOLD").mean()
c4_bot_acc_int = (top_down_days["Position"] != "LONG").mean()

# C5: 전체 흐름 (Accuracy)
ml_acc = ((res_df["ML_Signal"] == "BUY") == res_df["ActualUp"]).mean()
active_trades = res_df[res_df["Position"] != "NEUTRAL"]
if len(active_trades) > 0:
    int_win = ((active_trades["Position"] == "LONG") & (active_trades["TargetDiff"] > 0)) | \
              ((active_trades["Position"] == "SHORT") & (active_trades["TargetDiff"] <= 0))
    int_win_rate = int_win.mean()
else:
    int_win_rate = 0.0

# C6: 수익성 (Profitability)
cumulative_profit = res_df["Profit"].sum()
buy_and_hold_profit = res_df["TargetDiff"].sum()
cum_profit_series = res_df["Profit"].cumsum()
max_drawdown = (cum_profit_series.cummax() - cum_profit_series).max()
win_days = (res_df["Profit"] > 0).sum()
loss_days = (res_df["Profit"] < 0).sum()

print("\n==== 6대 기준 평가 결과 ====")
print(f"테스트 기간: {TEST_START} ~ {TEST_END} (총 {len(res_df)}일)")
print(f"C1 (수익 획득 / Recall) - ML 단독: {c1_recall_ml*100:.1f}%, 통합(Agent): {c1_recall_int*100:.1f}%")
print(f"C2 (손실 회피 / Specificity) - ML 단독: {c2_spec_ml*100:.1f}%, 통합(Agent): {c2_spec_int*100:.1f}%")
print(f"C3 (최고 상승일 적중률) - ML 단독: {c3_top_acc_ml*100:.1f}%, 통합(Agent): {c3_top_acc_int*100:.1f}%")
print(f"C4 (최대 하락일 방어율) - ML 단독: {c4_bot_acc_ml*100:.1f}%, 통합(Agent): {c4_bot_acc_int*100:.1f}%")
print(f"C5 (전체 예측/승률) - ML 정확도: {ml_acc*100:.1f}%, 통합 진입 승률: {int_win_rate*100:.1f}%")
print(f"C6 (수익성) - 누적 수익(pt): {cumulative_profit:.2f} (단순 보유시: {buy_and_hold_profit:.2f}), MDD: {max_drawdown:.2f}")
print(f"      상세: 총 수익 발생일 {win_days}일, 손실 발생일 {loss_days}일")
