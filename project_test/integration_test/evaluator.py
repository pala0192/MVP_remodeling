"""
백테스트 결과 분석 및 최종 보고서 생성.

입력: project_test/output/backtest_results.csv
출력: project_test/output/evaluation_report.md
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import pandas as pd

OUTPUT_DIR = Path(__file__).parent.parent / "output"
RESULTS_PATH  = OUTPUT_DIR / "backtest_results.csv"
METADATA_PATH = OUTPUT_DIR / "test_metadata.json"
REPORT_PATH   = OUTPUT_DIR / "evaluation_report.md"

# ============================================================
# 1. 데이터 로드
# ============================================================
if not RESULTS_PATH.exists():
    print("❌ backtest_results.csv 없음 — backtester.py 먼저 실행하세요.")
    raise SystemExit(1)

df = pd.read_csv(RESULTS_PATH)
meta = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}

total = len(df)

# ============================================================
# 2. ML 단독 성능
# ============================================================
ml_correct_total = df["ML_Correct"].sum()
ml_acc = ml_correct_total / total

ml_true_pos  = ((df["ML_Signal"] == "BUY")  & (df["Actual_Result"] == "상승")).sum()
ml_pred_pos  = (df["ML_Signal"] == "BUY").sum()
ml_actual_pos = (df["Actual_Result"] == "상승").sum()

ml_prec = ml_true_pos / ml_pred_pos   if ml_pred_pos   > 0 else 0.0
ml_rec  = ml_true_pos / ml_actual_pos if ml_actual_pos > 0 else 0.0
ml_f1   = 2 * ml_prec * ml_rec / (ml_prec + ml_rec) if (ml_prec + ml_rec) > 0 else 0.0

# ============================================================
# 3. ML + Mock Agent 성능
# ============================================================

# 3A: NEUTRAL 제외 (포지션 있는 날만 평가)
df_active = df[df["Integrated_Correct"].notna()].copy()
n_active  = len(df_active)
n_neutral = total - n_active

int_acc_excl = df_active["Integrated_Correct"].sum() / n_active if n_active > 0 else 0.0

int_true_pos  = ((df_active["Final_Position"] == "LONG")  & (df_active["Actual_Result"] == "상승")).sum()
int_pred_pos  = (df_active["Final_Position"] == "LONG").sum()
int_prec_excl = int_true_pos / int_pred_pos   if int_pred_pos   > 0 else 0.0

int_rec_excl  = int_true_pos / (df["Actual_Result"] == "상승").sum() if (df["Actual_Result"] == "상승").sum() > 0 else 0.0
int_f1_excl   = (2 * int_prec_excl * int_rec_excl / (int_prec_excl + int_rec_excl)
                 if (int_prec_excl + int_rec_excl) > 0 else 0.0)

# 3B: NEUTRAL 포함 (NEUTRAL은 ML 방향을 따라감)
def neutral_to_ml(row):
    if row["Integrated_Correct"] is not None and pd.notna(row["Integrated_Correct"]):
        return bool(row["Integrated_Correct"])
    return bool(row["ML_Correct"])  # NEUTRAL → ML 방향으로

df["Integrated_Correct_Incl"] = df.apply(neutral_to_ml, axis=1)
int_acc_incl = df["Integrated_Correct_Incl"].mean()

# ============================================================
# 4. 포지션 분포
# ============================================================
pos_dist = df["Final_Position"].value_counts()
agent_dist = df["Agent_Signal"].value_counts()

# ============================================================
# 5. 콘솔 출력
# ============================================================
print("=" * 65)
print(f"📊 15일 백테스트 평가 보고서")
print(f"   기간: {meta.get('test_start_date','?')} ~ {meta.get('test_end_date','?')} ({total}일)")
print("=" * 65)

print(f"\n[1] ML 모델 단독")
print(f"  Accuracy  (정확도): {ml_acc*100:.2f}%  ({int(ml_correct_total)}/{total}일 정확)")
print(f"  Precision (정밀도): {ml_prec*100:.2f}%  (BUY 중 실제 상승 비율)")
print(f"  Recall    (재현율): {ml_rec*100:.2f}%")
print(f"  F1-Score          : {ml_f1:.4f}")

print(f"\n[2] ML + Mock Agent (NEUTRAL 제외, {n_active}일만 평가)")
print(f"  Accuracy  (정확도): {int_acc_excl*100:.2f}%  ({int(df_active['Integrated_Correct'].sum())}/{n_active}일 정확)")
print(f"  Precision (정밀도): {int_prec_excl*100:.2f}%  (LONG 중 실제 상승 비율)")
print(f"  Recall    (재현율): {int_rec_excl*100:.2f}%")
print(f"  F1-Score          : {int_f1_excl:.4f}")
print(f"  NEUTRAL 보류      : {n_neutral}일")

print(f"\n[3] ML + Mock Agent (NEUTRAL → ML 방향 처리, {total}일 전체)")
print(f"  Accuracy  (정확도): {int_acc_incl*100:.2f}%")

print(f"\n[4] 포지션 분포")
for pos, cnt in pos_dist.items():
    print(f"  {pos:<10}: {cnt}일 ({cnt/total*100:.1f}%)")

print(f"\n[5] Agent 신호 분포")
for sig, cnt in agent_dist.items():
    print(f"  {sig:<6}: {cnt}일 ({cnt/total*100:.1f}%)")

print(f"\n[6] 개선도 (ML 단독 → ML+Agent NEUTRAL 제외)")
acc_delta  = (int_acc_excl  - ml_acc)  * 100
prec_delta = (int_prec_excl - ml_prec) * 100
print(f"  Accuracy  개선: {acc_delta:+.2f}%p")
print(f"  Precision 개선: {prec_delta:+.2f}%p")
print("=" * 65)

# ============================================================
# 6. Markdown 보고서 저장
# ============================================================
day_lines = "\n".join(
    f"| {r['Date']} | {r['ML_Proba']:.4f} | {r['ML_Signal']} | "
    f"{r['Agent_Signal']} ({r['Agent_Conf']:.3f}) | {r['Final_Position']} | "
    f"{r['Actual_Result']} | {'✓' if r['ML_Correct'] else '✗'} | "
    f"{'✓' if r['Integrated_Correct'] is True else ('✗' if r['Integrated_Correct'] is False else '-')} |"
    for _, r in df.iterrows()
)

report = f"""# 15일 Mock Agent 백테스트 — 최종 평가 보고서

**테스트 기간**: {meta.get('test_start_date','?')} ~ {meta.get('test_end_date','?')} ({total}일)
**학습 종료일**: {meta.get('train_end_date','?')}

---

## 1. 성능 요약

| 지표 | ML 단독 | ML+Agent (NEUTRAL 제외) | ML+Agent (NEUTRAL 포함) |
|------|---------|------------------------|------------------------|
| **Accuracy** | {ml_acc*100:.2f}% | {int_acc_excl*100:.2f}% | {int_acc_incl*100:.2f}% |
| **Precision** | {ml_prec*100:.2f}% | {int_prec_excl*100:.2f}% | - |
| **Recall** | {ml_rec*100:.2f}% | {int_rec_excl*100:.2f}% | - |
| **F1-Score** | {ml_f1:.4f} | {int_f1_excl:.4f} | - |

---

## 2. 개선도

| 지표 | 개선 |
|------|------|
| Accuracy | {acc_delta:+.2f}%p |
| Precision | {prec_delta:+.2f}%p |

---

## 3. 포지션 분포

| 포지션 | 일수 | 비율 |
|--------|------|------|
{"".join(f"| {p} | {c}일 | {c/total*100:.1f}% |" + chr(10) for p, c in pos_dist.items())}
---

## 4. 일별 상세 결과

| Date | ML_Proba | ML | Agent | Final_Pos | Actual | ML_OK | Int_OK |
|------|----------|-----|-------|-----------|--------|-------|--------|
{day_lines}

---

## 5. 해석

- **NEUTRAL 제외 Accuracy {int_acc_excl*100:.2f}%**: 포지션을 잡은 날만 평가한 정확도
- **NEUTRAL 보류 {n_neutral}일**: Agent가 "판단 불가"로 넘긴 날 (리스크 회피)
- **ML 단독 대비 {'개선' if acc_delta >= 0 else '감소'}: {acc_delta:+.2f}%p**

---

*생성: evaluator.py*
"""

REPORT_PATH.write_text(report, encoding="utf-8")
print(f"\n📄 보고서 저장: {REPORT_PATH}")
