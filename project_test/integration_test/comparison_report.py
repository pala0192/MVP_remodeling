"""
Mock Agent vs Real Agent 비교 분석.

입력:
  - project_test/output/backtest_results.csv            (Mock)
  - project_test/output/real_agent_backtest_results.csv (Real)
출력:
  - project_test/output/mock_vs_real_comparison.md
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

OUTPUT_DIR    = Path(__file__).parent.parent / "output"
MOCK_PATH     = OUTPUT_DIR / "backtest_results.csv"
REAL_PATH     = OUTPUT_DIR / "real_agent_backtest_results.csv"
REPORT_PATH   = OUTPUT_DIR / "mock_vs_real_comparison.md"

for p in [MOCK_PATH, REAL_PATH]:
    if not p.exists():
        print(f"{p.name} 없음 — 백테스터를 먼저 실행하세요.")
        raise SystemExit(1)

mock = pd.read_csv(MOCK_PATH)
real = pd.read_csv(REAL_PATH)


def calc_stats(df: pd.DataFrame) -> dict:
    total = len(df)
    ml_actual_pos = (df["Actual_Result"] == "상승").sum()

    ml_acc  = df["ML_Correct"].sum() / total
    ml_tp   = ((df["ML_Signal"] == "BUY") & (df["Actual_Result"] == "상승")).sum()
    ml_pp   = (df["ML_Signal"] == "BUY").sum()
    ml_prec = ml_tp / ml_pp if ml_pp > 0 else 0.0
    ml_rec  = ml_tp / ml_actual_pos if ml_actual_pos > 0 else 0.0

    df_active = df[df["Integrated_Correct"].notna()]
    n_active  = len(df_active)
    n_neutral = total - n_active

    int_acc  = df_active["Integrated_Correct"].sum() / n_active if n_active > 0 else 0.0
    int_tp   = ((df_active["Final_Position"] == "LONG") & (df_active["Actual_Result"] == "상승")).sum()
    int_pp   = (df_active["Final_Position"] == "LONG").sum()
    int_prec = int_tp / int_pp if int_pp > 0 else 0.0
    int_rec  = int_tp / ml_actual_pos if ml_actual_pos > 0 else 0.0

    pos_dist   = df["Final_Position"].value_counts().to_dict()
    agent_dist = df["Agent_Signal"].value_counts().to_dict()

    return {
        "total": total,
        "ml_acc": ml_acc, "ml_prec": ml_prec, "ml_rec": ml_rec,
        "int_acc": int_acc, "int_prec": int_prec, "int_rec": int_rec,
        "n_neutral": n_neutral, "n_active": n_active,
        "n_long":  pos_dist.get("LONG", 0),
        "n_short": pos_dist.get("SHORT", 0),
        "n_go":   agent_dist.get("GO", 0),
        "n_stop": agent_dist.get("STOP", 0),
    }


m = calc_stats(mock)
r = calc_stats(real)

# ============================================================
# 콘솔 출력
# ============================================================
print("=" * 70)
print("Mock vs Real Agent — 비교 분석")
print(f"기간: {mock['Date'].iloc[0]} ~ {mock['Date'].iloc[-1]} ({m['total']}일)")
print("=" * 70)

print(f"\n{'지표':<28} {'Mock':>12} {'Real':>12} {'변화':>10}")
print("-" * 65)
rows = [
    ("ML 단독 Accuracy",  m["ml_acc"],   r["ml_acc"],   "%"),
    ("ML 단독 Precision", m["ml_prec"],  r["ml_prec"],  "%"),
    ("통합 Accuracy",     m["int_acc"],  r["int_acc"],  "%"),
    ("통합 Precision",    m["int_prec"], r["int_prec"], "%"),
    ("통합 Recall",       m["int_rec"],  r["int_rec"],  "%"),
]
for label, mv, rv, unit in rows:
    delta = (rv - mv) * 100
    sign  = "+" if delta >= 0 else ""
    print(f"  {label:<26} {mv*100:>10.2f}%  {rv*100:>10.2f}%  {sign}{delta:>7.2f}%p")

print(f"\n{'포지션/신호 분포':<28} {'Mock':>12} {'Real':>12}")
print("-" * 55)
dist_rows = [
    ("NEUTRAL 일수",  m["n_neutral"], r["n_neutral"]),
    ("LONG 일수",     m["n_long"],    r["n_long"]),
    ("SHORT 일수",    m["n_short"],   r["n_short"]),
    ("Agent GO 일수", m["n_go"],      r["n_go"]),
    ("Agent STOP 일수",m["n_stop"],   r["n_stop"]),
]
for label, mv, rv in dist_rows:
    delta_str = f"{rv - mv:+d}"
    print(f"  {label:<26} {mv:>8}일  {rv:>8}일  ({delta_str})")

print("=" * 70)

# ============================================================
# 승패 판정 (채택 기준)
# ============================================================
criteria = {
    "통합 Accuracy ≥ 60%": r["int_acc"] >= 0.60,
    "통합 Precision ≥ 65%": r["int_prec"] >= 0.65,
    "NEUTRAL 비중 ≤ 45%": r["n_neutral"] / r["total"] <= 0.45,
    "LONG 일수 ≥ 25%": r["n_long"] / r["total"] >= 0.25,
}
n_pass = sum(criteria.values())
verdict = "✅ Real Agent 채택" if n_pass >= 3 else ("🔄 조건부 채택" if n_pass == 2 else "⚠️ Mock 유지")

print(f"\n[채택 기준 판정] ({n_pass}/4 통과) → {verdict}")
for k, v in criteria.items():
    print(f"  {'✓' if v else '✗'} {k}")
print("=" * 70)

# ============================================================
# Markdown 보고서 저장
# ============================================================
report = f"""# Mock vs Real Agent 비교 보고서

**테스트 기간**: {mock['Date'].iloc[0]} ~ {mock['Date'].iloc[-1]} ({m['total']}일)
**모델**: v2 (half_life=126, threshold=0.48)

---

## 1. 성능 비교

| 지표 | Mock Agent | Real Agent | 변화 |
|------|-----------|-----------|------|
| ML 단독 Accuracy | {m['ml_acc']*100:.2f}% | {r['ml_acc']*100:.2f}% | {(r['ml_acc']-m['ml_acc'])*100:+.2f}%p |
| ML 단독 Precision | {m['ml_prec']*100:.2f}% | {r['ml_prec']*100:.2f}% | {(r['ml_prec']-m['ml_prec'])*100:+.2f}%p |
| 통합 Accuracy | {m['int_acc']*100:.2f}% | {r['int_acc']*100:.2f}% | {(r['int_acc']-m['int_acc'])*100:+.2f}%p |
| 통합 Precision | {m['int_prec']*100:.2f}% | {r['int_prec']*100:.2f}% | {(r['int_prec']-m['int_prec'])*100:+.2f}%p |
| 통합 Recall | {m['int_rec']*100:.2f}% | {r['int_rec']*100:.2f}% | {(r['int_rec']-m['int_rec'])*100:+.2f}%p |

---

## 2. 포지션 / 신호 분포

| 항목 | Mock Agent | Real Agent | 변화 |
|------|-----------|-----------|------|
| NEUTRAL | {m['n_neutral']}일 ({m['n_neutral']/m['total']*100:.1f}%) | {r['n_neutral']}일 ({r['n_neutral']/r['total']*100:.1f}%) | {r['n_neutral']-m['n_neutral']:+d}일 |
| LONG | {m['n_long']}일 ({m['n_long']/m['total']*100:.1f}%) | {r['n_long']}일 ({r['n_long']/r['total']*100:.1f}%) | {r['n_long']-m['n_long']:+d}일 |
| SHORT | {m['n_short']}일 ({m['n_short']/m['total']*100:.1f}%) | {r['n_short']}일 ({r['n_short']/r['total']*100:.1f}%) | {r['n_short']-m['n_short']:+d}일 |
| Agent GO | {m['n_go']}일 ({m['n_go']/m['total']*100:.1f}%) | {r['n_go']}일 ({r['n_go']/r['total']*100:.1f}%) | {r['n_go']-m['n_go']:+d}일 |
| Agent STOP | {m['n_stop']}일 ({m['n_stop']/m['total']*100:.1f}%) | {r['n_stop']}일 ({r['n_stop']/r['total']*100:.1f}%) | {r['n_stop']-m['n_stop']:+d}일 |

---

## 3. 채택 기준 판정 ({n_pass}/4 통과) → {verdict}

| 기준 | 목표 | Real 결과 | 판정 |
|------|------|----------|------|
| 통합 Accuracy | ≥ 60% | {r['int_acc']*100:.2f}% | {'✅' if criteria['통합 Accuracy ≥ 60%'] else '❌'} |
| 통합 Precision | ≥ 65% | {r['int_prec']*100:.2f}% | {'✅' if criteria['통합 Precision ≥ 65%'] else '❌'} |
| NEUTRAL 비중 | ≤ 45% | {r['n_neutral']/r['total']*100:.1f}% | {'✅' if criteria['NEUTRAL 비중 ≤ 45%'] else '❌'} |
| LONG 일수 | ≥ 25% | {r['n_long']/r['total']*100:.1f}% | {'✅' if criteria['LONG 일수 ≥ 25%'] else '❌'} |

---

## 4. 해석

{"Real Agent가 채택 기준 " + str(n_pass) + "/4를 통과했습니다." if n_pass >= 3 else "Real Agent가 채택 기준 " + str(n_pass) + "/4를 통과했습니다."}

- **NEUTRAL 비중** {'감소 → 기회 확대' if r['n_neutral'] < m['n_neutral'] else '증가 → 기회 축소'} ({m['n_neutral']}일 → {r['n_neutral']}일)
- **통합 Precision** {'개선' if r['int_prec'] >= m['int_prec'] else '저하'} ({m['int_prec']*100:.2f}% → {r['int_prec']*100:.2f}%)
- **결론**: {verdict}

---

*생성: comparison_report.py*
"""

REPORT_PATH.write_text(report, encoding="utf-8")
print(f"\n비교 보고서 저장: {REPORT_PATH}")
