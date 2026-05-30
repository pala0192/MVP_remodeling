# v2 모델 요약 (Time-Decay XGBoost)

**확정일**: 2026-05-08 | **상태**: Walk-Forward 11창 검증 완료 → 운영 적용

---

## 1. v2 모델 파라미터

```python
HALF_LIFE_DAYS = 126          # 반감기 6개월 — 6개월 전 데이터 = 50% 가중치
THRESHOLD      = 0.48         # BUY 신호 임계값 (Precision ≥ 60% 보장)

XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 5, "learning_rate": 0.01,
    "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3,
}

# 가중치 공식: w(t) = exp(-ln(2) × days_ago / 126), 정규화: mean(w) = 1
```

---

## 2. Walk-Forward 검증 결과 (11창, 2023-07 ~ 2026-01)

| 지표 | Baseline | **v2** | 개선 |
|------|---------|--------|------|
| 평균 Accuracy | 66.1% ±20.6 | **73.3% ±17.3** | +7.3%p |
| 평균 Precision | 62.5% ±28.7 | **69.0% ±22.1** | +6.5%p |
| 평균 Recall | 70.1% ±30.4 | **78.4% ±24.8** | +8.3%p |
| 평균 신호 분리도 | +0.140 | **+0.273** | +0.133 (1.95배) |
| 최저 Accuracy | 33.3% | **53.3%** | +20.0%p |
| Acc ≥ 50% 창 수 | 8/11 | **11/11** | +3창 |

**페어 비교**: v2 승 — Accuracy 7-1, Precision 8-1, 분리도 10-1

**채택 기준 4/5 통과** (미달: Acc 표준편차 17.3% > 15%, Baseline 20.6%보다는 안정적)

---

## 3. 파라미터 선정 과정

| 단계 | 실험 | 결과 |
|------|------|------|
| A-1 | half_life 단독 효과 {63, 126, 252, 504, ∞} | half_life=252 단일 기간 best |
| A-2 Phase1 | CV 기반 half_life 탐색 | HL=252, 126, 63 top3 |
| A-2 Phase2 | XGBoost 파라미터 그리드 | depth=7, 3, 5 top3 |
| A-2 Phase3 | top3×top3 교차 검증 | **HL=126 + depth=5** 최종 (Prec 75%) |
| A-3 | 임계값 탐색 (Prec ≥ 60% 조건) | **threshold=0.48** 확정 |
| Walk-Forward | 11창 최종 검증 | 4/5 통과, 즉시 적용 권장 |

---

## 4. 검증 재현 방법

```bash
source /home/najunho/quant_project/qenv/bin/activate

# Walk-Forward 검증 재실행 (전체 11창)
python project_test/validation/v2_walk_forward_validation.py

# 파라미터 탐색 재실행 (A-1/A-2/A-3)
python project_test/validation/upgrade_experiment_v2.py

# Agent + ML 통합 테스트 재실행
python project_test/integration_test/backtester.py
python project_test/integration_test/evaluator.py
```

결과 파일: `project_test/output/v2_walk_forward_summary.json`

---

## 5. 주의사항

- 모든 검증 창은 항상 "해당 창 이전 데이터로만 학습" (미래 누수 차단)
- time-decay 가중치는 학습 fold에만 (검증 fold는 균등)
- 신호 생성 시 threshold=0.48 적용 필수 (기본 0.5 아님)
