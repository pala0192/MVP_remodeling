"""
Mock Agent 모듈 (test_plan.md 규칙 2 — ML 기반)

실제 Brave Search MCP 대신 ML 확률을 활용해 GO/STOP 신호 생성.
  - ml_proba > 0.55  → GO   (상승 신호 강함)
  - ml_proba ≤ 0.45  → STOP (하락 신호 강함)
  - 0.45 < ml_proba ≤ 0.55 → NEUTRAL (중립, seed 기반 결정)
"""

import hashlib
from datetime import date


def get_mock_agent_signal(ml_proba: float, reference_date: date = None) -> dict:
    """
    ML 확률 기반 Mock Agent 신호 생성 (결정론적 — 재실행 시 동일 결과 보장).

    Args:
        ml_proba: XGBoost 상승 확률 (0.0 ~ 1.0)
        reference_date: 기준일 (중립 영역에서 seed 계산에 사용)

    Returns:
        {"signal": "GO"|"STOP", "confidence": float, "reason": str}
    """
    # 신뢰도: 0.5에서 멀수록 확신 높음
    confidence = round(abs(ml_proba - 0.5) * 2, 4)

    if ml_proba > 0.55:
        signal = "GO"
        reason = f"ML 상승 확률 {ml_proba:.3f} > 0.55 — 상승 신호 신뢰"
    elif ml_proba <= 0.45:
        signal = "STOP"
        reason = f"ML 상승 확률 {ml_proba:.3f} ≤ 0.45 — 하락 신호 감지"
    else:
        # 중립 영역: 날짜 기반 결정론적 GO/STOP
        seed_input = str(reference_date) if reference_date else "default"
        hash_val = int(hashlib.md5(seed_input.encode()).hexdigest(), 16)
        signal = "GO" if hash_val % 2 == 0 else "STOP"
        reason = f"ML 중립 영역 {ml_proba:.3f} — 날짜 기반 결정 ({signal})"
        confidence = round(confidence * 0.5, 4)  # 중립 영역 신뢰도 절반으로 감소

    return {"signal": signal, "confidence": confidence, "reason": reason}
