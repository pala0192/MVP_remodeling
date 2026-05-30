import json
import xgboost as xgb
import pandas as pd
from pathlib import Path
from config import MODEL_DIR, FEATURE_COLS


def load_latest_model() -> tuple[xgb.XGBClassifier, str]:
    """models/ 디렉토리에서 가장 최신 모델을 로드합니다."""
    model_files = list(MODEL_DIR.glob("xgb_kospi200_*.json"))
    if not model_files:
        raise FileNotFoundError(
            "저장된 모델이 없습니다. classification_modeling.py를 먼저 실행하세요."
        )
    latest = sorted(model_files)[-1]
    model = xgb.XGBClassifier()
    model.load_model(latest)
    return model, str(latest)


class SignalIntegrator:
    """XGBoost ML 신호 + AI Agent 신호를 결합해 최종 포지션을 결정합니다."""

    def __init__(self, model: xgb.XGBClassifier):
        self.model = model

    def get_ml_proba(self, features: pd.DataFrame) -> float:
        """피처 DataFrame으로부터 상승 확률을 계산합니다."""
        X = features[FEATURE_COLS]
        proba = self.model.predict_proba(X)[0, 1]
        return float(proba)

    def integrate(self, ml_proba: float, agent_response: dict) -> dict:
        """
        신호 통합 로직 (CLAUDE.md 기준):
        - Agent STOP + ml_proba > 0.4 → NEUTRAL (size=0.5) [엄격한 SHORT 체크]
        - Agent STOP + ml_proba ≤ 0.4 → SHORT (size=min(1-ml_proba, agent_conf))
        - Agent GO + ml_proba > 0.6 → LONG (size=ml_proba) [강한 상승]
        - Agent GO + 0.5 < ml_proba ≤ 0.6 → LONG (size=ml_proba*0.5) [약한 상승]
        - Agent GO + ml_proba ≤ 0.5 → NEUTRAL (size=0.0) [중립]

        Args:
            ml_proba: XGBoost 상승 확률 (0.0 ~ 1.0)
            agent_response: {"signal": "GO"|"STOP", "confidence": float, "reason": str}

        Returns:
            {
                "position": "LONG" | "NEUTRAL" | "SHORT",
                "size": float,
                "confidence": float,
                "reasoning": dict
            }
        """
        agent_signal = agent_response.get("signal", "STOP")
        agent_conf = float(agent_response.get("confidence", 0.5))

        if agent_signal == "STOP":
            if ml_proba > 0.4:
                position, size = "NEUTRAL", 0.5
            else:
                position = "SHORT"
                size = round(min(1.0 - ml_proba, agent_conf), 4)
            confidence = round(agent_conf, 4)
        else:  # GO
            if ml_proba > 0.6:
                position = "LONG"
                size = round(ml_proba, 4)
            elif ml_proba > 0.5:
                position = "LONG"
                size = round(ml_proba * 0.5, 4)
            else:
                position, size = "NEUTRAL", 0.0
            confidence = round(ml_proba, 4)

        return {
            "position": position,
            "size": size,
            "confidence": confidence,
            "reasoning": {
                "ml_proba": round(ml_proba, 4),
                "agent_signal": agent_signal,
                "agent_conf": round(agent_conf, 4),
                "agent_reason": agent_response.get("reason", ""),
            },
        }


if __name__ == "__main__":
    import asyncio
    from agent import get_ai_agent_signal_with_mcp

    TODAY_FEATURES_PATH = Path(__file__).parent / "logs" / "today_features.csv"

    async def main():
        print("=" * 55)
        print("ML 신호 통합 실행")
        print("=" * 55)

        # 1. 피처 로드 (data_pipeline.py 먼저 실행 필요)
        if not TODAY_FEATURES_PATH.exists():
            print(f"피처 파일 없음: {TODAY_FEATURES_PATH}")
            print("   먼저 실행하세요: python data_pipeline.py")
            raise SystemExit(1)

        features = pd.read_csv(TODAY_FEATURES_PATH)
        print(f"\n[1] 피처 로드: {TODAY_FEATURES_PATH.name}")
        print(features.to_string(index=False))

        # 2. 모델 로드
        model, model_path = load_latest_model()
        print(f"\n[2] 모델 로드: {Path(model_path).name}")

        # 3. ML 상승확률 계산
        integrator = SignalIntegrator(model)
        ml_proba = integrator.get_ml_proba(features)
        print(f"\n[3] ML 상승확률: {ml_proba:.4f}  ({'상승 우세' if ml_proba > 0.5 else '하락 우세'})")

        # 4. 실제 AI Agent 실행 (Brave Search MCP)
        print("\n[4] AI Agent 실행 중 (Brave Search MCP)...")
        agent_response = await get_ai_agent_signal_with_mcp()
        print(f"    Agent 신호  : {agent_response.get('signal')}")
        print(f"    Agent 신뢰도: {agent_response.get('confidence')}")
        print(f"    Agent 근거  : {agent_response.get('reason')}")

        # 5. 신호 통합
        result = integrator.integrate(ml_proba, agent_response)

        print(f"\n[5] 신호 통합 결과")
        print(f"    포지션  : {result['position']}")
        print(f"    크기    : {result['size']}")
        print(f"    신뢰도  : {result['confidence']}")
        print(f"    근거    : ML={result['reasoning']['ml_proba']}, "
              f"Agent={result['reasoning']['agent_signal']}({result['reasoning']['agent_conf']})")

        # 6. 결과 저장
        out_path = TODAY_FEATURES_PATH.parent / "today_signal.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n결과 저장: {out_path}")
        print("=" * 55)

    asyncio.run(main())
