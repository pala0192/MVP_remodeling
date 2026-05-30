"""
예측일 피처 데이터 수집 파이프라인

fetch_prediction_features(prediction_date) 호출 시:
  - 내부적으로 prediction_date의 직전 영업일(t)까지 데이터 수집
  - t 기준 피처를 계산하여 prediction_date 종가 방향 예측에 사용

  예: prediction_date=5/8 → t=5/7 데이터 수집 → 5/8 종가 예측

수집 피처 (config.py FEATURE_COLS와 동일 순서):
  volume        - KOSPI 200 거래량 변화 (전일 대비, 천 계약 단위)
  value         - KOSPI 200 거래대금 변화 (전일 대비, 백만원 단위)
  futures_diff  - 선물 종가 - 현물 종가 (t 기준 스프레드/베이시스)
  nasdaq_diff   - NASDAQ 종가 변화 (전일 대비)
  usd_krw_diff  - 원달러 환율 변화 (전일 대비)
  bond_30y_diff - 30년물 채권 수익률 변화 (전일 대비, %p)
  macd_diff     - KOSPI 200 MACD 변화 (전일 대비)
  rsi_diff      - KOSPI 200 RSI(14) 변화 (전일 대비)
  futures_diff2 - 선물 종가 전일 대비 변화량

데이터 소스:
  FinanceDataReader  - KOSPI 200 (KS200) - volume, value, OHLC
  yfinance           - NASDAQ(^IXIC), USD/KRW(KRW=X)
  한국은행 ECOS API   - 30년물 국고채 금리 (817Y002, ITEM_CODE1=010300000)
  kospi200_futures.csv - KOSPI 200 선물 (investing.com 수동 다운로드, 프로젝트 루트에 위치)

학습 데이터 단위 일치 검증:
  volume: FDR Volume / 1000  (원본 KRX 거래량 단위)
  value:  FDR Amount / 1_000_000  (원본 KRX 거래대금 단위, 백만원)

futures_diff CSV 컬럼 형식 (investing.com):
  날짜, 종가, 시가, 고가, 저가, 거래량, 변동 %
  - 날짜: YYYY-MM-DD
  - 종가/시가: 쉼표 포함 문자열 (예: "1,050.50") → float 변환 필요
  - 정렬: 최신순 (내림차순)
"""
import os
import requests
import pandas as pd
from datetime import date, timedelta

try:
    import FinanceDataReader as fdr
except ImportError:
    raise ImportError("FinanceDataReader가 설치되지 않았습니다.\n설치: pip install finance-datareader")

try:
    import yfinance as yf
except ImportError:
    raise ImportError("yfinance가 설치되지 않았습니다.\n설치: pip install yfinance")

from config import FEATURE_COLS

ECOS_API_KEY = os.getenv("ECOS_API_KEY", "")
KOSPI200_FDR_CODE = "KS200"
ECOS_BOND_30Y_STAT = "817Y002"
ECOS_BOND_30Y_ITEM = "010300000"

VOLUME_DIVISOR = 1_000
VALUE_DIVISOR = 1_000_000
FUTURES_CSV_PATH = os.path.join(os.path.dirname(__file__), "kospi200_today_futures.csv")


class DataPipeline:
    def __init__(self, lookback_days: int = 60):
        self.lookback_days = lookback_days

    def fetch_prediction_features(self, prediction_date: date = None) -> pd.DataFrame:
        """
        prediction_date 종가 방향 예측을 위한 피처를 수집합니다.
        내부적으로 prediction_date의 직전 영업일(t) 데이터를 사용합니다.

        예: prediction_date=2026-05-08 → t=2026-05-07 데이터 수집

        Args:
            prediction_date: 예측 대상 날짜 (None이면 오늘)

        Returns:
            shape (1, 9) DataFrame — FEATURE_COLS 순서와 일치
        """
        if prediction_date is None:
            prediction_date = date.today()

        # t: prediction_date 직전 캘린더 기준 -1일
        # FDR/yfinance는 영업일만 반환하므로 실제 t는 kospi.index[-1]로 확정
        t_search_end = prediction_date - timedelta(days=1)
        end_str   = t_search_end.strftime("%Y-%m-%d")
        start_str = (t_search_end - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
        p_str     = prediction_date.strftime("%Y-%m-%d")  # yfinance end (exclusive)

        # 1. KOSPI 200 (FinanceDataReader)
        kospi = fdr.DataReader(KOSPI200_FDR_CODE, start_str, end_str)
        if len(kospi) < 27:
            raise ValueError(f"KOSPI 200 데이터 부족 ({len(kospi)}일, 최소 27일 필요)")

        t_date = kospi.index[-1].date()  # 실제 직전 영업일 확정

        kospi_close = kospi["Close"]
        volume = float(kospi["Volume"].iloc[-1] - kospi["Volume"].iloc[-2]) / VOLUME_DIVISOR
        value  = float(kospi["Amount"].iloc[-1] - kospi["Amount"].iloc[-2]) / VALUE_DIVISOR

        kospi_close_5d = kospi_close.iloc[-5:]
        kospi_5d_high = float(kospi_close_5d.max())
        kospi_5d_low = float(kospi_close_5d.min())
        volume_5d_mean = float(kospi["Volume"].iloc[-5:].mean()) / VOLUME_DIVISOR

        close_t = float(kospi_close.iloc[-1])
        close_t_minus_1 = float(kospi_close.iloc[-2])
        overhead_gap = close_t - kospi_5d_high
        drop_magnitude = kospi_5d_high - close_t_minus_1
        is_recovering = 1 if (drop_magnitude > 5.0) and (close_t > close_t_minus_1) else 0

        # Bollinger Bands (20일 기준)
        kospi_close_20d = kospi_close.iloc[-20:]
        bb_ma = float(kospi_close_20d.mean())
        bb_std = float(kospi_close_20d.std(ddof=1)) # Pandas rolling.std() defaults to ddof=1
        bb_upper = bb_ma + (bb_std * 2)
        bb_lower = bb_ma - (bb_std * 2)

        bb_breakout = 0
        if close_t > bb_upper:
            bb_breakout = 1
        elif close_t < bb_lower:
            bb_breakout = -1

        bb_position = (close_t - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # 2. NASDAQ (yfinance) — end는 exclusive이므로 p_str 사용
        nasdaq = yf.download("^IXIC", start=start_str, end=p_str, progress=False, auto_adjust=False)
        nasdaq_close = nasdaq["Close"].squeeze()
        nasdaq_diff = float(nasdaq_close.iloc[-1]) - float(nasdaq_close.iloc[-2])

        # 3. USD/KRW 환율 (yfinance) — 외환은 예측일 NaN 행이 포함될 수 있으므로 dropna
        usd_krw = yf.download("KRW=X", start=start_str, end=p_str, progress=False, auto_adjust=False)
        usd_krw_close = usd_krw["Close"].squeeze().dropna()
        usd_krw_diff = float(usd_krw_close.iloc[-1]) - float(usd_krw_close.iloc[-2])

        # 4. MACD, RSI (KOSPI 200 종가 기반 자체 계산)
        macd_series = self._calc_macd(kospi_close)
        rsi_series  = self._calc_rsi(kospi_close)
        macd_diff = float(macd_series.iloc[-1] - macd_series.iloc[-2])
        rsi_diff  = float(rsi_series.iloc[-1]  - rsi_series.iloc[-2])

        # 5. 선물 데이터 — t_date(직전 영업일) 기준으로 조회
        kospi_close_t = float(kospi["Close"].iloc[-1])
        futures_diff, futures_diff2 = self._fetch_futures_data(t_date, kospi_close_t)

        # 6. 30년물 채권 수익률 — t_date 기준으로 조회
        bond_30y_diff = self._fetch_bond_diff(t_date)

        features = pd.DataFrame([{
            "Date":          t_date.strftime("%Y-%m-%d"),  # 피처 기준일 (t)
            "volume":        round(volume, 4),
            "value":         round(value, 4),
            "futures_diff":  round(futures_diff, 4),
            "nasdaq_diff":   round(nasdaq_diff, 4),
            "usd_krw_diff":  round(usd_krw_diff, 4),
            "bond_30y_diff": round(bond_30y_diff, 4),
            "macd_diff":     round(macd_diff, 4),
            "rsi_diff":      round(rsi_diff, 4),
            "futures_diff2": round(futures_diff2, 4),
            "kospi_5d_high": round(kospi_5d_high, 4),
            "kospi_5d_low":  round(kospi_5d_low, 4),
            "volume_5d_mean":round(volume_5d_mean, 4),
            "overhead_gap":  round(overhead_gap, 4),
            "is_recovering": int(is_recovering),
            "bb_breakout":   int(bb_breakout),
            "bb_position":   round(bb_position, 4),
        }])

        print(f"[DataPipeline] 예측일: {prediction_date}  /  피처 기준일(t): {t_date}")
        for col in FEATURE_COLS:
            print(f"  {col:<16}: {features[col].iloc[0]:>15.4f}")

        return features

    def _calc_macd(self, close: pd.Series) -> pd.Series:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        return ema12 - ema26

    def _calc_rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        delta    = close.diff()
        gain     = delta.clip(lower=0)
        loss     = -delta.clip(upper=0)
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def _fetch_futures_data(self, t_date: date, kospi_close: float) -> tuple[float, float]:
        """
        kospi200_futures.csv에서 t_date 기준 선물 피처를 계산합니다.

        futures_diff  = t_date 선물 종가 − t_date 현물 종가 (스프레드/베이시스)
        futures_diff2 = t_date 선물 종가 − t_date 전일 선물 종가 (종가 전일 대비 변화)

        CSV 컬럼 형식 (investing.com):
          날짜, 종가, 시가, 고가, 저가, 거래량, 변동 %
          - 종가/시가: 쉼표 포함 문자열 (예: "1,050.50") → float 변환
          - 날짜 정렬: 내림차순 (최신 → 과거) → 내부에서 오름차순으로 재정렬

        Returns:
            (futures_diff, futures_diff2) — CSV 없거나 데이터 부족 시 (0.0, 0.0)
        """
        if not os.path.exists(FUTURES_CSV_PATH):
            print(f"⚠️ {FUTURES_CSV_PATH} 없음 → futures_diff/diff2 = 0.0")
            return 0.0, 0.0

        try:
            df = pd.read_csv(FUTURES_CSV_PATH, encoding="utf-8")

            for col in ["종가", "시가"]:
                df[col] = df[col].astype(str).str.replace(",", "").astype(float)

            df["날짜"] = pd.to_datetime(df["날짜"])
            df = df.sort_values("날짜").reset_index(drop=True)

            t_rows = df[df["날짜"] == pd.Timestamp(t_date)]
            if t_rows.empty:
                print(f"⚠️ {t_date} 선물 데이터 없음 → futures_diff/diff2 = 0.0")
                return 0.0, 0.0

            t_idx       = t_rows.index[0]
            if t_idx < 1:
                print(f"⚠️ {t_date} 기준 과거 선물 데이터 부족 → futures_diff/diff2 = 0.0")
                return 0.0, 0.0
            
            # 데이터 누수 방지를 위해 t_date 당일이 아닌 전일(t_idx-1) 선물 종가 사용
            close_t     = float(df.loc[t_idx - 1, "종가"])
            diff        = round(close_t - kospi_close, 4)

            if t_idx < 2:
                print(f"⚠️ {t_date} 전전일 선물 데이터 부족 → futures_diff2 = 0.0")
                return diff, 0.0

            close_prev  = float(df.loc[t_idx - 2, "종가"])
            diff2       = round(close_t - close_prev, 4)
            return diff, diff2

        except Exception as e:
            print(f"⚠️ 선물 데이터 계산 오류: {e} → 0.0 반환")
            return 0.0, 0.0

    def _fetch_bond_diff(self, t_date: date) -> float:
        """
        t_date 기준 30년물 국고채 수익률 전일 대비 변화 (한국은행 ECOS API)

        통계표: 817Y002 (국고채 금리)
        품목코드: 010300000 (30년물)
        주기: D (일일)

        Returns:
            float: 수익률 변화 (%p), 예: -0.05
        """
        if not ECOS_API_KEY:
            print("⚠️ ECOS_API_KEY 환경변수 없음 → bond_30y_diff = 0.0")
            return 0.0

        end_date   = t_date.strftime("%Y%m%d")
        start_date = (t_date - timedelta(days=15)).strftime("%Y%m%d")

        url = (
            f"https://ecos.bok.or.kr/api/StatisticSearch/{ECOS_API_KEY}/json/kr/1/1000/"
            f"{ECOS_BOND_30Y_STAT}/D/{start_date}/{end_date}"
        )

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            if "StatisticSearch" not in data:
                print(f"⚠️ ECOS API 응답 오류: {data.get('RESULT', data)}")
                return 0.0

            rows     = data["StatisticSearch"].get("row", [])
            bond_30y = [r for r in rows if r.get("ITEM_CODE1") == ECOS_BOND_30Y_ITEM]

            if len(bond_30y) < 2:
                print(f"⚠️ ECOS 30년물 데이터 부족 ({len(bond_30y)}개)")
                return 0.0

            bond_30y_sorted = sorted(bond_30y, key=lambda r: r["TIME"])
            today_yield     = float(bond_30y_sorted[-1]["DATA_VALUE"])
            prev_yield      = float(bond_30y_sorted[-2]["DATA_VALUE"])
            return today_yield - prev_yield

        except requests.exceptions.RequestException as e:
            print(f"⚠️ ECOS API 네트워크 오류: {e}")
            return 0.0
        except (KeyError, ValueError) as e:
            print(f"⚠️ ECOS API 파싱 오류: {e}")
            return 0.0


if __name__ == "__main__":
    from pathlib import Path

    pipeline = DataPipeline()
    features = pipeline.fetch_prediction_features()

    print("\n최종 피처:")
    print(features.to_string(index=False))

    out_dir  = Path(__file__).parent / "logs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "today_features.csv"
    features.to_csv(out_path, index=False)
    print(f"\n💾 저장 완료: {out_path}")
