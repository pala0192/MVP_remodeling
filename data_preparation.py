import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "original_dataset"

kospi_files = [
    "kospi200_20200507_20220506.csv",
    "kospi200_20220509_20240503.csv",
    "kospi200_20240507_20260504.csv"
]

# ==========================================
# 1. KOSPI 200 데이터 병합 및 기술적 지표 계산
# ==========================================
dfs = []
for f in kospi_files:
    file_path = DATA_DIR / f
    try:
        df_temp = pd.read_csv(file_path, encoding='utf-8')
    except:
        df_temp = pd.read_csv(file_path, encoding='cp949')
    dfs.append(df_temp)

df_kospi = pd.concat(dfs, ignore_index=True)
df_kospi['Date'] = pd.to_datetime(df_kospi['일자'])
df_kospi = df_kospi.sort_values('Date').set_index('Date')
df_kospi = df_kospi[['종가', '거래량', '거래대금']]
df_kospi.columns = ['kospi200_close', 'volume', 'value']

# [특징 7, 8] MACD 및 RSI 계산
ema12 = df_kospi['kospi200_close'].ewm(span=12, adjust=False).mean()
ema26 = df_kospi['kospi200_close'].ewm(span=26, adjust=False).mean()
df_kospi['macd'] = ema12 - ema26

delta = df_kospi['kospi200_close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df_kospi['rsi'] = 100 - (100 / (1 + rs))

# ==========================================
# 2. 외부 데이터 로드
# ==========================================
# 선물 데이터
futures_path = DATA_DIR / "kospi200_futures.csv"
try:
    df_futures = pd.read_csv(futures_path, index_col='날짜', parse_dates=['날짜'], encoding='utf-8')
except:
    df_futures = pd.read_csv(futures_path, index_col='날짜', parse_dates=['날짜'], encoding='cp949')

df_futures = df_futures[['종가']].copy()
df_futures.columns = ['futures_price']
if df_futures['futures_price'].dtype == 'object':
    df_futures['futures_price'] = df_futures['futures_price'].str.replace(',', '').astype(float)

# [데이터 누수 방지] 선물 시장은 15:45 마감이므로 15:30 기준 예측에서는 전일 종가를 사용해야 함
df_futures['futures_price'] = df_futures['futures_price'].shift(1)

# 거시경제 지표 데이터
df_usd = pd.read_csv(DATA_DIR / "cleaned_usd_krw.csv", index_col=0, parse_dates=True)
df_bond = pd.read_csv(DATA_DIR / "cleaned_interest_rate.csv", index_col=0, parse_dates=True)
df_nasdaq = pd.read_csv(DATA_DIR / "nasdaq_close.csv", index_col=0, parse_dates=True)

# KOSPI 200 인덱스를 기준으로 모든 데이터 병합 (결측치 제거 방지 위해 일단 left 조인)
df_merged = df_kospi.join(df_futures, how='left')
df_merged = df_merged.join(df_usd[['usd_krw_diff']] if 'usd_krw_diff' in df_usd.columns else df_usd, how='left')
df_merged = df_merged.join(df_bond[['bond_30y_diff']] if 'bond_30y_diff' in df_bond.columns else df_bond, how='left')
df_merged = df_merged.join(df_nasdaq[['nasdaq_close']], how='left')

# 결측치를 이전 날짜 데이터로 채움 (장이 열리지 않은 날 등의 보정)
df_merged.ffill(inplace=True)

# 5일 롤링 데이터 계산
df_merged['kospi_5d_high'] = df_merged['kospi200_close'].rolling(window=5).max()
df_merged['kospi_5d_low'] = df_merged['kospi200_close'].rolling(window=5).min()
df_merged['volume_5d_mean'] = df_merged['volume'].rolling(window=5).mean()

# 매물대 저항 (Overhead Resistance) 논리 계산
# 1. 고점 대비 하락폭 계산 (최근 5일 최고가 - 어제 종가)
drop_magnitude = df_merged['kospi_5d_high'] - df_merged['kospi200_close'].shift(1)
# 2. 대폭 하락(5포인트 이상) 후 반등(오늘 종가 > 어제 종가) 판단
is_recovering = (drop_magnitude > 5.0) & (df_merged['kospi200_close'] > df_merged['kospi200_close'].shift(1))

# 본전까지의 거리 (음수일수록 저항 강함)
df_merged['overhead_gap'] = df_merged['kospi200_close'] - df_merged['kospi_5d_high']
df_merged['is_recovering'] = is_recovering.astype(int)

# ---------------------------------------------------------
# 볼린저 밴드 (20일 기준) 및 이탈 신호
# ---------------------------------------------------------
df_merged['bb_ma'] = df_merged['kospi200_close'].rolling(window=20).mean()
df_merged['bb_std'] = df_merged['kospi200_close'].rolling(window=20).std()
df_merged['bb_upper'] = df_merged['bb_ma'] + (df_merged['bb_std'] * 2)
df_merged['bb_lower'] = df_merged['bb_ma'] - (df_merged['bb_std'] * 2)

# 볼린저 밴드 이탈 신호 (Breakout)
# 1: 상단 돌파, -1: 하단 이탈, 0: 밴드 내부
df_merged['bb_breakout'] = 0
df_merged.loc[df_merged['kospi200_close'] > df_merged['bb_upper'], 'bb_breakout'] = 1
df_merged.loc[df_merged['kospi200_close'] < df_merged['bb_lower'], 'bb_breakout'] = -1

# 볼린저 밴드 내 상대 위치 (%B)
df_merged['bb_position'] = (df_merged['kospi200_close'] - df_merged['bb_lower']) / (df_merged['bb_upper'] - df_merged['bb_lower'] + 1e-9)

df_merged.dropna(inplace=True)

# ==========================================
# 3. 최종 9개 Feature 및 Target 생성 (데이터 누수 방지 로직 적용)
# ==========================================
df_feat = pd.DataFrame(index=df_merged.index)

# 특징 1~9 생성
df_feat['volume'] = df_merged['volume'].diff()                                           # 1. 거래량 변화량
df_feat['value'] = df_merged['value'].diff()                                             # 2. 거래대금 변화량
df_feat['futures_diff'] = df_merged['futures_price'] - df_merged['kospi200_close']       # 3. 선물 종가 - 현물 종가 (베이시스)
df_feat['nasdaq_diff'] = df_merged['nasdaq_close'].shift(1).diff()                       # 4. 나스닥 T-1일 종가 대비 변화량 (한국시간 기준 오전 적용)
df_feat['usd_krw_diff'] = df_merged['usd_krw_diff']                                      # 5. 환율 변화량
df_feat['bond_30y_diff'] = df_merged['bond_30y_diff']                                    # 6. 국고채 수익률 변화량
df_feat['macd_diff'] = df_merged['macd'].diff()                                          # 7. 코스피 MACD 변화량
df_feat['rsi_diff'] = df_merged['rsi'].diff()                                            # 8. 코스피 RSI 변화량
df_feat['futures_diff2'] = df_merged['futures_price'].diff()                             # 9. 선물 가격 전일 대비 변화량
df_feat['kospi_5d_high'] = df_merged['kospi_5d_high']
df_feat['kospi_5d_low'] = df_merged['kospi_5d_low']
df_feat['volume_5d_mean'] = df_merged['volume_5d_mean']
df_feat['overhead_gap'] = df_merged['overhead_gap']
df_feat['is_recovering'] = df_merged['is_recovering']
df_feat['bb_breakout'] = df_merged['bb_breakout']
df_feat['bb_position'] = df_merged['bb_position']

# 정답(Target) 변수: [내일 코스피 종가] - [오늘 코스피 종가]
df_feat['target_diff_close'] = df_merged['kospi200_close'].shift(-1) - df_merged['kospi200_close']

# 차분(diff) 및 이동(shift) 과정에서 생긴 결측치 행 일괄 삭제
df_feat.dropna(inplace=True)

# ==========================================
# 4. VIF 재확인 및 CSV 저장
# ==========================================
# VIF 측정을 위해 독립 변수만 추출 (Target 제외)
X_vif = df_feat.drop(columns=['target_diff_close']).copy()
# VIF 계산의 안정성을 위해 상수항 추가
X_vif['const'] = 1

print("\n==== 최종 데이터셋 변수 공선성 검사 (VIF) ====")
vif_data = pd.DataFrame()
vif_data["Feature"] = X_vif.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(len(X_vif.columns))]
print(vif_data[vif_data['Feature'] != 'const'])

# dataset_v6 최종 파일 저장
save_path = DATA_DIR / "dataset_v6.csv"
df_feat.to_csv(save_path)
print(f"\n[완료] 학습 데이터셋 생성 및 저장 완료: {save_path}")
print(f"데이터 크기: {df_feat.shape}")