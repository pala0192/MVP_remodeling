from pathlib import Path
from dotenv import load_dotenv
import os

PROJECT_ROOT = Path(__file__).parent
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

load_dotenv(PROJECT_ROOT / ".env")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "")

FEATURE_COLS = [
    "volume", "value",
    "futures_diff",
    "nasdaq_diff",
    "usd_krw_diff",
    "bond_30y_diff",
    "macd_diff",
    "rsi_diff",
    "futures_diff2",
    "kospi_5d_high",
    "kospi_5d_low",
    "volume_5d_mean",
    "overhead_gap",
    "is_recovering",
    "bb_breakout",
    "bb_position"
]
TARGET_COL = "target_diff_close"
DATASET_FILE = PROJECT_ROOT / "original_dataset" / "dataset_v6.csv"
