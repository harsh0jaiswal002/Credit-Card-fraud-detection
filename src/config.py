"""Settings used by every part of the project. Change them here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"

TARGET = "Class"        # 0 = normal, 1 = fraud
RANDOM_STATE = 42       # makes results the same every time you run

# ---- Part 2 settings ----
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_FRAC = 0.60       # oldest 60% of transactions  -> train
VAL_FRAC = 0.20         # next 20%                    -> validation
                        # newest 20% (the rest)       -> test

# ---- Part 6 settings (the money assumptions) ----
# Every alert costs this much to check (analyst time, SMS/call to customer,
# annoyed customer). A MISSED fraud costs the full transaction amount.
# These are assumptions. Change them to match your own story.
ALERT_COST = 10.0
