"""Central configuration for AirCast."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "city_hour.csv"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
PREDS = REPORTS / "preds"

# Cities chosen for PM2.5 coverage >= 90% (Kolkata/Jaipur start later but are clean).
CITIES = ["Delhi", "Lucknow", "Jaipur", "Kolkata", "Hyderabad", "Chennai", "Bengaluru"]

# Pollutants used as inputs. PM10 is dropped: missing for most of Lucknow and Chennai.
POLLUTANTS = ["PM2.5", "NO2", "CO", "SO2", "O3"]
TARGET = "PM2.5"

INPUT_LEN = 168   # 7 days of hourly history
HORIZON = 72      # forecast the next 72 hours
EVAL_HORIZONS = [24, 48, 72]

# Chronological split (by the forecast window, never shuffled across time).
TRAIN_START = "2015-01-01"
TRAIN_END = "2019-01-01"
VAL_END = "2019-07-01"
TEST_END = "2020-07-02"

PM25_MAX = 1000.0          # readings above this are treated as sensor errors
MAX_INTERP_GAP = 24        # hours; longer gaps stay missing
MIN_INPUT_OBS = 0.75       # a window needs >=75% real PM2.5 readings in its history
MIN_TARGET_OBS = 0.50      # ... and >=50% real readings in its forecast window

SEED = 42

# Indian National AQI breakpoints for PM2.5 (ug/m3).
AQI_BINS = [0, 30, 60, 90, 120, 250, float("inf")]
AQI_LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# A forecast origin every 6 h keeps CPU training to minutes per epoch while still covering
# every season. On a GPU (e.g. Colab) set this to 1 for ~6x more training windows.
TRAIN_STRIDE = 6
