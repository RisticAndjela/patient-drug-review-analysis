from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
TEST_SIZE = 0.20

TEXT_COLUMN = "review"
RATING_COLUMN = "rating"
LABEL_COLUMN = "satisfaction"

CLASS_NAMES = ["low", "medium", "high"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}

# 1-4 = low, 5-7 = medium, 8-10 = high satisfaction.
LOW_MAX_RATING = 4
MEDIUM_MAX_RATING = 7

CATEGORICAL_COLUMNS = ["drugName", "condition"]
NUMERIC_COLUMNS = ["usefulCount", "review_length", "word_count", "review_year", "review_month"]
MODEL_INPUT_COLUMNS = [TEXT_COLUMN, *CATEGORICAL_COLUMNS, *NUMERIC_COLUMNS]

MAX_FEATURES_WORD = 50_000

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"
MODELS_DIR = RESULTS_DIR / "models"

for directory in (RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
