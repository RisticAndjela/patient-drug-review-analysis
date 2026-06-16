from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Reviews with rating >= 7 are treated as positive.
POSITIVE_THRESHOLD = 7

TEXT_COLUMN = "review"
TARGET_COLUMN = "rating"
LABEL_COLUMN = "sentiment"

ID_COLUMNS = ["uniqueID"]
CATEGORICAL_COLUMNS = ["drugName", "condition"]
NUMERIC_COLUMNS = ["usefulCount", "review_length", "word_count", "review_year", "review_month"]

MAX_FEATURES_WORD = 50000
MAX_FEATURES_CHAR = 30000

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RESULTS_DIR / "models"

for directory in [RESULTS_DIR, PLOTS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
