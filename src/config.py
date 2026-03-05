from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "merged_data.csv"
OUTPUT_PATH = BASE_DIR / "outputs"
LOG_PATH = BASE_DIR / "logs"

TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2