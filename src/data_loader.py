from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {"review", "rating"}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a Drugs.com CSV or TSV file and validate its essential columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {path.resolve()}")

    separator = "\t" if path.suffix.lower() == ".tsv" else ","
    data = pd.read_csv(path, sep=separator)

    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return data


def load_train_test(
    train_path: str | Path, test_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_data(train_path), load_data(test_path)
