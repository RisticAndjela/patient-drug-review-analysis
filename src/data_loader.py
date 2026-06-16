from pathlib import Path
import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the Drug Review dataset from CSV/TSV.

    Kaggle version usually contains TSV files:
    - drugsComTrain_raw.tsv
    - drugsComTest_raw.tsv
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {path}")

    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")

    return pd.read_csv(path)


def load_train_test(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = load_data(train_path)
    test_df = load_data(test_path)
    return train_df, test_df
