"""Minimal diagnostic for the downloaded macroeconomic dataset."""

import pandas as pd
import config


def run_data_check() -> None:
    """Print completeness information for the macro features used by the model."""
    path = config.RAW_DATA_DIR / "all_macro_data.csv"
    if not path.exists():
        raise FileNotFoundError("No macro dataset found. Run download_robust.py first.")
    macro = pd.read_csv(path, index_col="DATE", parse_dates=True)
    for column in ("CPI_Index", "CFNAI"):
        if column not in macro:
            print(f"{column}: missing")
        else:
            print(f"{column}: {macro[column].count()} populated values, {macro[column].isna().sum()} missing")


if __name__ == "__main__":
    run_data_check()
