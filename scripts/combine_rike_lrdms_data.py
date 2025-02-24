import pandas as pd


def _drop_full_nan_rows_and_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.dropna(axis=1, how="all", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    return df
