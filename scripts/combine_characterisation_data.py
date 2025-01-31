import os

import pandas as pd

from xai.constants import DATA_PATH
from xai.tool import mutation


def _drop_full_nan_rows_and_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.dropna(axis=1, how="all", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    return df


def main(
    path_max_characterisation: str = os.path.join(
        DATA_PATH, "raw", "Max_kinetics_SrIRED_standardized.xlsx"
    ),
    path_rike_characterisation: str = os.path.join(
        DATA_PATH, "raw", "Rike_kinetics_SrIRED_standardized.xlsx"
    ),
    out_dir: str = os.path.join(DATA_PATH, "processed"),
) -> None:
    # ... load data
    df_max = pd.read_excel(path_max_characterisation)
    df_rike = pd.read_excel(path_rike_characterisation)

    # ... parse variant names
    df_max["variant"] = (
        df_max["Variant"]
        .str.strip()
        .str.replace(" ", ",")
        .str.replace("-", ",")
        .apply(mutation.Variant.from_str)
    )
    df_max.drop(columns=["Variant"], inplace=True)
    df_rike["variant"] = (
        df_rike["Variant"]
        .str.strip()
        .str.replace(" ", ",")
        .str.replace("-", ",")
        .apply(mutation.Variant.from_str)
    )
    df_rike.drop(columns=["Variant"], inplace=True)

    # ... drop any full nan rows or columns
    _drop_full_nan_rows_and_columns(df_max)
    _drop_full_nan_rows_and_columns(df_rike)

    # ... get all the shared variants
    shared_variants = set(df_max["variant"]).intersection(set(df_rike["variant"]))
    df_max_shared = df_max[df_max["variant"].isin(shared_variants)]
    df_rike_shared = df_rike[df_rike["variant"].isin(shared_variants)]
    _drop_full_nan_rows_and_columns(df_max_shared)
    _drop_full_nan_rows_and_columns(df_rike_shared)

    # ... for the shared variants, assert that the fields that are filled in both dataframes agree up to 1e-1
    # for col in df_max.columns:
    #     if col != "variant" and col in df_rike.columns:
    #         assert np.allclose(df_max[col], df_rike[col], atol=1e-1), f"Column {col} is not the same in both dataframes: {df_max[col].head()} vs {df_rike[col].head()}"

    # for the shared data, impute the missing values, keep df_max if available. Impute df_rike if value in df_max is NaN
    for col in df_max_shared.columns:
        if col != "variant" and col in df_rike_shared.columns:
            df_rike_shared.loc[:, col] = df_rike_shared[col].combine_first(
                df_max_shared[col]
            )
            df_max_shared.loc[:, col] = df_max_shared[col].combine_first(
                df_rike_shared[col]
            )

    # ... merge dataframes (shared, max_only, rike_only)
    df_max_shared["source"] = "Both (Max)"
    df_max_only = df_max[~df_max["variant"].isin(shared_variants)]
    df_max_only["source"] = "Max"
    df_rike_only = df_rike[~df_rike["variant"].isin(shared_variants)]
    df_rike_only["source"] = "Rike"
    df = pd.concat([df_max_shared, df_max_only, df_rike_only], ignore_index=True)

    # ... check for duplicate rows
    assert df.duplicated(subset=["variant"]).sum() == 0, "Duplicate rows found"
    # ... add a column for the number of mutations
    df["nham"] = df.variant.apply(len)
    # ... a column for the source of the data
    df["source"] = df["source"].astype("category")
    # ... set index to variant
    df.set_index("variant", inplace=True)
    # ... sort by nham
    df.sort_values(by="nham", inplace=True)

    # ... save to csv
    df.to_csv(os.path.join(out_dir, "srired_chx_cpa_characterisation_data.csv"))


if __name__ == "__main__":
    main()
