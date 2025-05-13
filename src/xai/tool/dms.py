import re
from collections.abc import Sequence
from types import MappingProxyType

import pandas as pd

# Default configurations as immutable constants
DEFAULT_ID_COLS = ("aa_variant", "aa_nham")
DEFAULT_PREFIX_MAPPING = MappingProxyType({"e": "experiment", "r": "replica"})
DEFAULT_COLUMN_MAPPING = MappingProxyType({"experiment": "e", "replica": "r"})
DEFAULT_DELIMITER = "_"


def to_long(
    df: pd.DataFrame,
    id_cols: Sequence[str] = DEFAULT_ID_COLS,
    prefix_mapping: dict[str, str] = DEFAULT_PREFIX_MAPPING,
    delimiter: str = DEFAULT_DELIMITER,
) -> pd.DataFrame:
    """
    Transform a DMS dataframe from wide to long format by extracting components from column names.

    Args:
        df: pandas DataFrame in wide format
        id_cols: sequence of column names to use as identifiers
        prefix_mapping: dict mapping prefixes in column names to new column names
        delimiter: character used to separate prefixes from each other and from the measurement name

    Returns:
        DataFrame in long format with extracted metadata columns

    Example:
        Input df has columns: ['aa_variant', 'aa_nham', 'e1_r1_input', 'e1_r1_fitness_raw', 'e2_r1_input'...]

        dms_df_to_long(df) will produce:
        ['aa_variant', 'aa_nham', 'experiment', 'replica', 'input', 'fitness_raw']
    """
    # Create a regex pattern to extract values based on prefix_mapping
    pattern_parts = []
    for prefix in prefix_mapping:
        pattern_parts.append(f"({prefix}\\d+{delimiter})")

    # Find all data columns (those containing all prefixes)
    regex_pattern = ".*".join(pattern_parts)
    value_cols = [col for col in df.columns if re.search(regex_pattern, col)]

    if not value_cols:
        raise ValueError(
            f"No columns found matching pattern with prefixes {list(prefix_mapping.keys())}"
        )

    # Melt the dataframe
    df_melted = pd.melt(
        df,
        id_vars=id_cols,
        value_vars=value_cols,
        var_name="condition",
        value_name="value",
    )

    # Extract metadata based on prefix_mapping
    for prefix, col_name in prefix_mapping.items():
        df_melted[col_name] = (
            df_melted["condition"]
            .str.extract(f"({prefix}(\\d+))")
            .iloc[:, 1]
            .astype(int)
        )

    # Extract measurement type by removing all prefixes
    measurement = df_melted["condition"].copy()
    for prefix in prefix_mapping:
        # Remove each prefix pattern (e.g., "e1_")
        pattern = f"{prefix}\\d+{delimiter}"
        measurement = measurement.str.replace(pattern, "", regex=True)

    df_melted["measurement"] = measurement

    # Pivot to desired format with multiple value columns
    result = df_melted.pivot_table(
        index=list(id_cols) + list(prefix_mapping.values()),
        columns="measurement",
        values="value",
    ).reset_index()

    # Clean up column names
    result.columns.name = None

    return result


def to_wide(
    df: pd.DataFrame,
    id_cols: Sequence[str] | None = DEFAULT_ID_COLS,
    column_mapping: dict[str, str] | None = None,
    delimiter: str = DEFAULT_DELIMITER,
) -> pd.DataFrame:
    """
    Transform a DMS dataframe from long to wide format by combining columns into column names.

    Args:
        df: pandas DataFrame in long format
        id_cols: sequence of column names to use as identifiers
        column_mapping: dict mapping column names in df to prefixes in new column names
        delimiter: character used to separate prefixes from each other and from the measurement name

    Returns:
        DataFrame in wide format with combined column names

    Example:
        Input df has columns: ['aa_variant', 'aa_nham', 'experiment', 'replica', 'input', 'fitness_raw']

        dms_df_to_wide(df) will produce:
        ['aa_variant', 'aa_nham', 'e1_r1_input', 'e1_r1_fitness_raw', 'e2_r1_input'...]
    """
    if column_mapping is None:
        column_mapping = dict(DEFAULT_COLUMN_MAPPING)

    # Validate that all mapped columns exist
    for col in column_mapping.keys():
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' specified in column_mapping not found in dataframe"
            )

    # Get measurement columns (all columns except id_cols and column_mapping keys)
    measure_cols = [
        col
        for col in df.columns
        if col not in list(id_cols) + list(column_mapping.keys())
    ]

    if not measure_cols:
        raise ValueError("No measurement columns found")

    # Melt to one row per measurement
    df_melted = pd.melt(
        df,
        id_vars=list(id_cols) + list(column_mapping.keys()),
        value_vars=measure_cols,
        var_name="_measurement",
        value_name="_value",
    )

    # Create the condition column by directly prepending prefixes
    df_melted["_condition"] = ""

    # Build prefix strings in the specified order
    for col, prefix in column_mapping.items():
        df_melted["_condition"] += prefix + df_melted[col].astype(str) + delimiter

    # Append the measurement name
    df_melted["_condition"] += df_melted["_measurement"]

    # Pivot to wide format
    result = df_melted.pivot_table(
        index=list(id_cols), columns="_condition", values="_value"
    ).reset_index()

    # Clean up column names
    result.columns.name = None

    return result


def to_wide2(
    df,
    id_cols: Sequence[str] = ("aa_variant", "aa_nham", "round"),
    column_mapping: dict[str, str] = {"experiment": "e", "replica": "r", "stage": "s"},
    value_cols: Sequence[str] = ("count",),
) -> pd.DataFrame:
    if isinstance(value_cols, str):
        value_cols = (value_cols,)

    # Unpivot the 'stage' column into separate columns
    df_wide = df.pivot_table(
        index=id_cols, columns=list(column_mapping.keys()), values=value_cols
    )

    # Flatten column multi-index based on column_mapping
    multi_idx = df_wide.columns
    new_columns = []
    for col in multi_idx:
        # Handle multi-value columns case
        value_name = col[0] if len(value_cols) > 1 else value_cols[0]

        # Build the column name using the mapping prefixes
        col_parts = []
        for i, (key, prefix) in enumerate(column_mapping.items()):
            # Add +1 to index to account for value_name at position 0 when multiple value columns
            # idx = i if len(value_cols) == 1 else i + 1
            col_parts.append(f"{prefix}{col[i + 1]}")

        # Combine parts with underscores
        new_col_name = "_".join(col_parts)

        # Add value name as prefix if multiple value columns
        if value_name:
            new_col_name = f"{new_col_name}_{value_name}"

        new_columns.append(new_col_name)

    df_wide.columns = new_columns
    df_wide = df_wide.reset_index()

    return df_wide
