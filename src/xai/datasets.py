import os

##############################################################
### DEVELOP SPACE ############################################
##############################################################
# NOTE: Treat the space below here as a sandbox and as if it is a jupyter notebook. #%% denotes the start of a new cell and I use
#  the space below here for development and tinkering. I will delete it myself when I'm done.
# %%
import matplotlib.pyplot as plt
import pandas as pd

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.tool import dms, mutation

df_well = pd.read_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_characterisation_data.csv")
)
"""Low throughput characterisation data that was obtained by well plate screening of selected variants."""

df_nano = pd.read_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_evolution_data_aa.csv")
)
"""Nanopore derived umi-gene counts for the populations across the evolutionary round.

This dictionary is used to map UMIs in the lrDMS data to the corresponding gene.
Because the UMI is round-specific, the nanopore data can also give a basic snapshot of 
the population structure after each round of evolution.
"""

df_lrdms = pd.read_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_ngs_round_counts_aa.csv")
)
"""NGS derived umi-gene counts for the populations across the evolutionary round
after sorting with the lrDMS workflow

This dictionary is used to map UMIs in the lrDMS data to the corresponding gene.
Because the UMI is round-specific, the NGS data can also give a basic snapshot of 
the population structure after each round of evolution.
"""


# %% Understand the basic dataset structure for each:
# number of variants
df_lrdms.aa_variant.nunique()
df_lrdms.query("is_valid").aa_variant.nunique()
df_nano.aa_variant.nunique()
df_nano.query("is_valid").aa_variant.nunique()
df_well.variant.nunique()

# %%
# how far do the variants go in mutational space?
df_lrdms.drop_duplicates(
    subset=["aa_variant"]
).aa_nham.value_counts().sort_index().plot.bar(
    title="lrDMS - variants by mutational distance"
)
plt.show()
df_nano.drop_duplicates(
    subset=["aa_variant"]
).aa_nham.value_counts().sort_index().plot.bar(
    title="Nanopore - variants by mutational distance"
)
plt.show()
df_well.drop_duplicates(subset=["variant"]).nham.value_counts().sort_index().plot.bar(
    title="Well - variants by mutational distance"
)
plt.show()

# %%
# how many variants do I have per round?
df_lrdms.groupby(["round"]).agg({"aa_variant": "nunique"}).plot.bar(
    title="lrDMS - unique variants per round"
)
plt.show()

# Nano has a slightly different structure where counts per round are in 'round_1', 'round_2', etc.
# Let's melt the data to get counts by round
round_cols = df_nano.filter(regex=r"round_\d+$").columns.tolist()
df_nano_melted = df_nano.query("is_valid")[["aa_variant"] + round_cols].melt(
    id_vars=["aa_variant"], value_vars=round_cols, var_name="round", value_name="count"
)
# Extract round number from the column name
df_nano_melted["round"] = df_nano_melted["round"].str.replace("round_", "").astype(int)

# Count unique variants per round (where count > 0)
nano_variants_per_round = (
    df_nano_melted[df_nano_melted["count"] > 0]
    .groupby("round")
    .agg({"aa_variant": "nunique"})
)
nano_variants_per_round.plot.bar(title="Nanopore - unique variants per round")
plt.show()


# %%
# how many variants have I seen up to round X?
# For lrDMS data
lrdms_cumulative = []
for r in sorted(df_lrdms["round"].unique()):
    variants_up_to_r = df_lrdms[df_lrdms["round"] <= r]["aa_variant"].nunique()
    lrdms_cumulative.append({"round": r, "cumulative_variants": variants_up_to_r})

df_lrdms_cumulative = pd.DataFrame(lrdms_cumulative)
df_lrdms_cumulative.plot(
    x="round",
    y="cumulative_variants",
    marker="o",
    title="lrDMS - cumulative unique variants up to round X",
)
plt.show()

# For Nanopore data
nano_cumulative = []
for r in sorted(df_nano_melted["round"].unique()):
    variants_up_to_r = df_nano_melted[
        (df_nano_melted["round"] <= r) & (df_nano_melted["count"] > 0)
    ]["aa_variant"].nunique()
    nano_cumulative.append({"round": r, "cumulative_variants": variants_up_to_r})

df_nano_cumulative = pd.DataFrame(nano_cumulative)
df_nano_cumulative.plot(
    x="round",
    y="cumulative_variants",
    marker="o",
    title="Nanopore - cumulative unique variants up to round X",
)
plt.show()

# for the well data we need to get the index of first appearance for each variant from the lrdms data
# Get the first round appearance for each variant in lrDMS data
variant_first_round = df_lrdms.groupby("aa_variant")["round"].min().reset_index()
variant_first_round.rename(columns={"round": "first_appearance"}, inplace=True)

# Merge with well data to get the first appearance round for each variant
df_well_with_first_appearance = df_well.merge(
    variant_first_round, left_on="variant", right_on="aa_variant", how="left"
)

# Calculate cumulative variants for well data
well_cumulative = []
for r in sorted(df_lrdms["round"].unique()):
    variants_up_to_r = df_well_with_first_appearance[
        df_well_with_first_appearance["first_appearance"] <= r
    ]["variant"].nunique()
    well_cumulative.append({"round": r, "cumulative_variants": variants_up_to_r})

df_well_cumulative = pd.DataFrame(well_cumulative)
df_well_cumulative.plot(
    x="round",
    y="cumulative_variants",
    marker="o",
    title="Well - cumulative unique variants up to round X",
)
plt.show()

# %%
# how many positions have I got information for by mutational distance?
# lrDMS
from xai.tool.mutation import Variant

# Positions covered by mutational distance
positions_by_nham = []
for nham in range(1, df_lrdms.aa_nham.max() + 1):
    # Convert variant strings to Variant objects and extract positions
    variants = df_lrdms.query(f"aa_nham <= {nham}")["aa_variant"].tolist()
    positions = set()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            positions.add(mutation._pos0)

    unique_positions = len(positions)
    positions_by_nham.append({"nham": nham, "unique_positions": unique_positions})
    print(f"Mutational distance {nham}: {unique_positions} unique positions")

# Create a dataframe for visualization
df_positions_by_nham = pd.DataFrame(positions_by_nham)
df_positions_by_nham.plot(
    x="nham",
    y="unique_positions",
    marker="o",
    title="lrDMS - Number of unique positions covered by mutational distance",
)
plt.show()

# Well data by mutational distance
positions_by_nham_well = []
for nham in range(1, df_well.nham.max() + 1):
    # Convert variant strings to Variant objects and extract positions
    variants = df_well.query(f"nham <= {nham}")["variant"].tolist()
    positions = set()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            positions.add(mutation._pos0)

    unique_positions = len(positions)
    positions_by_nham_well.append({"nham": nham, "unique_positions": unique_positions})
    print(
        f"Well data - Mutational distance {nham}: {unique_positions} unique positions"
    )

# Create a dataframe for visualization
df_positions_by_nham_well = pd.DataFrame(positions_by_nham_well)
df_positions_by_nham_well.plot(
    x="nham",
    y="unique_positions",
    marker="o",
    title="Well - Number of unique positions covered by mutational distance",
)
plt.show()

# Positions covered as a function of round
# lrDMS data
positions_by_round = []
for r in sorted(df_lrdms["round"].unique()):
    # Get variants up to this round
    variants = df_lrdms[df_lrdms["round"] <= r]["aa_variant"].tolist()
    positions = set()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            positions.add(mutation._pos0)

    unique_positions = len(positions)
    positions_by_round.append({"round": r, "unique_positions": unique_positions})
    print(f"lrDMS - Round {r}: {unique_positions} unique positions")

# Create a dataframe for visualization
df_positions_by_round = pd.DataFrame(positions_by_round)
df_positions_by_round.plot(
    x="round",
    y="unique_positions",
    marker="o",
    title="lrDMS - Number of unique positions covered by round",
)
plt.show()

# Nanopore data
positions_by_round_nano = []
for r in sorted(df_nano_melted["round"].unique()):
    # Get variants with counts > 0 up to this round
    variants = (
        df_nano_melted[(df_nano_melted["round"] <= r) & (df_nano_melted["count"] > 0)][
            "aa_variant"
        ]
        .unique()
        .tolist()
    )

    positions = set()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            positions.add(mutation._pos0)

    unique_positions = len(positions)
    positions_by_round_nano.append({"round": r, "unique_positions": unique_positions})
    print(f"Nanopore - Round {r}: {unique_positions} unique positions")

# Create a dataframe for visualization
df_positions_by_round_nano = pd.DataFrame(positions_by_round_nano)
df_positions_by_round_nano.plot(
    x="round",
    y="unique_positions",
    marker="o",
    title="Nanopore - Number of unique positions covered by round",
)
plt.show()

# Well data by round (using first appearance information)
positions_by_round_well = []
for r in sorted(df_lrdms["round"].unique()):
    # Get variants that first appeared up to this round
    variants = df_well_with_first_appearance[
        df_well_with_first_appearance["first_appearance"] <= r
    ]["variant"].tolist()

    positions = set()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            positions.add(mutation._pos0)

    unique_positions = len(positions)
    positions_by_round_well.append({"round": r, "unique_positions": unique_positions})
    print(f"Well data - Round {r}: {unique_positions} unique positions")

# Create a dataframe for visualization
df_positions_by_round_well = pd.DataFrame(positions_by_round_well)
df_positions_by_round_well.plot(
    x="round",
    y="unique_positions",
    marker="o",
    title="Well - Number of unique positions covered by round",
)
plt.show()

# %%
# Find out which positions are most often modified as a function of the round
from collections import Counter

position_counts_by_round = []
for r in sorted(df_lrdms["round"].unique()):
    # Get variants for this round
    variants = df_lrdms[df_lrdms["round"] == r]["aa_variant"].unique().tolist()

    # Count occurrences of each position
    position_counter = Counter()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            position_counter[mutation._pos0] += 1

    # Get the most common positions
    most_common_positions = position_counter.most_common(10)
    position_counts_by_round.append(
        {
            "round": r,
            "position_counts": position_counter,
            "most_common": most_common_positions,
        }
    )

# Get the last round data
last_round_data = position_counts_by_round[3]
last_round = last_round_data["round"]
top_positions = [pos for pos, _ in last_round_data["most_common"]]

# Create a dataframe for visualization
position_data = []
for pos in top_positions:
    for round_data in position_counts_by_round:
        position_data.append(
            {
                "round": round_data["round"],
                "position": pos,
                "count": round_data["position_counts"].get(pos, 0),
            }
        )

df_position_counts = pd.DataFrame(position_data)
pivot_df = df_position_counts.pivot(index="round", columns="position", values="count")
pivot_df.plot(
    marker="o",
    title=f"lrDMS - Top 10 positions with highest mutational load in round {last_round}",
)
plt.legend(title="Position", loc="center left", bbox_to_anchor=(1, 0.5), ncol=2)
plt.ylabel("Number of variants with mutation")
plt.show()

# %%
# Plot the number of occurrences of each position as a function of aa_nham
position_counts_by_nham = {}

# Group variants by aa_nham
for nham in sorted(df_lrdms["aa_nham"].unique()):
    # Get variants with this nham
    variants = df_lrdms[df_lrdms["aa_nham"] == nham]["aa_variant"].unique().tolist()

    # Count occurrences of each position
    position_counter = Counter()
    for variant_str in variants:
        variant = Variant.from_str(variant_str)
        for mutation in variant.mutations:
            position_counter[mutation._pos0] += 1

    position_counts_by_nham[nham] = position_counter

# Get max hamming distance
max_nham = df_lrdms["aa_nham"].max()

# Calculate grid dimensions - 4 columns and appropriate number of rows
num_cols = 4
num_rows = (max_nham + num_cols - 1) // num_cols  # Ceiling division

# Create a figure with a grid of subplots
fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 5 * num_rows))
# Flatten axes array for easier indexing
axes = axes.flatten() if num_rows > 1 else [axes] if max_nham == 1 else axes

# For each hamming distance, create a subplot
for nham in range(1, max_nham + 1):
    ax = axes[nham - 1]

    # Get top 10 positions for this specific hamming distance
    if nham in position_counts_by_nham:
        top_positions_for_nham = [
            pos for pos, _ in position_counts_by_nham[nham].most_common(10)
        ]
    else:
        top_positions_for_nham = []

    # Create data for visualization
    nham_position_data = []
    for pos in top_positions_for_nham:
        for h, counter in position_counts_by_nham.items():
            nham_position_data.append(
                {"aa_nham": h, "position": pos, "count": counter.get(pos, 0)}
            )

    if nham_position_data:
        df_nham_position_counts = pd.DataFrame(nham_position_data)
        pivot_nham_df = df_nham_position_counts.pivot(
            index="aa_nham", columns="position", values="count"
        )

        # Plot on the specific subplot
        pivot_nham_df.plot(
            ax=ax,
            marker="o",
            title=f"lrDMS - Top 10 positions at Hamming distance {nham}",
        )
        # Place legend inside the plot
        ax.legend(title="Position", loc="upper right", fontsize="small")
        ax.set_ylabel("Number of variants with mutation")
    else:
        ax.set_title(f"No variants with Hamming distance {nham}")

    ax.set_xlabel("Amino acid Hamming distance")

# Hide any unused subplots
for i in range(max_nham, len(axes)):
    axes[i].set_visible(False)

plt.tight_layout()
plt.show()
# %%
# Create a figure with a grid of subplots for cumulative analysis
fig_cumulative, axes_cumulative = plt.subplots(
    num_rows, num_cols, figsize=(20, 5 * num_rows)
)
# Flatten axes array for easier indexing
axes_cumulative = (
    axes_cumulative.flatten()
    if num_rows > 1
    else [axes_cumulative]
    if max_nham == 1
    else axes_cumulative
)

# Create a dictionary to track cumulative position counts across hamming distances
cumulative_position_counts = {}

# For each hamming distance, create a subplot with cumulative data
for nham in range(1, max_nham + 1):
    ax = axes_cumulative[nham - 1]

    # Update cumulative counts by adding all positions up to current nham
    for h in range(1, nham + 1):
        if h in position_counts_by_nham:
            for pos, count in position_counts_by_nham[h].items():
                cumulative_position_counts[pos] = (
                    cumulative_position_counts.get(pos, 0) + count
                )

    # Get top 10 positions based on cumulative counts up to this nham
    top_positions_cumulative = [
        pos for pos, _ in Counter(cumulative_position_counts).most_common(10)
    ]

    # Create data for visualization
    cumulative_position_data = []
    for pos in top_positions_cumulative:
        # Track cumulative counts for each position across all hamming distances
        running_count = 0
        for h in range(1, max_nham + 1):  # Always go up to max_nham for complete traces
            if h in position_counts_by_nham:
                pos_count = position_counts_by_nham[h].get(pos, 0)
                running_count += pos_count

            cumulative_position_data.append(
                {
                    "aa_nham": h,
                    "position": pos,
                    "cumulative_count": running_count,
                    "highlight": h
                    <= nham,  # Flag to highlight the part of the trace up to current nham
                }
            )

    if cumulative_position_data:
        df_cumulative = pd.DataFrame(cumulative_position_data)
        pivot_cumulative_df = df_cumulative.pivot(
            index="aa_nham", columns="position", values="cumulative_count"
        )

        # Plot on the specific subplot - full traces for all positions
        pivot_cumulative_df.plot(
            ax=ax,
            marker="o",
            alpha=0.7,  # Slightly transparent for better visibility
            title=f"Top 10 pos up to Hamming distance {nham}",
        )

        # Highlight the part of each trace up to current nham with solid lines
        highlight_data = df_cumulative[df_cumulative["highlight"]]
        pivot_highlight = highlight_data.pivot(
            index="aa_nham", columns="position", values="cumulative_count"
        )
        if not pivot_highlight.empty:
            pivot_highlight.plot(
                ax=ax,
                marker="o",
                linewidth=2.5,  # Thicker lines for the highlighted part
                legend=False,  # Don't add duplicate legend entries
            )

        # Remove duplicate legend entries by getting unique handles and labels
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles, strict=False))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            title="Position",
            loc="upper right",
            fontsize="small",
        )

        ax.set_ylabel("Cumulative number of variants with mutation")
        ax.set_xlim(0.5, max_nham + 0.5)  # Set x-axis limits to show full range
    else:
        ax.set_title(f"No variants with Hamming distance up to {nham}")

    ax.set_xlabel("Amino acid Hamming distance")

# Hide any unused subplots
for i in range(max_nham, len(axes_cumulative)):
    axes_cumulative[i].set_visible(False)

plt.tight_layout()
plt.show()


# %%
# Enrichment sensitivity analysis
import matplotlib.pyplot as plt
import numpy as np

# Fixed wild‐type counts (you can change these numbers)
o_wt = 1000
i_wt = 1000

# Range of variant counts to explore
o_vals = np.arange(1, 30)  # output counts
i_vals = np.arange(1, 30)  # input counts
phi = 0.015  # overdispersion parameter

# Relative standard error (RSE) surface
rse = np.zeros((len(o_vals), len(i_vals)))
for oi, o in enumerate(o_vals):
    for ii, i in enumerate(i_vals):
        rse[oi, ii] = np.sqrt(1 / o + 1 / i + 1 / o_wt + 1 / i_wt + 4 * phi) * 100

plt.figure(figsize=(6, 5))
im = plt.imshow(
    rse,
    origin="lower",
    extent=(i_vals[0], i_vals[-1], o_vals[0], o_vals[-1]),
    aspect="auto",
)
plt.colorbar(label="Relative standard error (%)")

# Add contour lines for specific thresholds
levels = [20, 30, 40, 50, 60, 70, 80, 90, 100]  # Thresholds to mark
CS = plt.contour(
    i_vals, o_vals, rse, levels=levels, colors="white", linestyles="dashed"
)
plt.clabel(CS, inline=True, fontsize=8, fmt="%1.0f%%")

plt.xlabel("Input counts (i)")
plt.ylabel("Output counts (o)")
plt.title(f"Relative SE of enrichment vs counts (o_wt = i_wt = {o_wt}, phi = {phi})")
plt.tight_layout()
plt.show()
# %%
# Group lrDMS data by aa_variant and aggregate all counts by sum
# Ensure we're only summing the count columns, not other numeric columns that shouldn't be summed
count_columns = df_lrdms.filter(regex=r"counts$").columns.tolist()
frac_columns = df_lrdms.filter(regex=r"frac$").columns.tolist()
df_lrdms_grouped = (
    df_lrdms.groupby(["aa_variant", "aa_nham"])
    .agg(
        {
            **{col: "sum" for col in count_columns},
            **{col: "mean" for col in frac_columns},
        }
    )
    .sort_values(by="aa_nham", ascending=False)
)
df_lrdms_grouped

p = 12.5
percentile_pth = {}
for col in count_columns + frac_columns:
    percentile_pth[col] = np.percentile(df_lrdms_grouped[col], p)

# Display the 5th percentile values
for col in count_columns + frac_columns:
    print(f"{p}th percentile for {col}: {percentile_pth[col]}")
# %%
# Work towards getting fitness values
# Add replica index 1, 2, 3 to the lrDMS data
#  - columns with 1,4 in the name --> replica 1
#  - columns with 2,5 in the name --> replica 2
#  - columns with 3,6 in the name --> replica 3
# Add experiment (gate) index 1, 2 to the lrDMS data
#  - columns with 1,2,3 in the name --> experiment 1
#  - columns with 4,5,6 in the name --> experiment 2
# Melt the data into long format based on this, and keep the following metadata columns in additon:
#  - aa_variant
#  - aa_nham
#  - is_valid

# Create a mapping for replicas and experiments
replica_map = {}
experiment_map = {}
stage_map = {}
type_map = {}

# Get all count columns
count_columns = [
    col for col in df_lrdms.columns if "counts" in col and "dict" not in col
]

# Create mappings for replica and experiment
for col in count_columns:
    # Extract the number from the column name
    if "1" in col or "4" in col:
        replica_map[col] = 1
    elif "2" in col or "5" in col:
        replica_map[col] = 2
    elif "3" in col or "6" in col:
        replica_map[col] = 3

    if "1" in col or "2" in col or "3" in col:
        experiment_map[col] = 1
    elif "4" in col or "5" in col or "6" in col:
        experiment_map[col] = 2

    if "input" in col:
        stage_map[col] = 0
    elif "sort" in col:
        stage_map[col] = 1

    if "pop_frac" in col:
        type_map[col] = "population_fraction"
    else:
        type_map[col] = "count"

# Melt the dataframe to long format
metadata_cols = ["aa_variant", "aa_nham", "round"]
df_lrdms_long = df_lrdms.melt(
    id_vars=metadata_cols,
    value_vars=count_columns,
    var_name="origin",
    value_name="value",
)

# Add replica and experiment columns
df_lrdms_long["replica"] = df_lrdms_long["origin"].map(replica_map)
df_lrdms_long["experiment"] = df_lrdms_long["origin"].map(experiment_map)
df_lrdms_long["stage"] = df_lrdms_long["origin"].map(stage_map)
df_lrdms_long["type"] = df_lrdms_long["origin"].map(type_map)
df_lrdms_long.dropna()


# df_lrdms_long = df_lrdms_long.astype({'replica': 'int', 'experiment': 'int', 'stage': 'category', 'type': 'category'})
df_lrdms_counts = (
    df_lrdms_long.query("(value > 0.0) & (type == 'count')")
    .groupby(
        ["aa_variant", "aa_nham", "experiment", "replica", "stage", "origin", "type"],
        as_index=False,
    )
    .agg({"value": "sum", "round": lambda x: ",".join(x.astype(str))})
    .sort_values(["aa_nham", "experiment", "replica", "stage"])
    .reset_index(drop=True)
)
aa_variant_to_rounds = (
    df_lrdms_long.query("(value > 0.0) & (type == 'count')")
    .groupby(["aa_variant"], as_index=True)
    .agg({"round": lambda x: ",".join(map(str, sorted(set(x))))})
)
df_lrdms_counts["round"] = df_lrdms_counts["aa_variant"].map(
    aa_variant_to_rounds["round"]
)
df_lrdms_counts.to_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_ngs_counts_long_aa.csv"),
    index=False,
)

# df_lrdms_fracs = (df_lrdms_long
#     .query("(value > 0.0) & (type == 'population_fraction')")
#     .groupby(["aa_variant", "aa_nham", "experiment", "round", "stage"], as_index=False)
#     .agg({"value": "mean", "replica": lambda x: ",".join(x.astype(str))})
#     .sort_values(["aa_nham", "experiment", "round", "stage"])
#     .rename(columns={"value": "pop_frac"})
#     .reset_index(drop=True)
# )
# df_lrdms_fracs.to_csv(os.path.join(DATA_PATH, "processed", "srired_chx_cpa_ngs_fracs_long_aa.csv"), index=False)

# %%
# # Unpivot the 'stage' column into separate columns
# df_lrdms_counts_wide = df_lrdms_counts.pivot_table(index=['aa_variant', 'aa_nham', 'round'], columns=["experiment", "replica", 'stage'], values='value')
# # ...flatten multi-level columns
# df_lrdms_counts_wide.columns = [f"e{col[0]}_r{col[1]}_{col[2]}" for col in df_lrdms_counts_wide.columns.values]
# # ... set all nan values to 0
# df_lrdms_counts_wide = df_lrdms_counts_wide.fillna(0).sort_values("aa_nham")
# # ... calculate the 'raw' log enrichment over WT as (eX_rY_positive / eX_rY_input) / (eX_rY_positive.iloc[0] / eX_rY_input.iloc[0])
# df_lrdms_counts_wide = df_lrdms_counts_wide.reset_index()

df_lrdms_fitness_wide = (
    dms.to_wide(
        df_lrdms_counts.rename(columns={"value": "count"}).drop(
            columns=["origin", "type"]
        ),
        id_cols=["aa_variant", "aa_nham", "round"],
        column_mapping={"experiment": "e", "replica": "r", "stage": "s"},
    )
    .fillna(0)
    .sort_values(by="aa_nham")
)

# Calculate enrichment for each experiment and replica
enrichment_cols = []
for exp in df_lrdms_counts["experiment"].unique():
    for rep in df_lrdms_counts["replica"].unique():
        input_col = f"e{exp}_r{rep}_s0_count"
        positive_col = f"e{exp}_r{rep}_s1_count"

        # Check if both columns exist in the dataframe
        if (
            input_col in df_lrdms_fitness_wide.columns
            and positive_col in df_lrdms_fitness_wide.columns
        ):
            # Get WT values (assuming first row is WT with lowest aa_nham)
            wt_idx = df_lrdms_fitness_wide["aa_nham"].idxmin()
            wt_input = df_lrdms_fitness_wide.loc[wt_idx, input_col]
            wt_positive = df_lrdms_fitness_wide.loc[wt_idx, positive_col]
            wt_ratio = wt_positive / wt_input if wt_input > 0 else 1

            # Calculate enrichment relative to WT
            enrichment_vs_wt = (
                df_lrdms_fitness_wide[positive_col] / df_lrdms_fitness_wide[input_col]
            ) / wt_ratio

            # Calculate log enrichment
            log_enrichment_col = f"e{exp}_r{rep}_fitness_raw"
            df_lrdms_fitness_wide[log_enrichment_col] = np.log(enrichment_vs_wt)

# Calculate population fractions for each pool
count_cols = [col for col in df_lrdms_fitness_wide.columns if "count" in col]
for col in count_cols:
    col_pop_frac = col.replace("_count", "_pop_frac")
    df_lrdms_fitness_wide[col_pop_frac] = (
        df_lrdms_fitness_wide[col] / df_lrdms_fitness_wide[col].sum()
    )

df_lrdms_fitness_long = (
    dms.to_long(
        df_lrdms_fitness_wide,
        id_cols=["aa_variant", "aa_nham", "round"],
        prefix_mapping={"e": "experiment", "r": "replica"},
    )
    .sort_values(["aa_nham", "experiment", "replica"])
    .reset_index(drop=True)
)

# DimSum style error model (i.e. estimate the error of fitness_raw based on the value of fitness_raw)
# ... then average based on information content (i.e. inverse variance weighting)

# Save to CSV
df_lrdms_fitness_wide.to_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_ngs_fitness_wide_aa.csv"),
    index=False,
)
df_lrdms_fitness_long.to_csv(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_ngs_fitness_long_aa.csv"),
    index=False,
)

# %%
# Plot distribution of fitness values
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Get all fitness columns
fitness_cols = [col for col in df_lrdms_fitness_wide.columns if "fitness" in col]

# Extract experiment and replica information from column names
exp_rep_info = [
    (col, col.split("_")[0][1:], col.split("_")[1][1:]) for col in fitness_cols
]
experiments = sorted(set([info[1] for info in exp_rep_info]))
replicas = sorted(set([info[2] for info in exp_rep_info]))

# Create data for plotting
plot_data = pd.melt(
    df_lrdms_fitness_wide,
    id_vars=["aa_variant", "aa_nham"],
    value_vars=fitness_cols,
    var_name="Fitness Metric",
    value_name="Value",
)

# Extract experiment and replica info
plot_data["experiment"] = plot_data["Fitness Metric"].str.extract(r"e(\d+)").astype(str)
plot_data["replica"] = plot_data["Fitness Metric"].str.extract(r"r(\d+)").astype(str)
plot_data["exp_rep"] = "e" + plot_data["experiment"] + "_r" + plot_data["replica"]

# Replace -inf or very low values with -5 and mark them
plot_data["Value_capped"] = plot_data["Value"].copy()
plot_data["is_capped"] = False
mask = (
    (plot_data["Value"] < -4)
    | (plot_data["Value"].isna())
    | (plot_data["Value"] == float("-inf"))
)
plot_data.loc[mask, "Value_capped"] = -4
plot_data.loc[mask, "is_capped"] = True

# Create a figure for each experiment
for exp in experiments:
    plt.figure(figsize=(10, 6))

    # Filter data for this experiment
    exp_data = plot_data[plot_data["experiment"] == exp]

    # Plot density curves for each replica
    for rep in replicas:
        rep_data = exp_data[exp_data["replica"] == rep]
        if not rep_data.empty:
            sns.kdeplot(
                data=rep_data,
                x="Value_capped",
                label=f"Replica {rep}",
                fill=True,
                alpha=0.3,
            )

    # Add title and labels
    plt.title(f"Distribution of Fitness Values for Experiment {exp}")
    plt.xlabel("Fitness Value")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Create a summary plot showing all experiments and replicas together
plt.figure(figsize=(12, 6))

# Plot density curves for each experiment-replica combination
for exp in experiments:
    for rep in replicas:
        exp_rep_data = plot_data[
            (plot_data["experiment"] == exp) & (plot_data["replica"] == rep)
        ]
        if not exp_rep_data.empty:
            sns.kdeplot(
                data=exp_rep_data,
                x="Value_capped",
                label=f"e{exp}_r{rep}",
                fill=True,
                alpha=0.2,
            )

# Add title and labels
plt.title("Distribution of Fitness Values Across All Experiments and Replicas")
plt.xlabel("Fitness Value")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

# Create a strip plot instead of boxplot for comparison
plt.figure(figsize=(14, 8))
ax = sns.stripplot(
    x="Value_capped", y="exp_rep", data=plot_data, orient="h", alpha=0.4, jitter=True
)
ax.vlines(0, -0.2, 4.2, color="black", linestyle="--")
plt.title("Distribution of Fitness Values Across All Experiments and Replicas")
plt.xlabel("Fitness Value")
plt.ylabel("Experiment and Replica")
# Annotate specific variants of interest
variants_to_annotate = [
    "T241A",
    "S68P",
    "P203Q",
    "S68P,T241A",
    "P203Q,T241A",
    "S68P,P203Q,T241A",
    "S68P,P203Q,T241A,H244Y",
]

# Create a color map for variants
import matplotlib.colors as mcolors

variant_colors = {
    variant: color
    for variant, color in zip(
        variants_to_annotate, mcolors.TABLEAU_COLORS.values(), strict=False
    )
}

# Annotate each variant of interest
for variant in variants_to_annotate:
    variant_data = plot_data[plot_data["aa_variant"] == variant]
    variant_color = variant_colors[variant]

    # Group by exp_rep to ensure annotation for each strip
    for exp_rep, group in variant_data.groupby("exp_rep"):
        if not group.empty:
            # Use the first occurrence in each strip for annotation
            row = group.iloc[0]
            ax.annotate(
                variant,
                xy=(row["Value_capped"], row["exp_rep"]),
                xytext=(0, -40 + np.random.randint(-30, 25)),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8,
                color=variant_color,
                arrowprops=dict(arrowstyle="->", color=variant_color, lw=0.4),
            )
plt.ylim(-0.7, 4.3)
sns.despine()
plt.tight_layout()
plt.show()

# %%
# Generate sequences
variants = set(df_well.variant.apply(mutation.Variant.from_str))
variants = variants.union(
    set(df_lrdms_fitness_wide.aa_variant.apply(mutation.Variant.from_str))
)
variants = variants.union(
    set(mutation.generate_single_mutants(SRIRED_WT_SEQ, as_variants=True))
)
variants = list(variants)
seqs = [v.get_sequence(wildtype=SRIRED_WT_SEQ) for v in variants]
# %%
df_lrdms_max = pd.read_csv(
    "/Users/simon/code/hollfelderlab/xai-ired/data/raw/Max_IRED_lrDMS_CHX_CPA_dataset.csv"
)
df_lrdms_max.aa_seq = df_lrdms_max.aa_seq.str.rstrip("*")
df_lrdms_max["aa_len"] = df_lrdms_max["aa_seq"].apply(len)
df_lrdms_max = df_lrdms_max.query(
    "(Nham_aa > 1) & ~Nham_aa.isna() & ~STOP_readthrough & ~STOP & (aa_len == 290)"
)
extra_seqs = df_lrdms_max.aa_seq.unique().tolist()
seqs = list(set(seqs).union(set(extra_seqs)))

# Save sequences to fasta file
with open(
    os.path.join(DATA_PATH, "processed", "srired_chx_cpa_variants_aa.fasta"), "w"
) as f:
    for seq in seqs:
        f.write(f">{mutation.Variant.from_mutated_seq(seq, SRIRED_WT_SEQ)}\n{seq}\n")
# %%
