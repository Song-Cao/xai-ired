import os

##############################################################
### DEVELOP SPACE ############################################
##############################################################
# NOTE: Treat the space below here as a sandbox and as if it is a jupyter notebook. #%% denotes the start of a new cell and I use
#  the space below here for development and tinkering. I will delete it myself when I'm done.
# %%
import matplotlib.pyplot as plt
import pandas as pd

from xai.constants import DATA_PATH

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
