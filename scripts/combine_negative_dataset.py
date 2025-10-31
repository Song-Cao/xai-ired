import re
import ast
import pandas as pd
import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from xai.constants import SRIRED_WT_SEQ
from xai.tool import clean, mutation

                

# --- helpers ---
_triplet_re = re.compile(r"([A-Za-z])\s*[, ]\s*([0-9]+)\s*[, ]\s*([A-Za-z])")

def parse_mutation_string(s):
    """
    Accepts:
      - A Python-literal-like string: "[['W','208','R'], ['R','263','C']]"
      - A sloppy string without quotes/brackets strictly correct: [[W, 208, R], [R, 263, C]]
    Returns list like ['W208R', 'R263C'].
    """
    if isinstance(s, list):
        return [''.join(map(str, t)) for t in s]

    if not isinstance(s, str):
        return []

    # 1) Try safe literal parsing
    try:
        data = ast.literal_eval(s)
        return [''.join(map(str, t)) for t in data]
    except Exception:
        pass

    # 2) Fallback: regex over the raw text
    return [f"{a}{n}{b}" for a, n, b in _triplet_re.findall(s)]

def join_mutations(mut_list):
    """Convert ['W208R','R263C'] -> 'W208R,R263C'."""
    return ",".join(mut_list)

# --- load negatives from Excel ---
neg_df = pd.read_excel('../data/intermediate/R1_Variants_neg_output.xlsx')

# Keep rows where aa_mutations is not null and doesn’t contain '*'
mask = neg_df['aa_mutations'].notna() & (~neg_df['aa_mutations'].astype(str).str.contains(r'\*'))
seq_series = neg_df.loc[mask, 'aa_mutations']

# Parse each entry -> list like ['W208R', 'R263C'] -> then join with commas
neg_mut_joined = [join_mutations(parse_mutation_string(s)) for s in seq_series]

# Deduplicate while preserving order
neg_mut_list = list(dict.fromkeys(neg_mut_joined))

# --- read original CSV ---
df = pd.read_csv('../data/processed/srired_chx_cpa_ngs_fitness_merged_v2025-05-28.csv')


# --- build new rows ---
def make_row(s: str):
    n = len(s.split(","))
    return {
        "aa_variant": s,
        "aa_nham": n,
        "round": 0,                     # arbitrary fixed value
        "has_s0_in_all_replica": False,     # arbitrary fixed value
        "has_s1_in_all_replica": False,     # arbitrary fixed value
        "replica": "[1 2 3]",               # arbitrary fixed value
        "fitness_combined": -10.0,          # as requested
        "std_combined": 0.0,                # arbitrary fixed value
        "fitness_mean": -10.0,              # arbitrary fixed value
        "fitness_diff": 0.0,                # arbitrary fixed value
    }

new_rows = pd.DataFrame([make_row(s) for s in neg_mut_list])

# --- append and save ---
# Keep only new_rows whose aa_variant isn't already in df
new_rows_to_add = new_rows[~new_rows['aa_variant'].isin(df['aa_variant'])]
df_out = pd.concat([df, new_rows_to_add], ignore_index=True)
df_out = (df_out
          .dropna(subset=['aa_variant'])
          [~df_out['aa_variant'].astype(str).str.strip().str.lower().isin(['', 'nan'])])
df_out['round'] = df_out['round'].astype(str)
start_round = [min(list(map(int, x.split(',')))) for x in list(df_out['round'])]
df_out['start_round'] = start_round
df_out["aa_seq"] = df_out["aa_variant"].apply(
    lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
)
df_out.to_csv('../data/processed/srired_michal.csv', index=False)

# statistics
print(f'number of original IRED data: {len(df)}')
print(f'\tnumber of positives: {len(df_out[df_out["fitness_combined"] > -10.0])}')
print(f'\tnumber of negatives: {len(df)-len(df_out[df_out["fitness_combined"] > -10.0])}')
print(f'\tnumber of variants in 1st round: {len(df_out[df_out["start_round"]==1])}')
print(f'\tnumber of additional variants in 2nd round: {len(df_out[df_out["start_round"]==2])}')
print(f'\tnumber of additional variants in 3rd round: {len(df_out[df_out["start_round"]==3])}')
print(f'\tnumber of additional variants in 4th round: {len(df_out[df_out["start_round"]==4])}')
print(f'\tnumber of additional variants in 5th round: {len(df_out[df_out["start_round"]==5])}')
print(f'number of new negative samples: {len(df_out[df_out["start_round"]==0])}')