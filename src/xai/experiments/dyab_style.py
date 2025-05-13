import os

import pandas as pd
import torch

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.tool import mutation
from xai.tool.h5 import H5EmbeddingStore

# TODO: Remove this patch once we store sequence in embedding instead of variant headers
seq_to_variant = lambda seq: mutation.Variant.from_mutated_seq(
    seq, wildtype=SRIRED_WT_SEQ
)


def embed(seqs: list[str]) -> torch.Tensor:
    variants = [
        seq_to_variant(seq) for seq in seqs
    ]  # TODO: Remove this patch once we store sequence in embedding instead of variant headers
    if not all(v in embeddings for v in variants):
        raise NotImplementedError("Fresh embeddings needed....")
    return torch.stack([embeddings[v] for v in variants])


if __name__ == "__main__":
    esmc_h5_path = os.path.join(
        DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m.h5"
    )
    df_lrdms_path = os.path.join(
        DATA_PATH, "processed", "srired_chx_cpa_ngs_fitness_long_aa.csv"
    )

    df_lrdms = pd.read_csv(df_lrdms_path)
    embeddings = H5EmbeddingStore(esmc_h5_path)
