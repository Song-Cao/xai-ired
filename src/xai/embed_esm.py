import contextlib
import gc
import os
from collections.abc import Iterator

import biotite.sequence.io.fasta as fasta
import h5py
import numpy as np
import torch
from esm.models.esmc import ESMC
from tqdm.auto import tqdm

from xai.constants import DATA_PATH


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def load_model(device=None):
    """Load ESM model to specified device"""
    if device is None:
        device = get_device()
    return ESMC.from_pretrained("esmc_300m").to(device)


def batch_sequences(sequences: list[str], batch_size: int) -> Iterator[list[str]]:
    """Yield batches of sequences"""
    for i in range(0, len(sequences), batch_size):
        yield sequences[i : i + batch_size]


class EmbeddingProcessor:
    """
    Memory-efficient processor for generating embeddings with pre-allocated memory
    """

    def __init__(self, model, batch_size: int = 32, use_pinned_memory: bool = True):
        self.model = model
        self.device = model.device
        self.batch_size = batch_size
        self.use_pinned_memory = use_pinned_memory and self.device.type == "cuda"

        # These will be initialized when we know the shapes
        self.input_buffer = None
        self.output_buffer = None
        self.output_cpu_buffer = None
        self.max_seq_len = None
        self.embedding_dim = None

    def _initialize_buffers(self, first_batch: list[str]) -> None:
        """Initialize buffers with the right shapes based on the first batch"""
        # Get embedding dimension and max sequence length
        with torch.no_grad():
            tensor = self.model._tokenize(first_batch)
            sample_output = self.model.forward(sequence_tokens=tensor)
            self.embedding_dim = sample_output.embeddings.shape[-1]
            self.max_seq_len = tensor.shape[1]  # Max sequence length

        # Pre-allocate tensors with the right shape
        # Note: We allocate for the maximum batch size even if the last batch is smaller
        if self.use_pinned_memory:
            # Allocate pinned memory for faster transfers
            self.output_cpu_buffer = torch.zeros(
                (self.batch_size, self.max_seq_len, self.embedding_dim),
                dtype=torch.bfloat16,
                pin_memory=True,
            )

    def get_embeddings(
        self, sequences: list[str], show_progress: bool = True
    ) -> torch.Tensor:
        """
        Get embeddings for sequences using pre-allocated buffers

        Args:
            sequences: List of protein sequences
            show_progress: Whether to show a progress bar

        Returns:
            Tensor containing embeddings for all sequences
        """
        self.model.eval()
        all_embeddings = []

        # Create iterator with optional progress bar
        batches = list(batch_sequences(sequences, self.batch_size))

        # Initialize buffers with the first batch if not already done
        if self.embedding_dim is None and batches:
            self._initialize_buffers(batches[0])

        for batch in tqdm(batches, total=len(batches)):
            batch_size = len(batch)

            with (
                torch.no_grad(),
                torch.autocast(
                    enabled=True, device_type=self.device.type, dtype=torch.bfloat16
                )
                if self.device.type == "cuda"
                else contextlib.nullcontext(),
            ):
                # Process batch
                tensor = self.model._tokenize(batch)
                output = self.model.forward(sequence_tokens=tensor)

                # Get batch embeddings
                if self.use_pinned_memory:
                    # Copy to pre-allocated pinned memory
                    batch_embeddings = output.embeddings[:batch_size]
                    self.output_cpu_buffer[:batch_size].copy_(batch_embeddings)
                    all_embeddings.append(self.output_cpu_buffer[:batch_size].clone())
                else:
                    # Standard CPU transfer
                    all_embeddings.append(output.embeddings[:batch_size].cpu())

            # Explicit memory management - minimal in this version
            if self.device.type == "cuda":
                torch.cuda.synchronize()  # Ensure GPU operations are complete

        # Free memory
        del tensor, output
        torch.cuda.empty_cache()
        gc.collect()

        # Concatenate all batches
        return torch.cat(all_embeddings, dim=0)


# Example usage
if __name__ == "__main__":
    print("Loading model")
    model = load_model()

    # Example with a few sequences
    ff = fasta.FastaFile.read(
        "/home/smathis/code/tinker/xai-ired/srired_chx_cpa_variants_aa.fasta"
    )
    seqs = [str(ff[header]) for header in ff._entries]

    # Using pre-allocated memory
    print(f"Processing {len(seqs):,} sequences")
    processor = EmbeddingProcessor(model, batch_size=512, use_pinned_memory=True)
    embeddings = processor.get_embeddings(seqs)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    # Save embeddings to disk using NumPy's compressed format
    # Convert embeddings to NumPy array with proper dtype conversion
    # First convert from bfloat16 to float32 to preserve precision, then to NumPy
    embeddings = embeddings.to(torch.float32).numpy()
    embeddings = np.ascontiguousarray(embeddings)

    # Get the headers (variant names) from the fasta file
    headers = list(ff._entries)

    # Save to HDF5
    h5_path = os.path.join(
        DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m.h5"
    )
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("headers", data=headers.astype("S"))
        # Ensure data is C contiguous and use appropriate chunking for faster access
        f.create_dataset(
            "embeddings",
            data=embeddings,
            chunks=(1, *embeddings.shape[1:]),
            dtype=embeddings.dtype,
            compression="gzip",
        )
    print(
        f"Saved {len(headers)} embeddings with their variant headers as compressed hdf5 file"
    )

    # For loading:
    # from xai.tool.h5 import H5EmbeddingStore
    # embeddings = H5EmbeddingStore(h5_path)
    # embeddings["T241A"]

    # # Visualize embedding differences between variants sequentially
    # import matplotlib.pyplot as plt
    # # Define variants to compare
    # variants = ["WT", "T241A", "P203Q", "S68P", "S68P,T241A", "P203Q,T241A", "S68P,P203Q,T241A", "S68P,P203Q,T241A,H244Y"]

    # # Plot each variant comparison in individual plots
    # for i, var1 in enumerate(variants):
    #     for j, var2 in enumerate(variants):
    #         if i < j:  # Only plot unique comparisons
    #             # Create a new figure for each comparison
    #             plt.figure(figsize=(6, 3))

    #             # Calculate difference
    #             diff = embeddings[var1] - embeddings[var2]

    #             # Plot the difference with consistent color scale
    #             plt.imshow(diff, cmap='RdBu_r', aspect='auto', vmin=-0.04, vmax=0.04)
    #             plt.colorbar(label='Difference (capped at ±0.04)')

    #             # Add title
    #             plt.title(f'Embedding diff: {var1} - {var2}', fontsize=14)
    #             plt.tight_layout()

    #             # Show the plot (or use plt.savefig() to save it)
    #             plt.show()
