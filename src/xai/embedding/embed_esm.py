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


def get_device(allowed_accelerators: set[str] = {"cuda", "mps"}) -> torch.device:
    if torch.cuda.is_available() and "cuda" in allowed_accelerators:
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and "mps" in allowed_accelerators:
        return torch.device("mps")
    else:
        return torch.device("cpu")


def load_model(device: torch.device | None = None) -> ESMC:
    """Load ESM model to specified device"""
    if device is None:
        device = get_device(allowed_accelerators={"cuda"})
    return ESMC.from_pretrained("esmc_300m").to(device)


def batch_sequences(sequences: list[str], batch_size: int) -> Iterator[list[str]]:
    """Yield batches of sequences"""
    for i in range(0, len(sequences), batch_size):
        yield sequences[i : i + batch_size]


class EmbeddingProcessor:
    """
    Memory-efficient processor for generating embeddings with optional memory pinning
    and streaming to disk capabilities.
    """

    def __init__(self, model, batch_size: int = 32, pin_batch_size: int = None):
        """
        Initialize the embedding processor.
        
        Args:
            model: The ESM model to use for generating embeddings
            batch_size: Number of sequences to process in each batch. This should be 
                set based on the GPU memory available.
            pin_batch_size: Size of pinned memory buffer for faster GPU transfers.
                            If None, no pinned memory is used.
        """
        self.model = model
        self.device = model.device
        self.batch_size = batch_size
        self.pin_batch_size = pin_batch_size
        self.use_pinned_memory = pin_batch_size is not None and self.device.type == "cuda"

        # These will be initialized when we know the shapes
        self.output_cpu_buffer = None
        self.max_seq_len = None
        self.embedding_dim = None
        self.output_dtype = None

    def _initialize_buffers(self, first_batch: list[str]) -> None:
        """Initialize buffers with the right shapes based on the first batch"""
        # Get embedding dimension, max sequence length, and dtype
        with torch.no_grad():
            tensor = self.model._tokenize(first_batch)
            sample_output = self.model.forward(sequence_tokens=tensor)
            self.embedding_dim = sample_output.embeddings.shape[-1]
            self.max_seq_len = tensor.shape[1]  # Max sequence length
            self.output_dtype = sample_output.embeddings.dtype

        # Pre-allocate tensors with the right shape only if pin_batch_size is set
        if self.use_pinned_memory:
            # Allocate pinned memory for faster transfers
            self.output_cpu_buffer = torch.zeros(
                (self.pin_batch_size, self.max_seq_len, self.embedding_dim),
                dtype=self.output_dtype,
                pin_memory=True,
            )

    def _process_batch(
        self, batch: list[str], return_numpy: bool = False
    ) -> torch.Tensor:
        """
        Process a single batch of sequences and return embeddings.
        
        Args:
            batch: List of protein sequences to embed
            return_numpy: Whether to return NumPy array (True) or torch tensor (False)
            
        Returns:
            Embeddings for the batch as torch.Tensor or np.ndarray
        """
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
            if self.use_pinned_memory and batch_size <= self.pin_batch_size:
                # Copy to pre-allocated pinned memory
                batch_embeddings = output.embeddings[:batch_size]
                self.output_cpu_buffer[:batch_size].copy_(batch_embeddings)
                embeddings = self.output_cpu_buffer[:batch_size].clone()
            else:
                # Standard CPU transfer
                embeddings = output.embeddings[:batch_size].cpu()

        # Explicit memory management
        if self.device.type == "cuda":
            torch.cuda.synchronize()  # Ensure GPU operations are complete
            
        # Convert to numpy if requested
        if return_numpy:
            embeddings = embeddings.to(torch.float32).numpy()
            embeddings = np.ascontiguousarray(embeddings)
            
        return embeddings

    def get_embeddings(
        self, sequences: list[str], show_progress: bool = True
    ) -> torch.Tensor:
        """
        Get embeddings for sequences.
        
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
        iterator = tqdm(batches, total=len(batches)) if show_progress else batches

        # Initialize buffers with the first batch if not already done
        if self.embedding_dim is None and batches:
            self._initialize_buffers(batches[0])

        for batch in iterator:
            # Process the batch
            batch_embeddings = self._process_batch(batch)
            all_embeddings.append(batch_embeddings)

        # Free memory
        torch.cuda.empty_cache()
        gc.collect()

        # Concatenate all batches
        return torch.cat(all_embeddings, dim=0)

    def stream_embeddings_to_h5(
        self,
        sequences: list[str],
        headers: list[str],
        output_path: str,
        show_progress: bool = True,
        compression: str = "gzip",
        compression_opts: int = 4,
        dtype: np.dtype = np.float32,
    ) -> str:
        """
        Stream embeddings directly to an HDF5 file without storing all in memory.
        
        Args:
            sequences: List of protein sequences
            headers: List of identifiers for each sequence
            output_path: Path where to save the HDF5 file
            show_progress: Whether to show a progress bar
            compression: Compression method for HDF5 (e.g., 'gzip', 'lzf')
            compression_opts: Compression level (for gzip)
            dtype: NumPy data type to store embeddings
                            
        Returns:
            Path to the created HDF5 file
        """
        if len(sequences) != len(headers):
            raise ValueError("Number of sequences and headers must match")
            
        self.model.eval()
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # Create iterator with optional progress bar
        batches = list(batch_sequences(sequences, self.batch_size))
        headers_batches = list(batch_sequences(headers, self.batch_size))
        
        # Initialize buffers with the first batch if not already done
        if self.embedding_dim is None and batches:
            self._initialize_buffers(batches[0])
            
        # Convert headers to byte strings for h5py
        headers_bytes = np.array(headers, dtype="S")
            
        # Create the HDF5 file and datasets
        with h5py.File(output_path, "w") as h5f:
            # Store headers
            h5f.create_dataset("headers", data=headers_bytes)
            
            # Create dataset for embeddings
            embedding_shape = (len(sequences), self.max_seq_len, self.embedding_dim)
            embeddings_dset = h5f.create_dataset(
                "embeddings",
                shape=embedding_shape,
                dtype=dtype,
                chunks=(min(100, len(sequences)), self.max_seq_len, self.embedding_dim),
                compression=compression,
                compression_opts=compression_opts
            )
            
            # Process batches and write directly to HDF5
            iterator = tqdm(enumerate(zip(batches, headers_batches)), total=len(batches)) if show_progress else enumerate(zip(batches, headers_batches))
            
            for batch_idx, (batch, _) in iterator:
                # Calculate indices for this batch
                start_idx = batch_idx * self.batch_size
                end_idx = start_idx + len(batch)
                
                # Process the batch and convert to numpy
                batch_embeddings = self._process_batch(batch, return_numpy=True)
                
                # Write directly to the HDF5 dataset
                embeddings_dset[start_idx:end_idx] = batch_embeddings
                
                # Explicit cleanup
                del batch_embeddings
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                    
        # Final cleanup
        gc.collect()
        return output_path


# Example usage
if __name__ == "__main__":
    print("Loading model")
    model = load_model()

    # Example with a few sequences
    ff = fasta.FastaFile.read(os.path.join(DATA_PATH, "processed", "srired_chx_cpa_variants_aa.fasta"))
    seqs = [str(ff[header]) for header in ff._entries]
    headers = list(ff._entries)

    processor = EmbeddingProcessor(model, batch_size=512, pin_batch_size=512)

    # # Example 1: Using pinned memory for faster transfers
    # print(f"Processing {len(seqs):,} sequences")
    # embeddings = processor.get_embeddings(seqs)
    # print(f"Generated embeddings with shape: {embeddings.shape}")

    # # Save embeddings to disk using NumPy's compressed format
    # # Convert embeddings to NumPy array with proper dtype conversion
    # # First convert from bfloat16 to float32 to preserve precision, then to NumPy
    # embeddings = embeddings.to(torch.float32).numpy()
    # embeddings = np.ascontiguousarray(embeddings)

    # # Save to HDF5
    # h5_path = os.path.join(
    #     DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m.h5"
    # )
    # with h5py.File(h5_path, "w") as f:
    #     f.create_dataset("headers", data=np.array(headers, dtype="S"))
    #     # Ensure data is C contiguous and use appropriate chunking for faster access
    #     f.create_dataset(
    #         "embeddings",
    #         data=embeddings,
    #         chunks=(1, *embeddings.shape[1:]),
    #         dtype=embeddings.dtype,
    #         compression="gzip",
    #     )
    # print(
    #     f"Saved {len(headers)} embeddings with their variant headers as compressed hdf5 file"
    # )

    # Example 2: Stream directly to HDF5 (memory efficient for large datasets)
    h5_path = os.path.join(
        DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m_streamed2.h5"
    )
    output_path = processor.stream_embeddings_to_h5(
        sequences=seqs,
        headers=headers,
        output_path=h5_path,
    )
    print(f"Saved embeddings to {output_path}")
    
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
