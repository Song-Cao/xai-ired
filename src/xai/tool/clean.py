import gc
import sys
import traceback

__all__ = ["clean"]


def is_ipython() -> bool:
    """Check if running in IPython/Jupyter environment."""
    try:
        get_ipython()  # type: ignore
        return True
    except NameError:
        return False


def clean_ipython_history() -> None:
    """
    Cleans the IPython history by removing old input/output entries.

    This function is only effective when run within an IPython environment.
    It clears the input history, output history, and resets the prompt counters.
    """
    if not is_ipython():
        return

    ipython = get_ipython()  # type: ignore
    user_namespace = ipython.user_ns
    ipython.displayhook.flush()
    current_prompt_count = ipython.displayhook.prompt_count + 1

    # Clear input history
    for i in range(1, current_prompt_count):
        user_namespace.pop(f"_i{i}", None)

    # Reset recent history
    user_namespace.update(dict(_i="", _ii="", _iii=""))

    # Clear history manager
    history_manager = ipython.history_manager
    history_manager.input_hist_parsed[:] = [""] * current_prompt_count
    history_manager.input_hist_raw[:] = [""] * current_prompt_count
    history_manager._i = history_manager._ii = history_manager._iii = (
        history_manager._i00
    ) = ""


def clean_traceback() -> None:
    """
    Cleans the last traceback information from the sys module.

    This function removes the last traceback and type information,
    which can help in reducing memory usage and avoiding potential
    circular references.
    """
    if hasattr(sys, "last_traceback"):
        traceback.clear_frames(sys.last_traceback)
        delattr(sys, "last_traceback")
    if hasattr(sys, "last_type"):
        delattr(sys, "last_type")


def clean_gpu_cache() -> None:
    """
    Cleans GPU cache for both CUDA and MPS backends if PyTorch is available.

    This function attempts to clear GPU cache without directly importing PyTorch,
    making it safe to use even when PyTorch is not installed.
    Supports both NVIDIA CUDA and Apple Silicon MPS backends.
    """
    torch_ = sys.modules.get("torch")
    if not torch_:
        return

    # Clean CUDA cache (NVIDIA GPUs)
    if hasattr(torch_, "cuda"):
        cuda_module = torch_.cuda
        if hasattr(cuda_module, "empty_cache") and cuda_module.is_available():
            cuda_module.empty_cache()

    # Clean MPS cache (Apple Silicon)
    if hasattr(torch_, "mps"):
        mps_module = torch_.mps
        if hasattr(mps_module, "empty_cache") and torch_.backends.mps.is_available():
            torch_.mps.empty_cache()


def clean() -> None:
    """
    Performs a comprehensive cleanup of the Python environment.

    This function:
    1. Cleans IPython history (if in an IPython environment)
    2. Cleans the last traceback information
    3. Cleans CUDA cache (if PyTorch and CUDA are available)
    4. Runs garbage collection

    It's useful for freeing up memory and maintaining a clean state
    between notebook cell executions or script runs.
    """
    clean_ipython_history()
    clean_traceback()
    clean_gpu_cache()
    gc.collect()
