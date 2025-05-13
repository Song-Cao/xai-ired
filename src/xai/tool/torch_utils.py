import torch


def get_device(allowed_accelerators: set[str] = {"cuda", "mps"}) -> torch.device:
    if torch.cuda.is_available() and "cuda" in allowed_accelerators:
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and "mps" in allowed_accelerators:
        return torch.device("mps")
    else:
        return torch.device("cpu")
