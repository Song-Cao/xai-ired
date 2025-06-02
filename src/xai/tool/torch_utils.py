import time
from collections.abc import Sequence

import torch


def get_memory_usage(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.memory_allocated() / 1024**3
    elif device.type == "mps":
        return torch.mps.current_allocated_memory() / 1024**3
    elif device.type == "cpu":
        import psutil

        return psutil.Process().memory_info().rss / 1024**3
    else:
        raise ValueError(f"Unsupported device type: {device.type}")


def get_device(
    preferred_backends: Sequence[str] = ("cuda", "mps", "cpu"),
) -> torch.device:
    """
    Get the best available device based on preferences or system capabilities.

    Args:
        - preferred_backends: list of backend names in order of preference.

    Returns:
        - A torch.device for the best available backend
    """
    # Check each backend in order of preference
    for backend in preferred_backends:
        if backend == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")

        elif (
            backend == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
        ):
            return torch.device("mps")
        elif backend == "cpu":
            return torch.device("cpu")

    raise ValueError("No supported device found")


class Timer:
    """Timer."""

    def __init__(self, name, use_barrier: bool = True):
        self.name_ = name
        self.elapsed_ = 0.0
        self.started_ = False
        self.start_time = time.time()
        self.use_barrier = use_barrier

    def start(self) -> None:
        """Start the timer."""
        assert not self.started_, f"timer {self.name_} has already been started"
        if self.use_barrier and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif self.use_barrier and torch.backends.mps.is_available():
            torch.mps.synchronize()
        self.start_time = time.time()
        self.started_ = True

    def stop(self) -> None:
        """Stop the timer."""
        assert self.started_, f"timer {self.name_} is not started"
        if self.use_barrier and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif self.use_barrier and torch.backends.mps.is_available():
            torch.mps.synchronize()
        self.elapsed_ += time.time() - self.start_time
        self.started_ = False

    def reset(self) -> None:
        """Reset timer."""
        self.elapsed_ = 0.0
        self.started_ = False

    def elapsed(self, reset: bool = True) -> float:
        """Calculate the elapsed time."""
        started_ = self.started_
        # If the timing in progress, end it first.
        if self.started_:
            self.stop()
        # Get the elapsed time.
        elapsed_ = self.elapsed_
        # Reset the elapsed time
        if reset:
            self.reset()
        # If timing was in progress, set it back.
        if started_:
            self.start()
        return elapsed_


class Timers:
    """Group of timers."""

    def __init__(self):
        self.timers = {}

    def __call__(self, name, use_barrier: bool = True) -> Timer:
        if name not in self.timers:
            self.timers[name] = Timer(name, use_barrier=use_barrier)
        return self.timers[name]

    def start(self, *names) -> None:
        for name in names:
            self(name).start()

    def stop(self, *names) -> None:
        for name in names:
            self.timers[name].stop()

    def reset(self, *names) -> None:
        for name in names:
            self.timers[name].reset()

    def elapsed(self, *names, reset: bool = True) -> dict[str, float]:
        return {name: self.timers[name].elapsed(reset=reset) for name in names}
