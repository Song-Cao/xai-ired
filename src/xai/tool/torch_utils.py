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

    def __init__(self, name):
        self.name_ = name
        self.elapsed_ = 0.0
        self.started_ = False
        self.start_time = time.time()

    def start(self):
        """Start the timer."""
        assert not self.started_, "timer has already been started"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif torch.backends.mps.is_available():
            torch.mps.synchronize()
        self.start_time = time.time()
        self.started_ = True

    def stop(self):
        """Stop the timer."""
        assert self.started_, "timer is not started"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif torch.backends.mps.is_available():
            torch.mps.synchronize()
        self.elapsed_ += time.time() - self.start_time
        self.started_ = False

    def reset(self):
        """Reset timer."""
        self.elapsed_ = 0.0
        self.started_ = False

    def elapsed(self, reset=True):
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

    def __init__(self, use_wandb: bool = False, tensorboard_writer=None):
        self.timers = {}
        self.use_wandb = use_wandb
        self.tensorboard_writer = tensorboard_writer

    def __call__(self, name):
        if name not in self.timers:
            self.timers[name] = Timer(name)
        return self.timers[name]

    def write(self, names, iteration, normalizer=1.0, reset=False):
        """Write timers to a tensorboard writer"""
        # currently when using add_scalars,
        # torch.utils.add_scalars makes each timer its own run, which
        # pollutes the runs list, so we just add each as a scalar
        assert normalizer > 0.0
        for name in names:
            value = self.timers[name].elapsed(reset=reset) / normalizer

            if self.tensorboard_writer:
                self.tensorboard_writer.add_scalar(f"timers/{name}", value, iteration)

            if self.use_wandb:
                wandb.log({f"timers/{name}": value}, step=iteration)

    def log(self, names, normalizer=1.0, reset=True):
        """Log a group of timers."""
        assert normalizer > 0.0
        string = "time (ms)"
        for name in names:
            elapsed_time = self.timers[name].elapsed(reset=reset) * 1000.0 / normalizer
            string += f" | {name}: {elapsed_time:.2f}"
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() == 0:
                print(string, flush=True)
        else:
            print(string, flush=True)

    def reset(self, names):
        for name in names:
            self.timers[name].reset()
