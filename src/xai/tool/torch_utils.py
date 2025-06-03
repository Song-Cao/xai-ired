import time
from collections.abc import Sequence
from typing import Any
import socket
import os
import logging
import torch
from torch import Tensor, nn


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


def get_rank() -> int:
    """Get the rank of the current process. Always returns 0 if not distributed."""
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    else:
        return 0


def print_rank_0(*message: Any):
    if get_rank() == 0:
        print(*message, flush=True)


def compute_grad_norm(model: nn.Module) -> Tensor:
    """Compute grad norm on the fly for all trainable parameters"""
    norm_squared = torch.tensor(0.0, device=model.device, dtype=torch.float32)

    for p in model.parameters():
        if p.grad is not None:
            norm_squared += p.grad.detach().to(torch.float32).pow(2).sum()

    return norm_squared.sqrt()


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


class RankedLogger(logging.LoggerAdapter):
    """A multi-GPU-friendly python command line logger.

    Modified from https://github.com/ashleve/lightning-hydra-template/blob/main/src/utils/pylogger.py
    """

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Any | None = None,
    ) -> None:
        """Initializes a multi-GPU-friendly python command line logger that logs on all processes
        with their rank prefixed in the log message.

        Args:
            name: The name of the logger. Default is ``__name__``.
            rank_zero_only: Whether to force all logs to only occur on the rank zero process. Default is `False`.
            extra: (Optional) A dict-like object which provides contextual information. See `logging.LoggerAdapter`.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(
        self, level: int, msg: str, rank: int | None = None, *args, **kwargs
    ) -> None:
        """Delegate a log call to the underlying logger, after prefixing its message with the rank
        of the process it's being logged from.

        If `'rank'` is provided, then the log will only occur on that rank/process.

        Args:
            level: The level to log at. Look at `logging.__init__.py` for more information.
            msg: The message to log.
            rank: The rank to log at. If None, logs on all ranks.
            *args: Additional args to pass to the underlying logging function.
            **kwargs: Any additional keyword args to pass to the underlying logging function.
        """
        should_log = self.isEnabledFor(level) and (
            not self.rank_zero_only or get_rank() == 0
        )
        if not should_log:
            # ... early exit
            return

        msg, kwargs = self.process(msg, kwargs)
        current_rank = get_rank()
        hostname = socket.gethostname()
        pid = os.getpid()
        msg = f"[{hostname}:{pid}|rank {current_rank}]: {msg}"
        self.logger.log(level, msg, *args, **kwargs)
