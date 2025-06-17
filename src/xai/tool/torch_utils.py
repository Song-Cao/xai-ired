import logging
import socket
import time
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import torch
from colorlog import ColoredFormatter
from toolz import valmap
from torch import Tensor, nn
from torch._prims_common import DeviceLikeType
from torch.types import _dtype


def get_memory_usage(device: torch.device) -> float:
    """Returns the amount of memory allocated on the given device in GB."""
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


def device_of(obj: Any) -> torch.device:
    """Get the device of a PyTorch object, e.g. a `nn.Module` or a `Tensor`."""
    if hasattr(obj, "device"):
        return obj.device
    elif hasattr(obj, "parameters"):
        return next(obj.parameters()).device
    else:
        raise ValueError(f"Unsupported type: {type(obj)}")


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
    """A multi-GPU-friendly python command line logger with color support.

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
        logger.propagate = False  # Prevent duplicate messages

        # Add color to the logger
        log_colors = {
            "DEBUG": "white",
            "INFO": "bold_black",
            "WARNING": "bold_yellow",
            "ERROR": "bold_red",
            "CRITICAL": "bold_red,bg_white",
        }
        formatter = ColoredFormatter(
            "%(bold_white)s%(asctime)s%(reset)s | %(log_color)s%(levelname)s%(reset)s | "
            "%(cyan)s%(filename)s:%(lineno)d%(reset)s|%(cyan)s%(hostname)s:%(process)d|r%(rank)d%(reset)s: "
            "%(log_color)s%(message)s%(reset)s",
            log_colors=log_colors,
            datefmt="%m/%d-%H:%M:%S",
        )

        # Check if handlers already exist to avoid adding duplicates
        if not logger.hasHandlers():
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(
        self,
        level: int,
        msg: str,
        rank: int | None = None,
        *args: Any,
        **kwargs: Any,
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
            return

        msg, kwargs = self.process(msg, kwargs)
        current_rank = get_rank()
        hostname = socket.gethostname()

        # Safely handle the extra dictionary
        if "extra" not in kwargs or kwargs["extra"] is None:
            kwargs["extra"] = {}

        kwargs["extra"].update({"hostname": hostname, "rank": current_rank})

        self.logger.log(level, msg, *args, **kwargs)


@contextmanager
def _suppress_tracer_warnings():
    """
    Context manager to temporarily suppress known warnings in torch.jit.trace().
    Note: Cannot use catch_warnings because of https://bugs.python.org/issue29672

    References:
        - https://github.com/NVlabs/edm2/blob/main/torch_utils/misc.py
    """
    tracer_warning_filter = ("ignore", None, torch.jit.TracerWarning, None, 0)
    warnings.filters.insert(0, tracer_warning_filter)
    yield
    warnings.filters.remove(tracer_warning_filter)


def assert_shape(tensor: Tensor, ref_shape: Sequence[int | None]):
    """
    Assert that the shape of a tensor matches the given list of integers.
    None indicates that the size of a dimension is allowed to vary.
    Performs symbolic assertion when used in torch.jit.trace().

    Args:
        - tensor (Tensor): The tensor to check the shape of.
        - ref_shape (Sequence[int | None]): The expected shape of the tensor.

    References:
        - https://github.com/NVlabs/edm2/blob/main/torch_utils/misc.py
    """

    if tensor.ndim != len(ref_shape):
        raise AssertionError(
            f"Wrong number of dimensions: got {tensor.ndim}, expected {len(ref_shape)}"
        )

    for idx, (size, ref_size) in enumerate(zip(tensor.shape, ref_shape, strict=False)):
        if tensor.ndim != len(ref_shape):
            raise AssertionError(
                f"Wrong number of dimensions: got {tensor.ndim}, expected {len(ref_shape)}"
            )

        for idx, (size, ref_size) in enumerate(
            zip(tensor.shape, ref_shape, strict=False)
        ):
            if ref_size is None:
                pass
            elif isinstance(ref_size, torch.Tensor):
                with (
                    _suppress_tracer_warnings()
                ):  # as_tensor results are registered as constants
                    torch._assert(
                        torch.equal(torch.as_tensor(size), ref_size),
                        f"Wrong size for dimension {idx}",
                    )
            elif isinstance(size, torch.Tensor):
                with (
                    _suppress_tracer_warnings()
                ):  # as_tensor results are registered as constants
                    torch._assert(
                        torch.equal(size, torch.as_tensor(ref_size)),
                        f"Wrong size for dimension {idx}: expected {ref_size}",
                    )
            elif size != ref_size:
                raise AssertionError(
                    f"Wrong size for dimension {idx}: got {size}, expected {ref_size}"
                )


def assert_same_shape(tensor: Tensor, ref_tensor: Tensor) -> None:
    """Assert that two tensors have the same shape."""
    assert_shape(tensor, ref_tensor.shape)


def map_to(
    x: Any,
    *,
    device: DeviceLikeType | None = None,
    dtype: _dtype | None = None,
    non_blocking: bool = False,
    **to_kwargs,
) -> Any:
    """
    Recursively applies the `.to()` method to all tensors in a nested structure.

    This function handles nested structures such as dictionaries and lists, applying the `.to()` method
    to any PyTorch tensors while leaving other types unchanged.

    NOTE: If you are instantiating a new tensor, you should use the `device` and `dtype` arguments
    instead of calling `map_to()` on the tensor.
    (https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html#create-tensors-directly-on-the-target-device)


    Args:
        - x (Any): The input structure, which can be a tensor, dictionary, list, or any other type.
        - device (DeviceLikeType | None): The target device to move tensors to (e.g., 'cpu', 'cuda').
        - dtype (_dtype | None): The target dtype to cast tensors to.
        - non_blocking (bool): Whether to use non-blocking transfers when possible.
        - **to_kwargs: Additional keyword arguments to pass to the `.to()` method.

    Returns:
        - Any: The input structure with all contained tensors processed by the `.to()` method.

    Example:
        >>> data = {"tensor": torch.tensor([1, 2, 3]), "list": [torch.tensor([4, 5]), "string"]}
        >>> map_to(data, device="cuda", dtype=torch.float32)
        {'tensor': tensor([1., 2., 3.], device='cuda:0', dtype=torch.float32),
         'list': [tensor([4., 5.], device='cuda:0', dtype=torch.float32), 'string']}
    """
    if device is None and dtype is None:
        raise ValueError("Must provide at least one of `device` or `dtype`")

    if isinstance(x, dict):
        return valmap(
            lambda v: map_to(
                v, device=device, dtype=dtype, non_blocking=non_blocking, **to_kwargs
            ),
            x,
        )
    elif isinstance(x, (list, tuple)):
        return type(x)(
            map(
                lambda v: map_to(
                    v,
                    device=device,
                    dtype=dtype,
                    non_blocking=non_blocking,
                    **to_kwargs,
                ),
                x,
            )
        )
    elif isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype, non_blocking=non_blocking, **to_kwargs)
    else:
        return x
