from collections.abc import Callable
from functools import wraps
from typing import Any


def attempt(default_value: Any = None) -> Callable:
    """
    A decorator that wraps a function in a try-except block, returning a default value on exception.

    Args:
        - default_value: Value to return if the function raises an exception. Defaults to None.

    Returns:
        - The decorated function that handles exceptions gracefully.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                return func(*args, **kwargs)
            except KeyboardInterrupt as e:
                raise e
            except Exception:
                return default_value

        return wrapper

    return decorator
