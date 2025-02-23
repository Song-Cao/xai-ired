from functools import wraps

def attempt(default_value=None):
    """
    A decorator that wraps a function in a try-except block, returning a default value on exception.
    
    Args:
        - default_value: Value to return if the function raises an exception. Defaults to None.
    
    Returns:
        - The decorated function that handles exceptions gracefully.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                return default_value
        return wrapper
    return decorator