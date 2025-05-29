"""Tools to work with nested dictionaries."""

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")
U = TypeVar("U")


def _assert_dict_like(d: Any) -> None:
    """Assert that a value is a dictionary-like object."""
    if not hasattr(d, "items"):
        raise TypeError(f"Expected a dictionary-like object, got {type(d)}")


def flatten(
    d: dict[str, Any], *, fuse_keys: str | None = None
) -> dict[tuple[str, ...], Any] | dict[str, Any]:
    """Flatten a nested dictionary into a single level dictionary with tuple keys, preserving non-dict values.

    Args:
        - d (dict): A nested dictionary to flatten.
        - fuse_keys (str | None): If provided, joins the key tuple elements with this string to create string keys.
            If None, returns tuple keys.

    Returns:
        - dict: A flattened dictionary where nested dict keys become either tuple keys or fused string keys,
            but other values remain intact.

    Example:
        >>> d = {"a": {"b": [1, 2]}, "c": {"d": {"e": 3}}, "f": [4, 5]}
        >>> flatten(d)
        {('a', 'b'): [1, 2], ('c', 'd', 'e'): 3, ('f',): [4, 5]}
        >>> flatten(d, fuse_keys=".")
        {'a.b': [1, 2], 'c.d.e': 3, 'f': [4, 5]}
    """
    _assert_dict_like(d)

    def _flatten(
        d: dict[str, Any], parent_key: tuple[str, ...] = ()
    ) -> dict[tuple[str, ...], Any]:
        items: list[tuple[tuple[str, ...], Any]] = []
        for k, v in d.items():
            new_key = parent_key + (str(k),)
            if isinstance(v, dict):
                items.extend(_flatten(v, new_key).items())
            else:
                items.append((new_key, v))
        return dict(items)

    flattened = _flatten(d)

    if fuse_keys is not None:
        return {fuse_keys.join(k): v for k, v in flattened.items()}
    return flattened


def unflatten(
    d: dict[tuple[str, ...] | str, Any], *, split_keys: str | None = None
) -> dict[str, Any]:
    """Unflatten a flattened dictionary into a nested dictionary.

    Args:
        - d (dict): A flattened dictionary with either tuple keys or string keys.
        - split_keys (str | None): If provided, splits string keys with this string to create tuple keys.
            If None, expects tuple keys.

    Returns:
        - dict: A nested dictionary reconstructed from the flattened keys.

    Example:
        >>> d = {("a", "b"): [1, 2], ("c", "d", "e"): 3, ("f",): [4, 5]}
        >>> unflatten(d)
        {'a': {'b': [1, 2]}, 'c': {'d': {'e': 3}}, 'f': [4, 5]}
        >>> d = {"a.b": [1, 2], "c.d.e": 3, "f": [4, 5]}
        >>> unflatten(d, split_keys=".")
        {'a': {'b': [1, 2]}, 'c': {'d': {'e': 3}}, 'f': [4, 5]}
    """
    result: dict[str, Any] = {}

    for k, v in d.items():
        # Convert string keys to tuples if split_keys is provided
        keys = k.split(split_keys) if isinstance(k, str) and split_keys else k

        # Handle both string and tuple keys
        if not isinstance(keys, (tuple, list)):
            keys = (keys,)

        current = result
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = v

    return result


def get(
    d: dict[tuple[str, ...], Any],
    key: tuple[str, ...] | str,
    default: Any = None,
    sep: str = ".",
) -> Any:
    """Get a value from a nested dictionary using a tuple key.

    Equivalent behavior to .get for nested dictionaries.

    Args:
        - d (dict): A nested dictionary.
        - key (tuple): A tuple of keys to navigate through the dictionary.
        - default (Any): The value to return if the key is not found.
        - sep (str): The separator to use to split the key if it is a string.

    Returns:
        - Any: The value at the specified key. If the key is not found, the default value is returned.
    """
    _assert_dict_like(d)
    if isinstance(key, str):
        key = key.split(sep)
    if len(key) == 0:
        raise KeyError("Empty key")

    for k in key:
        if k not in d:
            return default
        d = d[k]
    return d


def getitem(d: dict[tuple[str, ...], Any], key: tuple[str, ...], sep: str = ".") -> Any:
    """Get a value from a nested dictionary using a tuple key.

    Equivalent behavior to __getitem__ for nested dictionaries.

    Args:
        - d (dict): A nested dictionary.
        - key (tuple): A tuple of keys to navigate through the dictionary.
        - sep (str): The separator to use to split the key if it is a string.

    Returns:
        - Any: The value at the specified key.
    """
    _assert_dict_like(d)
    if isinstance(key, str):
        key = key.split(sep)
    if len(key) == 0:
        raise KeyError("Empty key")

    for k in key:
        if k not in d:
            raise KeyError(f"Level {k=} of nested {key=} not found in dictionary")
        d = d[k]
    return d


def map_values(
    d: dict[str, Any],
    func: Callable[[Any], Any],
    *,
    apply_to_dicts: bool = False,
    in_place: bool = False,
) -> dict[str, Any]:
    """Apply a function to all values in a nested dictionary.

    Args:
        d (dict): A nested dictionary to map over.
        func (Callable): Function to apply to each value.
        apply_to_dicts (bool): If True, also applies func to intermediate dict values.
            If False (default), only applies to leaf values (non-dict values).
        in_place (bool): If True, modifies the original dictionary. If False (default),
            returns a new dictionary.

    Returns:
        dict: A new dictionary with the function applied to values, or the modified
            original dictionary if in_place=True.

    Example:
        >>> d = {"a": {"b": 1, "c": 2}, "d": 3}
        >>> map_nested(d, lambda x: x * 2)
        {'a': {'b': 2, 'c': 4}, 'd': 6}

        >>> map_nested(d, str)
        {'a': {'b': '1', 'c': '2'}, 'd': '3'}

        >>> # Apply to all values including dicts
        >>> map_nested(d, lambda x: f"value: {x}", apply_to_dicts=True)
        {'a': 'value: {'b': 1, 'c': 2}', 'd': 'value: 3'}
    """
    _assert_dict_like(d)

    def _map_recursive(obj: Any) -> Any:
        if isinstance(obj, dict):
            # Create new dict or use existing one based on in_place flag
            result = obj if in_place else {}

            for k, v in obj.items():
                mapped_value = _map_recursive(v)
                if in_place:
                    obj[k] = mapped_value
                else:
                    result[k] = mapped_value

            # Apply function to the dict itself if requested
            if apply_to_dicts:
                return func(result)
            return result
        else:
            # Apply function to leaf values
            return func(obj)

    return _map_recursive(d)


def map_keys(
    d: dict[str, Any],
    func: Callable[[str], str],
    *,
    recursive: bool = True,
    in_place: bool = False,
) -> dict[str, Any]:
    """Apply a function to all keys in a nested dictionary.

    Args:
        d (dict): A nested dictionary to map over.
        func (Callable): Function to apply to each key.
        recursive (bool): If True (default), applies to keys at all levels.
            If False, only applies to top-level keys.
        in_place (bool): If True, modifies the original dictionary. If False (default),
            returns a new dictionary.

    Returns:
        dict: A new dictionary with the function applied to keys.

    Example:
        >>> d = {"first_name": {"nested_key": 1}, "last_name": 2}
        >>> map_keys(d, lambda k: k.replace("_", "-"))
        {'first-name': {'nested-key': 1}, 'last-name': 2}

        >>> # Only top-level keys
        >>> map_keys(d, str.upper, recursive=False)
        {'FIRST_NAME': {'nested_key': 1}, 'LAST_NAME': 2}
    """
    _assert_dict_like(d)

    def _map_keys_recursive(obj: Any) -> Any:
        if isinstance(obj, dict):
            if in_place:
                # For in-place modification, we need to be careful about key changes
                items = list(obj.items())
                obj.clear()
                for k, v in items:
                    new_key = func(k)
                    new_value = _map_keys_recursive(v) if recursive else v
                    obj[new_key] = new_value
                return obj
            else:
                result = {}
                for k, v in obj.items():
                    new_key = func(k)
                    new_value = _map_keys_recursive(v) if recursive else v
                    result[new_key] = new_value
                return result
        else:
            return obj

    return _map_keys_recursive(d)


def map_items(
    d: dict[str, Any],
    func: Callable[[str, Any], tuple[str, Any]],
    *,
    recursive: bool = True,
    in_place: bool = False,
) -> dict[str, Any]:
    """Apply a function to all key-value pairs in a nested dictionary.

    Args:
        d (dict): A nested dictionary to map over.
        func (Callable): Function that takes (key, value) and returns (new_key, new_value).
        recursive (bool): If True (default), applies to items at all levels.
        in_place (bool): If True, modifies the original dictionary. If False (default),
            returns a new dictionary.

    Returns:
        dict: A new dictionary with the function applied to key-value pairs.

    Example:
        >>> d = {"a": {"b": 1}, "c": 2}
        >>> map_items(d, lambda k, v: (k.upper(), v * 10 if not isinstance(v, dict) else v))
        {'A': {'B': 10}, 'C': 20}
    """
    _assert_dict_like(d)

    def _map_items_recursive(obj: Any) -> Any:
        if isinstance(obj, dict):
            if in_place:
                items = list(obj.items())
                obj.clear()
                for k, v in items:
                    processed_value = _map_items_recursive(v) if recursive else v
                    new_k, new_v = func(k, processed_value)
                    obj[new_k] = new_v
                return obj
            else:
                result = {}
                for k, v in obj.items():
                    processed_value = _map_items_recursive(v) if recursive else v
                    new_k, new_v = func(k, processed_value)
                    result[new_k] = new_v
                return result
        else:
            return obj

    return _map_items_recursive(d)


def map_paths(
    d: dict[str, Any], func: Callable[[tuple[str, ...], Any], Any]
) -> dict[str, Any]:
    """Apply a function to values with their full path context.

    Args:
        d (dict): A nested dictionary to map over.
        func (Callable): Function that takes (path_tuple, value) and returns new_value.
            Only called for leaf values (non-dict values).

    Returns:
        dict: A new dictionary with the function applied based on paths.

    Example:
        >>> d = {"user": {"profile": {"name": "John", "age": 30}}, "settings": {"theme": "dark"}}
        >>> map_paths(d, lambda path, value: f"{'.'.join(path)}: {value}")
        {'user': {'profile': {'name': 'user.profile.name: John', 'age': 'user.profile.age: 30'}},
         'settings': {'theme': 'settings.theme: dark'}}
    """
    _assert_dict_like(d)

    def _map_with_path(obj: Any, path: tuple[str, ...] = ()) -> Any:
        if isinstance(obj, dict):
            result = {}
            for k, v in obj.items():
                current_path = path + (k,)
                result[k] = _map_with_path(v, current_path)
            return result
        else:
            # Apply function to leaf values with their path
            return func(path, obj)

    return _map_with_path(d)
