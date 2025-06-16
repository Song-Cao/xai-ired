def exists(x: object) -> bool:
    return x is not None


def default(x: object, default: object) -> object:
    return x if exists(x) else default
