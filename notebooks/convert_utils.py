
def print_keys(d, indent=0, max_depth=10):
    if indent > max_depth:
        return
    for key, value in d.items():
        info = type(value).__name__
        if hasattr(value, "shape"):          # numpy arrays, DataFrames
            info += f" {value.shape}"
        elif isinstance(value, (list, tuple)):
            info += f" len={len(value)}"
        print("  " * indent + f"{key}: {info}")

        if isinstance(value, dict):
            print_keys(value, indent + 1, max_depth)
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            print("  " * (indent + 1) + "[0]:")
            print_keys(value[0], indent + 2, max_depth)
