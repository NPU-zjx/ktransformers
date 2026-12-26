"""Load a class or function from a Python file named in the recipe."""

import importlib.util
import sys

from ktrl.trainer.precision_gate import digest


def load_object(extension):
    """`extension` is the resolved recipe entry: path, name, sha256. The file may not change during a run."""
    path, name = extension["path"], extension["name"]
    if digest(path) != extension["sha256"]:
        raise RuntimeError(f"{path} changed after the recipe was read")
    module_name = f"ktrl_extension_{extension['sha256'][:16]}"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = sys.modules[module_name] = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[module_name]
            raise
    if not hasattr(sys.modules[module_name], name):
        raise ValueError(f"{path} does not define {name}")
    return getattr(sys.modules[module_name], name)
